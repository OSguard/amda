"""Check torch.fft and torch.stft on the GPU against CPU FP64 and measure throughput.

Needs a CUDA build of PyTorch that resolves libcufft to libamda_compat. For a ROCm
baseline on the same card, run --bench-only --save FILE in a ROCm PyTorch
environment and pass the file with --baseline here.
"""
import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--c-test")
parser.add_argument("--smoke", action="store_true", help="short mock run")
parser.add_argument("--mock", action="store_true", help="448 small cases, no timing or leak run")
parser.add_argument("--no-bench", action="store_true", help="skip timings, e.g. for the full mock suite")
parser.add_argument("--bench-only", action="store_true", help="also usable with ROCm torch")
parser.add_argument("--save", type=Path, help="write benchmark microseconds as JSON")
parser.add_argument("--baseline", type=Path, help="JSON from ROCm --bench-only --save")
args = parser.parse_args()
torch.manual_seed(127)
torch.set_num_threads(1)
rows = []
errors = []
timings = {}
baseline = json.loads(args.baseline.read_text()) if args.baseline else {}


def run(name, fn):
    try:
        detail = fn()
        rows.append((name, "PASS", detail or ""))
    except Exception as exc:
        errors.append((name, str(exc)))
        rows.append((name, "FAIL", str(exc).strip().split("\n")[0][:130] or repr(exc)))


def compare(actual, ref, n, factor=1):
    out = actual.detach().cpu().to(ref.dtype)
    diff = torch.linalg.vector_norm(out - ref).item()
    norm = torch.linalg.vector_norm(ref).item()
    rel = diff / norm if norm else diff
    eps = 5e-7 if actual.dtype in (torch.float32, torch.complex64) else 1e-15
    limit = factor * eps * math.log2(n)
    if not rel <= limit:
        raise AssertionError(f"L2 {rel:.3g} exceeds {limit:.3g}")
    return rel


def matrix(kind, dtype):
    lengths = [1, 2, 3, 4, 5, 7, 8, 11, 13, 16, 17, 25, 30, 31, 32, 63, 64,
               97, 100, 127, 128, 160, 192, 255, 256, 257, 320, 400, 480, 512,
               600, 768, 960, 1024, 1025, 1536, 2048, 4096, 8191, 16384, 65537]
    if args.smoke:
        lengths = [8, 17, 32]
    elif args.mock:
        lengths = [*range(1, 26), 97, 400, 1024]
    worst = 0
    cases = 0
    complex_type = torch.complex64 if dtype == torch.float32 else torch.complex128
    for n in lengths:
        for stride in (1, 2):
            batch = 1 if stride == 1 else 3
            length = n // 2 + 1 if kind == "irfft" else n
            dt = dtype if kind == "rfft" else complex_type
            base = torch.randn(batch, length * stride, dtype=dt)
            x, gpu = base[:, ::stride], base.cuda()[:, ::stride]
            axis = -1
            if stride == 2:
                x, gpu, axis = x.T, gpu.T, 0
            ref_type = torch.float64 if kind == "rfft" else torch.complex128
            func = getattr(torch.fft, kind)
            try:
                ref = func(x.to(ref_type), n=n, dim=axis)
                # torch's out= interface is also exercised with aliased buffers.
                kwargs = {"out": gpu} if kind in ("fft", "ifft") and stride == 1 else {}
                actual = func(gpu, n=n, dim=axis, **kwargs)
                worst = max(worst, compare(actual, ref, n))
                cases += 1
            except Exception as exc:
                raise RuntimeError(f"N={n} stride={stride} {exc}") from exc
    return f"{cases} cases, max L2 {worst:.3g}"


def multidim():
    worst = 0
    for axes in [(1, 3), (3, 2), (1, 2, 3), (3, 1, 2)]:
        shape = (2, 3, 5, 8)
        sizes = [shape[a] for a in axes]
        n = math.prod(sizes)
        x = torch.randn(shape, dtype=torch.float64)
        z = torch.randn(shape, dtype=torch.complex128)
        for func, data in [(torch.fft.fftn, z), (torch.fft.ifftn, z), (torch.fft.rfftn, x)]:
            out = func(data.cuda(), dim=axes)
            worst = max(worst, compare(out, func(data, dim=axes), n))
        back = torch.fft.irfftn(out, s=sizes, dim=axes)
        worst = max(worst, compare(back, x, n, 2))
    return f"16 cases, max L2 {worst:.3g}"


def audio(n):
    x = torch.randn(2, n * 12, dtype=torch.float32)
    win = torch.hann_window(n)
    ref = torch.stft(x.double(), n, hop_length=n//4, window=win.double(), return_complex=True)
    spec = torch.stft(x.cuda(), n, hop_length=n//4, window=win.cuda(), return_complex=True)
    fwd = compare(spec, ref, n)
    back = torch.istft(spec, n, hop_length=n//4, window=win.cuda(), length=x.size(-1))
    return f"L2 {fwd:.3g}, round trip {compare(back, x.double(), n, 2):.3g}"


def autograd():
    cotangent = torch.randn(3, 129, dtype=torch.complex64)

    def grad(x):
        x.requires_grad_()
        y = torch.fft.rfft(x)
        return torch.autograd.grad(y, x, cotangent.to(y))[0]
    x = torch.randn(3, 257)
    return f"gradient L2 {compare(grad(x.cuda()), grad(x.double()), 257, 2):.3g}"


def streams():
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    jobs = []
    for i in range(8):
        with torch.cuda.stream(streams[i % 2]):
            x = torch.randn(4, 400)
            jobs.append((torch.fft.rfft(x.cuda()), torch.fft.rfft(x.double())))
    for stream in streams:
        stream.synchronize()
    return f"max L2 {max(compare(y, ref, 400) for y, ref in jobs):.3g}"


def lifetime():
    fft = ct.CDLL("libcufft.so.12")
    x = torch.randn(256, dtype=torch.complex64, device="cuda")
    y = torch.empty_like(x)
    def cycle(count):
        for _ in range(count):
            plan = ct.c_int()
            if fft.cufftPlan1d(ct.byref(plan), 256, 0x29, 1):
                raise RuntimeError("plan creation")
            try:
                if fft.cufftExecC2C(plan, ct.c_void_p(x.data_ptr()), ct.c_void_p(y.data_ptr()), -1):
                    raise RuntimeError("plan execution")
            finally:
                if fft.cufftDestroy(plan):
                    raise RuntimeError("plan destruction")
        torch.cuda.synchronize()
        return torch.cuda.mem_get_info()[0], int(Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")
    free, rss = cycle(100)
    end, resident = cycle(10000)
    delta = f"VRAM {free-end:+d} B, RSS {resident-rss:+d} B"
    if free-end > 2**20 or resident-rss > 8*2**20:
        raise AssertionError(delta)
    return delta


def bench(n):
    batch = max(4, 2**19//n)
    x = torch.randn(batch, n, dtype=torch.complex64, device="cuda")
    def sample():
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(25):
            torch.fft.fft(x)
        torch.cuda.synchronize()
        return (time.perf_counter()-start)*1e6/25
    sample()
    us = statistics.median(sample() for _ in range(5))
    timings[str(n)] = us
    result = f"batch {batch}, {us:.2f} us"
    if str(n) in baseline:
        ratio = us/baseline[str(n)]
        result += f", {ratio:.2f}x ROCm"
        if ratio > 3:
            raise AssertionError(result)
    return result


if args.c_test:
    run("C ABI", lambda: subprocess.check_output([args.c_test], text=True).strip())
if os.getenv("FFT_EXPECT"):
    loaded = {Path(line.split()[-1]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
              if "libamda_compat.so" in line}
    if loaded != {Path(os.environ["FFT_EXPECT"]).resolve()}:
        sys.exit(f"Wrong AMDA compat library loaded: {loaded}")
if not args.bench_only:
    for kind in ("fft", "ifft", "rfft", "irfft"):
        for dtype in (torch.float32, torch.float64):
            run(f"{kind} {dtype}", lambda: matrix(kind, dtype))
    run("2D / 3D", multidim)
    if not args.smoke:
        for n in ([400] if args.mock else [400, 512, 4096]):
            run(f"STFT / ISTFT {n}", lambda: audio(n))
        run("autograd", autograd)
        run("two streams", streams)
        if not args.mock:
            run("10,000 plans", lifetime)
if not args.smoke and not args.mock and not args.no_bench:
    for n in (128, 256, 512, 1024, 2048, 4096, 16384, 65536):
        run(f"C2C {n}", lambda: bench(n))
if args.save:
    args.save.write_text(json.dumps(timings, indent=2) + "\n")
print("| Test | Status | Result |\n|---|---|---|")
for name, status, result in rows:
    print(f"| {name} | {status} | {result} |")
sys.exit(int(bool(errors)))
