"""AMDA driver probes. Run via run.py, one process per policy."""
import ctypes as c
import json
from pathlib import Path
import struct
import sys

P = c.c_void_p
SIZE = 131072
FLIP = bytes(reversed(range(256)))
ROOT = Path(__file__).resolve().parents[2]


def emit(**row):
    print("RESULT " + json.dumps(row), flush=True)


def call(name, *args):
    rc = getattr(lib, "cu" + name)(*args)
    if rc:
        raise RuntimeError(f"cu{name} returned {rc}")


def handle(name, *args):
    ptr = P()
    call(name, c.byref(ptr), *args)
    return ptr


def kernel(name, source):
    module = handle("ModuleLoadData", source)
    func = handle("ModuleGetFunction", module, name.encode())

    if name == "bounds64":
        arch = c.c_int()
        call("FuncGetAttribute", c.byref(arch), 5, func)
        emit(group="target", case="sm_61", error=None if arch.value == 61 else f"got {arch.value}")

    def launch(ptr, threads, stream, blocks=1, *extra):
        params = (P * (1+len(extra)))(*map(c.addressof, (ptr, *extra)))
        call("LaunchKernel", func, blocks, 1, 1, threads, 1, 1, 0, stream, params, None)
    return launch


def put(ptr, data, stream):
    call("MemcpyHtoDAsync_v2", ptr, data, c.c_size_t(len(data)), stream)


def read(ptr, size, stream):
    out = c.create_string_buffer(size)
    call("MemcpyDtoHAsync_v2", out, ptr, c.c_size_t(size), stream)
    call("StreamSynchronize", stream)
    return out.raw


def check(group, case, got, want):
    error = None
    if got != want:
        i = next(i for i, (x, y) in enumerate(zip(got, want)) if x != y)
        error = f"byte {i}: got {got[i]}, expected {want[i]}"
    emit(group=group, case=case, error=error)


FLIP_PTX = b""".version 8.0
.target sm_61
.address_size 64
.visible .entry flip(.param .u64 data) {
    .reg .b64 %rd<3>;
    .reg .b32 %r<5>;
    ld.param.u64 %rd0, [data];
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mad.lo.u32 %r2, %r0, 128, %r1;
    mul.wide.u32 %rd1, %r2, 4;
    add.u64 %rd2, %rd0, %rd1;
    ld.global.u32 %r3, [%rd2];
    not.b32 %r4, %r3;
    st.global.u32 [%rd2], %r4;
    ret;
}
"""


def matrix(profile, rounds):
    a, b = [handle("MemAlloc_v2", c.c_size_t(SIZE)) for _ in range(2)]
    s, t = [handle("StreamCreate", 1) for _ in range(2)]
    flip = kernel("flip", FLIP_PTX)
    poison = b'\x5a' * SIZE
    for r in range(rounds):
        for n in (1, 15, 16, 4095, 4096, 4097, 65535, 65536, 65537):
            for x, y in ((64, 64), (65, 67)):
                for dirty in (False, True):
                    case = f"{r}/{n}/{x}-{y}/{'gpu' if dirty else 'host'}"
                    data = bytes((i + r + n + x + dirty) % 256 for i in range(256)) * 512
                    put(a, data, s)
                    put(b, poison, s)
                    if dirty:
                        flip(a, 128, s, 256)
                        flip(b, 128, s, 256)
                        data = data.translate(FLIP)
                    want = bytearray(poison.translate(FLIP) if dirty else poison)
                    want[y:y+n] = data[x:x+n]
                    call("MemcpyDtoDAsync_v2", P(b.value+y), P(a.value+x), c.c_size_t(n), s)
                    # Read a short view first, then consume the whole destination on GPU.
                    check(profile+"/view", case, read(P(b.value+y), n, s), data[x:x+n])
                    # Invert the destination, repeat D2D and consume without a host fence.
                    flip(b, 128, s, 256)
                    call("MemcpyDtoDAsync_v2", P(b.value+y), P(a.value+x), c.c_size_t(n), s)
                    flip(b, 128, s, 256)
                    want = bytearray(want.translate(FLIP))
                    want[y:y+n] = data[x:x+n]
                    check(profile+"/d2d", case, read(b, SIZE, s), want.translate(FLIP))
                    put(P(a.value+x), poison[:n], s)
                    flip(a, 128, s, 256)
                    want = data[:x] + poison[:n] + data[x+n:]
                    check(profile+"/host", case, read(a, SIZE, s), want.translate(FLIP))

    event = handle("EventCreate", 2)
    for i, consumer in enumerate((s, t, s, t)):
        data = bytes([i+13]) * (512 if i < 2 else SIZE)
        put(a, data, s)
        call("EventRecord", event, s)
        if consumer is t:
            call("StreamWaitEvent", consumer, event, 0)
        flip(a, 128, consumer, len(data)//512)
        check(profile+"/event", str(i), read(a, len(data), consumer), data.translate(FLIP))

    call("StreamBeginCapture_v2", s, 0)
    flip(a, 128, s, 256)
    graph = P()
    call("StreamEndCapture", s, c.byref(graph))
    exe = handle("GraphInstantiateWithFlags", graph, c.c_uint64(0))
    for i in range(2):
        data = bytes([i+31]) * SIZE
        put(a, data, s)
        call("GraphLaunch", exe, s)
        check(profile+"/graph", str(i), read(a, SIZE, s), data.translate(FLIP))


def ptx():
    buf = handle("MemAlloc_v2", c.c_size_t(16384))
    stream = handle("StreamCreate", 1)
    bounds = kernel("bounds64", (ROOT/"crates/amda-compiler/tests/bounds64.ptx").read_bytes())
    put(buf, bytes(32), stream)
    bounds(buf, 1, stream)
    for i, (v, name) in enumerate(zip((-1, 2**32, 1, 2**32),
                                      ("min.s64", "max.s64", "min.u64", "max.u64"))):
        check("bounds64", name, read(P(buf.value+8*i), 8, stream), struct.pack("<q", v))


def shuffle():
    buf = handle("MemAlloc_v2", c.c_size_t(4))
    stream = handle("StreamCreate", 1)
    run = kernel("block_sum", (ROOT/"crates/amda-cuda/tests/block_sum.ptx").read_bytes())
    for threads, valid in ((32, 1), (32, 31), (32, 32), (112, 112), (128, 112), (128, 109)):
        put(buf, bytes(4), stream)
        run(buf, threads, stream, 1, c.c_uint(valid))
        check("shuffle", f"{threads}/{valid}", read(buf, 4, stream), struct.pack("<f", valid))


def scratch():
    buf = handle("MemAlloc_v2", c.c_size_t(4096))
    stream = handle("StreamCreate", 1)
    run = kernel("scratch", Path(__file__).with_name("scratch.ptx").read_bytes())
    for n in (32, 256, 1024):
        put(buf, struct.pack(f"<{n}I", *(i+64 for i in range(n))), stream)
        run(buf, n, stream)
        check("scratch", str(n), read(buf, 4*n, stream), struct.pack(f"<{n}I", *range(n)))


def private():
    buf = handle("MemAlloc_v2", c.c_size_t(16384))
    stream = handle("StreamCreate", 1)
    mixed = kernel("mixed_tail", Path(__file__).with_name("mixed_tail.ptx").read_bytes())
    for n in (17, 32, 256, 1024):
        put(buf, b'\xaa' * 8 + b'\xcc' * (8*n), stream)
        mixed(buf, n, stream)
        check("private", str(n), read(buf, 8*n+8, stream), b'\xaa'*144 + bytes(8*(n-17)))


if __name__ == "__main__":
    lib = c.CDLL(sys.argv[1])
    profile = sys.argv[2]
    call("Init", 0)
    name = c.create_string_buffer(256)
    call("DeviceGetName", name, 256, 0)
    pci = c.create_string_buffer(32)
    call("DeviceGetPCIBusId", pci, 32, 0)
    emit(card=name.value.decode(), pci=pci.value.decode())
    ctx = handle("CtxCreate_v2", 0, 0)
    if profile == "ptx":
        ptx()
    elif profile == "shuffle":
        shuffle()
    elif profile == "scratch":
        scratch()
    elif profile == "private":
        private()
    else:
        matrix(profile, int(sys.argv[3]))
    call("CtxDestroy_v2", ctx)
