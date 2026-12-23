"""Run AMDA conformance probes against one release tree, device zero."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tree", type=Path, default=HERE.parents[1])
parser.add_argument("--out", type=Path, default=Path("conformance"))
parser.add_argument("--rounds", type=int, default=1)
parser.add_argument("--mock", action="store_true")
args = parser.parse_args()
if args.rounds < 1:
    parser.error("rounds must be positive")
missing = [tool for tool in ("llc", "ld.lld") if not shutil.which(tool)]
if missing:
    parser.error("not on PATH: " + ", ".join(missing))
tree = args.tree.resolve()
out = args.out
out.mkdir(parents=True, exist_ok=True)
release = tree/"target/release"
lib = release/"libamda_cuda.so"
cli = release/"amda"
env = dict(os.environ, AMDA_BACKEND="mock" if args.mock else "kfd")
commit = sp.check_output(["git", "-C", tree, "rev-parse", "HEAD"], text=True).strip()
data = dict(schema=1, backend=env["AMDA_BACKEND"], commit=commit,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            driver="mock" if args.mock else "amdgpu / Linux "+platform.release(),
            card="unknown", isa="unknown", rounds=args.rounds, groups={}, failures=[],
            complete=False, seconds={})
start = time.monotonic()


def save():
    data["elapsed"] = round(time.monotonic()-start, 3)
    lines = ["# AMDA conformance", ""]
    for key in ("backend", "card", "pci", "device", "isa", "driver", "commit", "utc", "complete"):
        lines.append(f"- {key} = {data.get(key, 'unknown')}")
    lines += ["", "| Group | Passed | Total |", "|---|---:|---:|"]
    for key, counts in data["groups"].items():
        lines.append(f"| {key} | {counts['passed']} | {counts['total']} |")
    for suffix, content in [("json", json.dumps(data, indent=2)), ("md", "\n".join(lines))]:
        temp = out/("report."+suffix+".tmp")
        temp.write_text(content+"\n")
        temp.replace(out/("report."+suffix))


def result(group, case, error=None):
    counts = data["groups"].setdefault(group, dict(passed=0, total=0))
    counts["total"] += 1
    if error is None:
        counts["passed"] += 1
    else:
        data["failures"].append(dict(group=group, case=case, error=error))


def execute(label, cmd, settings):
    then = time.monotonic()
    print("Running", label, flush=True)
    proc = sp.run(cmd, env=settings, stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
    data["seconds"][label] = round(time.monotonic()-then, 3)
    (out/(label+".log")).write_text(proc.stdout)
    if proc.returncode:
        result("execution", label, f"exit {proc.returncode}, see {label}.log")
    return proc


save()
data["library_sha256"] = hashlib.sha256(lib.read_bytes()).hexdigest()
info = execute("info", [cli, "info"], env)
first = info.stdout.partition("Device [1]")[0]
isa = re.search(r"ISA Target\s*:\s*(gfx\w+)", first)
backend = re.search(r"Backend\s*:\s*(\S+)", first)
if not (isa and backend and backend[1].startswith(env["AMDA_BACKEND"])):
    result("execution", "device", "unexpected backend or no ISA")
    save()
    sys.exit(2)
data["isa"] = isa[1]
ir = execute("ir", [cli, "compile", HERE.parents[1]/"crates/amda-compiler/tests/bounds64.ptx",
                    "--target", "gfx1030", "--emit", "llvm"], env)
for pred in ("slt", "sgt", "ult", "ugt"):
    result("ir-gfx1030", pred, None if f"icmp {pred} i64" in ir.stdout else "missing i64 compare")
save()
profiles = ["ptx", "shuffle", "auto", "scratch"]
if not args.mock:
    profiles += ["hal", "cpu", "blit", "private"]
for profile in profiles:
    hal = profile in ("hal", "cpu")
    settings = dict(env, AMDA_DISABLE_SDMA=str(int(profile == "cpu")),
                    AMDA_DISABLE_COMPUTE_DTOD=str(int(hal)),
                    AMDA_DISABLE_COMPUTE_HTOD=str(int(hal)),
                    AMDA_DISABLE_COMPUTE_DTOH=str(int(hal)),
                    AMDA_FORCE_COMPUTE_DTOD="0")
    settings.pop("AMDA_COMPUTE_DTOD_MIN", None)
    if profile == "blit":
        settings["AMDA_COMPUTE_DTOD_MIN"] = "16"
    data["running"] = profile
    save()
    proc = execute(profile, [sys.executable, HERE/"probe.py", lib, profile, str(args.rounds)], settings)
    del data["running"]
    count = 0
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            row = json.loads(line[7:])
            if "card" in row:
                data.update(row)
                if not args.mock:
                    device = Path("/sys/bus/pci/devices")/row["pci"]
                    for key in ("vendor", "device", "subsystem_vendor", "subsystem_device", "product_name"):
                        attr = device/key
                        if attr.is_file() and os.access(attr, os.R_OK):
                            data[key] = attr.read_text().strip()
                    version = Path("/sys/module/amdgpu/version")
                    if version.is_file():
                        data["driver"] = "amdgpu "+version.read_text().strip()+" / Linux "+platform.release()
            else:
                result(**row)
                count += 1
    expected = {"ptx": 5, "shuffle": 6, "scratch": 3, "private": 4}.get(profile, 108*args.rounds+6)
    if count != expected:
        result("execution", profile, f"received {count}/{expected} checks")
    save()
    if proc.returncode < 0:
        break
else:
    data["complete"] = "execution" not in data["groups"]
save()
print((out/"report.md").read_text())
sys.exit(int(bool(data["failures"])))
