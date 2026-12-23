# Single-device conformance smoke test

478 small checks that run in a few seconds and need nothing but Python 3 and a
release build. They compare driver copies, events, graphs, shuffles, 64-bit
integer PTX and private/scratch addressing against values computed on the CPU.

```bash
cargo build --release --workspace
python3 scripts/conformance/run.py --out results
```

- LLVM tools (`llc`, `ld.lld`) must be on `PATH`. The run uses device 0.
- Use a fresh output directory, exclusive GPU access and an external timeout:
  on old builds the scratch test can expose a dispatch hang.
- `--tree PATH` tests another built checkout, for example an older commit.
- `--rounds N` repeats the copy cases. `--mock` runs the subset that needs no GPU.

## What is checked

Each copy case covers one length, one pair of source/destination offsets and one
producer (host upload or GPU kernel). It checks a direct read, a GPU consumer
without a host fence in between, and a partial upload including untouched bytes.

The copy cases run under several profiles: `auto` (defaults), `hal` (no compute
copies), `cpu` (no SDMA and no compute copies) and `blit` (compute copies from
16 bytes). A profile requests a path; eligibility, mapping and queue state still
decide which engine is used.

The IR check always targets gfx1030. The mixed local/global kernel in
`mixed_tail.ptx` runs on hardware only.

## Reading the result

`report.md` is a summary to paste into an issue, `report.json` has every failure
with the first wrong byte, and one log per group helps with diagnosis. A run is
good when it exits with 0, `complete` is true and there are no failures. Check
the kernel log for GPU faults separately.
