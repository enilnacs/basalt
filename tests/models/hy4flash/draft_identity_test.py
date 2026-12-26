"""Exercise the serve path's Hy4.1 draft graphs, CPU wait counter and disposable warmup.

Uses real prompts in fresh processes. The optional reference is an engine without the new diagnostics.
Timing is descriptive. Greedy output, activated paths, profile safety and clean shutdown are assertions.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from check_lossless import guard

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from greedy_identity import PROMPTS, solo_reply  # noqa: E402


def exercise(label, engine, flags, logs, budget):
    guard(flags)
    start = time.monotonic()
    err = logs / (label + ".err")
    runs = []
    with err.open("w") as stream, subprocess.Popen(
        [str(engine), "--serve", *flags], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=stream, text=True, bufsize=1,
    ) as proc:
        try:
            if not any(line.startswith("READY ") for line in proc.stdout):
                raise RuntimeError(err.read_text()[-1500:])
            ready = time.monotonic() - start
            for name in PROMPTS:
                prompt = (ROOT / "data/bench/hy4flash" / (name + ".ids")).read_text().strip()
                start = time.monotonic()
                proc.stdin.write(f"GEN {budget} temperature=0 {prompt}\n")
                proc.stdin.flush()
                first = []

                def reply():
                    for line in proc.stdout:
                        if not first and line.startswith("T "):
                            first.append(time.monotonic())
                        yield line

                ids = solo_reply(reply(), budget)
                runs.append(ids)
                print(f"{label} {name} ready={ready:.2f}s first_token={(first[0]-start)*1000:.2f}ms "
                      f"ids={len(ids)} wall={time.monotonic()-start:.3f}s", flush=True)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=90):
                raise RuntimeError(err.read_text()[-1500:])
        finally:
            if proc.poll() is None:
                proc.kill()
    log = err.read_text()
    if ("prompt warmup: 32 tokens" in log) != ("--diag-prompt-warmup" in flags):
        raise AssertionError(f"{label} unexpected warmup state")
    if "--decode-timing" in flags:
        waits = re.findall(r"CPU expert wait ([0-9.]+) ms in (\d+) joins over (\d+) windows", log)
        if not waits or not all(sum(float(v) for v in col) > 0 for col in zip(*waits)):
            raise AssertionError(f"{label} missing CPU waits")
        captured = "DFly graph capture " in log
        if captured == ("--diag-no-draft-graphs" in flags):
            raise AssertionError(f"{label} missing or unexpected DFly capture")
        print(f"{label} GPU wait (ms, joins, windows) {waits}")
    if "no device memory for draft graphs" in log:
        raise AssertionError("drafter fell back to direct launches")
    (logs / (label + ".ids")).write_text(json.dumps(runs))
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--slots", type=int, default=5125, help="expert slots")
    opt = parser.parse_args()
    if not opt.model.is_file():
        return 77
    common = ["--model", str(opt.model), "--seed", "1", "--kv", "nvfp4", "--max-context", "1048576",
              "--spec", "8", "--max-running", "1", "--expert-cache", str(opt.slots), "--prompt-cache", "0",
              "--conversation-cache-mib", "0"]
    frozen = [*common, "--diag-tier-frozen", "--reproducible"]
    with tempfile.TemporaryDirectory() as tmp:
        out = opt.logs or Path(tmp)
        out.mkdir(exist_ok=True)
        def check(label, flags, binary=opt.engine):
            return exercise(label, binary, flags, out, opt.tokens)
        direct = check("direct", [*frozen, "--diag-no-draft-graphs", "--decode-timing"])
        graph = check("graph", [*frozen, "--decode-timing"])
        if graph != direct:
            raise AssertionError("greedy IDs changed with draft graph capture")
        print("OK graph and direct greedy outputs", flush=True)
        if opt.reference and graph != check("reference", frozen, opt.reference):
            raise AssertionError("greedy IDs changed against reference")
        # Exit without a user turn must never train a profile on warmup IDs.
        profile = out / "unused.prof"
        if profile.exists():
            raise AssertionError("use an empty log directory")
        proc = subprocess.run([str(opt.engine), "--serve", *common, "--diag-prompt-warmup",
                               "--expert-profile-save", str(profile)], input="QUIT\n", text=True,
                              capture_output=True, timeout=240)
        if proc.returncode or "prompt warmup: 32 tokens" not in proc.stderr or profile.exists():
            raise AssertionError("warmup did not run cleanly or wrote a synthetic profile\n" + proc.stderr[-1000:])
        print("OK untrained warmup profile", flush=True)
        # Dynamic placement can differ between cold processes. Print first-token latencies separately.
        check("cold", common)
        check("warm", [*common, "--diag-prompt-warmup"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
