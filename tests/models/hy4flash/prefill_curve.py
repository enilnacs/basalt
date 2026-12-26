"""Measure synchronized prefill intervals and subsequent greedy decode on one fresh HY4.1 slot.

Example (offline, on an idle GPU)
    python3 tests/models/hy4flash/prefill_curve.py --engine bin/basalt --model PACK \
        --kv fp8 --resident host --output /tmp/curve

Uses the shipped prefill fixture with its body repeated and a short chat suffix. Repetitions
can make the fixture easier to predict than a real conversation. No client prefix reuse.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

from check_lossless import guard

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from greedy_identity import Engine, solo_reply  # noqa: E402


def fixture(n):
    data = ROOT / "data/bench/hy4flash"
    start, body, end = [line.split(",") for line in (data / "prefill.ids").read_text().splitlines()]
    chat = (data / "conv.ids").read_text().strip().split(",")
    repeat = n - len(start) - len(end) - len(chat)
    if repeat < 0:
        raise ValueError("too few positions for template and suffix")
    ids = start + (body * (1 + repeat // len(body)))[:repeat] + end + chat
    if len(ids) != n or not all(t.isdigit() for t in ids):
        raise ValueError("invalid fixture")
    return ",".join(ids)


def intervals(lines, csv_file, times, n):
    writer = csv.writer(csv_file)
    writer.writerow(["positions", "total_ms", "chunk_rows", "chunk_ms", "chunk_tps", "mean_tps"])
    at = ms = 0
    for line in lines:
        # PL is estimated work within a chunk. PP reports completed, synchronized rows.
        if line.startswith("PP "):
            _, pos, total, elapsed, _ = line.split()
            p, t = int(pos), int(elapsed)
            if int(total) != n or not at <= p <= n or t < ms:
                raise ValueError(f"unexpected progress {line!r}")
            if p > at and t > ms:
                rate = round(1000 * (p - at) / (t - ms), 1)
                writer.writerow([p, t, p - at, t - ms, rate, round(1000 * p / t, 1)])
                csv_file.flush()
                at, ms = p, t
        if line.startswith("T "):
            if at < n - 1:
                raise ValueError(f"incomplete prefill, reached {at} of {n}")
            times.append(time.monotonic())
        yield line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--positions", type=int, default=1000000)
    parser.add_argument("--tokens", type=int, default=160)
    parser.add_argument("--resident", choices=("0", "host"), default="host")
    parser.add_argument("--kv", choices=("fp8", "int8", "nvfp4"), default="nvfp4")
    parser.add_argument("--expert-cache", type=int, default=5125)
    opt = parser.parse_args()
    if opt.positions + opt.tokens > 1048576 or opt.tokens < 2 or opt.expert_cache <= 0:
        parser.error("expected positive expert count and room for at least two generated tokens")
    ids = fixture(opt.positions)
    flags = ["--model", str(opt.model), "--max-context", "1048576", "--kv", opt.kv,
             "--kv-resident", opt.resident, "--max-running", "1", "--seed", "1", "--spec", "8",
             "--expert-cache", str(opt.expert_cache), "--prompt-cache", "0", "--conversation-cache-mib", "0",
             "--decode-timing"]
    guard(flags)
    opt.output.mkdir(parents=True)
    engine = Engine("fill", str(opt.engine), flags, opt.output)
    times = []
    try:
        engine.ready()
        with (opt.output / "curve.csv").open("w", newline="") as csv_file:
            start = time.monotonic()
            engine.send(f"GEN {opt.tokens} temperature=0 {ids}")
            reply = solo_reply(intervals(iter(engine.read, ""), csv_file, times, opt.positions), opt.tokens)
    finally:
        engine.close()
    if engine.proc.returncode or len(times) != len(reply) or len(reply) < 2:
        raise RuntimeError("incomplete reply or unsuccessful engine exit")
    first = times[0] - start
    summary = dict(tokens=opt.positions, first_token_s=first, wall_prefill_tps=opt.positions / first,
                   after_first_tps=(len(reply) - 1) / (times[-1] - times[0]), out_tokens=len(reply))
    print(summary)
    (opt.output / "results.json").write_text(json.dumps(dict(**summary, ids=reply, args=flags)) + "\n")


if __name__ == "__main__":
    main()
