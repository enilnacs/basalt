"""Hy4-flash: a prompt's last-row logits do not depend on how the prompt is cut. One chunk of 4,500 rows (three attention
steps, the sparse layers selecting past 2,048 positions) against chunks of 1,024 rows (one step each); the two may round
differently (KL well under 0.01), a row that reads another step's spans or cells does not (KL about 0.5)."""
import argparse
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from check_lossless import guard

ROWS = 4500
KL_MAX = 0.01


def tokens(n: int) -> list[int]:
    """Reproducible ids in the common part of the vocabulary (a linear congruential walk)."""
    x, out = 12345, []
    for _ in range(n):
        x = (1103515245 * x + 12345) % (1 << 31)
        out.append(1000 + x % 60000)
    return out


def last_row(path: Path, vocab: int) -> list[float]:
    data = path.read_bytes()
    if len(data) < vocab * 4:
        raise AssertionError(f"{path}: {len(data)} bytes, not a logits row")
    return list(struct.unpack(f"<{vocab}f", data[-vocab * 4:]))


def log_softmax(x: list[float]) -> list[float]:
    m = max(x)
    s = math.log(sum(math.exp(v - m) for v in x))
    return [v - m - s for v in x]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--vocab", type=int, default=120832)
    parser.add_argument("--long-nvfp4", action="store_true",
                        help="compare four steps per expert ring fill to the previous 8K policy on the 1M-context Hy4.1 NVFP4 pack")
    args = parser.parse_args()
    # The last token is decoded separately. Exercise four steps followed by three steps with a partial tail.
    count, step, context = (56481, 8192, 1048576) if args.long_nvfp4 else (ROWS, 1024, 5120)
    opts = ["--kv", "nvfp4"] if args.long_nvfp4 else []
    if not Path(args.model).is_file():
        print("SKIP: model pack unavailable")
        return 77
    with tempfile.TemporaryDirectory(prefix="basalt-hy4-steps-") as temp:
        ids = Path(temp) / "prompt.ids"
        ids.write_text(",".join(map(str, tokens(count))) + "\n")
        rows = {}
        for name, extra in (("auto", []), ("fixed", ["--diag-rows", str(step)])):
            out = Path(temp) / (name + ".f32")
            cmd = [str(Path(args.engine).resolve()), "--model", str(Path(args.model).resolve()), "--tokens-file", str(ids),
                   "--max-new", "1", "--temperature", "0", "--max-context", str(context), "--spec", "0",
                   "--diag-logits", str(out), *opts, *extra]
            guard(cmd)
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            if run.returncode != 0:
                print(run.stderr[-3000:], file=sys.stderr)
                raise AssertionError(f"{name}: the engine exited with {run.returncode}")
            if args.long_nvfp4:
                chunks, capacity = (2, 32768) if name == "auto" else (7, 8192)
                expected = f"prompt: {count - 1} rows in {chunks} chunks (capacity {capacity})"
                if expected not in run.stderr:
                    observed = next((line.strip() for line in run.stderr.splitlines() if "chunks (capacity " in line),
                                    "no plan logged (check free VRAM, the NVFP4 pack and RAM placement)")
                    print(f"FAIL: {name} expected {expected}, got {observed}", file=sys.stderr)
                    return 1
            rows[name] = last_row(out, args.vocab)
            if not all(map(math.isfinite, rows[name])):
                raise AssertionError(f"{name}: non-finite logits")
    a, b = rows["fixed"], rows["auto"]
    la, lb = log_softmax(a), log_softmax(b)
    kl = sum(math.exp(p) * (p - q) for p, q in zip(la, lb))
    top_a, top_b = a.index(max(a)), b.index(max(b))
    print(f"KL({step:,}-row chunks || auto) {kl:.6f}, top-1 {top_a} / {top_b}")
    if args.long_nvfp4 and a != b:
        print(f"FAIL: sharing weights changed logits, max absolute error {max(abs(x - y) for x, y in zip(a, b))}")
        return 1
    if kl > KL_MAX or top_a != top_b:
        print(f"FAIL: the prompt's cut changes its logits (KL limit {KL_MAX})")
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
