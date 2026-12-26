"""Verify a real RAM restore after a different conversation has overwritten the active slot."""
import argparse
from pathlib import Path
import re
import sys
import tempfile

from check_lossless import guard
from prompt_steps_test import tokens

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/program"))
from conversation_restore_test import Engine, TOKENS, fixture, turn  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--logs", type=Path)
    args = parser.parse_args()
    if not args.model.is_file():
        return 77
    bench = ROOT / "data/bench/hy4flash"
    # A partial index pool beyond the dense-to-sparse transition, with a different prefix for B.
    a = tokens(4107)
    b = list(reversed(a))
    tail = fixture(bench, "struct")[:40]
    options = ["--model", str(args.model), "--serve", "--max-running", "2", "--kv", "nvfp4",
               "--kv-resident", "host", "--prompt-cache", "4", "--conversation-cache-mib", "24576",
               "--conversation-cache-disk-mib", "0", "--max-context", "1048576", "--spec", "0",
               "--diag-tier-frozen", "--expert-cache", "3075", "--diag-rows", "8192", "--seed", "1",
               "--ram-reserve-mib", "10240", "--conversation-cache-min-free-mib", "10240"]
    guard(options)
    with tempfile.TemporaryDirectory() as tmp:
        logs = args.logs or Path(tmp)
        logs.mkdir(parents=True, exist_ok=True)
        path = logs / "host-restore.err"
        eng = Engine([str(args.engine), *options], path)
        try:
            reply, _ = turn(eng, a)
            follow = a + reply + tail
            reference, live_used = turn(eng, follow)
            other, _ = turn(eng, b)
            restored, used = turn(eng, follow)
        finally:
            eng.stop()
        log = path.read_text(errors="replace")
        if "host KV: sparse latent rows" not in log:
            raise AssertionError("wrong KV placement")
        print(f"Live reuse {live_used}, after replacement {used}/{len(follow)}, "
              f"identical {reference == restored}, {len(restored)} generated IDs")
        for line in log.splitlines():
            if re.search(r"conversation cache: restored|went to RAM", line):
                print(line)
        if used < len(a) + len(reply) or not other or not reply or len(reference) != TOKENS or restored != reference:
            raise AssertionError("insufficient reuse, incomplete generation or restored IDs differ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
