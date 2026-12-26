"""Check concurrent decoding in two actual Hy4.1 slots, including slot reuse with a different conversation."""
import argparse
from pathlib import Path
import sys
import tempfile

from check_lossless import guard

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from greedy_identity import Engine  # noqa: E402
from batch_identity import run_slots  # noqa: E402


class Chats(Engine):
    def reset(self):
        self.live = set()
        self.joint = set()
        self.blocked = False

    def read(self):
        line = super().read()
        fields = line.split()
        if fields[:1] == ["BADM"]:
            self.live.add(int(fields[1]))
        elif fields[:1] == ["BWAIT"]:
            self.blocked = True
        elif fields[:1] == ["BT"] and len(self.live) == 2:
            self.joint.add(int(fields[1]))
        elif fields[:1] == ["BDONE"]:
            self.live.discard(int(fields[1]))
        return line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--host", action="store_true")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--logs", type=Path)
    args = parser.parse_args()
    if not args.model.exists():
        return 77
    opts = ["--model", str(args.model), "--kv", "nvfp4", "--max-context", "1048576", "--max-running", "2",
            "--spec", "8", "--seed", "1", "--conversation-cache-mib", "24576", "--conversation-cache-disk-mib", "0"]
    if args.host:
        opts.extend(["--kv-resident", "host"])
    guard(opts)
    ids = [(ROOT / "data/bench/hy4flash" / f"{k}.ids").read_text().strip() for k in ("conv", "prose")]
    with tempfile.TemporaryDirectory() as tmp:
        logs = args.logs or Path(tmp)
        logs.mkdir(exist_ok=True)
        label = "two-host" if args.host else "two-device"
        engine = Chats(label, str(args.engine), opts, logs)
        try:
            engine.reset()
            engine.ready()
            for order in ((0, 1), (1, 0)):
                engine.reset()
                messages = [(slot, "temperature=0 " + ids[i]) for slot, i in enumerate(order)]
                tok, wall = run_slots(engine, messages, args.tokens)
                if engine.blocked or engine.live or engine.joint != {0, 1} or tok[0] == tok[1]:
                    raise AssertionError("expected two distinct conversations decoding together without BWAIT")
                counts = [len(tok[i]) for i in range(2)]
                print(f"{label} {order} tokens={counts} elapsed={wall:.3f}s aggregate={sum(counts)/wall:.2f} tok/s "
                      f"including prompt, both slots active", flush=True)
        finally:
            engine.close()
        if engine.proc.returncode != 0:
            raise AssertionError("unclean shutdown")


if __name__ == "__main__":
    sys.exit(main())
