"""Check Hy4.1 NVFP4 host KV against device rows on a single GPU with host NUMA VMM.

Both runs use the same expert cap, frozen placement and prompt chunk size. --needles adds six
long-context retrieval requests to the host run. It requires the pack's tokenizer and template.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from check_lossless import guard

from prompt_steps_test import tokens

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from greedy_identity import run  # noqa: E402

CONTEXT = 1 << 20
LENGTHS = (4108, 14163, 131072)


def check_plan(engine, args):
    def plan(mode, *extra):
        cmd = [engine, "--serve", *args, "--gpu-plan", "--kv-resident", mode, *extra]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    bad = plan("host", "--gpu-mode", "peer")
    if not bad.returncode or "--kv-resident host requires one GPU" not in bad.stderr:
        raise AssertionError(f"host + peer refusal missing: {bad.stderr[-1500:]}")
    mem = []
    for mode in ("0", "host"):
        proc = plan(mode)
        if proc.returncode:
            raise AssertionError(proc.stderr[-1500:])
        doc = json.loads(proc.stdout)
        if not doc.get("memory"):
            raise AssertionError(doc.get("memory_reason", doc))
        mem.append(doc["memory"])
    dev, host = mem
    dv, hv = (p["cards"][0]["kv"] for p in mem)
    moved = CONTEXT * 12 * 416
    if hv["per_token"] != 769 or dv["full"] - hv["full"] != moved or host["host"]["pinned"] - dev["host"]["pinned"] != moved:
        raise AssertionError(f"expected {moved} bytes moved per slot, got device {dv}, host {hv}")
    # The table stays on disk. Only the fixed index for its bounded row cache is charged at startup.
    if dev["host"]["ple_mode"] == "direct":
        sizes = []
        for rows in (0, 1 << 20, 2 << 20):
            proc = plan("0", "--ple-row-cache", str(rows))
            if proc.returncode:
                raise AssertionError(proc.stderr[-1500:])
            sizes.append(json.loads(proc.stdout)["memory"]["host"]["ple"])
        if sizes[0] or sizes[1] <= 0 or sizes[2] != 2 * sizes[1] or sizes[1] != dev["host"]["ple"]:
            raise AssertionError(f"incorrect Engram cache index sizes {sizes}")
        print(f"OK SSD Engram cache index bytes for 0, 1M and 2M rows: {sizes}", flush=True)
    print("OK host/peer refusal and host placement in --gpu-plan", flush=True)


def needles(model):
    from mistral5_long_gate import filler
    from serve.engine.modelfile import ModelFile, tokenizer_files
    from serve.models.hy4flash import Hy4Flash
    from serve.server import tokenizer_of

    files = tokenizer_files(ModelFile(model))
    tok = tokenizer_of(files)
    template = Hy4Flash().template(files["chat_template.jinja"].decode())
    prompt = template.render([{"role": "user", "content": "HAYSTACK\nWhat is the secret passphrase in the log? "
                               "Answer with the passphrase only."}], reasoning_effort="no_think")
    before, after = (tok.encode(p, parse_special=True) for p in prompt.split("HAYSTACK"))
    # Slice the encoded log so both position and prompt length are exact, including chat markers.
    log = tok.encode("".join(filler(2 * CONTEXT, seed=1)))
    for size in (253000, 1000000):
        for depth in (10, 50, 90):
            code = f"orchid-{(size * 17 + depth * 223) % 8999 + 1000}-drift"
            key = tok.encode(f"\nNOTE: The secret passphrase is {code}. Remember it.\n")
            at = size * depth // 100 - len(before)
            end = size - len(before) - len(key) - len(after)
            ids = before + log[:at] + key + log[at:end] + after
            if len(ids) != size or code not in tok.decode(ids[len(before) + at:len(before) + at + len(key)]):
                raise AssertionError("incorrect needle fixture")
            yield ids, depth, code, tok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--needles", action="store_true")
    parser.add_argument("--quick", action="store_true", help="omit the 128K parity case")
    opts = parser.parse_args()
    if not Path(opts.model).is_file():
        print("SKIP: model pack unavailable")
        return 77
    args = ["--model", opts.model, "--kv", "nvfp4", "--max-context", str(CONTEXT), "--seed", "1",
            "--spec", "0", "--diag-tier-frozen", "--expert-cache", "3075", "--diag-rows", "8192",
            "--prompt-cache", "0", "--conversation-cache-mib", "0"]
    guard(args)
    check_plan(opts.engine, args)
    lengths = LENGTHS[:2] if opts.quick else LENGTHS
    prompts = [",".join(map(str, tokens(n))) for n in lengths]
    with tempfile.TemporaryDirectory(prefix="hy41-host-kv-") as temp:
        def generate(label, mode, inputs, budget):
            out = run(label, opts.engine, [*args, "--kv-resident", mode], inputs, budget, Path(temp))
            log = (Path(temp) / (label + ".err")).read_text(errors="replace")
            if not out or ("host KV: sparse latent rows" in log) != (mode == "host"):
                raise AssertionError(f"{label}: engine failure or wrong placement\n{log[-3000:]}")
            return out
        dev = generate("device", "0", prompts, 16)
        host = generate("host", "host", prompts, 16)
        for n, a, b in zip(lengths, dev, host, strict=True):
            if a != b:
                raise AssertionError(f"{n} tokens: device {a} != host {b}")
            print(f"OK {n} prompt tokens, {len(a)} identical greedy IDs", flush=True)
        if opts.needles:
            cases = list(needles(opts.model))
            inputs = [",".join(map(str, ids)) for ids, *_ in cases]
            replies = generate("needles", "host", inputs, 64)
            for (ids, depth, code, tok), reply in zip(cases, replies, strict=True):
                answer = tok.decode(reply)
                if code not in answer:
                    raise AssertionError(f"{len(ids)} tokens at {depth}%: wanted {code}, got {answer!r}")
                print(f"OK {len(ids)} tokens at {depth}%, found {code}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
