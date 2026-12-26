"""Check one or more engine configs, argv snapshots or basalt-bench result files.

This gate is intentionally stricter than the CLI. A disabled lossy knob also fails.
"""
import argparse
import json
from pathlib import Path
import re


_BAD = {"route-prior", "route-tail-skip"}
_OPTION = re.compile(r"(?<![\w-])--route[-_](?:prior|tail[-_]skip)(?==|\s|['\"]|$)", re.I)


def guard(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower().replace("_", "-").lstrip("-") in _BAD or (key.lower() == "lossy" and item):
                raise ValueError(f"disallowed {key}")
            guard(item)
    elif isinstance(value, list):
        for item in value:
            guard(item)
    elif isinstance(value, str) and _OPTION.search(value):
        raise ValueError("disallowed routing option")


def check(path):
    text = path.read_text()
    if not text.strip():
        raise ValueError("empty input")
    if path.suffix == ".json" or text.lstrip().startswith(("{", "[")):
        # Preserve duplicate keys for inspection, including shadowed configs.
        def inspect(pairs):
            for key, value in pairs:
                guard({key: value})
            return dict(pairs)
        guard(json.loads(text, object_pairs_hook=inspect))
    else:
        guard(text.replace("\x00", " "))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    for name in parser.parse_args().files:
        try:
            check(name)
        except ValueError as exc:
            raise SystemExit(f"{name} failed the routing check ({exc})") from exc
