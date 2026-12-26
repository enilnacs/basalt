import tempfile
from pathlib import Path
import unittest

from check_lossless import check, guard


class LosslessTests(unittest.TestCase):
    def test_reject(self):
        for value in ({"engine": {"route_prior": 0}}, {"models": [{"route-tail-skip": 15}]},
                      ["--route-prior"], "--route-tail-skip=7", {"lossy": ["route_prior"]},
                      {"engine_args": "basalt '--route_prior' 2"}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                guard(value)

    def test_valid(self):
        guard({"engine_args": ["--spec", "8", "--kv", "nvfp4"], "lossy": []})

    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot"
            for data in ('{"engine":{"route_tail_skip":1},"engine":{}}',
                         'basalt\x00--route-prior\x001\x00', ''):
                path.write_text(data)
                with self.assertRaises(ValueError):
                    check(path)
