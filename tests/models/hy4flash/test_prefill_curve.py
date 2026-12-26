"""Offline checks for the synchronized HY4.1 prompt progress collector."""
import io
import unittest

from prefill_curve import fixture, intervals


class CurveTest(unittest.TestCase):
    def test_interval_rate(self):
        out, stamps = io.StringIO(), []
        lines = ["PL 7 21 2 3500", "PP 10 21 5 2000", "PP 10 21 8 1250",
                 "PP 20 21 15 1333", "T 123"]
        self.assertEqual(list(intervals(lines, out, stamps, 21)), lines)
        self.assertEqual(out.getvalue().splitlines()[1:], ["10,5,10,5,2000.0,2000.0", "20,15,10,10,1000.0,1333.3"])
        self.assertEqual(len(stamps), 1)

    def test_bad_stream(self):
        for lines in [["PP 1 3 100 10", "T 0"], ["PP 1 4 100 10"],
                      ["PP 2 3 50 40", "PP 1 3 80 12"]]:
            with self.assertRaises(ValueError):
                list(intervals(lines, io.StringIO(), [], 3))

    def test_fixture(self):
        self.assertEqual(len(fixture(131072).split(",")), 131072)
        with self.assertRaises(ValueError):
            fixture(1)
