"""Exercise the comparator with deterministic data and no latency assumptions."""

import unittest

from check_performance import regressions


class PerformanceTest(unittest.TestCase):
    def setUp(self):
        self.baseline = {"environment": {"cpu": "A"}, "microseconds": {"build": 10.0, "backward": 20.0}}

    def compare(self, **times):
        report = dict(self.baseline, microseconds=times)
        return regressions(self.baseline, report, 10.0)

    def test_threshold(self):
        self.assertEqual(self.compare(build=11.0, backward=15.0), {})
        failures = self.compare(build=12.0, backward=15.0)
        self.assertEqual(list(failures), ["build"])
        self.assertAlmostEqual(failures["build"], 20.0)

    def test_missing_case(self):
        with self.assertRaises(ValueError):
            self.compare(build=10.0)

    def test_invalid_time(self):
        for value in (0, -1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.compare(build=value, backward=20.0)

    def test_machine_change(self):
        other = dict(self.baseline, environment={"cpu": "B"})
        with self.assertRaises(ValueError):
            regressions(self.baseline, other, 10.0)


if __name__ == "__main__":
    unittest.main()
