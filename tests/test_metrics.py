import unittest

import numpy as np
from scipy.stats import ttest_rel

from metrics import case_metrics, surface_distances
from summarize import TEST_METRICS, summarize


class MetricsTest(unittest.TestCase):
    def test_swaps_and_misses(self):
        gt = np.array([[[1, 1, 2, 0]]])
        swapped = case_metrics(np.array([[[2, 2, 1, 0]]]), gt, (1, 1, 1))
        self.assertEqual(swapped["dice_fg"], 1)
        self.assertEqual(swapped["dice_mean"], 0)
        self.assertEqual(swapped["bscr"], 1)
        missed = case_metrics(np.zeros_like(gt), gt, (1, 1, 1))
        self.assertEqual(missed["bscr"], 0)
        self.assertEqual(missed["hd95_left"], np.sqrt(18))
        self.assertNotIn("bscr", case_metrics(gt, gt, (1, 1, 1), score_bscr=False))

    def test_distances_use_physical_surfaces(self):
        a = np.zeros((3, 3, 3), bool)
        a[1, 1, 1] = True
        self.assertEqual(surface_distances(a, np.roll(a, 1, axis=0), (4, 1, 1)), (4, 4))
        _, assd = surface_distances(a, np.ones_like(a), (1, 1, 1))
        self.assertAlmostEqual(assd, (1 + 6 + 12 * np.sqrt(2) + 8 * np.sqrt(3)) / 27)

    def test_run_sd_and_case_pairing(self):
        def runs(values):
            return [
                {
                    "split_ratio": "20",
                    "eval_split": "test",
                    "cases": {case: dict.fromkeys(TEST_METRICS, x + offset) for case, x in values.items()},
                }
                for offset in (-0.01, 0, 0.01)
            ]

        methods = {
            "APRNet": runs({"a": 0.7, "b": 0.8, "c": 0.9}),
            "A": runs({"c": 0.8, "b": 0.7, "a": 0.5}),
            "B": runs({"a": 0.4, "b": 0.4, "c": 0.4}),
        }
        report = summarize(methods)
        self.assertAlmostEqual(report["methods"]["APRNet"]["dice_left"]["sd"], 0.01)
        tests = report["paired_tests"]
        self.assertEqual(len(tests), 12)
        self.assertEqual(tests["dice_left"]["baseline"], "A")
        self.assertEqual(tests["hd95_right"]["baseline"], "B")
        expected = ttest_rel([0.7, 0.8, 0.9], [0.5, 0.7, 0.8]).pvalue
        self.assertAlmostEqual(tests["dice_left"]["p"], expected)
        self.assertGreaterEqual(tests["hd95_right"]["q"], tests["hd95_right"]["p"])
        del methods["A"][1]["cases"]["a"]
        with self.assertRaisesRegex(ValueError, "case IDs"):
            summarize(methods)
