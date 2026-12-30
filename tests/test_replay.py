import unittest
from lipread.replay import summarize


class TestReplay(unittest.TestCase):
    def test_rejections_count_as_deletions(self):
        rows = [{"text": "go now", "haar": ("ok", "go now"),
                 "calibrated": ("calibration", "")},
                {"text": "go", "haar": ("ok", "no"), "calibrated": ("ok", "go")}]
        report = summarize(rows, True)
        self.assertAlmostEqual(report["wer_reduction_pp"], -100/3)
        self.assertEqual(report["calibrated"]["exact"], .5)
        self.assertNotIn("wer", summarize(rows, False)["haar"])
