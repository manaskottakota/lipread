import unittest
from lipread.replay import summarize


class GainComparison(unittest.TestCase):
    def test_same_failed_attempts_and_independent_scores(self):
        row = {"text":"one two", "haar":("ok","one"),
               "haar_gain":("ok","one two"), "calibrated":("tracking",""),
               "calibrated_gain":("tracking","")}
        scores = summarize([row],True)
        self.assertEqual(scores["haar"]["wer"], .5)
        self.assertEqual(scores["haar_gain"]["wer"], 0.)
        self.assertEqual(scores["calibrated_gain"]["wer"], 1.)
        self.assertEqual(scores["calibrated_gain"]["status"], {"tracking":1})
