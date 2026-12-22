import json
import math
import tempfile
import unittest
from pathlib import Path
import numpy as np
from lipread.language import CharLanguageModel, train_manifest
from lipread.decoder import beam_decode
from lipread.text import VOCAB,TO_ID

class TestLanguage(unittest.TestCase):
    def test_distribution(self):
        lm=CharLanguageModel.fit(["cat sits"]*20)
        self.assertAlmostEqual(sum(math.exp(lm.next_log_prob("ca",c)) for c in lm.alphabet),1.,places=6)
        self.assertGreater(lm.next_log_prob("ca","t"),lm.next_log_prob("ca","z"))

    def test_ambiguous_visual_evidence(self):
        lm=CharLanguageModel.fit(["cat"]*50)
        p=np.full((3,len(VOCAB)),-20.)
        for i,ch in enumerate("cat"):p[i,TO_ID[ch]]=-.5
        p[0,TO_ID["b"]]=-.45
        self.assertEqual(beam_decode(p,12),"bat")
        self.assertEqual(beam_decode(p,12,lm=lm,lm_weight=.25),"cat")

    def test_training_only(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"manifest.jsonl"
            path.write_text("\n".join(json.dumps(x) for x in [{"text":"cat","split":"train"},{"text":"zebra","split":"test"}]))
            out=Path(d)/"lm.json";lm=train_manifest(path,out)
            self.assertNotIn("z",lm.counts[""])
            self.assertEqual(lm.counts,CharLanguageModel.load(out).counts)

if __name__=="__main__":unittest.main()
