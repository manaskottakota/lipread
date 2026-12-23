import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lipread import grid_ablation as experiment

class BaselineVerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        (self.root/"git-revision.txt").write_text(experiment.BASELINE_REVISION)
        (self.root/"grid-prepared").mkdir()
        (self.root/"runs/grid-words").mkdir(parents=True)
        (self.root/"runs/grid-words/encoder-init.pt").touch()
        (self.root/"runs/grid-lm.json").touch()
        self.rows=[]
        for split,speaker in [("train",1),("val",3),("test",30)]:
            rel=split+".npy"
            (self.root/"grid-prepared"/rel).touch()
            self.rows.append({"split":split,"speaker":speaker,"path":rel})
        self.mock_counts=patch.object(experiment,"EXPECTED_COUNTS",{"train":1,"val":1,"test":1})
        self.mock_speakers=patch.object(experiment,"EXPECTED_SPEAKERS",{"train":{1},"val":{3},"test":{30}})
        for mock in [self.mock_counts,self.mock_speakers]:
            mock.start();self.addCleanup(mock.stop)
    def verify(self):
        (self.root/"grid-prepared/manifest.jsonl").write_text("\n".join(map(json.dumps,self.rows)))
        return experiment.verify_baseline(self.root)
    def test_verifies(self):
        self.assertEqual(len(self.verify()),3)
    def test_bad_speaker(self):
        self.rows[1]["speaker"]=1
        with self.assertRaisesRegex(ValueError,"speaker"):
            self.verify()
    def test_missing_path(self):
        self.rows[0]["path"]="missing.npy"
        with self.assertRaisesRegex(ValueError,"crop paths"):
            self.verify()
    def test_bad_revision(self):
        (self.root/"git-revision.txt").write_text("wrong")
        with self.assertRaisesRegex(ValueError,"revision"):
            self.verify()

if __name__=="__main__":
    unittest.main()
