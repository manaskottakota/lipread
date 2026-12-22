import json
import tempfile
import unittest
from pathlib import Path

from lipread.audit_run import audit_experiment


class AuditRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / "manifest.jsonl"
        self.rows = [dict(path=f"{split}.npy", speaker=i, split=split)
                     for i, split in enumerate(("train", "val", "test"))]
        self.write_manifest()
        for name, wer in (("validation-greedy.json", 0.8),
                          ("validation-lm.json", 0.7), ("test.json", 1.2)):
            self.write_report(name, wer=wer)
        self.write_json("decoder-selection.json", {"selected_on": "validation", "lm": True})
        (self.root / "best.pt").write_bytes(b"fixture only, not a real checkpoint")

    def write_json(self, name, data):
        (self.root / name).write_text(json.dumps(data))

    def write_manifest(self):
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in self.rows))

    def write_report(self, name, wer=0.8, samples=1):
        self.write_json(name, dict(wer=wer, cer=0.6, exact=0.0, loss=1.4, samples=samples))

    def audit(self):
        return audit_experiment(self.manifest, self.root)

    def test_valid_and_wer_can_exceed_one(self):
        report = self.audit()
        self.assertEqual(report["test"]["wer"], 1.2)
        self.assertEqual(report["selected_decoder"], "lm")
        self.assertEqual(report["dataset"]["scope"], "speaker-disjoint")

    def test_leakage(self):
        self.rows[-1]["speaker"] = self.rows[0]["speaker"]
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "leakage"):
            self.audit()

    def test_within_speaker_requires_disjoint_utterance_groups(self):
        for i, row in enumerate(self.rows):
            row.update(speaker="one", evaluation_scope="within-speaker", split_group=str(i))
        self.write_manifest()
        self.assertEqual(self.audit()["dataset"]["scope"], "within-speaker")
        self.rows[-1]["split_group"] = "0"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "leakage"):
            self.audit()

    def test_report_count(self):
        self.write_report("test.json", samples=2)
        with self.assertRaisesRegex(ValueError, "sample count"):
            self.audit()

    def test_wrong_decoder(self):
        self.write_json("decoder-selection.json", {"selected_on": "validation", "lm": False})
        with self.assertRaisesRegex(ValueError, "Decoder selection"):
            self.audit()

    def test_missing_checkpoint(self):
        (self.root / "best.pt").unlink()
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.audit()

    def test_nonfinite_metrics(self):
        self.write_report("test.json", wer=float("nan"))
        with self.assertRaisesRegex(ValueError, "Invalid wer"):
            self.audit()


if __name__ == "__main__":
    unittest.main()
