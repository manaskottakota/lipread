import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from lipread.gpu_pipeline import prepare_speakers

class SpeakerFallbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "grid-prepared"
        self.data.mkdir()
        self.manifest = self.data / "manifest.jsonl"
        self.archives = self.root / "downloads"
        self.args = SimpleNamespace(speakers=[1, 5], fallback_speakers=[3, 14, 14, 15, 30],
                                    per_speaker=1000, prep_workers=2, purge_downloads=False)
        self.failures = {5: 42}
        self.attempts = []

    def fake_run(self, *args):
        if args[0] != "prepare-grid":
            return
        s = args[args.index("--speakers") + 1]
        self.attempts.append(s)
        if s in self.failures:
            raise subprocess.CalledProcessError(self.failures[s], args)
        p = self.data / f"{s}.npy"
        p.write_bytes(b"mock")
        row = {"speaker": s, "path": p.name}
        with self.manifest.open("a") as f:
            f.write(json.dumps(row) + "\n")

    def prepare(self):
        with patch("lipread.gpu_pipeline.run", self.fake_run):
            prepare_speakers(self.args, self.root, self.archives, self.data, self.manifest)

    def test_replaces_unusable_speaker_and_never_uses_heldout_for_training(self):
        self.prepare()
        selection = json.loads((self.root / "grid-speaker-selection.json").read_text())
        self.assertEqual(selection, {"train": [1, 14], "val": [3], "test": [30], "rejected": [5]})
        self.assertEqual(self.attempts, [1, 5, 14, 3, 30])

    def test_real_runtime_failure_is_not_hidden(self):
        self.failures[5] = 1
        with self.assertRaises(subprocess.CalledProcessError):
            self.prepare()
        self.assertEqual(self.attempts, [1, 5])

    def test_heldout_failure_is_fatal(self):
        self.failures[3] = 42
        with self.assertRaises(subprocess.CalledProcessError):
            self.prepare()
        self.assertEqual(self.attempts, [1, 5, 14, 3])

    def test_resume_reuses_existing_prepared_speakers(self):
        self.prepare()
        self.attempts.clear()
        self.prepare()
        self.assertEqual(self.attempts, [5])

if __name__ == "__main__":
    unittest.main()
