import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from experiments.rebuild_replay import prepare


class ReplayArchiveTest(unittest.TestCase):
    def test_separate_enrollment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(root/"s3.zip","w") as videos, ZipFile(root/"alignments.zip","w") as labels:
                videos.writestr("s3/._bad.mpg", b"")
                for i in reversed(range(7)):
                    videos.writestr(f"s3/a{i}.mpg", b"sample")
                    labels.writestr(f"alignments/s3/a{i}.align",
                                    "0 6000 sil\n"+"".join(f"1 2 {w}\n" for w in "bin red at a one now".split()))
            item = json.loads(prepare(root,3,1).read_text())
            self.assertEqual(len(item["neutral"]),6)
            self.assertNotIn(item["video"],[p for p,_ in item["neutral"]])
            self.assertEqual(item["text"],"bin red at a one now")
            with self.assertRaises(ValueError):
                prepare(root,3,2)

    def test_disjoint_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(root/"s14.zip","w") as videos, ZipFile(root/"alignments.zip","w") as labels:
                videos.writestr("s14/a.mpg", b"sample")
                labels.writestr("alignments/s14/b.align", "0 6000 sil")
                labels.writestr("alignments/s3/a.align", "0 6000 sil")
            with self.assertRaisesRegex(ValueError, "0/1 exact matches"):
                prepare(root,14,1)
            self.assertFalse((root/"pair-14.jsonl").exists())
