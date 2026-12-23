import tempfile
import unittest
from pathlib import Path
from lipread.ssr import index_lip_videos

class LipProxyIndexTests(unittest.TestCase):
    def test_nested_archive_and_flat_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for rel in ("proxies/lip/timit/timit-1.mp4","proxies/lip/wsj/wsj-2.mp4",
                        "proxies/lip/flat.mp4","proxies/uti/ignored.mp4",
                        "proxies/lip/timit/readme.txt"):
                p=root/rel
                p.parent.mkdir(parents=True,exist_ok=True)
                p.touch()
            self.assertEqual(set(index_lip_videos(root)),{"timit-1","wsj-2","flat"})

    def test_duplicate_stems_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for folder in ("a","b"):
                p=root/"proxies/lip"/folder/"same.mp4"
                p.parent.mkdir(parents=True)
                p.touch()
            with self.assertRaisesRegex(ValueError,"Ambiguous"):
                index_lip_videos(root)

    def test_missing_lip_videos(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,"No lip proxy"):
                index_lip_videos(tmp)

if __name__=="__main__":
    unittest.main()
