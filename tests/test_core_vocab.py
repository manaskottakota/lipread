import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from lipread.core_vocab import audit_manifest, load_core, rank_source, tokens

CORE = Path(__file__).resolve().parents[1]/"experiments/vocabulary/core500.csv"

class CoreVocabularyTests(unittest.TestCase):
    def test_fixed_core_exactly_500_and_pinned(self):
        words = load_core(CORE)
        self.assertEqual(len(set(words)), 500)
        self.assertEqual(words[:5], ["i","and","the","you","a"])
        self.assertEqual(hashlib.sha256(CORE.read_bytes()).hexdigest(),
                         "64dc55cbb9ec05900ec03d8298c86ec0ae9f886acf2c8a2c89cb2d884640a28f")
    def test_rank_ties_and_invalid_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"source.csv"
            source.write_text("word,count,per_million\nbanana,10,10\napple,10,10\n!,100,100\ncat,5,5\n")
            self.assertEqual([r[0] for r in rank_source(source, 2)], ["apple","banana"])
    def test_surface_forms(self):
        self.assertEqual(tokens("I'm here. Uh-huh! YOU’re fine."), ["i'm","here","uh-huh","you're","fine"])
    def test_audit_counts_by_split_and_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp)/"manifest.jsonl"
            rows = [{"split":"train","speaker":"a","text":"you you alpha"},
                    {"split":"train","speaker":"b","text":"you alpha"},
                    {"split":"test","speaker":"c","text":"you beta"}]
            manifest.write_text("\n".join(map(json.dumps, rows)))
            report = audit_manifest(manifest,["you"])
            self.assertEqual(report["train"]["core_tokens"],3)
            self.assertEqual(report["train"]["per_core_word"]["you"]["speakers"],2)
            self.assertEqual(report["test"]["token_coverage"],.5)
            self.assertEqual(set(report["train"]["per_core_word"]["you"]),{"occurrences","speakers"})

if __name__=="__main__":
    unittest.main()
