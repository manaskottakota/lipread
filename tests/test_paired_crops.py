import unittest
from experiments.paired_crops import index, split_keys, TRAIN, EVAL


class PairedCrops(unittest.TestCase):
    def test_partition(self):
        keys = list(range(100))
        for s in TRAIN + EVAL:
            a,b,c = split_keys(keys,s)
            self.assertEqual((a,b,c),split_keys(reversed(keys),s))
            self.assertEqual(len(a),6)
            self.assertEqual(len(b),10)
            self.assertFalse(set(a+b) & set(c))
            self.assertEqual(len(c),84 if s in TRAIN else 0)

    def test_bad_split_or_key(self):
        row = dict(speaker=30,path="crops/s30_a.npy",split="train")
        with self.assertRaises(ValueError):
            index([row],30)
        row["split"]="test"
        with self.assertRaises(ValueError):
            index([row,row],30)
        self.assertEqual(index([row],30), {"a":row})
