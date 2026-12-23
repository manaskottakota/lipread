import random
import unittest
import numpy as np
from lipread.augment import perturb_clip

class ClipPerturbationTests(unittest.TestCase):
    def test_shape_range_reproducibility_and_no_mutation(self):
        frames=np.linspace(-1,1,12*48*80,dtype=np.float32).reshape(12,48,80)
        original=frames.copy()
        a=perturb_clip(frames,random.Random(42))
        b=perturb_clip(frames,random.Random(42))
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(frames,original)
        self.assertEqual(a.shape,frames.shape)
        self.assertEqual(a.dtype,frames.dtype)
        self.assertLessEqual(a.max(),1)
        self.assertGreaterEqual(a.min(),-1)
    def test_translation_is_coherent_across_time(self):
        frame=np.arange(48*80,dtype=np.float32).reshape(48,80)
        frames=np.stack([frame+i for i in range(6)])
        a=perturb_clip(frames,random.Random(1))
        np.testing.assert_array_equal(np.diff(a,axis=0),np.ones_like(a[1:]))
    def test_short_clips_and_invalid_shape(self):
        self.assertEqual(perturb_clip(np.zeros((1,48,80)),random.Random(7)).shape,(1,48,80))
        with self.assertRaises(ValueError):
            perturb_clip(np.zeros((48,80)),random.Random(7))

if __name__=="__main__":
    unittest.main()
