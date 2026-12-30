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

    def test_exposure_is_clip_coherent(self):
        # No frame hold is possible for this six-frame clip. A fixed affine
        # exposure transform preserves the same inter-frame difference.
        frame=np.linspace(-.5,.5,48*80,dtype=np.float32).reshape(48,80)
        frames=np.stack([frame+i*.01 for i in range(6)])
        a=perturb_clip(frames,random.Random(1))
        ratios=np.diff(a,axis=0)/np.diff(frames,axis=0)
        np.testing.assert_allclose(ratios,ratios[0],rtol=1e-4,atol=1e-4)
        self.assertGreater(float(ratios.mean()),.89)
        self.assertLess(float(ratios.mean()),1.11)

    def test_short_clips_and_invalid_inputs(self):
        self.assertEqual(perturb_clip(np.zeros((1,48,80),dtype=np.float32),
                                      random.Random(7)).shape,(1,48,80))
        with self.assertRaises(ValueError):
            perturb_clip(np.zeros((48,80),dtype=np.float32),random.Random(7))
        with self.assertRaises(ValueError):
            perturb_clip(np.zeros((2,48,80),dtype=np.uint8),random.Random(7))
        with self.assertRaises(ValueError):
            perturb_clip(np.full((2,48,80),np.nan,dtype=np.float32),random.Random(7))


if __name__=="__main__":
    unittest.main()
