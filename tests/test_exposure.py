import unittest
import numpy as np
from lipread.exposure import stabilize_exposure


class TestExposure(unittest.TestCase):
    def test_constant_gain_preserves_motion(self):
        x = np.array([40, 60, 80], dtype=np.uint8)[:, None, None]
        y = stabilize_exposure(x, target=120)
        np.testing.assert_array_equal(y[:, 0, 0], [80, 120, 160])
        np.testing.assert_array_equal(x[:, 0, 0], [40, 60, 80])

    def test_bounds_and_type(self):
        x = np.array([0, 1, 250], dtype=np.uint8)[:, None, None]
        np.testing.assert_array_equal(stabilize_exposure(x)[:, 0, 0], [0, 2, 255])
        with self.assertRaises(ValueError):
            stabilize_exposure(x.astype(float))
