import unittest
from types import SimpleNamespace
import numpy as np
from lipread.calibration import FaceBaseline


def face(span=50, gap=0, shift=0, scale=1, roll=0):
    points = {}
    for i, p in [(33,-50), (263,50), (1,35j), (61,70j-span/2),
                 (291,70j+span/2), (13,70j), (14,70j+gap*1j)]:
        z = 320+180j + shift + p*scale*np.exp(roll*1j)
        points[i] = SimpleNamespace(x=z.real/640, y=z.imag/480)
    return SimpleNamespace(landmark=points)


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.base = FaceBaseline()

    def ready(self):
        for _ in range(self.base.required-1):
            self.assertIsNone(self.base.update([face()],640,480))
        return self.base.update([face()],640,480)

    def test_motion(self):
        box = self.ready()
        np.testing.assert_allclose(box, self.base.update([face(32,16)],640,480))
        moved = self.base.update([face(shift=20, scale=1.2, roll=.2)],640,480)
        z = box[:,0]+1j*box[:,1]
        expected = (z-(320+180j))*1.2*np.exp(.2j)+(340+180j)
        np.testing.assert_allclose(moved[:,0]+1j*moved[:,1], expected, atol=.0001)

    def test_loss(self):
        for faces in [[], [face(),face()], [face(shift=270)], [face(scale=.3)],
                      [face(roll=.8)], [face(gap=50)], [face(shift=float("nan"))]]:
            self.ready()
            self.assertIsNone(self.base.update(faces,640,480))
            self.assertIsNone(self.base.reference)

    def test_unstable(self):
        for i in range(40):
            self.assertIsNone(self.base.update([face(40+i%2*20)],640,480))
        for _ in range(30):
            self.assertIsNone(self.base.update([face(gap=12)],640,480))
