import unittest
from unittest.mock import MagicMock, patch
import numpy as np
from lipread import inference
from lipread.calibration import FaceBaseline


class WebcamTest(unittest.TestCase):
    def test_abort_and_retry(self):
        crop = np.zeros((48,80), dtype=np.uint8)
        camera = MagicMock()
        camera.read.return_value = True, np.zeros((120,160,3), dtype=np.uint8)
        tracker = MagicMock()
        tracker.baseline = FaceBaseline()
        tracker.crop.side_effect = [None] + [crop]*10 + [None]*2 + [crop]*12
        keys = [32,32]+[-1]*9+[32,32,32]+[-1]*9+[32,ord("q")]
        with patch.object(inference, "cv2") as cv, patch.object(inference, "load_real"), \
                patch.object(inference, "MouthCropper", return_value=tracker), \
                patch.object(inference, "time") as clock, \
                patch.object(inference, "predict", return_value="ok") as predict:
            cv.VideoCapture.return_value = camera
            cv.waitKey.side_effect = keys
            cv.cvtColor.return_value = np.zeros((48,80,3), dtype=np.uint8)
            clock.monotonic.side_effect = [i/25 for i in range(len(keys))]
            inference.webcam("unused", tracker="calibrated")
            predict.assert_called_once()
            self.assertEqual(len(predict.call_args.args[1]), 11)
            camera.release.assert_called_once()
            tracker.close.assert_called_once()
