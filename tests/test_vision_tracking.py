import numpy as np
import pytest

from lipread.vision import MouthCropper, HEIGHT, WIDTH


class FakeFaceDetector:
    def empty(self):
        return False

    def detectMultiScale(self, *args, **kwargs):
        return np.asarray([[30, 20, 120, 150]])


def test_haar_crop_preserves_checkpoint_shape():
    cropper = MouthCropper("haar")
    cropper.detector = FakeFaceDetector()
    frame = np.zeros((220, 200, 3), dtype=np.uint8)
    crop = cropper.crop(frame)
    assert crop.shape == (HEIGHT, WIDTH)
    assert crop.dtype == np.uint8
    cropper.close()


def test_unknown_tracker_fails_clearly():
    with pytest.raises(ValueError, match="tracker must be"):
        MouthCropper("not-a-tracker")


def test_landmark_mode_has_actionable_optional_dependency_error(monkeypatch):
    import builtins
    original_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "mediapipe":
            raise ImportError("blocked for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(RuntimeError, match="pip install -e"):
        MouthCropper("landmark")
