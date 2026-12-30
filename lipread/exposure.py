"""Experimental clip-wide gain, preserving temporal variation across frames."""
import numpy as np


def stabilize_exposure(crops, target=146.0):
    """Target from the local pilot training speaker. Never estimate it on test."""
    x = np.asarray(crops)
    if x.ndim != 3 or not x.size or x.dtype != np.uint8:
        raise ValueError("Expected nonempty uint8 [time, height, width] crops")
    if not 0 < target < 255:
        raise ValueError("Expected a grayscale target inside (0,255)")
    level = float(np.median(x.mean(axis=(1, 2))))
    gain = np.clip(target / max(level, 1.), .5, 2.5)
    return np.rint(np.clip(x.astype(np.float32) * gain, 0, 255)).astype(np.uint8)
