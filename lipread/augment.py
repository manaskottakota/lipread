"""Clip-coherent webcam-domain augmentation for Hush mouth sequences.

All transforms preserve frame count and timestamp alignment for CTC. They are
training-only; no learned or third-party augmentation model is used.
"""
import numpy as np


def perturb_clip(frames, rng):
    """Apply mild crop/exposure changes and occasional frame hold.

    Spatial and exposure parameters are sampled once per clip so the model does
    not learn artificial frame-to-frame flicker. The input is normalized
    floating-point [T,H,W] data in [-1,1].
    """
    if frames.ndim != 3 or not len(frames):
        raise ValueError("Expected nonempty [time,height,width] clip")
    if not np.issubdtype(frames.dtype, np.floating):
        raise ValueError("Expected normalized floating-point frames")
    if not np.isfinite(frames).all() or frames.min() < -1.001 or frames.max() > 1.001:
        raise ValueError("Expected finite frames normalized to [-1,1]")

    t, h, w = frames.shape
    dy = rng.randint(-2, 2)
    dx = rng.randint(-3, 3)
    padded = np.pad(frames, ((0, 0), (2, 2), (3, 3)), mode="edge")
    result = padded[:, 2 + dy:2 + dy + h, 3 + dx:3 + dx + w].copy()

    # Approximate per-camera / per-room exposure differences. Keep these
    # parameters fixed for the utterance to avoid synthetic temporal flicker.
    contrast = rng.uniform(.90, 1.10)
    brightness = rng.uniform(-.06, .06)
    result = np.clip(result * contrast + brightness, -1, 1)

    # Mimic brief webcam frame duplication without changing CTC timestamps.
    if t >= 8 and rng.random() < .35:
        start = rng.randint(1, t - 2)
        duration = min(rng.randint(1, 3), t - start)
        result[start:start + duration] = result[start - 1]
    return result.astype(frames.dtype, copy=False)
