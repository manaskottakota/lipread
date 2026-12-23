"""Clip-coherent augmentation for Hush's mouth sequences.

Preserve frame count and time indices for CTC and weak alignment targets.
No learned or third-party augmentation model is used.
"""
import numpy as np

def perturb_clip(frames, rng):
    """Apply a small coherent translation and occasional frame hold."""
    if frames.ndim != 3 or not len(frames):
        raise ValueError("Expected nonempty [time,height,width] clip")
    t,h,w=frames.shape
    # One offset for the entire clip; avoid synthetic jitter in optical motion.
    dy=rng.randint(-2,2); dx=rng.randint(-3,3)
    padded=np.pad(frames,((0,0),(2,2),(3,3)),mode="edge")
    result=padded[:,2+dy:2+dy+h,3+dx:3+dx+w].copy()
    # Mimic brief webcam frame duplication. Do not change target timestamps.
    if t>=8 and rng.random()<.35:
        start=rng.randint(1,t-2)
        duration=min(rng.randint(1,3),t-start)
        result[start:start+duration]=result[start-1]
    return result
