"""Compare brightness sensitivity on completed calibrated replays only."""
import json
import sys
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from .exposure import stabilize_exposure
from .replay import replay, read_frames


def compare(path):
    cv2.setNumThreads(1)
    results = defaultdict(list)
    for item in map(json.loads, path.read_text().splitlines()):
        neutral = []
        for name, n in item["neutral"]:
            neutral.extend(read_frames(path.parent / name)[0][:n])
        frames, rate = read_frames(path.parent / item["video"])
        if rate != 25 or len(frames) != item["frames"]:
            raise ValueError("Bad replay")
        clips = []
        for gain in (1., .45, 1.5):
            lut = np.clip(np.arange(256)*gain, 0, 255).astype(np.uint8)
            crop, status = replay("calibrated", [cv2.LUT(f,lut) for f in neutral],
                                  [cv2.LUT(f,lut) for f in frames])
            clips.append(crop)
        for name, other in zip(("dim", "bright"), clips[1:]):
            pair = results[f"{item['speaker']}/{name}"]
            if clips[0] is None or other is None:
                pair.append(None)
                continue
            # Evaluate against the identical unmodified original crop.
            base = clips[0].astype(np.float32)
            pair.append([float(np.abs(base-x).mean())
                         for x in (other, stabilize_exposure(other))])
    for key, rows in results.items():
        valid = [r for r in rows if r is not None]
        print(key, len(valid), "/", len(rows), np.mean(valid, axis=0) if valid else "NA")


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
