"""Paired camera replay. Input JSONL paths are relative to the manifest."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from .vision import MouthCropper, read_frames, FPS
from .text import metrics


def replay(mode, warmup, frames):
    tracker = MouthCropper(mode)
    try:
        ready = None
        for frame in warmup:
            ready = tracker.crop(frame)
        if tracker.baseline and ready is None:
            return None, "calibration"
        crops = [tracker.crop(frame) for frame in frames]
        good = [i for i, crop in enumerate(crops) if crop is not None]
        if not good or (tracker.baseline and len(good) != len(frames)):
            return None, "tracking"
        if any(b-a > .30*FPS for a, b in zip(good, good[1:])):
            return None, "gap"
        # Match webcam trimming and nearest-neighbor gap fill.
        return np.stack([crops[min(good, key=lambda j: abs(i-j))]
                         for i in range(good[0], good[-1]+1)]), "ok"
    finally:
        tracker.close()


def summarize(rows, scoring):
    out = {}
    modes = ["haar", "calibrated"]
    if "haar_gain" in rows[0]:
        modes.extend(["haar_gain", "calibrated_gain"])
    for mode in modes:
        reasons = [r[mode][0] for r in rows]
        counts = {k: reasons.count(k) for k in sorted(set(reasons))}
        out[mode] = {"attempts": len(rows), "status": counts}
        if scoring:
            out[mode].update(metrics([r["text"] for r in rows],
                                     [r[mode][1] for r in rows]))
    if scoring:
        out["wer_reduction_pp"] = 100*(out["haar"]["wer"]-out["calibrated"]["wer"])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--lm", type=Path)
    parser.add_argument("--gain", action="store_true", help="Also decode fixed-gain crops")
    parser.add_argument("--gain-target", type=float, default=146.,
                        help="Fixed clip brightness target for --gain")
    args = parser.parse_args()
    if not 0 < args.gain_target < 255 or (not args.gain and args.gain_target != 146.):
        parser.error("A target in (0,255) requires --gain")
    if args.gain:
        if not args.checkpoint:
            parser.error("--gain requires --checkpoint")
        from .exposure import stabilize_exposure
    cv2.setNumThreads(1)
    meta = {"manifest": hashlib.sha256(args.manifest.read_bytes()).hexdigest()}
    if args.gain:
        meta["gain_target"] = args.gain_target
    if args.checkpoint:
        import torch
        from .inference import load_real, CharLanguageModel, beam_decode, as_float
        model = load_real(args.checkpoint)
        lm = CharLanguageModel.load(args.lm) if args.lm else None
        for path in (args.checkpoint, args.lm):
            if path:
                meta[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

        @torch.inference_mode()
        def decode(crops):
            inp = torch.from_numpy(as_float(crops))[None, :, None]
            logits = model(inp, torch.tensor([len(crops)]))
            return beam_decode(logits.log_softmax(-1)[0].numpy(), beam_size=16,
                               lm=lm, lm_weight=.15, length_bonus=.2 if lm else 0.)

    groups = defaultdict(list)
    seen = set()
    root = args.manifest.parent
    for line in args.manifest.read_text().splitlines():
        item = json.loads(line)
        path = (root / item["video"]).resolve()
        if path in seen or not item["text"].strip():
            raise ValueError("Duplicate clip or empty reference")
        seen.add(path)
        frames, fps = read_frames(path)
        if fps != FPS or len(frames) != item["frames"]:
            raise ValueError("Expected complete 25 fps recording")
        warmup = []
        for video, n in item["neutral"]:
            if (root / video).resolve() == path:
                raise ValueError("Separate calibration recording required")
            prefix, rate = read_frames(root / video)
            if rate != FPS or not 0 < n <= len(prefix):
                raise ValueError("Invalid calibration segment")
            warmup.extend(prefix[:n])
        for light, gain in [("original", 1.), ("dim", .45), ("bright", 1.5)]:
            lut = np.clip(np.arange(256)*gain, 0, 255).astype(np.uint8)
            neutral = [cv2.LUT(f, lut) for f in warmup]
            clip = [cv2.LUT(f, lut) for f in frames]
            row = {"text": item["text"]}
            for mode in ("haar", "calibrated"):
                crops, status = replay(mode, neutral, clip)
                hyp = decode(crops) if args.checkpoint and crops is not None else ""
                row[mode] = (status, hyp)
                if args.gain:
                    corrected = decode(stabilize_exposure(crops, target=args.gain_target)) if crops is not None else ""
                    row[mode + "_gain"] = (status, corrected)
            groups[str(item["speaker"]), light].append(row)
    if not seen:
        raise ValueError("Empty manifest")
    print(json.dumps({"meta": meta, "groups": {
        f"{s}/{light}": summarize(rows, args.checkpoint is not None)
        for (s, light), rows in groups.items()}}, indent=2))


if __name__ == "__main__":
    main()
