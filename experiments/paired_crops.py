"""Paired crop construction for a private copy of the original GRID v3 split."""
import hashlib
import json
import random
import tempfile
from pathlib import Path
from zipfile import ZipFile

TRAIN = (1, 2, 4, 7, 8, 9, 16, 17, 24)
EVAL = (3, 30)
SEED = 1701


def verify(base):
    files = {"grid-ctc/best.pt": "d7856aa00ea67cebd90b72f699c377e908cc9572e219029d02183489e7ff0fd3",
             "grid-lm.json": "d81fe8b4fbdc0f14134a1be6a513d362e8f143578d9923185da894642314ab5f"}
    for name, expected in files.items():
        if hashlib.sha256((base/"runs"/name).read_bytes()).hexdigest() != expected:
            raise ValueError("Wrong checkpoint or decoder")
    return base/"grid-prepared"/"manifest.jsonl"


def index(rows, speaker):
    selected = {}
    for row in rows:
        if int(row["speaker"]) != speaker:
            continue
        expected = "train" if speaker in TRAIN else {3: "val", 30: "test"}[speaker]
        if row["split"] != expected:
            raise ValueError("Speaker leakage")
        stem = Path(row["path"]).stem
        prefix = f"s{speaker}_"
        if not stem.startswith(prefix) or stem[len(prefix):] in selected:
            raise ValueError("Ambiguous clip key")
        selected[stem[len(prefix):]] = row
    return selected


def split_keys(keys, speaker):
    keys = sorted(keys)
    if len(keys) < 17:
        raise ValueError("Insufficient recordings")
    train = keys[16:] if speaker in TRAIN else []
    random.Random(SEED+speaker).shuffle(train)
    return keys[:6], keys[6:16], train


def process(job):
    import cv2
    import numpy as np
    from lipread.vision import MouthCropper, read_frames
    from lipread.replay import replay
    from lipread.text import normalize

    root, base, speaker, limit = job
    cv2.setNumThreads(1)
    manifest = verify(base)
    rows = index(map(json.loads, manifest.read_text().splitlines()), speaker)
    folder = root / f"paired-{speaker}"
    folder.mkdir(exist_ok=True)
    with ZipFile(root/f"s{speaker}.zip") as z, ZipFile(root/"alignments.zip") as labels:
        sources = {Path(n).stem:n for n in z.namelist()
                   if n.endswith(".mpg") and Path(n).stem.isalnum()}
        enroll, probe, train = split_keys(sources, speaker)
        train = [k for k in train if k in rows]
        if limit:
            train = train[:limit]

        def data(key):
            alignment = labels.read(f"alignments/s{speaker}/{key}.align").decode()
            tokens = [l.split()[-1] for l in alignment.splitlines() if l.strip()]
            text = normalize(" ".join(w for w in tokens if w not in ("sil","sp")))
            if len(text.split()) != 6 or (key in rows and rows[key]["text"] != text):
                raise ValueError("Label mismatch")
            with tempfile.NamedTemporaryFile(suffix=".mpg") as f:
                f.write(z.read(sources[key]))
                f.flush()
                frames, fps = read_frames(f.name)
            if fps != 25 or len(frames) != 75:
                return [], text, 0
            a, b, word = alignment.splitlines()[0].split()
            return frames, text, int(b)//1000 if a == "0" and word == "sil" else 0

        warm = []
        for key in enroll:
            frames, _, n = data(key)
            warm.extend(frames[:n])
        if len(warm) < 20:
            raise ValueError("Too little enrollment footage")
        # Probe inputs use the same independent replay as the preceding benchmark.
        for key in probe:
            for light, gain in (("normal",1.),("dim",.45),("bright",1.5)):
                out = folder / f"probe-{key}-{light}.npz"
                if out.exists():
                    continue
                frames, text, _ = data(key)
                lut = np.clip(np.arange(256)*gain,0,255).astype(np.uint8)
                neutral = [cv2.LUT(f,lut) for f in warm]
                clip = [cv2.LUT(f,lut) for f in frames]
                pair = {}
                for mode in ("haar","calibrated"):
                    crops, status = replay(mode,neutral,clip) if clip else (None,"decode")
                    pair[mode] = crops if crops is not None else np.empty(0,np.uint8)
                np.savez(out, text=text, **pair)

        # Calibrate once per speaker. Reuse only the neutral geometry across clips.
        tracker = MouthCropper("calibrated")
        try:
            for frame in warm:
                tracker.crop(frame)
            ref = tracker.baseline.reference
            if ref is None:
                print("NO_ENROLLMENT",speaker,flush=True)
                return speaker,0,len(train)
            good = 0
            for i,key in enumerate(train):
                out = folder/f"train-{key}.npz"
                if out.exists():
                    good += 1
                    continue
                frames,text,_ = data(key)
                if not frames:
                    continue
                tracker.mesh.reset()
                tracker.baseline.reset()
                tracker.baseline.reference = ref.copy()
                crops = [tracker.crop(f) for f in frames]
                if any(c is None for c in crops):
                    continue
                # Keep the v3 control array read-only and check length before pairing.
                control = np.load(manifest.parent/rows[key]["path"],allow_pickle=False)
                if control.shape != (75,48,80):
                    continue
                np.savez(out, text=text, calibrated=np.stack(crops), haar=control)
                good += 1
                if (i+1)%100 == 0:
                    print("CROPS",speaker,i+1,good,flush=True)
            return speaker,good,len(train)-good
        finally:
            tracker.close()
