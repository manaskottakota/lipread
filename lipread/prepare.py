"""Download and prepare the official GRID release; never commit raw faces."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import re
import random
import numpy as np
from .vision import preprocess
from .text import normalize,encode

RECORD="https://zenodo.org/api/records/3625687"

class NoUsableGridSpeaker(RuntimeError):
    """A speaker has no matching or usable clips, not a download/runtime error."""

def download_grid(root,speakers):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(RECORD,timeout=60) as r:
        record=json.load(r)
    files={f["key"]:f for f in record["files"]}
    for name in ["alignments.zip",*(f"s{s}.zip" for s in speakers)]:
        info=files[name]; destination=root/name
        def verified(p):
            if not p.exists() or p.stat().st_size!=info["size"]: return False
            algo,expected=info["checksum"].split(":")
            digest=hashlib.new(algo)
            with p.open("rb") as f:
                for chunk in iter(lambda:f.read(1024*1024),b""): digest.update(chunk)
            return digest.hexdigest()==expected
        if verified(destination): continue
        partial=destination.with_suffix(".part")
        print("Downloading",name,flush=True)
        with urllib.request.urlopen(info["links"]["self"],timeout=120) as r,partial.open("wb") as out:
            shutil.copyfileobj(r,out)
        if not verified(partial): raise RuntimeError(f"Checksum mismatch: {name}")
        partial.replace(destination)

def safe_extract(archive,dest):
    dest=Path(dest).resolve()
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if not (dest/item.filename).resolve().is_relative_to(dest):
                raise ValueError("Unsafe archive path")
        z.extractall(dest)

def alignment_text(path):
    return normalize(" ".join(line.split()[-1] for line in path.read_text().splitlines()
                              if line.strip() and line.split()[-1] not in {"sil","sp"}))

def speaker_of(path):
    for part in Path(path).parts:
        m=re.fullmatch(r"[st]0?(\d+)",part,re.I)
        if m: return int(m.group(1))
    return None

def grid_prepare(root,out,speakers,limit=None,workers=1):
    root=Path(root); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    cache=out/"crops"; cache.mkdir(exist_ok=True)
    manifest=out/"manifest.jsonl"
    old=[json.loads(x) for x in manifest.read_text().splitlines()] if manifest.exists() else []
    rows=[x for x in old if x.get("speaker") not in speakers]
    alignroot=root/"alignments"
    if not alignroot.exists():
        safe_extract(root/"alignments.zip",alignroot)
    align={}
    for p in alignroot.rglob("*.align"):
        speaker=speaker_of(p.relative_to(alignroot))
        if speaker is not None and not p.name.startswith("._"): align[(speaker,p.stem)]=p
    if not align: raise RuntimeError("No GRID alignment files found")
    if workers<1: raise ValueError("workers must be positive")
    if workers>1:
        import cv2
        cv2.setNumThreads(1)
    for s in speakers:
        split="val" if s==3 else "test" if s==30 else "train"
        with tempfile.TemporaryDirectory(dir=root) as temp:
            temp=Path(temp)
            safe_extract(root/f"s{s}.zip",temp)
            # Archives may contain videos or directories of numbered JPEG frames.
            sources={p.stem:p for p in temp.rglob("*") if p.suffix.lower() in {".mpg",".mpeg",".mp4",".avi",".mov"}}
            for p in temp.rglob("*"):
                if p.is_dir() and (s,p.name) in align and any(q.suffix.lower() in {".jpg",".jpeg",".png"} for q in p.iterdir()):
                    sources[p.name]=p
            keys=sorted(set(sources)&{k for speaker,k in align if speaker==s})
            random.Random(17+s).shuffle(keys)
            if not keys: raise NoUsableGridSpeaker(f"No aligned video sources for speaker {s}")
            count=0
            def crop_one(k):
                text=alignment_text(align[(s,k)])
                target=encode(text)
                path=cache/f"s{s}_{k}.npy"
                try:
                    if path.exists():
                        crops=np.load(path,allow_pickle=False)
                        if crops.ndim!=3 or crops.shape[1:]!=(48,80) or crops.dtype!=np.uint8:
                            crops=preprocess(sources[k])
                    else:
                        crops=preprocess(sources[k])
                    if len(crops)<len(target)+sum(a==b for a,b in zip(target,target[1:])):return None
                    np.save(path,crops,allow_pickle=False)
                except (ValueError,OSError) as exc:
                    print("Skipped",exc,flush=True);return None
                return {"path":str(path.relative_to(out)),"text":text,"speaker":s,"split":split,"source":"GRID","alignment":align[(s,k)].read_text()}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                # Bound outstanding work, preserve seeded order and limit usable rows.
                for start in range(0,len(keys),max(1,workers*4)):
                    if limit is not None and count>=limit:break
                    for row in pool.map(crop_one,keys[start:start+workers*4]):
                        if row is not None and (limit is None or count<limit):
                            rows.append(row);count+=1
                            if count%100==0: print(f"s{s}: {count} prepared",flush=True)
            if not count:raise NoUsableGridSpeaker(f"No usable clips for speaker {s}")
            print(f"s{s}: {count} clips ({split})",flush=True)
        temporary=manifest.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(r)+"\n" for r in rows))
        temporary.replace(manifest)
    if not rows: raise RuntimeError("No prepared examples")
    manifest.write_text("".join(json.dumps(r)+"\n" for r in rows))
    return manifest

def prepare_custom(source,out):
    """Input JSONL: video, text, speaker, split, optional already_cropped."""
    source=Path(source); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    cache=out/"crops"; cache.mkdir(exist_ok=True)
    rows=[]; speakers={}
    incoming=[json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    for i,r in enumerate(incoming):
        speaker=str(r["speaker"]); split=r["split"]
        if split not in {"train","val","test"}: raise ValueError(f"Invalid split {split}")
        if speaker in speakers and speakers[speaker]!=split:
            raise ValueError(f"Speaker leakage: {speaker}")
        speakers[speaker]=split
        path=source.parent/r["video"]
        text=normalize(r["text"]); target=encode(text)
        frames=preprocess(path,r.get("already_cropped",False))
        if not target or len(frames)<len(target)+sum(a==b for a,b in zip(target,target[1:])):
            raise ValueError(f"CTC alignment impossible: {path}")
        dest=cache/f"custom_{i:06}.npy"; np.save(dest,frames,allow_pickle=False)
        rows.append({"path":str(dest.relative_to(out)),"text":text,"speaker":speaker,"split":split,"source":"custom"})
    if not rows: raise ValueError("Empty input")
    (out/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
