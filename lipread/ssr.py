"""Adapter for extracted SSR7000 Lightweight Proxies data.

Single speaker only: held-out utterance evaluation, never speaker-disjoint.
Uses only the lip videos and text; ignores tongue ultrasound and audio.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from .text import normalize,encode

SOURCE="https://doi.org/10.5281/zenodo.16934924"

def parse_transcripts(path):
    rows={}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields=line.strip().split(maxsplit=1)
        if len(fields)==2:
            key,text=fields; text=normalize(text)
            if key in rows:raise ValueError(f"Duplicate utterance {key}")
            if text:rows[key]=text
    return rows

def index_lip_videos(root):
    """Index nested lip-only proxy directories by official utterance identifier."""
    videos={}
    for path in sorted((Path(root)/"proxies/lip").rglob("*.mp4")):
        if not path.is_file():
            continue
        if path.stem in videos:
            raise ValueError(f"Ambiguous lip proxy utterance ID: {path.stem}")
        videos[path.stem]=path
    if not videos:
        raise ValueError("No lip proxy videos found under proxies/lip")
    return videos

def preprocess(*args, **kwargs):
    from .vision import preprocess as process
    return process(*args, **kwargs)

def prepare_ssr(root,out,limit=None):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    train=parse_transcripts(root/"splits/train/text")
    heldout=parse_transcripts(root/"splits/valid/text")
    if set(train)&set(heldout):raise ValueError("Official split overlap")
    videos=index_lip_videos(root)
    print("Lip proxy inventory:",len(videos),"matched train:",len(set(train)&videos.keys()),
          "matched official test:",len(set(heldout)&videos.keys()),flush=True)
    selections=[]
    for key,text in train.items():
        score=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%100
        selections.append(("val" if score<10 else "train",key,text))
    selections.extend(("test",key,text) for key,text in heldout.items())
    selections.sort(key=lambda item:hashlib.sha256(item[1].encode()).digest())
    counts={"train":0,"val":0,"test":0};rows=[]
    for split,key,text in selections:
        if limit is not None and counts[split]>=limit:continue
        if key not in videos:continue
        try:
            a=preprocess(videos[key],already_cropped=True)
            target=encode(text)
            if len(a)<len(target)+sum(x==z for x,z in zip(target,target[1:])):continue
        except ValueError as e:
            print("Skipped",key,e,flush=True);continue
        # Utterance key is hashed for portable local filenames.
        dest=out/(hashlib.sha256(key.encode()).hexdigest()[:20]+".npy")
        np.save(dest,a,allow_pickle=False)
        rows.append({"path":dest.name,"text":text,"speaker":"SSR7000-speaker-1","split_group":key,
                     "evaluation_scope":"within-speaker","split":split,"source":SOURCE})
        counts[split]+=1
    if not all(counts.values()):raise ValueError(f"Empty split: {counts}")
    (out/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    print(counts)
