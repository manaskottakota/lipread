"""Sample diverse GRID clips by HTTP Range without fetching full speaker archives.

Every fetched entry is checked against its ZIP central-directory CRC and size.
Range support is required; a server returning an entire archive is rejected.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io
import json
import random
import re
import struct
import tempfile
import threading
import urllib.error
import urllib.request
import zipfile
import zlib
import numpy as np
import cv2
from .prepare import RECORD,download_grid
from .vision import preprocess
from .text import normalize,encode

def fetch_range(url,start,end):
    request=urllib.request.Request(url,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"})
    with urllib.request.urlopen(request,timeout=45) as r:
        if r.status!=206: raise RuntimeError(f"Server did not honor byte range: {r.status}")
        expected=f"bytes {start}-{end}/"
        if not r.headers.get("Content-Range","").startswith(expected): raise RuntimeError("Incorrect Content-Range")
        raw=r.read(end-start+2)
    if len(raw)!=end-start+1: raise RuntimeError("Incomplete byte range")
    return raw

class RangeReader(io.RawIOBase):
    def __init__(self,url,size,fetch=fetch_range):
        self.url=url; self.size=size; self.pos=0; self.fetch=fetch
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self,offset,whence=0):
        base={0:0,1:self.pos,2:self.size}[whence]
        if base+offset<0: raise ValueError("Negative seek")
        self.pos=base+offset;return self.pos
    def read(self,n=-1):
        if n<0: n=self.size-self.pos
        n=min(n,self.size-self.pos)
        if n<=0:return b""
        raw=self.fetch(self.url,self.pos,self.pos+n-1);self.pos+=n;return raw

def extract_entry(url,size,info,fetch=fetch_range):
    # Fetch compressed payload plus maximum ZIP local-header name and extra length.
    start=info.header_offset
    initial=fetch(url,start,min(size-1,start+30+len(info.filename.encode())+info.compress_size+4096-1))
    if len(initial)<30: raise ValueError("Truncated local ZIP header")
    sig,_,flags,method,_,_,_,_,_,nl,el=struct.unpack_from("<IHHHHHIIIHH",initial)
    if sig!=0x04034b50 or flags&1: raise ValueError("Invalid or encrypted ZIP entry")
    off=30+nl+el;end=off+info.compress_size
    if end>len(initial):initial+=fetch(url,start+len(initial),start+end-1)
    payload=initial[off:end]
    if method==zipfile.ZIP_DEFLATED: raw=zlib.decompress(payload,-15)
    elif method==zipfile.ZIP_STORED: raw=payload
    else: raise ValueError(f"Unsupported ZIP compression {method}")
    if len(raw)!=info.file_size or zlib.crc32(raw)!=info.CRC: raise ValueError("ZIP entry integrity check failed")
    return raw

def prepare_sample(root,out,speakers,per_speaker,workers=8,seed=42,selection=None):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    download_grid(root,[])
    with urllib.request.urlopen(RECORD,timeout=60) as r: record=json.load(r)
    files={f["key"]:f for f in record["files"]}
    cv2.setNumThreads(1)
    if selection:
        requested=json.loads(Path(selection).read_text())
        speakers=list(dict.fromkeys(int(r["speaker"]) for r in requested))
    else:requested=None
    jobs=[]
    rate_limited=threading.Event()
    with zipfile.ZipFile(root/"alignments.zip") as align:
        names=set(align.namelist())
        for speaker in speakers:
            info=files[f"s{speaker}.zip"];url=info["links"]["self"];size=info["size"]
            with zipfile.ZipFile(RangeReader(url,size)) as z:
                candidates=[entry for entry in z.infolist() if entry.filename.endswith(".mpg") and not Path(entry.filename).name.startswith("._") and f"alignments/s{speaker}/{Path(entry.filename).stem}.align" in names]
            if requested is not None:
                by_key={Path(c.filename).stem:c for c in candidates}
                chosen=[by_key[r["clip"]] for r in requested if int(r["speaker"])==speaker]
            else:
                if len(candidates)<per_speaker: raise ValueError(f"Archive s{speaker} has only {len(candidates)} matched clips; inspect speaker mapping")
                random.Random(seed+speaker).shuffle(candidates)
                chosen=candidates[:per_speaker]
            for entry in chosen:
                key=Path(entry.filename).stem
                raw=align.read(f"alignments/s{speaker}/{key}.align").decode()
                text=normalize(" ".join(p[-1] for line in raw.splitlines() if (p:=line.split()) and p[-1] not in {"sil","sp"}))
                jobs.append((speaker,url,size,entry,key,raw,text))
            print(f"Speaker {speaker}: selected {len(chosen)} of {len(candidates)} clips",flush=True)
    def process(job):
        speaker,url,size,entry,key,raw,text=job
        path=out/f"s{speaker}_{key}.npy"
        try:
            cached=False
            if path.exists():
                a=np.load(path,mmap_mode="r",allow_pickle=False)
                cached=a.ndim==3 and a.shape[1:]==(48,80) and a.dtype==np.uint8
            if not cached:
                if rate_limited.is_set():return None
                video=extract_entry(url,size,entry)
                with tempfile.TemporaryDirectory() as temp:
                    p=Path(temp)/"clip.mpg";p.write_bytes(video);frames=preprocess(p)
                y=encode(text)
                if len(frames)<len(y)+sum(x==z for x,z in zip(y,y[1:])):raise ValueError("CTC alignment impossible")
                np.save(path,frames,allow_pickle=False)
            return {"path":path.name,"speaker":speaker,"text":text,"alignment":raw,"split":"val" if speaker==3 else "test" if speaker==30 else "train","source":"GRID-random-range"}
        except Exception as exc:
            if isinstance(exc,urllib.error.HTTPError) and exc.code==429:
                rate_limited.set()
                print("Rate limit reached; no new download requests will be started. Rerun later to resume.",flush=True)
            print(f"Skipped {speaker}/{key}: {exc}",flush=True)
            return None
    rows=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,r in enumerate(pool.map(process,jobs),1):
            if r:rows.append(r)
            if i%10==0 or i==len(jobs):print(f"{i}/{len(jobs)} processed; {len(rows)} usable",flush=True)
    if not rows:raise RuntimeError("No samples prepared")
    found={r["split"] for r in rows}
    if found!={"train","val","test"}:
        print(f"Warning: incomplete splits {sorted(found)}; rerun later to complete downloads.",flush=True)
    (out/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    return out/"manifest.jsonl"
