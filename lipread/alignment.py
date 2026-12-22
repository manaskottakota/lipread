"""Weak frame supervision derived from word-level GRID time intervals.

Characters are distributed uniformly within each word interval: an approximate
training signal only, never claimed as measured phoneme boundaries.
"""
import numpy as np
from .text import encode,TO_ID

def weak_targets(alignment,nframes):
    spans=[(int(p[0]),int(p[1]),p[2]) for line in alignment.splitlines() if len(p:=line.split())==3]
    if not spans or spans[-1][1]<=0: raise ValueError("Missing alignment timing")
    total=spans[-1][1]
    target=np.zeros(nframes,dtype=np.int64)
    words=[(a,b,w) for a,b,w in spans if w not in {"sil","sp"}]
    for index,(a,b,word) in enumerate(words):
        ids=encode(word)
        lo=max(0,round(a*nframes/total)); hi=min(nframes,round(b*nframes/total))
        if not ids or hi<=lo: continue
        for j in range(lo,hi):
            target[j]=ids[min(len(ids)-1,(j-lo)*len(ids)//(hi-lo))]
        if index and lo>0: target[lo-1]=TO_ID[" "]
    return target
