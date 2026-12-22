"""Prefix beam search over CTC paths without a dictionary or language model."""
import math
import numpy as np
from .text import VOCAB

NEG=-math.inf

def logadd(a,b):
    if a==NEG: return b
    if b==NEG: return a
    return max(a,b)+math.log1p(math.exp(-abs(a-b)))

def beam_decode(log_probs,beam_size=12):
    if beam_size<1: raise ValueError("beam_size must be positive")
    probs=np.asarray(log_probs)
    if probs.ndim!=2 or probs.shape[1]!=len(VOCAB): raise ValueError("Invalid probability dimensions")
    beam={(): (0.,NEG)}
    for frame in probs:
        next_beam={}
        def add(prefix, blank=NEG, nonblank=NEG):
            pb,pn=next_beam.get(prefix,(NEG,NEG))
            next_beam[prefix]=(logadd(pb,blank),logadd(pn,nonblank))
        # Keep top symbols per frame plus blank, limiting decoder cost.
        symbols=np.argsort(frame)[-min(len(frame),beam_size+1):]
        for prefix,(pb,pn) in beam.items():
            total=logadd(pb,pn)
            add(prefix,blank=total+float(frame[0]))
            for token in symbols:
                token=int(token)
                if token==0: continue
                p=float(frame[token])
                if prefix and prefix[-1]==token:
                    add(prefix,nonblank=pn+p)
                    add(prefix+(token,),nonblank=pb+p)
                else:
                    add(prefix+(token,),nonblank=total+p)
        beam=dict(sorted(next_beam.items(),key=lambda item:logadd(*item[1]),reverse=True)[:beam_size])
    best=max(beam,key=lambda prefix:logadd(*beam[prefix]))
    return " ".join("".join(VOCAB[i] for i in best).split())
