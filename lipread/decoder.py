"""Prefix beam search over CTC paths with optional character-language-model shallow fusion."""
import math
import numpy as np
from .text import VOCAB

NEG=-math.inf

def logadd(a,b):
    if a==NEG: return b
    if b==NEG: return a
    return max(a,b)+math.log1p(math.exp(-abs(a-b)))

def beam_decode(log_probs,beam_size=12,lm=None,lm_weight=.15,length_bonus=0.):
    if beam_size<1: raise ValueError("beam_size must be positive")
    probs=np.asarray(log_probs)
    if probs.ndim!=2 or probs.shape[1]!=len(VOCAB): raise ValueError("Invalid probability dimensions")
    if lm_weight<0: raise ValueError("Negative LM weight")
    beam={(): (0.,NEG)}
    from functools import lru_cache
    @lru_cache(maxsize=65536)
    def prefix_score(prefix):
        if not prefix: return 0.
        if lm is None or lm_weight==0: return length_bonus*len(prefix)
        return prefix_score(prefix[:-1])+lm_weight*lm.next_log_prob("".join(VOCAB[i] for i in prefix[:-1]),VOCAB[prefix[-1]])+length_bonus
    def score(item,final=False):
        prefix,values=item
        value=logadd(*values)+prefix_score(prefix)
        if final and lm is not None and lm_weight:
            value+=lm_weight*lm.next_log_prob("".join(VOCAB[i] for i in prefix),"$")
        return value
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
        beam=dict(sorted(next_beam.items(),key=score,reverse=True)[:beam_size])
    best=max(beam.items(),key=lambda item:score(item,True))[0]
    return " ".join("".join(VOCAB[i] for i in best).split())
