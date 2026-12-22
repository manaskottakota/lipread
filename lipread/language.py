"""Small character language model learned solely from training transcripts.

No external pretrained recognizer, no hardcoded GRID sentence grammar.
"""
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from .text import CHARS, normalize

class CharLanguageModel:
    def __init__(self, order=4, smoothing=.15, counts=None):
        if not 1<=order<=8 or smoothing<=0: raise ValueError("Invalid LM configuration")
        self.order=order
        self.smoothing=smoothing
        self.counts=counts or {}
        self.alphabet=CHARS+"$"

    @classmethod
    def fit(cls, texts, order=4, smoothing=.15):
        model=cls(order,smoothing)
        counts=defaultdict(Counter)
        seen=0
        for raw in texts:
            text=normalize(raw)
            if not text: continue
            seen+=1
            ctx="^"*(order-1)
            for token in text+"$":
                for n in range(order):
                    counts[ctx[-n:] if n else ""][token]+=1
                ctx=(ctx+token)[-(order-1):] if order>1 else ""
        if not seen: raise ValueError("No nonempty training transcripts")
        model.counts={k:dict(v) for k,v in counts.items()}
        return model

    @lru_cache(maxsize=32768)
    def distribution(self, context, token):
        if token not in self.alphabet: raise ValueError("Character not in language model")
        # Interpolate smoothed suffix estimates; unseen contexts back off.
        context=context[-(self.order-1):] if self.order>1 else ""
        base=self.counts.get("",{})
        prob=(base.get(token,0)+self.smoothing)/(sum(base.values())+self.smoothing*len(self.alphabet))
        for n in range(1,len(context)+1):
            counts=self.counts.get(context[-n:],{})
            size=sum(counts.values())
            if size:
                weight=size/(size+10.)
                local=(counts.get(token,0)+self.smoothing)/(size+self.smoothing*len(self.alphabet))
                prob=weight*local+(1-weight)*prob
        return math.log(prob)

    def next_log_prob(self, prefix, token):
        return self.distribution("^"*(self.order-1)+prefix, token)

    def save(self,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps({"order":self.order,"smoothing":self.smoothing,"counts":self.counts},ensure_ascii=False))

    @classmethod
    def load(cls,path):
        return cls(**json.loads(Path(path).read_text()))

def train_manifest(manifest,out,order=4):
    rows=[json.loads(line) for line in Path(manifest).read_text().splitlines() if line.strip()]
    texts=[row["text"] for row in rows if row["split"]=="train"]
    model=CharLanguageModel.fit(texts,order=order)
    model.save(out)
    print(f"Language model: {len(texts)} training transcripts; {len(model.counts)} contexts; saved {out}")
    return model
