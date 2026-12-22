"""JSONL manifests with precomputed mouth crops; speaker-disjoint splits."""
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from .text import encode
from .vision import as_float, HEIGHT, WIDTH

class SpeechDataset(Dataset):
    def __init__(self, manifest, split, augment=False):
        manifest=Path(manifest)
        self.root=manifest.parent
        self.rows=[json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        self.rows=[r for r in self.rows if r["split"]==split]
        if not self.rows: raise ValueError(f"No {split} examples in {manifest}")
        self.augment=augment

    def __len__(self): return len(self.rows)

    def __getitem__(self,i):
        r=self.rows[i]
        a=np.load(self.root/r["path"],allow_pickle=False)
        if a.ndim!=3 or a.shape[1:]!=(HEIGHT,WIDTH) or a.dtype!=np.uint8:
            raise ValueError(f"Invalid crop array: {r['path']}")
        y=encode(r["text"])
        if not y or len(a)<len(y)+sum(x==z for x,z in zip(y,y[1:])):
            raise ValueError(f"CTC alignment impossible: {r['path']}")
        a=as_float(a)
        if self.augment:
            if random.random()<.5: a=a[:,:,::-1]
            a=np.clip(a*random.uniform(.85,1.15)+random.uniform(-.1,.1),-1,1)
        return torch.from_numpy(a.copy()).unsqueeze(1),torch.tensor(y,dtype=torch.long),r["text"]

def collate(batch):
    frames,labels,texts=zip(*batch)
    lengths=torch.tensor([len(x) for x in frames],dtype=torch.long)
    target_lengths=torch.tensor([len(y) for y in labels],dtype=torch.long)
    return (torch.nn.utils.rnn.pad_sequence(frames,batch_first=True),lengths,
            torch.cat(labels),target_lengths,list(texts))
