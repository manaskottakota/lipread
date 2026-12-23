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
    def __init__(self, manifest, split, augment=False, weak=False, enhanced=False):
        manifest=Path(manifest)
        self.root=manifest.parent
        self.rows=[json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        scopes={r.get("evaluation_scope","speaker-disjoint") for r in self.rows}
        if len(scopes)!=1 or not scopes.issubset({"speaker-disjoint","within-speaker"}): raise ValueError("Conflicting or unknown evaluation scopes")
        self.evaluation_scope=scopes.pop()
        speaker_splits={}
        paths=set()
        for row in self.rows:
            speaker=str(row["speaker"]); partition=row["split"]
            if self.evaluation_scope=="within-speaker":
                if not row.get("split_group"):raise ValueError("Within-speaker data requires explicit split_group")
                speaker=str(row["split_group"])
            if partition not in {"train","val","test"}: raise ValueError(f"Invalid split: {partition}")
            if speaker in speaker_splits and speaker_splits[speaker]!=partition: raise ValueError(f"Speaker leakage: {speaker}")
            speaker_splits[speaker]=partition
            if row["path"] in paths: raise ValueError(f"Duplicate sample: {row['path']}")
            paths.add(row["path"])
        self.rows=[r for r in self.rows if r["split"]==split]
        if not self.rows: raise ValueError(f"No {split} examples in {manifest}")
        if enhanced and (not augment or split!="train"):
            raise ValueError("Enhanced augmentation is training-only")
        self.enhanced=enhanced
        self.augment=augment
        self.weak=weak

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
            if self.enhanced:
                from .augment import perturb_clip
                a=perturb_clip(a,random)
        item=(torch.from_numpy(a.copy()).unsqueeze(1),torch.tensor(y,dtype=torch.long),r["text"])
        if self.weak:
            from .alignment import weak_targets
            if "alignment" not in r: raise ValueError("Weak alignment training requires word intervals")
            return (*item,torch.from_numpy(weak_targets(r["alignment"],len(a))))
        return item

def collate(batch):
    frames,labels,texts=zip(*(item[:3] for item in batch))
    lengths=torch.tensor([len(x) for x in frames],dtype=torch.long)
    target_lengths=torch.tensor([len(y) for y in labels],dtype=torch.long)
    result=(torch.nn.utils.rnn.pad_sequence(frames,batch_first=True),lengths,
            torch.cat(labels),target_lengths,list(texts))
    if len(batch[0])==4:
        return (*result,torch.nn.utils.rnn.pad_sequence([item[3] for item in batch],batch_first=True,padding_value=-100))
    return result
