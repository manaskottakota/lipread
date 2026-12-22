"""Restricted-vocabulary word baseline and visual encoder warm-start.

Uses annotated word boundaries during training/evaluation; it does not solve
automatic segmentation of continuous silent speech.
"""
from collections import Counter
from pathlib import Path
import json
import hashlib
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from .model import LipReader
from .data import SpeechDataset
from .vision import as_float
from .train import device_for
from .text import normalize,VOCAB

def spans(raw,n):
    rows=[(int(p[0]),int(p[1]),normalize(p[2])) for line in raw.splitlines() if len(p:=line.split())==3]
    if not rows or rows[-1][1]<=0:return []
    total=rows[-1][1]
    return [(max(0,round(a*n/total)),min(n,round(b*n/total)),w) for a,b,w in rows if w not in {"sil","sp",""}]

class WordDataset(Dataset):
    def __init__(self,manifest,split,vocab=None,min_count=2):
        d=SpeechDataset(manifest,split); self.root=d.root
        self.samples=[]
        for r in d.rows:
            array=np.load(d.root/r["path"],mmap_mode="r",allow_pickle=False)
            for a,b,w in spans(r["alignment"],len(array)):
                if b-a>=3:self.samples.append((r["path"],a,b,w))
        if vocab is None:
            counts=Counter(r[3] for r in self.samples)
            vocab=sorted(w for w,n in counts.items() if n>=min_count)
        self.vocab=list(vocab); self.ids={w:i for i,w in enumerate(self.vocab)}
        self.total=len(self.samples)
        self.samples=[s for s in self.samples if s[3] in self.ids]
        if not self.samples:raise ValueError("No usable word crops")
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        p,a,b,w=self.samples[i]
        array=np.load(self.root/p,allow_pickle=False)
        return torch.from_numpy(as_float(array[a:b])).unsqueeze(1),self.ids[w]

def collate_words(batch):
    x,y=zip(*batch)
    return torch.nn.utils.rnn.pad_sequence(x,batch_first=True),torch.tensor([len(t) for t in x]),torch.tensor(y)

class WordReader(nn.Module):
    def __init__(self,classes,width=64,hidden=64):
        super().__init__();self.encoder=LipReader(width,hidden)
        self.config={"width":width,"hidden":hidden}
        self.classifier=nn.Linear(2*hidden,classes)
    def forward(self,x,lengths):
        features=self.encoder.encode(x,lengths)
        return self.classifier(features.sum(1)/lengths.to(x.device).unsqueeze(1))

def epoch(model,batches,device,optimizer=None,scaler=None):
    training=optimizer is not None;model.train(training)
    loss_sum=0.; correct=0; top5=0;total=0
    with torch.set_grad_enabled(training):
        for x,l,y in batches:
            x,y=x.to(device),y.to(device)
            if training:optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=scaler is not None):
                logits=model(x,l)
            logits=logits.float()
            loss=nn.functional.cross_entropy(logits,y)
            if training:
                if scaler is None:
                    loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
                else:
                    scaler.scale(loss).backward();scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(optimizer);scaler.update()
            n=len(y);total+=n;loss_sum+=float(loss.detach())*n
            correct+=int((logits.argmax(-1)==y).sum())
            top5+=int((logits.topk(min(5,logits.shape[-1]),dim=-1).indices==y[:,None]).any(1).sum())
    return {"loss":loss_sum/total,"accuracy":correct/total,"top5":top5/total,"samples":total}

def train_words(args):
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    dev=device_for(args.device);train=WordDataset(args.manifest,"train",min_count=args.min_count)
    val=WordDataset(args.manifest,"val",train.vocab)
    model=WordReader(len(train.vocab),args.width,args.hidden).to(dev)
    batches=lambda d,shuffle:DataLoader(d,batch_size=args.batch,shuffle=shuffle,collate_fn=collate_words,num_workers=getattr(args,"workers",0),pin_memory=dev.type=="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    history=[];best=(-1.,float("-inf"));start=0
    amp=getattr(args,"amp",False)
    if amp and dev.type!="cuda":raise ValueError("--amp requires CUDA")
    scaler=torch.amp.GradScaler("cuda") if amp else None
    manifest_sha=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    resume=getattr(args,"resume",False)
    if resume:
        ck=torch.load(out/"word-last.pt",map_location="cpu",weights_only=True)
        if ck["manifest_sha"]!=manifest_sha or ck["classes"]!=train.vocab or ck["config"]!=model.config:
            raise ValueError("Word resume configuration or dataset changed")
        model.load_state_dict(ck["state"]);opt.load_state_dict(ck["optimizer"])
        if scaler is not None and ck.get("scaler"):scaler.load_state_dict(ck["scaler"])
        history=ck["history"];best=tuple(ck["best"]);start=ck["epoch"]
        if args.epochs<start:raise ValueError("--epochs must be total epoch target")
    print(f"{len(train.vocab)} classes; {len(train)} train / {len(val)} val; val coverage {len(val)/val.total:.3f}",flush=True)
    for i in range(start,args.epochs):
        tr=epoch(model,batches(train,True),dev,opt,scaler);v=epoch(model,batches(val,False),dev)
        row={"epoch":i+1,"train":tr,"val":v,"val_coverage":len(val)/val.total};history.append(row);print(json.dumps(row),flush=True)
        score=(v["accuracy"],-v["loss"])
        if score>best:
            best=score
            torch.save({"state":model.state_dict(),"classes":train.vocab,"config":model.config,"validation":v},out/"word-best.pt")
            # Export fully compatible character model with trained visual encoder.
            torch.save({"state":model.encoder.state_dict(),"config":model.config,"vocab":list(VOCAB),"data_kind":"word-pretraining","epoch":i+1},out/"encoder-init.pt")
        torch.save({"state":model.state_dict(),"classes":train.vocab,"config":model.config,"manifest_sha":manifest_sha,"optimizer":opt.state_dict(),"scaler":scaler.state_dict() if scaler else None,"history":history,"best":list(best),"epoch":i+1},out/"word-last.tmp")
        (out/"word-last.tmp").replace(out/"word-last.pt")
        (out/"history.json").write_text(json.dumps(history,indent=2)+"\n")

def evaluate_words(args):
    torch.set_num_threads(args.threads);dev=device_for(args.device)
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    model=WordReader(len(ck["classes"]),**ck["config"]).to(dev);model.load_state_dict(ck["state"])
    data=WordDataset(args.manifest,args.split,ck["classes"])
    result=epoch(model,DataLoader(data,batch_size=args.batch,collate_fn=collate_words),dev)
    result["coverage"]=len(data)/data.total
    result["all_word_accuracy"]=result["accuracy"]*result["coverage"]
    print(json.dumps(result,indent=2))
