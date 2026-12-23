"""Original fixed-core silent-video CTC experiment (private research only)."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

from .core_vocab import load_core, tokens
from .ssr import index_lip_paths, parse_transcripts, SOURCE

CORE_SHA = "64dc55cbb9ec05900ec03d8298c86ec0ae9f886acf2c8a2c89cb2d884640a28f"
OTHER = "<other>"
BLANK = "<blank>"


def project(text, active):
    return [w if w in active else OTHER for w in tokens(text)]


def collapse(ids):
    return [x for i, x in enumerate(ids) if x and (i == 0 or x != ids[i-1])]


def alignment(ref, hyp):
    """Minimum edits with deterministic tie resolution, retaining word matches."""
    table = [[(0, []) for _ in range(len(hyp)+1)] for _ in range(len(ref)+1)]
    for i in range(1, len(ref)+1):
        table[i][0] = (i, [(w, None) for w in ref[:i]])
    for j in range(1, len(hyp)+1):
        table[0][j] = (j, [(None, w) for w in hyp[:j]])
    for i, a in enumerate(ref, 1):
        for j, b in enumerate(hyp, 1):
            choices = [(table[i-1][j-1], int(a != b), (a, b)),
                       (table[i-1][j], 1, (a, None)),
                       (table[i][j-1], 1, (None, b))]
            best, cost, pair = min(choices, key=lambda c: c[0][0]+c[1])
            table[i][j] = (best[0]+cost, best[1]+[pair])
    return table[-1][-1]


def score(pairs, core):
    edits = words = exact = n = true = predicted = correct = 0
    support = Counter()
    hits = Counter()
    for raw, hyp in pairs:
        ref = [w if w in core else OTHER for w in raw]
        distance, aligned = alignment(ref, hyp)
        edits += distance
        words += len(ref)
        exact += (ref == hyp)
        n += 1
        for a, b in aligned:
            if a in core:
                true += 1
                support[a] += 1
            if b in core:
                predicted += 1
            if a == b and a in core:
                correct += 1
                hits[a] += 1
    return {"projected_wer": edits/max(words, 1), "projected_exact": exact/max(n, 1),
            "core_word_recall": correct/max(true, 1), "core_word_precision": correct/max(predicted, 1),
            "core_macro_recall": sum(hits[w]/support[w] for w in support)/max(len(support), 1),
            "core_reference_tokens": true, "core_predicted_tokens": predicted,
            "core_correct_tokens": correct, "core_reference_types": len(support), "utterances": n}


def prepare(root, out):
    import numpy as np
    from .vision import preprocess
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    videos = index_lip_paths(root)
    seen = set()
    rows = []
    skipped = Counter()
    counts = Counter()
    # Validate both transcript files before processing any clips.
    labels = {s:parse_transcripts(root/"splits"/s/"text", preserve_original=True) for s in ("train","valid")}
    for official in ("train", "valid"):
        for key, text in labels[official].items():
            if key in seen:
                raise ValueError("Duplicate official utterance ID")
            seen.add(key)
            split = "test" if official == "valid" else ("val" if int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%100<10 else "train")
            if key not in videos:
                skipped[split+":missing"] += 1
                continue
            words = tokens(text)
            if not words:
                skipped[split+":empty"] += 1
                continue
            try:
                a = preprocess(videos[key], already_cropped=True)
                # Worst case: every adjacent pair collapses to the same class.
                if len(a)<2*len(words)-1:
                    skipped[split+":too_short"] += 1
                    continue
            except (ValueError, OSError):
                skipped[split+":decode"] += 1
                continue
            dest = hashlib.sha256(key.encode()).hexdigest()+".npy"
            np.save(out/dest, a, allow_pickle=False)
            rows.append({"path":dest,"text":text,"speaker":"SSR7000-speaker-1","split_group":dest,
                         "split":split,"source":SOURCE,"evaluation_scope":"within-speaker"})
            counts[split] += 1
            if len(rows)%500 == 0:
                print("Prepared",len(rows),dict(counts),flush=True)
    if set(counts)!={"train","val","test"}:
        raise ValueError("Missing nonempty split")
    manifest = out/"manifest.jsonl"
    manifest.write_text("".join(json.dumps(r)+"\n" for r in rows))
    print("Decoded split counts",dict(counts),"skipped",dict(skipped),flush=True)
    return manifest


def train(manifest, core, out, epochs=30, batch=12, seed=17):
    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    from .data import collate
    from .augment import perturb_clip
    from .model import LipReader
    from .vision import as_float
    from .core_vocab import audit_manifest
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for full experiment")
    device = torch.device("cuda")
    out = Path(out); out.mkdir(parents=True,exist_ok=True)
    manifest = Path(manifest)
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    report = audit_manifest(manifest, core)
    (out/"coverage.json").write_text(json.dumps(report,indent=2))
    print("Decoded coverage",json.dumps({s:{k:v for k,v in r.items() if k!="per_core_word"} for s,r in report.items()}),flush=True)
    active = {w for w in core if report["train"]["per_core_word"][w]["occurrences"]>0}
    vocab = [BLANK, OTHER]+[w for w in core if w in active]
    ids = {w:i for i,w in enumerate(vocab)}
    if not active: raise ValueError("No core words in training split")
    class Clips(Dataset):
        def __init__(self, split):
            self.rows = [r for r in rows if r["split"]==split]
            self.training = split=="train"
        def __len__(self): return len(self.rows)
        def __getitem__(self,i):
            row = self.rows[i]
            a = as_float(np.load(manifest.parent/row["path"],allow_pickle=False))
            if self.training:
                if random.random()<.5: a = a[:,:,::-1]
                a = np.clip(a*random.uniform(.85,1.15)+random.uniform(-.1,.1),-1,1)
                a = perturb_clip(a,random)
            y = [ids[w] for w in project(row["text"], active)]
            return torch.from_numpy(a.copy()).unsqueeze(1),torch.tensor(y,dtype=torch.long),row["text"]
    def loader(split):
        return DataLoader(Clips(split),batch_size=batch,shuffle=split=="train",collate_fn=collate,num_workers=0)
    model = LipReader()
    model.output = nn.Linear(model.config["hidden"]*2,len(vocab))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.03)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",patience=3,factor=.5)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = nn.CTCLoss(blank=0,zero_infinity=False)
    def run(batches, training):
        model.train(training)
        pairs=[]; total=0; n=0
        with torch.set_grad_enabled(training):
            for x,l,y,yl,txt in batches:
                if training: optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda",enabled=True):
                    logits=model(x.to(device),l)
                loss=loss_fn(logits.float().log_softmax(-1).transpose(0,1),y.to(device),l,yl)
                if not torch.isfinite(loss): raise RuntimeError("Nonfinite CTC loss")
                if training:
                    scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(),5)
                    scaler.step(optimizer); scaler.update()
                pred=logits.detach().argmax(-1).cpu().tolist()
                pairs.extend((tokens(t),[vocab[i] for i in collapse(p[:int(length)])]) for t,p,length in zip(txt,pred,l))
                n+=len(txt); total+=float(loss.detach())*len(txt)
        return {**score(pairs,set(core)),"loss":total/n}
    loaders={s:loader(s) for s in ("train","val","test")}
    best=(-1.0,-1.0); history=[]; stale=0
    provenance={"source":SOURCE,"scope":"within-speaker","core_sha256":CORE_SHA,"seed":seed,
                "manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest(),"active_core_count":len(active),
                "architecture":"original CNN/temporal convolution/BiGRU; word CTC; random initialization",
                "batch":batch,"max_epochs":epochs,"parameters":sum(p.numel() for p in model.parameters())}
    print("Provenance",json.dumps(provenance),flush=True)
    for epoch in range(1,epochs+1):
        start=time.monotonic()
        tr=run(loaders["train"],True); val=run(loaders["val"],False)
        scheduler.step(1-val["core_word_recall"])
        entry={"epoch":epoch,"train":tr,"val":val,"seconds":round(time.monotonic()-start,2)}
        history.append(entry);print(json.dumps(entry),flush=True)
        ck={"state":model.state_dict(),"config":model.config,"vocab":vocab,"epoch":epoch,
            "provenance":provenance,"validation":val}
        rank=(val["core_macro_recall"],-val["projected_wer"])
        if rank>best:
            best=rank; stale=0;torch.save(ck,out/"best.pt")
        else: stale+=1
        (out/"history.json").write_text(json.dumps(history,indent=2))
        if stale>=8: break
    ck=torch.load(out/"best.pt",map_location=device,weights_only=True)
    model.load_state_dict(ck["state"])
    result={"selected_epoch":ck["epoch"],"validation":ck["validation"],"test":run(loaders["test"],False),
            "provenance":provenance,"checkpoint_sha256":hashlib.sha256((out/"best.pt").read_bytes()).hexdigest()}
    (out/"results.json").write_text(json.dumps(result,indent=2))
    print("FINAL",json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True);p.add_argument("--prepared",required=True)
    p.add_argument("--core",required=True);p.add_argument("--out",required=True)
    p.add_argument("--epochs",type=int,default=30);p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    if hashlib.sha256(Path(a.core).read_bytes()).hexdigest()!=CORE_SHA:
        raise ValueError("Locked core checksum mismatch")
    core=load_core(a.core)
    manifest=prepare(a.root,a.prepared)
    train(manifest,core,a.out,a.epochs,a.batch)

if __name__=="__main__":
    main()
