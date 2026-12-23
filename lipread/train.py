"""Train and evaluate with CTC; checkpoint by validation WER."""
import json
import hashlib
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from .data import SpeechDataset,collate
from .model import LipReader
from .text import VOCAB,decode,metrics

def device_for(name):
    if name!="auto": return torch.device(name)
    if torch.cuda.is_available(): return torch.device("cuda")
    # CTC backend is not consistently available on MPS; CPU is the portable default.
    return torch.device("cpu")

def restore(path,device):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if tuple(ck["vocab"])!=VOCAB: raise ValueError("Checkpoint vocabulary mismatch")
    model=LipReader(**ck["config"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval(),ck

def loader(manifest,split,batch,workers=0,weak=False,enhanced=False):
    return DataLoader(SpeechDataset(manifest,split,split=="train",weak,enhanced),
                      batch_size=batch,shuffle=split=="train",collate_fn=collate,num_workers=workers)

def run_epoch(model, batches, device, optimizer=None, beam_size=0, weak_weight=0., lm=None, lm_weight=.15, length_bonus=0., scaler=None):
    training=optimizer is not None
    model.train(training)
    criterion=nn.CTCLoss(blank=0,zero_infinity=False)
    refs=[]; hyps=[]; total=0.; n=0
    with torch.set_grad_enabled(training):
        for batch in batches:
            x,l,y,yl,txt=batch[:5]
            x,y=x.to(device),y.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=scaler is not None):
                logits=model(x,l)
            logits=logits.float()
            loss=criterion(logits.log_softmax(-1).transpose(0,1),y,l,yl)
            if weak_weight and training:
                ce=nn.functional.cross_entropy(logits.transpose(1,2),batch[5].to(device),ignore_index=-100)
                loss=loss+weak_weight*ce
            if not torch.isfinite(loss): raise RuntimeError("Non-finite loss: check CTC alignment")
            if training:
                if scaler is not None:
                    scaler.scale(loss).backward();scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(optimizer);scaler.update()
                else:
                    loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5)
                    optimizer.step()
            if beam_size:
                from .decoder import beam_decode
                pred=logits.detach().log_softmax(-1).cpu().numpy()
                hyps.extend(beam_decode(p[:int(length)],beam_size,lm,lm_weight,length_bonus) for p,length in zip(pred,l))
            else:
                pred=logits.detach().argmax(-1).cpu()
                hyps.extend(decode(p[:int(length)]) for p,length in zip(pred,l))
            refs.extend(txt)
            n+=len(txt); total+=float(loss.detach())*len(txt)
    result=metrics(refs,hyps); result["loss"]=total/n
    return result

def train(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device=device_for(args.device)
    if args.resume and args.init_checkpoint:raise ValueError("Choose --resume or --init-checkpoint, not both")
    if args.resume:
        model,resume=restore(args.resume,device)
        if "optimizer" not in resume:raise ValueError("Resume requires a last.pt checkpoint with optimizer state")
    elif args.init_checkpoint:
        model,_=restore(args.init_checkpoint,device)
    else:
        model=LipReader(args.width,args.hidden).to(device)
    augmentation=getattr(args,"augmentation","basic")
    weight_decay=getattr(args,"weight_decay",.01)
    lr_patience=getattr(args,"lr_patience",0)
    train_loader=loader(args.manifest,"train",args.batch,args.workers,weak=args.weak_weight>0,enhanced=augmentation=="enhanced")
    val_loader=loader(args.manifest,"val",args.batch,args.workers)
    train_speakers={str(r["speaker"]) for r in train_loader.dataset.rows}
    val_speakers={str(r["speaker"]) for r in val_loader.dataset.rows}
    scope=train_loader.dataset.evaluation_scope
    if scope=="speaker-disjoint" and train_speakers & val_speakers: raise ValueError("Train/validation speaker overlap")
    print(f"Evaluation scope: {scope}",flush=True)
    if weight_decay<0 or lr_patience<0:
        raise ValueError("Weight decay and LR patience must be nonnegative")
    settings={"augmentation":augmentation,"weight_decay":weight_decay,
              "lr_patience":lr_patience,"lr":args.lr,"seed":args.seed,
              "weak_weight":args.weak_weight}
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=weight_decay)
    scheduler=(torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.5,
                patience=lr_patience,min_lr=args.lr*.05) if lr_patience else None)
    amp=getattr(args,"amp",False)
    if amp and device.type!="cuda":raise ValueError("--amp requires CUDA")
    scaler=torch.amp.GradScaler("cuda") if amp else None
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    manifest_sha=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    best=(float("inf"),float("inf")); history=[]; start_epoch=1; stale=0
    if args.resume:
        if Path(args.resume).resolve().parent!=out.resolve() or not (out/"best.pt").exists():
            raise ValueError("Resume in the original run directory with its best.pt")
        if resume.get("manifest_sha")!=manifest_sha:raise ValueError("Resume manifest changed")
        previous=resume.get("training_settings")
        if previous is not None and previous!=settings:
            raise ValueError("Resume training settings changed")
        if previous is None and (augmentation!="basic" or lr_patience or weight_decay!=.01):
            raise ValueError("Legacy checkpoint requires baseline training settings")
        opt.load_state_dict(resume["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(resume["scheduler"])
        if scaler is not None and resume.get("scaler"):scaler.load_state_dict(resume["scaler"])
        history=resume["history"]; start_epoch=resume["epoch"]+1
        best=tuple(resume["best_score"]);stale=resume.get("stale",0)
        if args.epochs<start_epoch:raise ValueError("--epochs is the total epoch target; increase it")
        if resume.get("evaluation_scope")!=scope:raise ValueError("Resume evaluation scope mismatch")
        if resume.get("data_kind")!=args.data_kind:raise ValueError("Resume data kind mismatch")
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}",flush=True)
    for epoch in range(start_epoch,args.epochs+1):
        start=time.monotonic()
        tr=run_epoch(model,train_loader,device,opt,weak_weight=args.weak_weight,scaler=scaler)
        val=run_epoch(model,val_loader,device)
        entry={"epoch":epoch,"train":tr,"val":val,"seconds":round(time.monotonic()-start,2)}
        entry["lr"]=opt.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step(val["wer"])
        history.append(entry); print(json.dumps(entry),flush=True)
        ck={"state":model.state_dict(),"config":model.config,"vocab":list(VOCAB),
            "epoch":epoch,"validation":val,"data_kind":args.data_kind,"evaluation_scope":scope,"manifest_sha":manifest_sha,"training_settings":settings}
        score=(val["wer"],val["loss"])
        if score<best:
            best=score;stale=0;torch.save(ck,out/"best.pt")
        else:stale+=1
        torch.save({**ck,"optimizer":opt.state_dict(),"history":history,"best_score":list(best),"stale":stale,"scaler":scaler.state_dict() if scaler else None,"scheduler":scheduler.state_dict() if scheduler else None},out/"last.pt")
        (out/"history.json").write_text(json.dumps(history,indent=2)+"\n")
        if args.patience and stale>=args.patience:
            print("Early stopping after",epoch,"epochs",flush=True);break
    return out/"best.pt"

def evaluate(args):
    torch.set_num_threads(args.threads)
    device=device_for(args.device); model,ck=restore(args.checkpoint,device)
    batches=loader(args.manifest,args.split,args.batch)
    from .language import CharLanguageModel
    lm=CharLanguageModel.load(args.lm) if args.lm else None
    if lm and not args.beam_size: raise ValueError("--lm requires --beam-size > 0")
    result=run_epoch(model,batches,device,beam_size=args.beam_size,lm=lm,lm_weight=args.lm_weight,length_bonus=args.length_bonus)
    print(json.dumps(result,indent=2))
    if args.report:
        path=Path(args.report);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2)+"\n")
    return result
