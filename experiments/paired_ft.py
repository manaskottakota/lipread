"""One fixed epoch on paired crops. Private CPU experiment, no default changes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
from .paired_crops import TRAIN, EVAL, SEED, verify, process


def fit(root, base, files, mode, tag):
    import torch
    import numpy as np
    from lipread.train import restore
    from lipread.text import encode
    from lipread.vision import as_float
    torch.manual_seed(SEED)
    model, ck = restore(base/"runs/grid-ctc/best.pt",torch.device("cpu"))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=.01)
    losses = []
    for i in range(0,len(files),8):
        clips, targets = [], []
        for path in files[i:i+8]:
            with np.load(path,allow_pickle=False) as data:
                clips.append(data[mode])
                targets.append(torch.tensor(encode(str(data["text"])),dtype=torch.long))
        x = torch.from_numpy(as_float(np.stack(clips)))[:,:,None]
        lengths = torch.full((len(clips),),75,dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        logits = model(x,lengths)
        loss = torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0,1),
                    torch.cat(targets),lengths,torch.tensor([len(y) for y in targets]))
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite CTC loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
    target = root/f"{tag}-{mode}.pt"
    torch.save(dict(state=model.state_dict(),config=ck["config"],vocab=ck["vocab"],
                    data_kind="real",tracker=mode,seed=SEED,steps=len(losses),
                    source_sha256=hashlib.sha256((base/"runs/grid-ctc/best.pt").read_bytes()).hexdigest(),
                    pairs_sha256=hashlib.sha256("\n".join(str(p.relative_to(root)) for p in files).encode()).hexdigest()),target)
    print("FIT",mode,len(files),len(losses),round(sum(losses)/len(losses),5),
          hashlib.sha256(target.read_bytes()).hexdigest(),flush=True)
    return restore(target,torch.device("cpu"))[0]


def score(root, base, models, speakers):
    import numpy as np
    import torch
    from lipread.language import CharLanguageModel
    from lipread.decoder import beam_decode
    from lipread.vision import as_float
    from lipread.text import metrics
    from lipread.exposure import stabilize_exposure
    lm = CharLanguageModel.load(base/"runs/grid-lm.json")

    @torch.inference_mode()
    def decode(model, x):
        if not x.size:
            return ""
        logits = model(torch.from_numpy(as_float(x))[None,:,None],torch.tensor([len(x)]))
        return beam_decode(logits.log_softmax(-1)[0].numpy(),beam_size=16,lm=lm,
                           lm_weight=.15,length_bonus=.2)

    out = {}
    for s in speakers:
        out[s] = {}
        for light in ("normal","dim","bright"):
            refs, predictions, failures = [], [[] for _ in range(5)], Counter()
            for path in sorted((root/f"paired-{s}").glob(f"probe-*-{light}.npz")):
                with np.load(path,allow_pickle=False) as data:
                    refs.append(str(data["text"]))
                    h,c = data["haar"],data["calibrated"]
                    failures["haar"] += int(not h.size)
                    failures["calibrated"] += int(not c.size)
                    corrected = stabilize_exposure(h,target=66) if h.size else h
                    for dest,model,x in zip(predictions,(models[0],models[0],models[0],models[1],models[2]),
                                            (h,corrected,c,h,c)):
                        dest.append(decode(model,x))
            if len(refs)!=10:
                raise ValueError("Missing probe clips")
            scores = [metrics(refs,hyps) for hyps in predictions]
            out[s][light] = dict(failures=dict(failures), scores=scores)
            print("WER",s,light,[round(100*m["wer"],2) for m in scores],
                  "failed",list(failures.values()),flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("base",type=Path)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    root,base = args.root,args.base
    manifest = verify(base)
    counts = Counter(r["split"] for r in map(json.loads,manifest.read_text().splitlines()))
    if counts != {"train":8869,"val":989,"test":1000}:
        raise ValueError(f"Wrong split counts {counts}")
    print("SPLITS",dict(counts),flush=True)
    speakers = (1,) if args.smoke else TRAIN+EVAL
    tag = "smoke" if args.smoke else "full"
    os.environ["OMP_NUM_THREADS"]="1"
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    with ProcessPoolExecutor(max_workers=2) as pool:
        for summary in pool.map(process,[(root,base,s,8 if args.smoke else None) for s in speakers]):
            print("PAIR_COUNT",*summary,flush=True)
    import torch
    from lipread.train import restore
    torch.set_num_threads(3)
    files = sorted(f for s in speakers if s in TRAIN for f in (root/f"paired-{s}").glob("train-*.npz"))
    if not files:
        raise ValueError("No matched training clips")
    random.Random(SEED).shuffle(files)
    original = restore(base/"runs/grid-ctc/best.pt",torch.device("cpu"))[0]
    models = [original]+[fit(root,base,files,mode,tag) for mode in ("haar","calibrated")]
    report = score(root,base,models,speakers)
    (root/f"{tag}-metrics.json").write_text(json.dumps(report))
    print("DONE",tag,flush=True)


if __name__ == "__main__":
    main()
