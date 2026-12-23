"""Validation-only regularization experiment on the verified v3 GRID artifacts.

Reads a private, immutable notebook output; never republishes training clips.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from .gpu_pipeline import digest, run

BASELINE_REVISION="e950eb1a11dab26803c0904604747491cbbf6424"
EXPECTED_COUNTS={"train":8869,"val":989,"test":1000}
EXPECTED_SPEAKERS={"train":{1,2,4,7,8,9,16,17,24},"val":{3},"test":{30}}

def verify_baseline(root):
    root=Path(root)
    revision=(root/"git-revision.txt").read_text().strip()
    if revision!=BASELINE_REVISION:
        raise ValueError("Unexpected baseline revision")
    manifest=root/"grid-prepared/manifest.jsonl"
    init=root/"runs/grid-words/encoder-init.pt"
    lm=root/"runs/grid-lm.json"
    rows=[json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if Counter(row["split"] for row in rows)!=EXPECTED_COUNTS:
        raise ValueError("Baseline split counts changed")
    speakers={s:{int(row["speaker"]) for row in rows if row["split"]==s} for s in EXPECTED_COUNTS}
    if speakers!=EXPECTED_SPEAKERS:
        raise ValueError("Baseline speaker membership changed")
    paths=[(manifest.parent/row["path"]).resolve() for row in rows]
    if len(set(paths))!=len(rows) or not all(p.is_relative_to(manifest.parent.resolve()) and p.is_file() for p in paths):
        raise ValueError("Missing, duplicate or unsafe baseline crop paths")
    if not init.is_file() or not lm.is_file():
        raise ValueError("Baseline word checkpoint or language model missing")
    return manifest,init,lm

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--epochs",type=int,default=30)
    args=parser.parse_args()
    manifest,init,lm=verify_baseline(args.baseline)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Free CUDA GPU required")
    args.out.mkdir(parents=True,exist_ok=False)
    metadata={"source_revision":BASELINE_REVISION,
              "experiment_revision":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              "manifest_sha256":digest(manifest,"sha256"),"initial_checkpoint_sha256":digest(init,"sha256"),
              "lm_sha256":digest(lm,"sha256"),"split_counts":EXPECTED_COUNTS,
              "seed":42,"epochs":args.epochs,"augmentation":"enhanced","weight_decay":.03,
              "lr_patience":3,"early_stop_patience":8,"test_evaluated":False}
    (args.out/"provenance.json").write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata),flush=True)
    run("train","--manifest",manifest,"--out",args.out,"--data-kind","real",
        "--init-checkpoint",init,"--epochs",args.epochs,"--batch",8,"--workers",2,
        "--seed",42,"--device","cuda","--amp","--weak-weight",.4,"--augmentation","enhanced",
        "--weight-decay",.03,"--lr-patience",3,"--patience",8)
    common=["evaluate","--manifest",manifest,"--checkpoint",args.out/"best.pt",
            "--device","cuda","--split","val"]
    run(*common,"--beam-size",0,"--report",args.out/"validation-greedy.json")
    run(*common,"--beam-size",16,"--lm",lm,"--lm-weight",.15,
        "--length-bonus",.2,"--report",args.out/"validation-lm.json")
    greedy=json.loads((args.out/"validation-greedy.json").read_text())
    context=json.loads((args.out/"validation-lm.json").read_text())
    (args.out/"decoder-selection.json").write_text(json.dumps(
        {"lm":context["wer"]<greedy["wer"],"selected_on":"validation"},indent=2))
    print("Validation-only experiment complete; held-out test intentionally untouched.",flush=True)

if __name__=="__main__":
    main()
