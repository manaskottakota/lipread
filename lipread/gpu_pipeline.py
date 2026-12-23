"""Repeatable research training in Kaggle or Colab.

No paid resources, microphone data, or uploads. Outputs remain in the notebook
working directory. Large downloads use publisher checksums.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request

SSR_RECORD="https://zenodo.org/api/records/16934924"

def run(*args):
    print("+ lipread",*args,flush=True)
    subprocess.run([sys.executable,"-m","lipread.cli",*map(str,args)],check=True)

def digest(path,algo):
    h=hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def ssr_download(root):
    root.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(SSR_RECORD,timeout=60) as r: meta=json.load(r)
    entry=next(f for f in meta["files"] if f["key"]=="proxies_dataset_v1.tar.gz")
    archive=root/entry["key"];algo,checksum=entry["checksum"].split(":")
    if not archive.exists() or archive.stat().st_size!=entry["size"] or digest(archive,algo)!=checksum:
        temp=archive.with_suffix(".part")
        with urllib.request.urlopen(entry["links"]["self"],timeout=120) as src,temp.open("wb") as out:
            shutil.copyfileobj(src,out)
        if temp.stat().st_size!=entry["size"] or digest(temp,algo)!=checksum: raise RuntimeError("SSR checksum mismatch")
        temp.replace(archive)
    extracted=root/"extracted";extracted.mkdir(exist_ok=True)
    # Extract only lip video and split transcripts, not ultrasound data.
    with tarfile.open(archive,"r:gz") as tar:
        for member in tar:
            path=Path(member.name)
            if path.is_absolute() or ".." in path.parts: raise ValueError("Unsafe archive path")
            parts=path.parts
            is_lip="proxies" in parts and "lip" in parts and path.suffix==".mp4"
            is_text="splits" in parts and path.name=="text"
            if member.isfile() and (is_lip or is_text):
                target=extracted/path;target.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(member) as src,target.open("wb") as dst:shutil.copyfileobj(src,dst)
    # rglob with slash can vary; locate train/text then locate dataset root.
    roots=[p.parent.parent.parent for p in extracted.rglob("text") if p.parent.name=="train" and p.parent.parent.name=="splits"]
    valid=[p for p in roots if (p/"proxies/lip").is_dir() and (p/"splits/valid/text").is_file()]
    if len(valid)!=1:raise RuntimeError("Unexpected SSR archive layout; inspect extracted directory")
    return valid[0]

def prepare_speakers(args, root, archives, data, manifest):
    """Replace only unusable training speakers; never skip held-out speakers or runtime errors."""
    heldout = [3, 30]
    requested = list(dict.fromkeys(s for s in args.speakers if s not in heldout))
    if not requested or 21 in requested:
        raise ValueError("Select training speakers other than speaker 21")
    candidates = requested + [s for s in dict.fromkeys(args.fallback_speakers)
                              if s not in requested and s not in heldout and s != 21]
    done_path = root / "grid-done.json"
    done = json.loads(done_path.read_text()) if done_path.exists() else {}
    # Validate resumed manifests before trusting completion markers.
    seen = set()
    if manifest.exists():
        grouped = {}
        for line in manifest.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                grouped.setdefault(str(row["speaker"]), []).append(data / row["path"])
        seen = {key for key, paths in grouped.items() if all(p.is_file() for p in paths)}
    done = {key: value for key, value in done.items() if key in seen}
    selected, rejected = [], []
    def prepare(s):
        key = str(s)
        if done.get(key) == args.per_speaker:
            return
        run("download-grid", "--root", archives, "--speakers", s)
        run("prepare-grid", "--root", archives, "--out", data, "--speakers", s,
            "--limit", args.per_speaker, "--workers", args.prep_workers)
        done[key] = args.per_speaker
        temporary = done_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(done))
        temporary.replace(done_path)
        if args.purge_downloads:
            (archives / f"s{s}.zip").unlink(missing_ok=True)
    # Validate both fixed evaluation speakers before spending GPU quota on training data.
    for s in heldout:
        prepare(s)
    for s in candidates:
        if len(selected) == len(requested):
            break
        try:
            prepare(s)
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 42:
                raise
            rejected.append(s)
            print(f"Skipping unusable training speaker {s}; trying a replacement", flush=True)
            if args.purge_downloads:
                (archives / f"s{s}.zip").unlink(missing_ok=True)
            continue
        selected.append(s)
    if len(selected) != len(requested):
        raise RuntimeError(f"Only {len(selected)} usable training speakers; wanted {len(requested)}")
    # Never silently mix stale crops from different experimental speaker sets.
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    actual = {int(row["speaker"]) for row in rows}
    if actual != set(selected + heldout):
        raise RuntimeError(f"Unexpected manifest speakers: {sorted(actual)}")
    (root / "grid-speaker-selection.json").write_text(json.dumps({
        "train": selected, "val": [3], "test": [30], "rejected": rejected}, indent=2))
    print("Verified speaker selection:", selected, "held-out:", heldout, flush=True)

def run_pipeline(args):
    import torch
    if not torch.cuda.is_available():raise RuntimeError("No CUDA GPU attached. Choose a free GPU accelerator in the notebook settings.")
    print("GPU:",torch.cuda.get_device_name(0),flush=True)
    root=Path(args.root).resolve();root.mkdir(parents=True,exist_ok=True)
    data=root/"grid-prepared";manifest=data/"manifest.jsonl"
    archives=root/"grid-downloads";runs=root/"runs";runs.mkdir(exist_ok=True)
    prepare_speakers(args, root, archives, data, manifest)
    rows=[json.loads(x) for x in manifest.read_text().splitlines()]
    print("Prepared splits:",{s:sum(r["split"]==s for r in rows) for s in ["train","val","test"]},flush=True)
    if sum(r["split"]=="train" for r in rows)<args.min_train:raise RuntimeError("Not enough training clips; inspect data prep")
    lm=runs/"grid-lm.json";run("train-lm","--manifest",manifest,"--out",lm)
    words=runs/"grid-words";ctc=runs/"grid-ctc"
    if not (ctc/"last.pt").exists():
        resume=["--resume"] if (words/"word-last.pt").exists() else []
        run("train-words","--manifest",manifest,"--out",words,"--width",args.width,"--hidden",args.width,"--epochs",args.word_epochs,"--device","cuda","--batch",args.word_batch,"--workers",2,"--amp",*resume)
    def fit(manifest,out,epochs,init,weak):
        last=out/"last.pt"
        if last.exists():
            ck=torch.load(last,map_location="cpu",weights_only=True)
            if ck["epoch"]>=epochs:return
            init_flags=["--resume",last]
        else:init_flags=["--init-checkpoint",init]
        run("train","--manifest",manifest,"--out",out,"--data-kind","real","--device","cuda","--epochs",epochs,"--batch",args.batch,"--workers",2,"--weak-weight",weak,"--amp",*init_flags)
    fit(manifest,ctc,args.epochs,words/"encoder-init.pt",.4)
    def assess(manifest,checkpoint,lm,out):
        # Compare with and without language context on validation before selecting
        # the single held-out test evaluation. Results are stored independently.
        plain=out/"validation-greedy.json";context=out/"validation-lm.json"
        run("evaluate","--manifest",manifest,"--checkpoint",checkpoint,"--split","val","--beam-size",0,"--device","cuda","--report",plain)
        context_flags=["--beam-size",16,"--lm",lm,"--lm-weight",.15,"--length-bonus",.2]
        run("evaluate","--manifest",manifest,"--checkpoint",checkpoint,"--split","val","--device","cuda","--report",context,*context_flags)
        choose_lm=json.loads(context.read_text())["wer"]<json.loads(plain.read_text())["wer"]
        (out/"decoder-selection.json").write_text(json.dumps({"lm":choose_lm,"selected_on":"validation"},indent=2))
        if not (out/"test.json").exists():
            run("evaluate","--manifest",manifest,"--checkpoint",checkpoint,"--split","test","--device","cuda","--report",out/"test.json",*(context_flags if choose_lm else ["--beam-size",0]))
    assess(manifest,ctc/"best.pt",lm,ctc)
    if args.silent:
        ssr_root=ssr_download(root/"ssr")
        silent=root/"ssr-prepared";sm=silent/"manifest.jsonl"
        if not sm.exists():run("prepare-ssr","--root",ssr_root,"--out",silent)
        slm=runs/"ssr-lm.json";run("train-lm","--manifest",sm,"--out",slm)
        fit(sm,runs/"ssr-ctc",args.silent_epochs,ctc/"best.pt",0.)
        assess(sm,runs/"ssr-ctc"/"best.pt",slm,runs/"ssr-ctc")
    print("Run outputs:",runs,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="gpu-output")
    p.add_argument("--speakers",nargs="+",type=int,default=[1,2,4,7,8,9,16,17,24])
    p.add_argument("--fallback-speakers", nargs="+", type=int, default=[25,26,27,28,29,31,32,33,34])
    p.add_argument("--per-speaker",type=int,default=1000)
    p.add_argument("--min-train",type=int,default=500)
    p.add_argument("--prep-workers",type=int,default=4)
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--word-epochs",type=int,default=15)
    p.add_argument("--word-batch",type=int,default=64)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--silent",action="store_true",help="Train on SSR7000 for noncommercial research only")
    p.add_argument("--silent-epochs",type=int,default=15)
    p.add_argument("--purge-downloads",action="store_true",help="Remove reproducible source speaker ZIPs after crops are prepared")
    run_pipeline(p.parse_args())

if __name__=="__main__":main()
