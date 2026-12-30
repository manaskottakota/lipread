import argparse

def main():
    p=argparse.ArgumentParser(prog="lipread")
    sub=p.add_subparsers(dest="command",required=True)
    d=sub.add_parser("download-grid")
    d.add_argument("--root",default="data/grid")
    d.add_argument("--speakers",type=int,nargs="+",default=[1,3,30])
    r=sub.add_parser("sample-grid")
    r.add_argument("--root",default="data/grid"); r.add_argument("--out",default="data/grid-sampled")
    r.add_argument("--speakers",type=int,nargs="+",default=[1,2,4,3,30]); r.add_argument("--per-speaker",type=int,default=50)
    r.add_argument("--selection",help="Exact JSON selection list instead of random sampling")
    r.add_argument("--workers",type=int,default=8); r.add_argument("--seed",type=int,default=42)
    g=sub.add_parser("prepare-grid")
    g.add_argument("--root",default="data/grid")
    g.add_argument("--out",default="data/grid-prepared")
    g.add_argument("--speakers",type=int,nargs="+",default=[1,3,30])
    g.add_argument("--limit",type=int)
    g.add_argument("--workers",type=int,default=1)
    ss=sub.add_parser("prepare-ssr")
    ss.add_argument("--root",required=True); ss.add_argument("--out",default="data/ssr-prepared"); ss.add_argument("--limit",type=int)
    c=sub.add_parser("prepare-custom")
    c.add_argument("source"); c.add_argument("--out",required=True)
    t=sub.add_parser("train")
    t.add_argument("--manifest",required=True); t.add_argument("--out",default="runs/grid")
    t.add_argument("--epochs",type=int,default=20); t.add_argument("--batch",type=int,default=8)
    t.add_argument("--width",type=int,default=128); t.add_argument("--hidden",type=int,default=128)
    t.add_argument("--weak-weight",type=float,default=0.)
    t.add_argument("--augmentation",choices=["basic","enhanced"],default="basic")
    t.add_argument("--weight-decay",type=float,default=.01)
    t.add_argument("--lr-patience",type=int,default=0,help="Reduce LR on validation WER plateau (0 disables)")
    t.add_argument("--lr",type=float,default=.001); t.add_argument("--seed",type=int,default=42)
    t.add_argument("--workers",type=int,default=0); t.add_argument("--threads",type=int,default=4)
    t.add_argument("--device",default="auto"); t.add_argument("--init-checkpoint")
    t.add_argument("--amp",action="store_true",help="CUDA mixed precision")
    t.add_argument("--resume",help="Resume from a last.pt checkpoint containing optimizer state")
    t.add_argument("--patience",type=int,default=0,help="Stop after this many non-improving validation epochs (0 disables)")
    t.add_argument("--data-kind",choices=["real","synthetic"],required=True)
    e=sub.add_parser("evaluate")
    e.add_argument("--manifest",required=True); e.add_argument("--checkpoint",required=True)
    e.add_argument("--split",choices=["val","test"],default="test"); e.add_argument("--batch",type=int,default=8)
    e.add_argument("--report",help="Save evaluation metrics to JSON")
    e.add_argument("--beam-size",type=int,default=0)
    e.add_argument("--lm"); e.add_argument("--lm-weight",type=float,default=.15); e.add_argument("--length-bonus",type=float,default=0.)
    lm=sub.add_parser("train-lm"); lm.add_argument("--manifest",required=True); lm.add_argument("--out",required=True); lm.add_argument("--order",type=int,default=4)
    e.add_argument("--threads",type=int,default=4); e.add_argument("--device",default="auto")
    tw=sub.add_parser("train-words")
    tw.add_argument("--manifest",required=True); tw.add_argument("--out",default="runs/words")
    tw.add_argument("--epochs",type=int,default=15); tw.add_argument("--batch",type=int,default=32)
    tw.add_argument("--width",type=int,default=64); tw.add_argument("--hidden",type=int,default=64)
    tw.add_argument("--min-count",type=int,default=2); tw.add_argument("--lr",type=float,default=.001)
    tw.add_argument("--seed",type=int,default=42); tw.add_argument("--threads",type=int,default=4); tw.add_argument("--device",default="auto")
    tw.add_argument("--workers",type=int,default=0); tw.add_argument("--amp",action="store_true"); tw.add_argument("--resume",action="store_true")
    ew=sub.add_parser("evaluate-words")
    ew.add_argument("--manifest",required=True); ew.add_argument("--checkpoint",required=True)
    ew.add_argument("--split",choices=["val","test"],default="test"); ew.add_argument("--batch",type=int,default=32)
    ew.add_argument("--threads",type=int,default=4); ew.add_argument("--device",default="auto")
    i=sub.add_parser("infer")
    i.add_argument("video"); i.add_argument("--checkpoint",required=True); i.add_argument("--cropped",action="store_true")
    w=sub.add_parser("webcam")
    w.add_argument("--checkpoint",required=True); w.add_argument("--camera",type=int,default=0)
    w.add_argument("--max-seconds",type=float,default=8)
    for decoder in (i,w):
        decoder.add_argument("--lm"); decoder.add_argument("--lm-weight",type=float,default=.15); decoder.add_argument("--length-bonus",type=float,default=0.)
        decoder.add_argument("--tracker",choices=["haar","landmark"] + (["calibrated"] if decoder is w else []),default="haar",
                             help="landmark is experimental; existing checkpoints were trained with haar crops")
    args=p.parse_args()
    if args.command=="download-grid":
        from .prepare import download_grid
        download_grid(args.root,args.speakers)
    elif args.command=="sample-grid":
        from .range_grid import prepare_sample
        print(prepare_sample(args.root,args.out,args.speakers,args.per_speaker,args.workers,args.seed,args.selection))
    elif args.command=="prepare-grid":
        from .prepare import grid_prepare, NoUsableGridSpeaker
        try:
            print(grid_prepare(args.root,args.out,args.speakers,args.limit,args.workers))
        except NoUsableGridSpeaker as exc:
            print(str(exc), flush=True)
            raise SystemExit(42) from exc
    elif args.command=="prepare-ssr":
        from .ssr import prepare_ssr
        prepare_ssr(args.root,args.out,args.limit)
    elif args.command=="prepare-custom":
        from .prepare import prepare_custom
        prepare_custom(args.source,args.out)
    elif args.command=="train":
        from .train import train
        print(train(args))
    elif args.command=="train-lm":
        from .language import train_manifest
        train_manifest(args.manifest,args.out,args.order)
    elif args.command=="evaluate":
        from .train import evaluate
        evaluate(args)
    elif args.command=="train-words":
        from .word_model import train_words
        train_words(args)
    elif args.command=="evaluate-words":
        from .word_model import evaluate_words
        evaluate_words(args)
    elif args.command=="infer":
        from .inference import infer_file
        infer_file(args.video,args.checkpoint,args.cropped,args.lm,args.lm_weight,args.length_bonus,args.tracker)
    elif args.command=="webcam":
        from .inference import webcam
        webcam(args.checkpoint,args.camera,args.max_seconds,args.lm,args.lm_weight,args.length_bonus,args.tracker)

if __name__=="__main__": main()
