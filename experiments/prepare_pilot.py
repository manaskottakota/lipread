"""Recreate exact prefix pilot from complete official ZIP archives, no video redistribution."""
import argparse
import json
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from lipread.vision import preprocess
from lipread.text import normalize

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="data/grid")
    p.add_argument("--out",default="data/pilot")
    args=p.parse_args()
    root=Path(args.root); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    records=json.loads(Path(__file__).with_name("grid-pilot-selection.json").read_text())
    rows=[]
    with zipfile.ZipFile(root/"alignments.zip") as align:
        for s in sorted({r["archive"] for r in records}):
            with zipfile.ZipFile(root/f"s{s}.zip") as archive:
                index={Path(n).stem:n for n in archive.namelist() if n.endswith(".mpg") and not Path(n).name.startswith("._")}
                for r in (r for r in records if r["archive"]==s):
                    key=r["clip"]; a=r["alignment_speaker"]
                    raw=align.read(f"alignments/s{a}/{key}.align").decode()
                    text=normalize(" ".join(line.split()[-1] for line in raw.splitlines() if line.strip() and line.split()[-1] not in {"sil","sp"}))
                    with tempfile.TemporaryDirectory() as temp:
                        video=Path(temp)/"clip.mpg"
                        video.write_bytes(archive.read(index[key]))
                        crops=preprocess(video)
                    filename=f"s{s}_{key}.npy"
                    np.save(out/filename,crops,allow_pickle=False)
                    rows.append({"path":filename,"text":text,"speaker":s,"split":r["split"],"source":"GRID-prefix-pilot","alignment":raw})
    # Maintain same order as the original experiment.
    order={f"s{r['archive']}_{r['clip']}.npy":i for i,r in enumerate(records)}
    rows.sort(key=lambda r:order[r["path"]])
    (out/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
if __name__=="__main__":main()
