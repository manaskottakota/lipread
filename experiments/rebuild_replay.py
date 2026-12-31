"""Reconstruct a private GRID prefix replay from verified speaker ZIPs."""
import json
from pathlib import Path
from zipfile import ZipFile
from experiments.grid_replay import build


def prepare(root, speaker, count=10):
    if speaker not in (3, 14, 30) or count < 1:
        raise ValueError("Expected a pilot speaker and a positive clip count")
    directory = root / f"grid/pilot/s{speaker}"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    with ZipFile(root / "alignments.zip") as labels, ZipFile(root / f"s{speaker}.zip") as archive:
        videos = sorted((Path(n).stem, n) for n in archive.namelist()
                        if n.endswith(".mpg") and Path(n).stem.isalnum())
        available = {Path(n).stem for n in labels.namelist()
                     if n.startswith(f"alignments/s{speaker}/") and n.endswith(".align")}
        matched = {key for key, _ in videos} & available
        if any(key not in matched for key, _ in videos[:6+count]):
            raise ValueError(f"Unmatched prefix for speaker {speaker}: "
                             f"{len(matched)}/{len(videos)} exact matches in archive")
        for key, name in videos[:6+count]:
            raw = labels.read(f"alignments/s{speaker}/{key}.align").decode()
            words = [line.split()[-1] for line in raw.splitlines() if line.strip()]
            words = [w for w in words if w not in {"sil", "sp"}]
            if len(words) != 6:
                raise ValueError("Unexpected GRID label length")
            (directory / f"{key}.mpg").write_bytes(archive.read(name))
            rows.append(dict(path=f"s{speaker}_{key}.npy", speaker=speaker,
                             text=" ".join(words), alignment=raw))
    if len(rows) != count+6 or len(set(r["path"] for r in rows)) != len(rows):
        raise ValueError("Incomplete or duplicate recordings")
    source = root / f"source-{speaker}.jsonl"
    source.write_text("".join(json.dumps(row)+"\n" for row in rows))
    manifest = root / f"pair-{speaker}.jsonl"
    manifest.write_text("".join(json.dumps(item)+"\n" for item in build(source)))
    return manifest
