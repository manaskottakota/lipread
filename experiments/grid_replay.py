"""Build a private GRID replay manifest from the existing pilot, no new data."""
import json
from pathlib import Path
from collections import defaultdict


def build(source):
    speakers = defaultdict(list)
    for row in map(json.loads, source.read_text().splitlines()):
        speakers[row["speaker"]].append(row)
    for speaker, rows in sorted(speakers.items()):
        rows.sort(key=lambda r: r["path"])

        def video(row):
            stem = Path(row["path"]).stem.split("_", 1)[1]
            return f"grid/pilot/s{speaker}/{stem}.mpg"

        # Concatenate separate leading silence segments as a neutral pose proxy.
        neutral = []
        for row in rows[:6]:
            start, end, label = row["alignment"].splitlines()[0].split()
            if start == "0" and label == "sil" and int(end) >= 1000:
                neutral.append([video(row), int(end)//1000])
        if sum(n for _, n in neutral) < 20:
            raise ValueError("Insufficient neutral footage")
        for row in rows[6:]:
            yield dict(speaker=speaker, video=video(row), neutral=neutral,
                       frames=75, text=row["text"])


if __name__ == "__main__":
    for item in build(Path("data/pilot/manifest.jsonl")):
        print(json.dumps(item))
