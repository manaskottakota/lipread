"""Reproducible fixed 500-word conversational curriculum and coverage audit."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

CORE_SIZE = 500
SOURCE_SHA256 = "ea3120b1c3f8b795a3c8652b025a9987357df8b0c5e073282b6d4d72e1e62860"
# Preserve contractions and conventional hyphenated forms as distinct word forms.
WORD = re.compile(r"[a-z]+(?:['-][a-z]+)*")
def tokens(text):
    return WORD.findall(text.lower().replace("’", "'"))

def rank_source(path, size=CORE_SIZE):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    eligible = []
    for row in rows:
        word = row["word"].strip().lower().replace("’", "'")
        if not WORD.fullmatch(word):
            continue
        if word in seen:
            raise ValueError("Duplicate normalized word in frequency source")
        seen.add(word)
        count = int(row["count"])
        rate = Decimal(row["per_million"])
        if count <= 0 or not rate.is_finite() or rate < 0:
            raise ValueError("Invalid frequency")
        eligible.append((word, count, rate))
    if len(eligible) < size:
        raise ValueError("Not enough eligible words")
    return sorted(eligible, key=lambda row: (-row[1], row[0]))[:size]

def write_core(source, out):
    source = Path(source)
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Frequency source changed; review provenance before replacing fixed list")
    rows = rank_source(source)
    with Path(out).open("w", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(("rank", "word", "count", "per_million"))
        for index, row in enumerate(rows, 1):
            w.writerow((index, *row))
    return sum(r[2] for r in rows) / Decimal(10000)

def load_core(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    words = [r["word"] for r in rows]
    if len(words) != CORE_SIZE or len(set(words)) != CORE_SIZE or any(
        not WORD.fullmatch(w) for w in words
    ) or [int(r["rank"]) for r in rows] != list(range(1, CORE_SIZE + 1)):
        raise ValueError("Invalid fixed 500-word curriculum")
    return words

def audit_manifest(manifest, words):
    """Count transcript coverage, not visual accuracy; keep speakers and text private."""
    core = set(words)
    counts = defaultdict(Counter)
    speakers = defaultdict(lambda: defaultdict(set))
    utterances = Counter()
    with Path(manifest).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            split = row["split"]
            if split not in {"train", "val", "test"}:
                raise ValueError("Unexpected split")
            seq = tokens(row["text"])
            counts[split].update(seq)
            utterances[split] += 1
            for word in set(seq) & core:
                speakers[split][word].add(str(row["speaker"]))
    output = {}
    for split, count in sorted(counts.items()):
        covered = sum(count[w] for w in core)
        total = sum(count.values())
        output[split] = {
            "utterances": utterances[split],
            "tokens": total,
            "core_tokens": covered,
            "token_coverage": covered / total if total else None,
            "core_words_observed": sum(count[w] > 0 for w in core),
            "core_words_with_20_or_more_occurrences": sum(count[w] >= 20 for w in core),
            "core_words_with_3_or_more_speakers": sum(len(speakers[split][w]) >= 3 for w in core),
            "per_core_word": {w: {"occurrences": count[w], "speakers": len(speakers[split][w])} for w in words},
        }
    return output

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--source", required=True)
    build.add_argument("--out", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--manifest", required=True)
    audit.add_argument("--core", required=True)
    audit.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "build":
        coverage = write_core(args.source, args.out)
        print(f"Fixed {CORE_SIZE} word forms; source token share {coverage:.4f}%")
    else:
        report = audit_manifest(args.manifest, load_core(args.core))
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for split, stats in report.items():
            print(split, {k: v for k, v in stats.items() if k != "per_core_word"})

if __name__ == "__main__":
    main()
