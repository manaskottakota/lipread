"""Audit finished GPU experiment artifacts without importing PyTorch.

Checks manifest split integrity, validation-only decoder selection, report sample
counts, and checkpoint existence. It does not re-run inference or certify that
the checkpoint produced the reported scores.
"""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

SPLITS = {"train", "val", "test"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_manifest(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    scopes = {row.get("evaluation_scope", "speaker-disjoint") for row in rows}
    if len(scopes) != 1 or not scopes <= {"speaker-disjoint", "within-speaker"}:
        raise ValueError("Unknown or mixed evaluation scope")
    scope = scopes.pop()
    counts, groups = Counter(), {}
    paths = set()
    for row in rows:
        split = row["split"]
        if split not in SPLITS:
            raise ValueError(f"Invalid split: {split}")
        group = row.get("split_group") if scope == "within-speaker" else row["speaker"]
        if group is None or str(group) == "":
            raise ValueError("Missing evaluation group")
        group = str(group)
        if group in groups and groups[group] != split:
            raise ValueError(f"Evaluation group leakage: {group}")
        groups[group] = split
        path = row["path"]
        if path in paths:
            raise ValueError(f"Duplicate clip: {path}")
        paths.add(path)
        counts[split] += 1
    if set(counts) != SPLITS:
        raise ValueError("Empty required split")
    return {"scope": scope, "clips": dict(counts),
            "groups": dict(Counter(groups.values()))}


def read_report(path, samples):
    report = json.loads(Path(path).read_text())
    if type(report.get("samples")) is not int or report["samples"] != samples:
        raise ValueError(f"Unexpected sample count in {path}")
    for key in ("wer", "cer", "exact", "loss"):
        value = report.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key} in {path}")
        if key == "exact" and value > 1:
            raise ValueError(f"Invalid exact-match rate in {path}")
    return {key: report[key] for key in ("wer", "cer", "exact", "loss", "samples")}


def audit_experiment(manifest, run_dir):
    manifest, run_dir = Path(manifest), Path(run_dir)
    splits = audit_manifest(manifest)
    greedy = read_report(run_dir / "validation-greedy.json", splits["clips"]["val"])
    context = read_report(run_dir / "validation-lm.json", splits["clips"]["val"])
    selection = json.loads((run_dir / "decoder-selection.json").read_text())
    expected = context["wer"] < greedy["wer"]
    if selection.get("selected_on") != "validation" or selection.get("lm") is not expected:
        raise ValueError("Decoder selection does not match validation WER")
    test = read_report(run_dir / "test.json", splits["clips"]["test"])
    checkpoint = run_dir / "best.pt"
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise ValueError("Missing or empty best checkpoint")
    return {"dataset": splits, "manifest_sha256": sha256(manifest),
            "checkpoint_sha256": sha256(checkpoint), "checkpoint_bytes": checkpoint.stat().st_size,
            "validation": {"greedy": greedy, "lm": context},
            "selected_decoder": "lm" if expected else "greedy", "test": test,
            "audit_scope": "artifact consistency only; inference not rerun"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit_experiment(args.manifest, args.run_dir), indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
