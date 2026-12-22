# LipRead

A local visual speech recognition research project for silently mouthed dictation on macOS. The speech model is implemented in PyTorch and initialized from random weights, not a pretrained lip-reading model. OpenCV's existing face detector is used only for cropping.

## Architecture
25 fps grayscale lower-face crops (48×80) → appearance + signed frame-difference channels → spatial CNN → residual dilated temporal convolutions → bidirectional GRU → character CTC. It recognizes character sequences rather than choosing from a fixed command list. The design combines standard neural-network components; it is not a claim of a new research architecture.

## Setup
Python 3.10–3.13; a GPU is recommended for full training (CUDA); CPU works for development. On macOS use a Python environment with OpenCV GUI support.
```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q
```

## Train on GRID
The [official GRID archive](https://zenodo.org/records/3625687) contains acted, audible speech with transcripts. We use video only, not audio. Its grammar is restricted, so GRID performance is not evidence of open-vocabulary silent dictation.
```sh
lipread download-grid --speakers 1 3 30
lipread prepare-grid --speakers 1 3 30 --limit 100
lipread train --manifest data/grid-prepared/manifest.jsonl --data-kind real --epochs 20
lipread evaluate --manifest data/grid-prepared/manifest.jsonl --checkpoint runs/grid/best.pt
```
Speaker 3 is validation and speaker 30 is test; all other selected speakers are training. Omit --limit and add more speakers (except 21, which has no video) for a meaningful experiment. Track WER, CER and exact match; model selection uses validation WER then validation loss.

## Silent speech and open vocabulary
Create a UTF-8 JSONL file with one record per clip: `{"video":"clips/a.mp4","text":"the quick brown fox","speaker":"speaker01","split":"train"}`. Use distinct speakers for train/val/test. `lipread prepare-custom clips.jsonl --out data/custom` converts clips. Train with that manifest and optionally `--init-checkpoint runs/grid/best.pt` for fine-tuning. LRS2 and LRW require access agreements; LRS3's original download is no longer served by its publisher. SSR7000 contains silent articulations from a single speaker and uses a noncommercial license; check the applicable terms before obtaining it. Its lip-video subset may be useful for adaptation but is not a multi-speaker benchmark. No dataset or weights from these sources are included.

## Webcam (prototype)
```sh
lipread webcam --checkpoint runs/grid/best.pt
```
Allow camera access if macOS prompts. SPACE begins/ends a clip, C copies the resulting text on macOS, Q closes. Paste with Cmd+V in the target app. The model is not streaming: inference happens when recording ends. It does not open a microphone, upload frames, or store camera video. Test results are not a promise of real-world silent dictation accuracy. Only use your own face or other consenting participants.

## Attribution
- GRID: Cooke, Barker, Cunningham, Shao (2006), *An audio-visual corpus for speech perception and automatic speech recognition*, JASA 120(5), 2421–2424; [dataset DOI](https://doi.org/10.5281/zenodo.3625687) (CC BY 4.0).
- CTC: Graves et al., *Connectionist Temporal Classification*, ICML 2006.
- OpenCV and PyTorch provide reusable infrastructure. No pretrained speech recognizer or other project's implementation is used.

## Measured progress

See [the reproducible real-data pilot](experiments/README.md), its logs and research-only checkpoint. The first small run is not accurate enough to use for dictation. Full multi-speaker training and adaptation to genuinely silent speech remain necessary. The optional `--weak-weight` flag adds approximate character-level supervision derived from actual GRID word intervals; the default is CTC-only.

For diverse random samples without downloading complete GRID video archives:
```sh
lipread sample-grid --speakers 1 2 4 3 30 --per-speaker 50 --workers 8
```
This requires HTTP Range support and checks the ZIP checksum of each sampled entry. The complete download command remains available.

## Restricted single-word baseline

On GRID, use `lipread train-words --manifest data/grid-sampled/manifest.jsonl` to train a word classifier from video-only crops whose boundaries come from dataset annotations. The resulting `encoder-init.pt` can initialize `lipread train --init-checkpoint runs/words/encoder-init.pt` for continuous CTC recognition. Word classification metrics are conditional on known word boundaries and coverage; they are not continuous dictation WER.

### Truly silent speech dataset

[SSR7000 Lightweight Proxies](https://doi.org/10.5281/zenodo.16934924) is a large (~2.49 GB compressed) archive with cropped lip video, tongue ultrasound and aligned text. The adapter uses only lip video and transcripts. The proxy record lists CC BY 4.0, but the original project specifies CC BY-NC 4.0; treat research use as noncommercial until this discrepancy is resolved. After obtaining and safely extracting the archive into a local data directory:
```sh
lipread prepare-ssr --root data/ssr-extracted --out data/ssr-prepared
lipread train --manifest data/ssr-prepared/manifest.jsonl --data-kind real --init-checkpoint runs/grid/best.pt --out runs/ssr
```
SSR contains one speaker. The adapter explicitly labels this as **within-speaker** evaluation, reserves official validation transcripts for final evaluation, and derives a disjoint validation subset from official training utterances. Results cannot establish generalization to unseen speakers. The adapter is implemented but has not yet been tested on the full archive.

For long training jobs, the newer trainer saves optimizer state in `last.pt`. Continue the same run with `lipread train --manifest ... --out runs/grid --data-kind real --resume runs/grid/last.pt --epochs 40` (epochs is the total target). Optional `--patience 8` stops after eight epochs without improvement. This is optimizer-state resume, not bit-identical replay.
