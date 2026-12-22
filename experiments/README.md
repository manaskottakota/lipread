# GRID prefix pilot (Dec 22, 2026)

Purpose: test whether the full data-to-training-to-evaluation pipeline works. This is **not** a usable dictation model or a representative benchmark.

- 100 training clips, 30 validation clips, 30 test clips, from three archives; each split uses a different archive.
- Because full archive downloads exceeded the initial time budget, only CRC-verified complete video entries from their prefixes were used. This introduces severe alphabetical sampling bias: every transcript begins with “bin”; validation and test also all begin with “blue”.
- The archive labeled s14 contained 100/100 selected clip names matching the s15 alignment folder, none matching s14. The exact matching transcript was used, but the physical identity of that archive is unverified. Treat the split as archive-disjoint, not independently verified speaker-disjoint. The normal training default uses s1 instead.
- These are videos of audible speech; no silent-speech or Mac webcam accuracy has been measured.
- CPU PyTorch 2.6.0; 122,119 parameters, width=32, hidden=32, seed=42, batch=8, 12 epochs. No pretrained speech weights.

## Reproduce
After installing dependencies:
```sh
lipread download-grid --speakers 14 3 30
python experiments/prepare_pilot.py
lipread train --manifest data/pilot/manifest.jsonl --out runs/pilot --data-kind real --width 32 --hidden 32 --batch 8 --epochs 12 --threads 6
lipread evaluate --manifest data/pilot/manifest.jsonl --checkpoint runs/pilot/best.pt --split test --beam-size 12
```

The checkpoint is a research artifact, not release-quality software.
Initial CTC-only held-out WER: 100%; CER: 95.76%; exact sentences: 0/30. Training loss fell from 6.81 to 2.55. This confirms that optimization runs, but not that usable recognition has been achieved.

Baseline checkpoint SHA-256: `77033bee6617ed4e7d7f7e59ace804e4a2e01d80b3bdcd498ae68e168a5c6ef7`.

See the raw epoch logs and evaluation JSON in `results/`.

## Weak timing supervision follow-up
Starting with the CTC-only checkpoint, ran another 12 epochs with auxiliary cross-entropy on approximate character targets derived from GRID word boundaries, using `--weak-weight 2 --init-checkpoint runs/pilot/best.pt`. The checkpoint chosen on validation greedy WER and loss scored 99.44% WER, 86.16% CER, 0/30 exact sentences on the held-out beam-decoded evaluation. This is an improvement in CER but still not usable. The final epoch validation CER was 84.19% with greedy decoding. No test result was used for checkpoint selection. Both histories and both checkpoints are preserved.

## Random five-archive experiment

The random-access downloader retrieved 168 usable clips: 105 training (speakers 1, 2, 4), 33 validation (speaker 3), 30 test (speaker 30). Seven requested clips failed due to HTTP 429. All matched their official speaker alignment folder and passed ZIP CRC checks. The exact successful selection is saved in `grid-random-selection.json`.

```sh
lipread sample-grid --selection experiments/grid-random-selection.json --workers 4
lipread train-words --manifest data/grid-sampled/manifest.jsonl --out runs/random-words --width 32 --hidden 32 --epochs 18 --threads 5 --batch 32
lipread evaluate-words --manifest data/grid-sampled/manifest.jsonl --checkpoint runs/random-words/word-best.pt
```

The word classifier learned 49 classes from 606 annotated training word crops. It attained 14.58% validation top-1 and 41.15% validation top-5; the held-out test scored 8.99% top-1, 34.27% top-5 on 178 covered words (98.89% coverage; all-word accuracy 8.89%). Training accuracy reached 50.33%, indicating strong overfitting. The word boundaries are provided by corpus annotations, so these results do not measure live word segmentation or dictation.

## Random-corpus sentence fine-tuning

```sh
lipread train --manifest data/grid-sampled/manifest.jsonl --out runs/random-ctc --data-kind real --init-checkpoint runs/random-words/encoder-init.pt --width 32 --hidden 32 --epochs 12 --batch 8 --weak-weight 1 --threads 5
lipread evaluate --manifest data/grid-sampled/manifest.jsonl --checkpoint runs/random-ctc/best.pt --split test --beam-size 12
```

The run trained for 12 epochs on 105 randomly sampled sentences. Held-out WER and CER were both 100% with beam decoding; exact sentences 0/30. Transfer from the word classifier was not sufficient at this scale. This result does not establish whether the architecture succeeds on a properly sized training set. The checkpoint, logs, and exact selection are preserved to make the failure reproducible. The separate prefix pilot's WER is not directly comparable because it uses different data.

## Next training gate

No CUDA device was available for these CPU experiments. Further training on the same tiny subsets is not a substitute for scaling the labeled data. Use a larger multi-speaker GRID corpus first, then open-vocabulary research data with the required access permissions, then the SSR7000 lip-only adapter. Measure both WER and CER on independently held-out speakers or declared within-speaker splits. Only after a substantial improvement should the webcam app be treated as a dictation tool. The real-time Mac webcam path has not been tested in this Linux environment; file-based inference was exercised successfully, but its transcript was incorrect.
