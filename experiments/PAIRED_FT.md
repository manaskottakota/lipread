# GRID v3 matched crop fine-tune

Frozen at 5ed137f3d5afb3f62f654fca62cd42682b779480. Research experiment only.
The original checkpoint and its language model are identified by SHA256 in
experiments/paired_crops.py. Use private temporary storage with the 11
GRID archives and alignments from lipread.prepare.download_grid. BASE is
the private lipread-training mount from Kaggle version 386685374.

```sh
python -m experiments.paired_ft ROOT BASE --smoke
python -m experiments.paired_ft ROOT BASE
```

Use a fresh ROOT for each new protocol. Smoke pairs are reused once in the
full pool. Each fit reloads the original model. Private cached crops, weights
and logs stay outside git. Python 3.12, CPU Torch 2.6.0, NumPy 1.26.4,
MediaPipe 0.10.21, OpenCV contrib 4.11.0.86, MPLBACKEND=Agg.

## Comparisons

Each WER row is in this order:

1. Original weights with Haar.
2. Original weights with Haar and clip brightness target 66, no warp.
3. Original weights with calibrated crops.
4. One epoch of Haar fine-tuning with Haar inference.
5. One epoch of calibrated fine-tuning with calibrated inference.

Both fits use the same matched examples in the same order. AdamW with LR
0.00003, weight decay 0.01, batch 8, gradient norm limit 5, CTC only,
seed 1701. Fixed endpoint without checkpoint selection. Beam 16, LM 0.15,
length bonus 0.2 throughout. Original model and defaults remain unchanged.

The first six sorted videos supply leading silence as neutral references.
The next ten are probes at 1.0, 0.45 and 1.5 pixel gain. All others must
match the original training manifest to be eligible. Use the original
stored Haar array as control. Reset the landmark tracker across training
utterances, retaining the speaker's reference geometry. Drop a training
pair if either crop is unusable. Count probe rejection as an empty prediction.
Report failures and WER for each speaker. Weight each condition equally.

Speakers 1,2,4,7,8,9,16,17,24 were seen by the base model. Their probes
are excluded from the new fits but may have been used by the base model.
Speaker 3 is reused validation. Speaker 30 is the only original held-out
test speaker and was previously evaluated. No fresh independent test set.
45.56% is the historical Haar WER on speaker 30 across simulated exposures.
Do not infer webcam or silent dictation accuracy from voiced GRID.
