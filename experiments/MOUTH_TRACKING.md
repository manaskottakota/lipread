# Mouth tracking and webcam evaluation plan

## What we learned from public implementations

This project was reviewed for design ideas, not copied source code or checkpoints:

- Auto-AVSR (Ma et al.) uses a dedicated face-landmark stage to locate a mouth ROI before visual feature extraction. Its public preparation entrypoint supports MediaPipe or RetinaFace detectors and separates crop extraction from sequence modeling: https://github.com/mpc001/auto_avsr
- LipNet established end-to-end spatiotemporal convolution followed by bidirectional recurrent sequence modeling and CTC. Hush already has its own temporal CNN/GRU/CTC implementation; replacing it with a copied implementation would add little value: https://arxiv.org/abs/1611.01599
- AV-HuBERT uses masked multimodal cluster prediction to learn visual speech representations from paired audio/video. It is a much larger self-supervised recipe and is not a drop-in improvement for our small GRID-only training budget. We use the paper as conceptual background only, not its code or weights: https://arxiv.org/abs/2201.02184

## Implemented first step

lipread.vision.MouthCropper now has two explicit modes:

- haar is unchanged in geometry and remains the default because the existing GRID checkpoint was trained on this crop distribution.
- landmark uses MediaPipe Face Mesh landmarks around the mouth corners and upper/lower lip to form a scale-aware lower-face crop. MediaPipe is an optional dependency (pip install -e '.[tracking]') and is used only as a face tracker, never as a speech recognizer.

The landmark path is experimental. It changes the input distribution, so the existing checkpoint's predictions with this crop must not be treated as a fair accuracy comparison. A matched training/preprocessing experiment is needed before selecting it. No third-party lip-reading source code, speech-recognition checkpoint, or training weight is included.

## Run a local A/B webcam inspection

Install the optional tracker:

```sh
pip install -e '.[tracking]'
```

Run the unchanged training-matched crop:

```sh
lipread webcam --checkpoint /path/to/best.pt --tracker haar
```

Run the experimental landmark crop:

```sh
lipread webcam --checkpoint /path/to/best.pt --tracker landmark
```

These are crop-pipeline diagnostics, not yet a valid accuracy A/B: the GRID checkpoint was trained with the Haar crop. For fair WER/CER, preprocess the same labelled clips with each tracker, train/fine-tune matched models using the same train/validation speaker split and seed budget, select on validation only, and evaluate once on a held-out split. Existing test results have already been inspected, so a fresh speaker/session set is preferable for final confirmation.

## Webcam benchmark protocol (51 GRID slot words)

The 51 labels are the slot vocabulary in the six-word GRID grammar (command, colour, preposition, letter, digit, adverb), not a free-form 51-word language model. Keep evaluation at both levels:

1. **Slot word accuracy:** correct slots / total slots, plus a per-slot confusion matrix.
2. **Sentence exact match:** all six slots correct in one sentence.
3. **WER/CER:** retain standard sequence metrics for comparison to prior GRID runs.
4. **Tracking quality:** percentage of frames with a valid crop, number/duration of tracking gaps, and face reacquisition count.
5. **Latency:** capture FPS, crop time, model time, end-to-end p50/p95.

Use a fixed prompt list with balanced coverage of each slot value. Record at least two sessions on separate days, vary distance and lighting deliberately, and keep the prompt order randomized. Save clips and labels locally only with the participant's consent; do not commit raw video or face crops. Split by session before looking at results. Report the user's webcam result separately from GRID's unseen-speaker result.

## Current limitations

- This change only adds a selectable tracker. It does not retrain the speech model or prove improved WER.
- Existing checkpoints should continue using haar until matched retraining shows that landmark crops help.
- MediaPipe is a third-party face-landmark library; it is disclosed as an optional dependency and is not claimed as Hush's original model.
- The public Hush site remains in research-in-progress mode. No research checkpoint is published by this change.
