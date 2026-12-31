# GRID v3 paired tracker replay

Private Kaggle CPU evaluation. Original [v3 training run](https://www.kaggle.com/code/manaskottakota/lipread-gpu-training?scriptVersionId=386685374)
at e950eb1a11dab26803c0904604747491cbbf6424. Replay code aeb9dc3a7e7c92ef76183b0a52f963bbb7cf617b.
Beam 16, language weight 0.15, length bonus 0.2. Torch 2.6.0 CPU, MediaPipe 0.10.21,
Python 3.12.3. No retraining. SHA256 fingerprints:

- grid-ctc/best.pt (3,040,197 bytes) `d7856aa00ea67cebd90b72f699c377e908cc9572e219029d02183489e7ff0fd3`
- grid-lm.json `d81fe8b4fbdc0f14134a1be6a513d362e8f143578d9923185da894642314ab5f`
- validation manifest `d0bed510691eda65110b340ec4046a8ad3d4d443812b975050dce40cb77fcef0`

Use lipread.prepare.download_grid on the same GRID release, then
experiments.rebuild_replay.prepare(root, speaker, 10) and
python -m lipread.replay MANIFEST --checkpoint CHECKPOINT --lm LANGUAGE_MODEL.
First six sorted clips supply separate leading silence for enrollment.
The next ten are scored three times with simulated pixel gains. Each cell
has 60 reference words. Failed captures count as empty predictions.
These are voiced recordings evaluated visually, not live or silent dictation.
Do not compare this narrow prefix directly with the 1,000-clip baseline or the width-32 pilot.

## Validation speaker 3

| Gain | Haar WER / CER / exact (%) | Calibrated WER / CER / exact (%) |
|---|---|---|
| 1.0 | 45.00 / 28.69 / 0 | 93.33 / 62.87 / 0 |
| 0.45 | 30.00 / 16.88 / 10 | 95.00 / 58.65 / 0 |
| 1.5 | 43.33 / 27.85 / 0 | 90.00 / 54.85 / 0 |

Both completed 30/30. Calibration increased WER at every exposure.
The checkpoint learned from Haar crops. A change in framing is a plausible
cause, but this experiment does not isolate scale, centering or rotation.
Keep the original Haar default.

## Frozen exposure experiment

Validation only. Reuse the same tracked sequences for both decodes. The earlier
target of 146 (f355d23) improved pixel consistency but worsened mean Haar WER.
The lower target is round(146 × 0.45) because simulated dim input gave the
lowest raw validation WER. All four variants completed all 30 replays.
Each entry is WER / CER / exact in percent.

| Gain | Haar 146 | Calibrated 146 | Haar 66 | Calibrated 66 |
|---|---|---|---|---|
| 1 | 45 / 28.27 / 0 | 93.33 / 62.87 / 0 | 23.33 / 14.77 / 10 | 81.67 / 55.27 / 0 |
| 0.45 | 38.33 / 26.16 / 0 | 93.33 / 64.14 / 0 | 31.67 / 16.03 / 10 | 81.67 / 56.54 / 0 |
| 1.5 | 46.67 / 29.96 / 0 | 95 / 60.34 / 0 | 45 / 30.80 / 0 | 88.33 / 58.65 / 0 |

Freeze 7f450fec193d900ce4f98f7d8ece51c20667bfcf with
`--gain --gain-target 66` for speakers 14 and 30. Primary comparison
is unmodified Haar versus Haar with target 66 using equal weight per lighting
condition (validation WER 39.44% to 33.33%). Report both calibrated controls.
Speaker 30 is a reused v3 test speaker. Speaker 14 was outside v3 training
and was used in the earlier pilot, including estimating the brightness target.
No tuning on these follow-up results.

## Frozen results on the reused test speaker

Speaker 30 manifest SHA256 `a4f14ce74411568b2439333d6b38a958e9f1bcf9f13c9b0b2a752086edb511d2`.
Checkpoint and LM hashes matched validation. Zero failed captures for
each tracker across 30 paired attempts. WER / CER / exact in percent.

| Input | Haar | Calibrated | Haar 66 | Calibrated 66 |
|---|---|---|---|---|
| Original | 33.33 / 18.99 / 10 | 43.33 / 24.05 / 0 | 40 / 24.89 / 0 | 75 / 48.95 / 0 |
| Dim | 66.67 / 45.57 / 0 | 96.67 / 81.43 / 0 | 55 / 36.29 / 0 | 76.67 / 48.95 / 0 |
| Bright | 36.67 / 18.57 / 10 | 48.33 / 28.27 / 0 | 51.67 / 29.11 / 0 | 51.67 / 29.96 / 0 |
| Mean | 45.56 / 27.71 / 6.67 | 62.78 / 44.59 / 0 | 48.89 / 30.10 / 0 | 67.78 / 42.62 / 0 |

The selected target increased errors from 82 to 88 per 180 repeated word
positions. It helped dim input alone. Calibration alone increased errors to
113. Retain unmodified Haar. No new test-set tuning or deployment.

Speaker 14 was excluded before inference. In the verified archives, 0 of
1,000 distinct video stems matched the 1,000 speaker-specific label stems.
No cross-speaker substitution or inferred transcripts were used. The earlier
pilot speaker 14 alignment provenance requires review. This leaves 20 unique
voiced clips across two speakers including validation. This small repeated
test cannot estimate unfamiliar webcam or silent speech performance.
