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
