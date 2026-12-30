# LipRead

I started this project because I wanted to be able to dictate text on my Mac without actually making any noise. Think of sitting in a library, silently mouthing a sentence, and having it appear on your screen.

The idea is to use the MacBook's built-in camera to read lip movements and turn them into text, without relying on a microphone.

## How it works

The recognition model is built in PyTorch and trained from scratch; it does not use pretrained lip-reading weights.

- Capture and crop the lower face at 25 FPS.
- Use a CNN to extract visual features from each frame and the motion between frames.
- Use temporal convolutions and a bidirectional GRU to model the sequence.
- Use CTC decoding to turn the sequence into text.

## Where things stand

The current benchmark is based on the constrained six-slot GRID sentence grammar, not unrestricted dictation. The model has an experimental webcam interface, but real-world webcam accuracy has not been established. See the [experiment logs](experiments/README.md) and [GPU baseline](experiments/results/gpu-baseline-v1.md).

The existing model was trained using the original OpenCV Haar lower-face crop. An optional MediaPipe landmark-based mouth crop has now been added for controlled webcam experiments. It is not enabled by default: changing the crop changes the model's input distribution, so it must be evaluated with matched preprocessing and training before claiming an accuracy gain. See [mouth tracking research and evaluation protocol](experiments/MOUTH_TRACKING.md).

## Getting started

Python 3.10–3.13 is required. A CUDA GPU is recommended for larger training runs.

```bash
git clone https://github.com/manaskottakota/lipread.git
cd lipread
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest -q
```

### Train the model

GRID contains short audiovisual sentences; this project uses only video and transcripts.

```bash
lipread download-grid --speakers 1 3 30
lipread prepare-grid --speakers 1 3 30 --limit 100
lipread train --manifest data/grid-prepared/manifest.jsonl --data-kind real --epochs 20
lipread evaluate --manifest data/grid-prepared/manifest.jsonl --checkpoint runs/grid/best.pt
```

### Try the webcam prototype

Default: preserve the original Haar crop used during training.

```bash
lipread webcam --checkpoint runs/grid/best.pt --tracker haar
```

Experimental landmark crop (requires optional MediaPipe dependency):

```bash
pip install -e '.[tracking]'
lipread webcam --checkpoint runs/grid/best.pt --tracker landmark
```

The landmark crop is for crop/face-tracking experiments only until a checkpoint is trained and evaluated with that preprocessing. Do not compare its current predictions directly to the Haar-trained model as if it were a controlled model improvement.

### Calibrate for your face (local experiment)

Use Python 3.11 with the tracking extra above and your private checkpoint.

```sh
lipread webcam --checkpoint runs/grid/best.pt --tracker calibrated
```

Face the camera alone, hold still and gently close your lips for 20 consecutive
frames. Wait for Ready, press Space to start and again to stop. Press R when
switching users or to reset. The preview follows head movement using the eye
corners while keeping the resting mouth scale fixed relative to the eyes.
Tracking loss cancels the clip. This is geometry calibration only. It cannot
identify a user or learn how they pronounce words. The thresholds are experimental.

Compare against Haar with the same checkpoint and prompts in alternating order.
Report failed captures as well as word error and sentence exact match, separately
for silent and voiced articulation. The existing Haar checkpoint has no validated
accuracy with these crops.

Camera processing is local. No microphone is used, and webcam recordings are not saved or uploaded. Predictions remain experimental.

## Training on silent speech

Mouthing a sentence silently differs from speaking it aloud. GRID is a useful starting point, but does not capture that difference well. The SSR7000 adapter uses only lip videos and transcripts, not ultrasound data. SSR7000 is a single-speaker research dataset; its held-out utterance results cannot demonstrate generalization to other people. Respect its original noncommercial license and do not redistribute restricted data or derived weights.

## Credits

- GRID — Cooke, Barker, Cunningham and Shao (2006), CC BY 4.0.
- SSR7000 — silent speech corpus, subject to its original terms.
- Graves et al. (2006) — Connectionist Temporal Classification.
- PyTorch, OpenCV, and optional MediaPipe for face landmarks.

The recognition model and training pipeline are implemented in this repository using established machine-learning techniques. External research is cited in the experiment documentation; third-party lip-reading weights and implementations are not included.
