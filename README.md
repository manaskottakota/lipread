# LipRead

I started this project because I wanted to be able to dictate text on my Mac without actually making any noise. Think of sitting in a library, silently mouthing a sentence, and having it appear on your screen.

The idea is to use the MacBook's built-in camera to read lip movements and turn them into text, without relying on a microphone.

## How it works

The model is built in PyTorch and trained from scratch. I'm using OpenCV to locate and crop the mouth, but the actual speech recognition model doesn't use pretrained lip-reading weights.

- Capture and crop the mouth at 25 FPS.
- Use a CNN to extract visual features from each frame and the motion between frames.
- Use temporal convolutions and a bidirectional GRU to understand how those features change over time.
- Use CTC decoding to turn the sequence into text.

Rather than recognizing a fixed set of commands, the goal is to eventually handle full sentences.

## Where things stand

I've built the model, data processing and training pipeline, and an experimental webcam interface. Initial training runs use the GRID audiovisual speech dataset, and I've also experimented with using word-level recognition to initialize the sentence model.

The training pipeline works, but the recognition accuracy is still far from where it needs to be. The initial experiments were run on small subsets of the dataset on a CPU. The next step is larger-scale GPU training and fine-tuning on recordings of people actually mouthing words silently.

The [experiment logs and results](experiments/README.md) are available in the repo, including the unsuccessful runs. There's also a [plan for scaling up training](experiments/SCALE_TRAINING.md).

## Getting started

You'll need Python 3.10–3.13. A CUDA GPU is recommended for larger training runs, but you can run the smaller experiments on a CPU.

```bash
git clone https://github.com/manaskottakota/lipread.git
cd lipread
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest -q
```

### Train the model

The [GRID dataset](https://doi.org/10.5281/zenodo.3625687) contains videos of people speaking short sentences. Only the video and transcripts are used.

```bash
lipread download-grid --speakers 1 3 30
lipread prepare-grid --speakers 1 3 30 --limit 100
lipread train --manifest data/grid-prepared/manifest.jsonl --data-kind real --epochs 20
lipread evaluate --manifest data/grid-prepared/manifest.jsonl --checkpoint runs/grid/best.pt
```

Speaker 3 is reserved for validation and speaker 30 for testing. For a larger training run, add more speakers and remove the limit (speaker 21 has no video).

You can also sample clips without downloading the entire video archives:

```bash
lipread sample-grid --speakers 1 2 4 3 30 --per-speaker 50 --workers 4
```

The trainer supports word-level pretraining, optional weak character supervision from GRID's word timings, checkpoint resuming and early stopping. See the [training guide](experiments/SCALE_TRAINING.md) for a larger experiment.

### Try the webcam prototype

```bash
lipread webcam --checkpoint runs/grid/best.pt
```

Allow camera access if macOS asks. Press Space to start or stop recording, C to copy the prediction, and Q to quit.

The camera processing happens locally. No microphone is used, and webcam recordings aren't saved or uploaded. This is still a prototype, so the predictions shouldn't be relied on yet.

## Training on silent speech

One of the challenges is that mouthing a sentence silently isn't quite the same as speaking it out loud. GRID is a useful starting point, but it doesn't capture that difference well.

I've added support for [SSR7000](https://doi.org/10.5281/zenodo.16934924), which includes genuinely silent speech recordings. The adapter uses only the lip videos and transcripts, not ultrasound data.

After obtaining and extracting the dataset:

```bash
lipread prepare-ssr --root data/ssr-extracted --out data/ssr-prepared
lipread train --manifest data/ssr-prepared/manifest.jsonl --data-kind real --init-checkpoint runs/grid/best.pt --out runs/ssr
```

SSR7000 contains just one speaker, so its held-out utterance results won't demonstrate generalization to other people. The adapter hasn't been tested on the full archive yet. The original project's license is noncommercial; the proxy archive lists different terms, so treat it as noncommercial research data until that is resolved.

You can also train with your own consented recordings using `lipread prepare-custom`. Each JSONL record should include the video path, transcript, speaker ID and split, with distinct speakers across splits.

## What's next

- Train on a much larger set of speakers and sentences.
- Fine-tune on genuinely silent speech.
- Improve accuracy on unseen speakers.
- Reduce inference latency and make it practical to use across macOS apps.

## Credits

- [GRID](https://doi.org/10.5281/zenodo.3625687) — Cooke, Barker, Cunningham and Shao (2006), CC BY 4.0.
- [SSR7000](https://github.com/supernaiter/ssr7000) — silent speech corpus.
- Graves et al. (2006) — Connectionist Temporal Classification.
- PyTorch and OpenCV.

The recognition model and training pipeline are implemented in this repository using established machine learning techniques.
