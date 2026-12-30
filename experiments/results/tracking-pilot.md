# Paired tracking pilot

Use the existing private GRID prefix pilot only. Six separate clips per speaker
supply concatenated leading silence as a substitute for neutral enrollment.
Silence does not guarantee relaxed lips. Each tracker gets the same warmup,
then the same complete 75-frame utterance at 25 fps. The exposure stress test
multiplies decoded pixel values by 0.45 and 1.5 with clipping. These are repeated
measurements of the same clips, not additional speakers or real room lighting.
No new training or live camera capture occurred.

## Reproduction

From the repository root with the private pilot files and tracking extra installed
(Python 3.12, OpenCV 4.11.0, MediaPipe 0.10.21, NumPy 1.26.4, Torch 2.6 CPU):

```sh
python experiments/grid_replay.py > data/replay.jsonl
python - <<'PY'
import collections, json
counts = collections.Counter()
with open("data/dev.jsonl","w") as dev, open("data/pair.jsonl","w") as pair:
    for line in open("data/replay.jsonl"):
        s = json.loads(line)["speaker"]
        counts[s] += 1
        if counts[s] <= 4 and s != 30:
            dev.write(line)
        if counts[s] <= 10:
            pair.write(line)
PY
python -m lipread.replay data/dev.jsonl
python -m lipread.exposure_probe data/dev.jsonl
python -m lipread.replay data/pair.jsonl --checkpoint runs/pilot/best.pt
```

The paired manifest SHA256 is `e60c1413dd77dac5dbd4690ef129b9fcf48587f8bde24538a7339aac6fec87a9`.
Local pilot checkpoint SHA256 is `77033bee6617ed4e7d7f7e59ace804e4a2e01d80b3bdcd498ae68e168a5c6ef7`.
This width-32 pilot uses beam 16 without a language model. Speaker 14 is the
pilot training speaker, 3 is validation and 30 is the previously used test
speaker. Report separately. The first ten remaining clips per speaker include
28 distinct words across 30 sentences, a biased subset of GRID. Failed captures
score as empty transcripts. Capture success cannot establish mouth localization.

For the separate private v3 comparison, supply the original
`--checkpoint runs/grid-ctc/best.pt --lm runs/grid-lm.json` together.
Its original training revision is e950eb1a11dab26803c0904604747491cbbf6424.
The Kaggle output viewer listed best.pt but download timed out. No paired
v3 result yet. Never compare these pilot scores directly to the full v3 test.

## Development probe

Both trackers returned crops on all 24 replays of eight development clips.
The gain experiment uses a fixed target of 146, rounded from the median of
the mean intensities of 100 speaker 14 training crops (145.995). No speech
predictions or test clips were used to set the gain. Pixel MAE compares each
variant with its own unmodified calibrated crop, averaged over four clips per cell.

| Speaker | Exposure | Raw MAE | Corrected MAE |
|---|---|---:|---:|
| 3 | dim | 77.90 | 7.06 |
| 3 | bright | 58.87 | 7.32 |
| 14 | dim | 79.91 | 2.27 |
| 14 | bright | 59.23 | 5.10 |

The exposure probe is offline only. A single brightness target may distort
other complexions and well-lit scenes. Require paired recognition scores
including unmodified lighting before enabling it in any application.

## Paired pilot scores

[Per-speaker metrics](tracking-pilot.json) use the replay implementation from
2f0062a and manifest builder dae3024. Each tracker returned usable sequences
for 90/90 attempts. Both produced 100% WER and 0/90 exact sentences across all
conditions. The only CER change was on speaker 3 at original exposure,
95.78% to 92.83%. On speaker 30 both scored 94.94% CER at original exposure
and 95.78% at both altered exposures. No word or sentence improvement was
observed. This pilot already had 100% validation WER, so it cannot establish
which tracker is better for the trained Kaggle model. Keep Haar as default.
