# SSR7000 fixed-core silent-speech experiment

Manas requested no additional training datasets. This experiment uses the original
SSR7000 silent lip videos only, with a randomly initialized Hush CNN / temporal
convolution / BiGRU encoder and a new word-level CTC head; no GRID initialization,
audio, tongue ultrasound, pretrained third-party model, or external language model.

The locked list is `experiments/vocabulary/core500.csv`, SHA-256
`64dc55cbb9ec05900ec03d8298c86ec0ae9f886acf2c8a2c89cb2d884640a28f`.
Use the original transcript tokenization (including internal apostrophes and hyphens).
The output vocabulary contains only core forms observed in decoded **training** clips,
plus CTC blank and an OTHER placeholder for non-core words. OTHER preserves alignment
positions rather than pretending the model learned out-of-core words. Core words
missing from training remain errors if they occur in evaluation. The user-facing
result must preserve this distinction.

Use the SSR7000 official test split as test, with a deterministic 10% hash-derived
validation split from official train. Single speaker, held-out utterances only,
not evidence of transfer to other speakers. Selection uses validation macro-core
recall, then projected WER; report core-token precision/recall and macro recall,
projected WER/exact match, not unrestricted dictation accuracy or CER. OOV words are
not transcribed and projected exact match is not literal sentence accuracy.
All video crops and transcripts are private temporary files; only aggregate reports
and restricted research checkpoints reside in private notebook output.

Dataset source: [SSR7000](https://github.com/supernaiter/ssr7000), Kimura et al.,
[LREC 2022](https://aclanthology.org/2022.lrec-1.741/), CC BY-NC 4.0. The
[lightweight proxies](https://zenodo.org/records/16934924) do not remove the original
restrictions. Do not publish any SSR-derived weights or video or use the model for
commercial deployment without appropriate rights.

Private CPU audit: [Hush SSR7000 coverage audit](https://www.kaggle.com/code/manaskottakota/hush-ssr7000-coverage-audit/edit).
At last inspection 99% of the input mount had downloaded; no coverage count yet.
Counts from the initial audit establish transcript/video-ID matches, not successful
decoding. The training recipe repeats the coverage audit on successfully prepared
clips.

```sh
python -m lipread.ssr_core --root /private/SSR7000/proxies_dataset_v1 \
  --prepared /kaggle/temp/ssr-core-crops \
  --core experiments/vocabulary/core500.csv --out /kaggle/working/ssr-core \
  --epochs 30 --batch 12
```

Local pure-Python tests: projection preserves out-of-core position, CTC collapse
handles repeated tokens, and metrics penalize missed core words. Three passed;
full neural/GPU smoke tests pending. No metrics or accuracy claimed yet.

## Actual private audit — December 22, 2026

The downloaded proxy artifact has 7,941 lip MP4 files. The official split keys
are relative paths such as `timit/timit-1043.pkl`, whereas corresponding
proxies are `timit/timit-1043.mp4`. Matching full relative paths with the
final extension removed gives 7,941/7,941 matches, no unmatched IDs and no
duplicate official IDs: 7,891 official train and 50 official valid. The planned
normalized-ID hash split yields 7,100 train, 791 validation, 50 test.
These proxy counts differ from the original paper's 7,384/100 counts;
do not claim equivalence of the two releases.

**Blocking data issue:** all 7,891 train and all 50 valid label values are
literal underscore placeholders, not English transcripts. There are zero
lexically labeled utterances in the downloaded proxy artifact. Therefore the
number of core words present in the footage is **unknown**, not zero.
The notebook's initial stem-only join failed; the subsequent corrected join
and aggregate placeholder check verified the actual issue. A full visual
training run would learn invalid targets, so it was not launched.

The authors' earlier public [Drive folder](https://drive.google.com/drive/folders/1DqI2WVa1S8CRIsrDQvUYbTKJVxHE_rfn)
(reference in repository README revision f1ee73cbe1df48f0990d2deca3b22e647719f7c4)
and original dataset archive referenced in their public [Colab](https://colab.research.google.com/drive/19Ltv3O3yuB81yoUclY5CEbGpALjiDgr1)
both return 404 through authorized Drive access. The repository has an
[open broken-download issue](https://github.com/supernaiter/ssr7000/issues/2).
The published Zenodo archive is the placeholder-label proxy release, and
the public source repository has no transcript files. Recover the genuine
SSR7000 labels from the authors with the correct provenance, rights and
matching keys; do not infer labels from TIMIT/WSJ file numbers or substitute
another dataset. No restricted raw data or labels were committed.

The adapter now uses canonical relative paths for split joins, and rejects
any missing/nonlexical label before decoding or fitting. Four new pure
experiment tests and three existing nested-index tests passed locally;
GPU training remains untested.

CPU sampled video check: fixed seed 17, 32 randomly selected matched proxies;
**32/32 decoded**, 15,678 frames, all 128×128. No samples or crops saved.
Private notebook quick-save requested after the aggregate report and decode check.
This verifies only sampled media readability, not the missing lexical labels or
all-video decode success. No GPU quota consumed by this audit.
