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
