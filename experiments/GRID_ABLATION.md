# GRID regularization experiment

The v3 baseline completed GRID evaluation. See [measured results](results/gpu-baseline-v1.md).
The validation/test gap and train/validation gap motivate an independently implemented
training-only augmentation and regularization experiment.

Reuse the private Kaggle v3 output as **read-only** input if available. Do not
download or publish that output as a whole: it contains face crops and research artifacts.
The script validates the baseline revision, speaker membership, counts, file existence,
and records manifest, initial checkpoint and language model hashes before training.
Use the same original word-pretrained encoder, train split, validation split, architecture,
CTC loss, auxiliary weight, seed and decoding settings as the baseline.
The changed factors are clip-coherent translation, brief frame duplication, AdamW decay
0.03 rather than 0.01, LR reduction on validation WER plateau, and validation-based
early stopping (patience 8). This is a bundled screening experiment, not an isolated
causal ablation; separate settings should be compared if it improves validation.

```sh
python -m lipread.grid_ablation --baseline /path/to/private/v3/lipread-training --out /kaggle/working/grid-regularization
```

Compare greedy validation WER to 23.7951%, and LM validation WER to 18.2002%.
Do not evaluate the test speaker for each candidate. Select on validation, then
evaluate the final candidate with a frozen decoder; the existing test speaker has
already been evaluated once and is no longer an untouched final test. Reserve new
speakers for additional confirmation where rights and availability permit.

SSR stage: the v3 output tree shows nested lip video directories (e.g.
`proxies/lip/timit/timit-1.mp4`), not the flat layout described on the
[proxy record](https://zenodo.org/records/16934924). The adapter now recursively
indexes only lip videos and rejects duplicate utterance IDs. This is an original
adapter fix, verified with artificial filenames; actual dataset matching/decoding is
not yet tested. The [original SSR7000 release](https://github.com/supernaiter/ssr7000)
and [paper](https://aclanthology.org/2022.lrec-1.741/) specify CC BY-NC 4.0 and
one silent-speaking participant. Keep the SSR work research-only, with separate
checkpoints and attribution, and do not distribute derived weights. The proxy metadata
does not override the original dataset's restrictions. No third-party model code
or pretrained weights are imported for this experiment.

## Active experiment — December 22, 2026

[Private Kaggle version 1](https://www.kaggle.com/code/manaskottakota/hush-grid-regularization?scriptVersionId=386724316) submitted as Save & Run All on GPU T4 x2, 26 hours free allocation remaining at selection (03:39 of 30 hours used). Notebook privacy verified before submission, only the original owner listed. The previous private GRID notebook output was attached as input at `/kaggle/input/notebooks/manaskottakota/lipread-gpu-training/lipread-training`. The run was visibly running, and logs verified checked-out original experiment revision `6bc821efaaf8274e5a635cf61b557bb821adf91b`. Baseline input verification and GPU smoke tests are still pending; failed-source output attachment availability is not yet verified inside the runtime. No duplicate training job was started. Next check this exact run before considering retries; preserve validation-only selection and no test leakage.

The live experiment logs subsequently confirmed **22 tests passed in 14.35 seconds**, including the existing CPU training/resume smoke test, augmentation tests, baseline provenance checks, and SSR indexing tests. At 44.9 seconds the notebook was still running; full artifact validation and epoch metrics were not yet emitted.
