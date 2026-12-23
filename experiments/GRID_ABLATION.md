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

## Vocabulary/data rights screening (December 22, 2026)

- [GRID publisher](https://spandh.dcs.shef.ac.uk/gridcorpus/) describes research use; [Zenodo catalogue](https://doi.org/10.5281/zenodo.3625687) is a separate distribution record. Verify the terms of the actual distribution and participant consent before public model release; the constrained benchmark is not a free-form dictation corpus.
- [LRS3 publisher](https://mm.kaist.ac.kr/datasets/lip_reading/) describes research access and original video-owner copyright; downloads are no longer available from that page. [TED's current terms](https://www.ted.com/about/our-organization/our-policies-terms/ted-com-terms-of-use) explicitly limit AI training absent separate authorization. Do not scrape TED or use unofficial repackaged LRS3 data for this project without verified permissions.
- [Oxford-BBC LRW](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/lrw1.html) requires a data-sharing agreement and noncommercial academic use. [TCD-TIMIT](https://sigmedia.tv/datasets/tcd_timit/) offers 62 recorded speakers with phonetically rich continuous speech, but is noncommercial and requires an approved university account. Neither is approved for commercial product training by their public terms.
- [LRS-VoxMM](https://mm.kaist.ac.kr/projects/voxmm/) is a wider-domain research candidate, but its underlying video's permissions and consent for intended downstream product use have not been established. No download or training launched.
- SSR7000 remains suitable only for a separately tracked noncommercial research experiment, subject to original conditions. A product-oriented alternative is a new, opt-in recording corpus with an explicit consent and training/retention/release agreement, self-authored or clearly licensed prompts, participant-level and session-level splits, and recordings of actually silent as well as voiced articulation. No personal video should be collected or published without participant consent. Until lawful and sufficiently diverse data is available, public unrestricted dictation must not be advertised as verified.
