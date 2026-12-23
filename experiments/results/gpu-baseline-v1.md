# GPU baseline, version 1

Submitted December 22, 2026 via Kaggle's Save & Run All.

- [Private run and logs](https://www.kaggle.com/code/manaskottakota/lipread-gpu-training?scriptVersionId=386612230)
- Accelerator requested: GPU T4 x2 (free quota); training currently uses one CUDA device.
- Internet enabled; no paid resources requested.
- The notebook clones the project and runs `python -m lipread.gpu_pipeline --root /kaggle/working/lipread-training --purge-downloads --silent`.
- Target: twelve GRID training speakers and two held-out speakers, up to 14,000 clips, 15 word-pretraining epochs, 30 CTC epochs, validation-based decoder selection, then optional SSR7000 research-only adaptation.

## Observed status at submission

Kaggle accepted the version and showed it queued. This is not a completed training result. The exact checked-out commit, prepared clip count, actual GPU usage, checkpoints, and held-out WER/CER remain unverified until logs and outputs are available.

Do not publish raw videos or face crops. Only report measured metrics after a successful evaluation.

## First live execution milestone (December 22, 2026)

Verified Kaggle logs at 1043.9 seconds of wall-clock execution: Tesla T4 detected, repository cloned, official GRID archives downloaded, and mouth-crop preparation underway. Speaker 1 completed with 989 training clips; speaker 2 completed with 997. Speaker 4 had reached 200 prepared clips. At least 2,186 clips had been prepared including the in-progress speaker; duplicate log messages were not double-counted. Some clips were rejected by tracking quality checks. No epoch metrics or trained checkpoint were yet visible. The remote job was left running unchanged.

## Next preparation milestone (December 22, 2026)

At 1484.5 seconds, speakers 1, 2 and 4 had completed with 989, 997 and 999 training clips, respectively (2,985 total, excluding duplicate log messages). Speaker 5 preparation was underway. No training epoch or held-out metrics were visible yet.

## Version 1 outcome and version 2 retry

Version 1 stopped at 1419.8 seconds: `RuntimeError: No aligned video sources for speaker 5`. 2,985 completed clips were observed, but no model training or metrics were produced. The alignment archive contains 1,000 transcripts for speaker 5; the downloaded video archive did not match the adapter's supported source layout/keys. The exact archive layout was not inspected.

Version 2 was submitted on December 22, 2026 using a fresh private T4 x2 runtime, after replacing speaker 5 with known locally tested speaker 14 and adding explicit fallback for unusable training speakers. The held-out speakers remain 3 and 30. Git revision pinned to `738b922c3c25a008a87fa8d4584313d351451602`. Four mocked speaker fallback/resume tests and seven artifact audit tests passed locally; the full GPU training path remains unverified. The new version was visibly running when submitted.

[Version 2 logs](https://www.kaggle.com/code/manaskottakota/lipread-gpu-training?scriptVersionId=386645990)

## Version 2: fallback working on Kaggle (December 22, 2026)

At 4,222.1 seconds (about 70 minutes), the private notebook was running on T4 x2. Logs explicitly verified Git revision `738b922c3c25a008a87fa8d4584313d351451602`. Completed training speaker counts (deduplicated): s1 989, s2 997, s4 999, s7 989, s8 895, s9 1,000, s16 1,000; **6,869 completed training clips** across seven speakers. s17 had reached 500 prepared clips, not included in the completed total. Speakers 6 and 10–15 had no usable aligned video sources in this runtime; the new training-speaker fallback continued rather than aborting, and s16 completed successfully. This differs from the earlier local speaker-14 test; the remote archive layouts have not been verified. Held-out speakers were not yet processed, and no model epoch, checkpoint, test WER/CER, or decoder outcome was available. The running job was left unchanged; no second GPU job was started.

## Version 2 outcome (December 22, 2026)

Kaggle reported failure after 5,796.1 seconds: `RuntimeError: Only 9 usable training speakers; wanted 12`. Nine completed training speakers (1, 2, 4, 7, 8, 9, 16, 17, 24) yielded 8,869 clips, counted once per speaker. No epoch, checkpoint, or test metrics. The only confirmed failure was the strict requested-speaker count; root cause of individual archive mismatches remains unverified. The retry configuration uses these nine remotely verified training speakers and checks fixed held-out speakers 3 and 30 first. If one is missing, it fails before processing training data; it never substitutes held-out speakers. Four preparation tests and seven artifact audit tests passed locally. Retry code revision: `e950eb1a11dab26803c0904604747491cbbf6424`. This reduces the intended training population from twelve speakers to nine; results must be labeled accordingly.

## Version 3 submission (December 22, 2026)

[Private successor run and logs](https://www.kaggle.com/code/manaskottakota/lipread-gpu-training?scriptVersionId=386685374). Kaggle accepted the GPU T4 x2 Save & Run All job and the viewer confirmed private visibility and queued status. The notebook asserts and logs Git revision `e950eb1a11dab26803c0904604747491cbbf6424` before invoking the pipeline with `--purge-downloads --silent`. Free GPU quota display was 02:00 / 30 hrs at submission; no paid service was selected. This is a new attempt after v2 failed, not a duplicate active job. No completed training or accuracy evidence yet.

## Version 3: complete GRID preparation and first GPU epoch (December 22, 2026)

At 3,394.5 seconds (about 56.6 minutes), Kaggle still showed the private T4 x2 run as running. Logs verified pinned revision `e950eb1a11dab26803c0904604747491cbbf6424` and the pipeline reported prepared splits: **8,869 training clips (9 speakers), 989 validation clips (speaker 3), and 1,000 test clips (speaker 30)**, 10,858 total. Per-speaker train counts, counted once despite duplicate log rows: s1 989, s2 997, s4 999, s7 989, s8 895, s9 1,000, s16 1,000, s17 1,000, s24 1,000. The language model stage ran and GPU word pretraining started (51 classes, 52,188 train and 5,932 validation word segments, 100% validation coverage). At epoch 1 of 15, train top-1 accuracy was 56.13%, validation top-1 62.85%, validation top-5 90.44%, validation loss 1.2901. These are **known-boundary word classification validation metrics**, not continuous dictation accuracy or held-out test metrics. CTC training and final evaluation were not yet visible, and no completed output/checkpoint was verified. The active run was left unchanged.

## Version 3: measured GRID baseline (December 22, 2026)

All 15 word pretraining and 30 sentence CTC epochs completed on the pinned revision above. The best known-boundary validation word top-1 was 72.08% (epoch 9), top-5 92.16%. The 51-class word task is not sentence recognition. The 30th CTC epoch reached training WER 2.97%, but validation WER 28.11%, showing a large speaker generalization gap. The selected CTC checkpoint was epoch 23, with greedy validation WER 23.7951%.

| Split / decoder | Clips | WER | CER | Exact sentence match |
| --- | ---: | ---: | ---: | ---: |
| Validation speaker 3, greedy | 989 | 23.7951% | 10.3295% | 25.0758% |
| Validation speaker 3, beam 16 + train-only LM | 989 | 18.2002% | 8.7127% | 33.8726% |
| Held-out speaker 30, selected LM | 1,000 | 30.6667% | 15.0901% | 8.3000% |

Decoder selected by lower validation WER, then evaluated once on test (LM weight 0.15, length bonus 0.2). Validation WER improved by 5.59 percentage points (23.51% relative) versus greedy. No paired greedy test evaluation was run; do not imply a test-set decoder improvement. The private Kaggle output listing confirms `runs/grid-ctc/best.pt` (3.04 MB), `last.pt` (9.14 MB), history, decoder-selection, and all three evaluation JSON files; checkpoint bytes/hash have not been downloaded. The reported test result is on a single unseen speaker within the restricted GRID grammar, not unrestricted silent speech. This is now the reference GPU baseline; future experiments should select on validation, report any repeated use of this test speaker, and reserve new untouched speakers for final evaluation where feasible.

### Overall notebook failure after successful GRID evaluation

The notebook reported failure at 5,948.1 seconds, but only **after** the held-out GRID result printed at 5,829.4 seconds. SSR preparation then raised `ValueError: No lip proxy videos found; point --root at extracted dataset` in the extracted `proxies_dataset_v1` directory. No SSR training or metrics occurred. Do not rerun the completed GRID benchmark merely because the optional SSR stage failed. Keep existing private output private; the next experiment should reuse provenance-verified GRID data within Kaggle if available, and SSR must be investigated independently with verified license and archive layout before another training attempt. No raw clips, crops, or model weights are included in this commit.

## Next active GPU experiment

Baseline GRID training and held-out evaluation are complete; the overall v3 failure is isolated to SSR. The next active job is [Hush GRID regularization, version 1](https://www.kaggle.com/code/manaskottakota/hush-grid-regularization?scriptVersionId=386724316), documented in [GRID_ABLATION.md](../GRID_ABLATION.md). Monitor this job rather than retrying the finished baseline. SSR recursive indexing fix is committed separately; no SSR evaluation yet.
