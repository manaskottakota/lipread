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
