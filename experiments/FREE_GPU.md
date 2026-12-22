# Free GPU training

The free Kaggle notebook tier offers GPU time subject to quota and availability.
Phone verification may be required. No paid runtime is needed. Colab is another
option, but availability is variable.

[Open the Colab notebook](https://colab.research.google.com/github/manaskottakota/lipread/blob/main/notebooks/free_gpu.ipynb)
or import `notebooks/free_gpu.ipynb` into a Kaggle notebook. Enable a GPU and
internet access, then run the notebook. It clones this repository, uses the
runtime's PyTorch installation and refuses to run on CPU.

The pipeline downloads the official GRID archives for twelve training speakers,
plus separate validation and test speakers, prepares up to 14,000 clips, trains
a larger word encoder and CTC sequence model, compares plain and language-model
decoding on validation, and optionally adapts to the single-speaker SSR7000
silent dataset. This is a target, not a measured dataset count or accuracy.
Actual results depend on availability, clip quality and available runtime.

The `--silent` option is for **noncommercial research** pending clarification of
SSR7000's proxy and original license terms. It downloads only the official
proxy archive, checks the checksum and extracts lip videos and text.

The script saves checkpoints in the output directory after each CTC epoch.
Kaggle ephemeral session storage is not guaranteed to persist: save output
privately and retrieve trained weights before the session expires. Do not
publish the raw videos or face crops. The job does not auto-push weights,
publish data or spend money. Full training may require multiple free sessions.
Use fewer speakers or `--per-speaker` to run a smaller smoke experiment.

## Audit a finished experiment

After a run completes, audit the output before reporting metrics:

```bash
python -m lipread.audit_run \
  --manifest /kaggle/working/lipread-training/grid-prepared/manifest.jsonl \
  --run-dir /kaggle/working/lipread-training/runs/grid-ctc \
  --out /kaggle/working/lipread-training/runs/grid-ctc/audit.json
```

For SSR7000, use `ssr-prepared/manifest.jsonl` and `runs/ssr-ctc` instead.
The audit checks split-group leakage, duplicate clip paths, metric sample counts,
finite metrics, validation-only decoder selection, and checkpoint presence. It
records hashes but does not rerun inference or independently establish that
the reported predictions came from the checkpoint. SSR7000 results are
within-speaker, not evidence of generalization to new users. Only commit aggregate
metrics and audit summaries, not the manifests, cropped videos, or restricted weights.
