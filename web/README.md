# LipRead test studio

The hosted page is a static camera preview; **no public inference model or
installer is released yet**. Recordings are discarded, not uploaded. A future
public release needs an evaluated and license-cleared checkpoint and an
explicit inference integration.

To use browser capture with your own trusted local checkpoint:

```sh
python -m pip install -e .
python -m lipread.web --checkpoint runs/grid/best.pt
```

Open http://localhost:8765. Leave the command running. Use a checkpoint that
actually exists; an earlier research checkpoint can be used for testing but
is not evidence of reliable dictation. The optional decoder flags `--lm`,
`--lm-weight` and `--length-bonus` let you match the evaluated decoder.
Without a checkpoint the same command serves a camera-only preview. The
server is loopback-only, uses the existing video preprocessing and inference
code, never requests audio and removes its temporary video immediately after
prediction. No data or model weights are included in the website.

Fonts are Inter and Playfair Display, distributed under their accompanying
SIL Open Font Licenses. The static files in this directory can be hosted
independently; the local-only API is not intended for remote/public deployment.
