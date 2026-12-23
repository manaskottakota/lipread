# Hush. research studio

The public Hush website displays a research-in-progress notice. The experimental
camera interface is retained separately in `lipread/studio.html` for local
development, and is not linked or loaded by the hosted landing page. Private
model weights remain unpublished.

The browser-bundle export described below is retained for research provenance;
the hosted page no longer offers an importer. To test on your own Mac, use
the local Python studio instructions below.

The private JSON is the owner's baseline epoch 23 from GRID v3 (checkpoint SHA-256
d7856aa00ea67cebd90b72f699c377e908cc9572e219029d02183489e7ff0fd3).
ONNX export was numerically verified against PyTorch on 25, 75, 100 synthetic
frames (maximum absolute error 0.000206). ONNX SHA-256
c618de271b3a58aa7a303adab6dab0dc6df7072ab3fc5611a0f9ff006e471d89.
Private bundle SHA-256 b1347e48009e7a6da576661950953fd30889a088392082bfab4df93b593c6792.
The selected decoder is beam 16, LM weight 0.15, length bonus 0.2.
The browser's manual mouth alignment is an approximation of the original
OpenCV face crop; real webcam inference and silent articulation remain
unbenchmarked. No claim that browser accuracy equals GRID's held-out benchmark.
Prompt text is never passed to inference.

For original automatic OpenCV crops on your Mac, download a trusted local
PyTorch best.pt checkpoint and its grid-lm.json separately and run:

```sh
python -m pip install -e .
python -m lipread.web --checkpoint /path/to/best.pt --lm /path/to/grid-lm.json --length-bonus .2
```

Open http://localhost:8765. Verify CLI options with `--help`. The loopback server
never requests audio and deletes temporary recordings. No installer is released.
Fonts are Inter and Playfair Display under their accompanying SIL Open Font
Licenses.
