# Hush. test studio

The hosted website can load a **private, owner-supplied GRID browser bundle**.
No model weights, dataset records, or user camera frames are published to Vercel
or GitHub. The model is inferred in the browser via ONNX Runtime Web (pinned
1.22.0, MIT), and the existing original CTC beam and train-only character LM
decoder is ported to JavaScript. No microphone is requested. Use the model only
for private research in accordance with dataset rights.

1. In the owner's [private Kaggle output](https://www.kaggle.com/code/manaskottakota/hush-ssr7000-coverage-audit/output), download `hush-grid-private.json`.
2. Open Hush's browser studio, choose **Open model bundle**, select the JSON.
3. Enable camera, align the lower face in the guide and record a valid GRID
   six-word sentence, e.g. "place red at A two please".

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
