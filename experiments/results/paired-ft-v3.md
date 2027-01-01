# GRID v3 paired crop results

The original Haar crop with one more epoch had 75 word errors on the reused test replay, down from 82 of 180 reference words. Brightness alone had 88. Calibrated crops improved from 113 to 104 errors with matched fine-tuning. No default changed. The 3.89 percentage point Haar gain needs replication, especially because bright test performance regressed by two words.

## Design and coverage

Private Kaggle CPU run, [protocol](../PAIRED_FT.md), code 5ed137f3d5afb3f62f654fca62cd42682b779480. Verified GRID v3 (386685374) checkpoint and fixed decoder hashes against paired_crops.py and manifest counts of 8,869 train, 989 validation and 1,000 test. The first six sorted videos per speaker supply neutral frames. Only the following ten six-word probes per speaker were scored, repeated at gains 1, 0.45 and 1.5. These are simulated lighting changes to voiced GRID clips. No webcam or silent dictation data. The nine original training speakers may have had these probes in pretraining. Validation s3 and test s30 were excluded from both fits and previously evaluated. Pooling them is descriptive only. There is no fresh test speaker.

Of 8,726 eligible training clips after reservations, 4,873 matched pairs entered **each** fit. Accepted/excluded counts by speaker were s1 968/5, s2 0/981, s4 0/983, s7 970/3, s8 0/881, s9 976/8, s16 0/984, s17 983/1, s24 976/8. Neutral enrollment failed for s2, s4, s8 and s16. Their probes stayed in scoring. Each rejected capture yields an empty transcript, including six word deletions. Failure counts are shared across models using the same crop type.

Both fits reloaded the original checkpoint, trained for 610 updates in the same order and reloaded their saved weights for scoring. Mean batch CTC losses were 0.05301 (Haar) and 1.80074 (calibrated). Private temporary checkpoint SHA256 values:

- Original v3 `d7856aa00ea67cebd90b72f699c377e908cc9572e219029d02183489e7ff0fd3`
- Original FT `cf172d9024cfb713fbab9899b4c7edb573a0ed204e8410df022baafa977de423`
- Calibrated FT `6cb6216d8970e2568b7f1be2a5bd7c8052bd43a77280a4c0183d58b590f5ceb3`

## WER (%) and failed captures

Lower is better. Brightness only uses the original weights and unwarped Haar crops with exposure target 66. FT denotes a single fine-tuning epoch with the indicated crop and no brightness correction. Each speaker-light row has 10 captures and 60 words. Aggregates use integer edit counts recovered from those WERs before rounding. All includes 110 unique clips replayed 330 times in total, with 1,980 reference words across exposures.

| Group | Original | Brightness only | Calibrated | Original FT | Calibrated FT | Haar failures | Calibrated failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 18.48 | 17.42 | 88.08 | 16.41 | 71.11 | 6 | 120 |
| Normal | 10.61 | 14.70 | 85.91 | 8.79 | 64.09 | 2 | 40 |
| Dim | 32.88 | 23.94 | 94.55 | 27.88 | 85.30 | 2 | 40 |
| Bright | 11.97 | 13.64 | 83.79 | 12.58 | 63.94 | 2 | 40 |
| Seen by v3 | 13.15 | 12.16 | 90.37 | 11.54 | 72.78 | 6 | 120 |
| Validation | 39.44 | 33.33 | 92.78 | 35.00 | 69.44 | 0 | 0 |
| Test | 45.56 | 48.89 | 62.78 | 41.67 | 57.78 | 0 | 0 |
| Validation + test | 42.50 | 41.11 | 77.78 | 38.33 | 63.61 | 0 | 0 |

## Per-speaker WER (%) and failed captures

| Group | Original | Brightness only | Calibrated | Original FT | Calibrated FT | Haar failures | Calibrated failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| s1 Normal | 1.67 | 5.00 | 90.00 | 5.00 | 70.00 | 0 | 0 |
| s1 Dim | 11.67 | 13.33 | 100.00 | 11.67 | 86.67 | 0 | 0 |
| s1 Bright | 5.00 | 5.00 | 83.33 | 6.67 | 65.00 | 0 | 0 |
| s2 Normal | 1.67 | 11.67 | 100.00 | 1.67 | 100.00 | 0 | 10 |
| s2 Dim | 31.67 | 23.33 | 100.00 | 25.00 | 100.00 | 0 | 10 |
| s2 Bright | 3.33 | 5.00 | 100.00 | 3.33 | 100.00 | 0 | 10 |
| s4 Normal | 3.33 | 10.00 | 100.00 | 3.33 | 100.00 | 0 | 10 |
| s4 Dim | 53.33 | 20.00 | 100.00 | 50.00 | 100.00 | 0 | 10 |
| s4 Bright | 6.67 | 6.67 | 100.00 | 8.33 | 100.00 | 0 | 10 |
| s7 Normal | 1.67 | 0.00 | 61.67 | 0.00 | 15.00 | 0 | 0 |
| s7 Dim | 8.33 | 1.67 | 75.00 | 6.67 | 66.67 | 0 | 0 |
| s7 Bright | 3.33 | 0.00 | 68.33 | 0.00 | 15.00 | 0 | 0 |
| s8 Normal | 20.00 | 26.67 | 100.00 | 20.00 | 100.00 | 2 | 10 |
| s8 Dim | 41.67 | 26.67 | 100.00 | 33.33 | 100.00 | 2 | 10 |
| s8 Bright | 21.67 | 23.33 | 100.00 | 21.67 | 100.00 | 2 | 10 |
| s9 Normal | 1.67 | 10.00 | 91.67 | 0.00 | 40.00 | 0 | 0 |
| s9 Dim | 28.33 | 10.00 | 100.00 | 20.00 | 98.33 | 0 | 0 |
| s9 Bright | 1.67 | 0.00 | 75.00 | 1.67 | 31.67 | 0 | 0 |
| s16 Normal | 5.00 | 13.33 | 100.00 | 6.67 | 100.00 | 0 | 10 |
| s16 Dim | 26.67 | 26.67 | 100.00 | 26.67 | 100.00 | 0 | 10 |
| s16 Bright | 3.33 | 5.00 | 100.00 | 5.00 | 100.00 | 0 | 10 |
| s17 Normal | 3.33 | 21.67 | 85.00 | 3.33 | 36.67 | 0 | 0 |
| s17 Dim | 46.67 | 45.00 | 83.33 | 35.00 | 80.00 | 0 | 0 |
| s17 Bright | 6.67 | 6.67 | 73.33 | 5.00 | 40.00 | 0 | 0 |
| s24 Normal | 0.00 | 0.00 | 80.00 | 0.00 | 31.67 | 0 | 0 |
| s24 Dim | 16.67 | 10.00 | 90.00 | 11.67 | 61.67 | 0 | 0 |
| s24 Bright | 0.00 | 1.67 | 83.33 | 0.00 | 26.67 | 0 | 0 |
| s3 Normal | 45.00 | 23.33 | 93.33 | 30.00 | 68.33 | 0 | 0 |
| s3 Dim | 30.00 | 31.67 | 95.00 | 28.33 | 75.00 | 0 | 0 |
| s3 Bright | 43.33 | 45.00 | 90.00 | 46.67 | 65.00 | 0 | 0 |
| s30 Normal | 33.33 | 40.00 | 43.33 | 26.67 | 43.33 | 0 | 0 |
| s30 Dim | 66.67 | 55.00 | 96.67 | 58.33 | 70.00 | 0 | 0 |
| s30 Bright | 36.67 | 51.67 | 48.33 | 40.00 | 60.00 | 0 | 0 |
