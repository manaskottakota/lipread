# Scale-up plan

The CPU runs in this repository are small feasibility experiments. For larger training, use an existing CUDA-capable machine and enough disk for the selected archives and cropped arrays; no paid cloud resources were provisioned.

1. Install the repository with a CUDA-enabled PyTorch build compatible with the machine.
2. Download complete verified GRID archives with `lipread download-grid --speakers 1 2 4 5 6 7 8 9 10 11 12 13 3 30`. If a speaker archive has unexpected alignment keys, stop and audit rather than remapping silently.
3. Prepare the same speakers with `lipread prepare-grid --speakers 1 2 4 5 6 7 8 9 10 11 12 13 3 30` (no limit). Speakers 3 and 30 remain validation and test.
4. Train a larger encoder first: `lipread train-words --manifest data/grid-prepared/manifest.jsonl --width 128 --hidden 128 --device cuda --epochs 40 --out runs/grid-words`.
5. Train CTC: `lipread train --manifest data/grid-prepared/manifest.jsonl --data-kind real --device cuda --init-checkpoint runs/grid-words/encoder-init.pt --weak-weight 1 --epochs 60 --patience 8 --out runs/grid-ctc`.
6. Evaluate on speaker 30 with both greedy and beam decoding; retain logs. GRID is limited vocabulary and audible speech, so even strong results are not open-vocabulary silent speech evidence.
7. Obtain appropriate licenses/access for diverse sentence video data, then adapt on SSR7000 or consenting personalized silent recordings. Verify domain transfer, lighting, face position, and real-world Mac latency separately.

Keep the test set untouched until model selection is complete, and avoid tuning hyperparameters against previously reported test subsets.
