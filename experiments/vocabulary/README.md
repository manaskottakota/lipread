# Fixed 500-word spoken-English curriculum

Selected on December 22, 2026 from the Lingevo spoken word-form frequency CSV
derived from the Open American National Corpus (OANC) Switchboard and Charlotte
conversation transcripts. This is a corpus-defined ranking of US English word
forms, not a universal ranking across accents, languages, and domains.

- Source: https://lingevo.com/resources/oanc/oanc_wordfreq_spoken.csv
- Source documentation and permission: https://lingevo.com/resources/
- Original corpus: https://anc.org/data/oanc/ (usage and redistribution unrestricted,
  including commercial use). Corpus contains telephone and face-to-face transcripts.
- Credit: Word lists by Lingevo (lingevo.com). Contains data derived from the Open
  American National Corpus (OANC), https://anc.org/data/oanc/.
- Source SHA-256: ea3120b1c3f8b795a3c8652b025a9987357df8b0c5e073282b6d4d72e1e62860
- Output SHA-256: 64dc55cbb9ec05900ec03d8298c86ec0ae9f886acf2c8a2c89cb2d884640a28f

Filter to English word forms (letters with internal apostrophe/hyphen), retain
fillers and contractions, sort by descending occurrence count then alphabetically
for ties. Exactly 500 unique forms. The full source has 11,155 entries and
the 500 selected words account for **84.4311% of source tokens** (sum of
published rounded per-million rates); this is in-corpus token coverage, NOT
independent coverage or lip-reading accuracy. Fillers are included because
the target is spoken English rather than edited prose.

Reproduce:

```sh
curl -fL https://lingevo.com/resources/oanc/oanc_wordfreq_spoken.csv -o /tmp/oanc_spoken.csv
python -m lipread.core_vocab build --source /tmp/oanc_spoken.csv --out experiments/vocabulary/core500.csv
python -m lipread.core_vocab audit --manifest /private/path/manifest.jsonl --core experiments/vocabulary/core500.csv --out /tmp/core500-coverage.json
```

Current local GRID sampled pilot training split contains 19/500 distinct core
forms, 314/630 word tokens (49.84%); only 6 forms occur at least 20 times.
This is an audit of the 105-clip local pilot, not the full GPU run. The list
does not establish that any of its words have been learned visually. The
full SSR7000 matched video/transcript audit is pending on the private Kaggle
artifacts; exact counts, actual decoded clips and held-out metrics are needed.
The original SSR7000 license restricts its research data; do not release
restricted checkpoints or clips. The new core list consists of independently
permitted frequency statistics and is not derived from SSR7000.

Next: train a visual model focused on these fixed 500 words, prioritize
silent articulation and monitor per-word coverage across speakers. Preserve
the distinction between hyphenated lexical forms here and the existing CTC
normalizer, which splits hyphens. Contextual completion outside the core
is a separate stage, not a larger visually trained vocabulary.
