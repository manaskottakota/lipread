"""Character vocabulary, CTC decoding and corpus-level error metrics."""
import re
import unicodedata

CHARS = " abcdefghijklmnopqrstuvwxyz0123456789'"
VOCAB = ("<blank>", *CHARS)
TO_ID = {char: idx for idx, char in enumerate(VOCAB)}

def normalize(text):
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", text).split())

def encode(text):
    return [TO_ID[c] for c in normalize(text)]

def decode(ids):
    out = []
    prev = None
    for i in ids:
        i = int(i)
        if i != 0 and i != prev:
            out.append(VOCAB[i])
        prev = i
    return " ".join("".join(out).split())

def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
        prev = row
    return prev[-1]

def metrics(refs, hyps):
    if len(refs) != len(hyps) or not refs:
        raise ValueError("Expected nonempty, paired references and hypotheses")
    refs, hyps = list(map(normalize,refs)), list(map(normalize,hyps))
    word_errors = sum(distance(a.split(), b.split()) for a,b in zip(refs,hyps))
    char_errors = sum(distance(a,b) for a,b in zip(refs,hyps))
    return {"wer": word_errors/max(1,sum(len(a.split()) for a in refs)),
            "cer": char_errors/max(1,sum(map(len,refs))),
            "exact": sum(a==b for a,b in zip(refs,hyps))/len(refs),
            "samples":len(refs)}
