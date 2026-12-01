"""CRF NER: a low-compute, non-neural alternative to look-back / chunked BERT NER.

A linear-chain CRF (python-crfsuite via sklearn-crfsuite) tags every word
"unit" (common.units: words and punctuation marks) as O / B-ENT / I-ENT.
Training and inference run on ONE CPU core in minutes, with no GPU and no
pretrained transformer.

Features per unit (see unit_features):
  * the unit itself, its shape, prefixes/suffixes, case and digit flags;
  * a +-2 unit window of neighbouring words and shapes, and bigrams;
  * layout: start/end of line, blank line before, colon after, section header
    (the same "look back to the nearest header" idea as lookback.py);
  * dictionary features from the out-of-fold mention dictionary: the longest
    training surface form covering the unit (B/I position, annotation-rate
    bucket, occurrence bucket) and the unit's own annotation rate.  Training
    notes in fold k only see a dictionary built from the other folds, the same
    leakage control the linker uses.

The CRF's per-unit marginals P(O), P(B), P(I) are returned in the same format
as the BERT ensembles, so decoding, gazetteer, linking, tuning and evaluation
are unchanged.
"""
from __future__ import annotations

import json
import math
import pickle
import re
from pathlib import Path

import numpy as np

from common import find_sections, section_at, units

LABELS = ["O", "B-ENT", "I-ENT"]
CONFIG_NAME = "crf_config.json"
MODEL_NAME = "crf.pkl"
_SHAPE_RE = re.compile(r"(.)\1+")


def shape(w: str) -> str:
    s = "".join("X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c for c in w)
    return _SHAPE_RE.sub(r"\1\1", s)  # collapse runs to length 2 ("Xxxxx" -> "Xxx" style)


def _bucket(x: float, edges=(0.05, 0.2, 0.4, 0.6, 0.8, 0.95)) -> str:
    for i, e in enumerate(edges):
        if x < e:
            return str(i)
    return str(len(edges))


def dictionary_tags(toks: list[str], forms: dict, max_n: int = 8, min_occ: int = 2):
    """Longest-match dictionary cover of the note: per unit (pos, rate, occ) or None.
    Unlike the gazetteer this has no rate threshold: the CRF learns how far to trust it."""
    out = [None] * len(toks)
    i = 0
    while i < len(toks):
        hit = None
        for n in range(min(max_n, len(toks) - i), 0, -1):
            v = forms.get(tuple(toks[i:i + n]))
            if v is not None and v[1] >= min_occ:
                hit = (n, v)
                break
        if hit:
            n, (r, o) = hit
            for k in range(n):
                out[i + k] = ("B" if k == 0 else "I", r, o, n)
            i += n
        else:
            i += 1
    return out


def note_features(text: str, forms: dict, us=None) -> list[dict]:
    us = units(text) if us is None else us
    raw = [text[a:b] for a, b in us]
    toks = [w.lower() for w in raw]
    shapes = [shape(w) for w in raw]
    secs = find_sections(text)
    dtags = dictionary_tags(toks, forms)
    n = len(us)
    feats = []
    for i, (a, b) in enumerate(us):
        w, lw = raw[i], toks[i]
        line_start = text.rfind("\n", 0, a)
        before = text[line_start + 1:a]
        nxt = text[b:b + 2]
        f = {
            "bias": 1.0,
            "w": lw, "shape": shapes[i], "p3": lw[:3], "s3": lw[-3:], "s2": lw[-2:],
            "upper": w.isupper(), "title": w.istitle(), "digit": w.isdigit(),
            "punct": not w[0].isalnum(), "len": str(min(len(w), 8)),
            "bol": before.strip() == "",                       # first unit on its line
            "blank_before": before.strip() == "" and text[max(0, line_start - 2):line_start + 1].count("\n") >= 2,
            "eol": text[b:text.find("\n", b) if text.find("\n", b) >= 0 else len(text)].strip() == "",
            "colon_after": nxt[:1] == ":" or nxt[1:2] == ":",
            "sec": section_at(secs, a)[:30],
        }
        uni = forms.get((lw,))
        f["urate"] = _bucket(uni[0]) if uni and uni[1] >= 2 else "none"
        d = dtags[i]
        if d:
            pos, r, o, ln = d
            f["dict"] = pos
            f["dict_rate"] = pos + _bucket(r)
            f["dict_occ"] = str(min(int(math.log2(o + 1)), 8))
            f["dict_len"] = str(min(ln, 4))
        else:
            f["dict"] = "O"
        for k in (-2, -1, 1, 2):
            j = i + k
            if 0 <= j < n:
                f[f"w{k}"] = toks[j]
                f[f"shape{k}"] = shapes[j]
                f[f"dict{k}"] = dtags[j][0] if dtags[j] else "O"
            else:
                f[f"w{k}"] = "<pad>"
        if i > 0:
            f["bi-1"] = toks[i - 1] + "|" + lw
        if i + 1 < n:
            f["bi+1"] = lw + "|" + toks[i + 1]
        feats.append(f)
    return feats


def unit_labels(us, spans) -> list[str]:
    start = {}
    for s, e in spans:
        start[s] = e
    labs, cur_end = [], -1
    for a, b in us:
        if a in start:
            labs.append("B-ENT")
            cur_end = start[a]
        elif a < cur_end:
            labs.append("I-ENT")
        else:
            labs.append("O")
    return labs


def marginals_to_array(marg) -> np.ndarray:
    return np.array([[m.get("O", 0.0), m.get("B-ENT", 0.0), m.get("I-ENT", 0.0)] for m in marg],
                    dtype=np.float32).reshape(-1, 3)


class NEREnsemble:
    """Same interface as lookback.NEREnsemble. `forms` = MentionDictionary.gazetteer_forms()
    of the groups allowed for the notes being tagged (no leakage)."""

    def __init__(self, model_dirs: list[str], device=None, forms: dict | None = None):
        self.members = []
        for d in model_dirs:
            if not (Path(d) / CONFIG_NAME).exists():
                raise ValueError(f"{d} is not a CRF NER model (no {CONFIG_NAME})")
            with open(Path(d) / MODEL_NAME, "rb") as f:
                crf = pickle.load(f)  # our own file, written by 03_train_crf_ner.py
            cfg = json.loads((Path(d) / CONFIG_NAME).read_text())
            self.members.append((crf, cfg))
        self.forms = forms or {}

    def unit_probs(self, text: str):
        us = units(text)
        per_model = []
        if not us:
            z = np.zeros((0, 3), dtype=np.float32)
            return us, z, [z for _ in self.members]
        x = note_features(text, self.forms, us)
        for crf, cfg in self.members:
            xx = x if cfg.get("use_dictionary", True) else [
                {k: v for k, v in f.items() if not k.startswith(("dict", "urate"))} for f in x]
            per_model.append(marginals_to_array(crf.predict_marginals_single(xx)))
        return us, np.mean(per_model, axis=0), per_model


# decoding and gazetteer are identical to the BERT pipelines
from decode import add_gazetteer, decode_units, gazetteer_matches  # noqa: E402,F401
