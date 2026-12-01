"""Unit-level BIO decoding and the gazetteer, copied unchanged from lookback.py / ner.py."""
from __future__ import annotations

import numpy as np

from common import units


def decode_units(text: str, us, up: np.ndarray):
    """BIO decode with repair (I after O -> B). Returns [(start,end,conf)]."""
    lab = up.argmax(1)
    spans, cur = [], None
    for u, l in enumerate(lab):
        if l == 1 or (l == 2 and cur is None):
            if cur is not None:
                spans.append(cur)
            cur = [us[u][0], us[u][1], [1.0 - up[u, 0]]]
        elif l == 2:
            cur[1] = us[u][1]
            cur[2].append(1.0 - up[u, 0])
        else:
            if cur is not None:
                spans.append(cur)
                cur = None
    if cur is not None:
        spans.append(cur)
    return [(s, e, float(np.mean(c))) for s, e, c in spans]


def gazetteer_matches(text: str, forms: dict, min_rate: float, min_occ: int = 2,
                      max_n: int = 8):
    """forms: {unit_tuple: (rate, occ)} -> non-overlapping longest matches."""
    us = units(text)
    toks = [text[a:b].lower() for a, b in us]
    out = []
    i = 0
    while i < len(us):
        hit = None
        for n in range(min(max_n, len(us) - i), 0, -1):
            key = tuple(toks[i:i + n])
            v = forms.get(key)
            if v is not None and v[0] >= min_rate and v[1] >= min_occ:
                hit = (us[i][0], us[i + n - 1][1], v[0], n)
                break
        if hit:
            out.append(hit[:3])
            i += hit[3]
        else:
            i += 1
    return out


def add_gazetteer(spans, text, forms, min_rate):
    """Add dictionary matches that do not overlap NER spans."""
    if min_rate is None or min_rate > 1:
        return spans
    occupied = np.zeros(len(text) + 1, dtype=bool)
    for s, e, _ in spans:
        occupied[s:e] = True
    out = list(spans)
    for s, e, r in gazetteer_matches(text, forms, min_rate):
        if not occupied[s:e].any():
            out.append((s, e, float(r)))
            occupied[s:e] = True
    return sorted(out)
