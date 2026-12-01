"""CPU linker: out-of-fold context model, feature helpers and the gradient-boosted ranker.
Used by cpu_features.py and relink.py.

Context features: naive-Bayes log-likelihood ratio of the context words around the mention
given the code, P(section | code), P(semantic tag | section).  Counts are kept per group
(train folds f0..fk and dev) so training fold k only sees counts from the other folds,
like the mention dictionary of stages 1 and 4.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from common import context, find_sections, load_splits, notes_for, section_at
from linking import load_concepts

WORD = re.compile(r"[a-z][a-z0-9]+")


def ctx_words(left: str, right: str, n: int = 8) -> list[str]:
    return WORD.findall(left.lower())[-n:] + WORD.findall(right.lower())[:n]


# --------------------------------------------------------------------------
# Context counts (per group) and the out-of-fold context model
# --------------------------------------------------------------------------
class ContextCounts:
    """Context-word and section counts per code, kept separately for every
    group (train folds f0..fk and dev) so any combination can be built."""

    def __init__(self, data_dir: str, out_dir: str, concepts: dict):
        sp = load_splits(out_dir)
        self.concepts = concepts
        texts, ann = notes_for(data_dir, out_dir, "alltrain")
        secs = {n: find_sections(t) for n, t in texts.items()}
        self.word = defaultdict(lambda: defaultdict(Counter))
        self.sec = defaultdict(lambda: defaultdict(Counter))
        for r in ann.itertuples():
            g = sp["fold_of"][r.note_id]
            left, right = context(texts[r.note_id], int(r.start), int(r.end), 120)
            c = str(r.concept_id)
            self.word[g][c].update(ctx_words(left, right))
            self.sec[g][c][section_at(secs[r.note_id], int(r.start))] += 1

    def model(self, groups: list[str]) -> "ContextModel":
        return ContextModel(self, groups)


class ContextModel:
    def __init__(self, counts: ContextCounts, groups: list[str]):
        self.w, self.s = defaultdict(Counter), defaultdict(Counter)
        for g in groups:
            for c, cc in counts.word[g].items():
                self.w[c].update(cc)
            for c, cc in counts.sec[g].items():
                self.s[c].update(cc)
        self.wn = {c: sum(v.values()) for c, v in self.w.items()}
        self.sn = {c: sum(v.values()) for c, v in self.s.items()}
        self.bg = Counter()
        for v in self.w.values():
            self.bg.update(v)
        self.bgn, self.V = sum(self.bg.values()), len(self.bg) + 1
        self.ts = defaultdict(Counter)
        for c, cc in self.s.items():
            tag = counts.concepts.get(c, {}).get("tag", "")
            for sec, n in cc.items():
                self.ts[sec][tag] += n
        self.ts_n = {sec: sum(v.values()) for sec, v in self.ts.items()}

    def word_llr(self, c: str, words: list[str]) -> float:
        if c not in self.w or not words:
            return 0.0
        a, n, s = 0.1, self.wn[c], 0.0
        for w in words:
            s += (math.log((self.w[c][w] + a) / (n + a * self.V))
                  - math.log((self.bg[w] + a) / (self.bgn + a * self.V)))
        return s / len(words)

    def sec_logp(self, c: str, sec: str) -> float:
        if c not in self.s:
            return -5.0
        return math.log((self.s[c][sec] + 0.5) / (self.sn[c] + 25.0))

    def tag_sec(self, tag: str, sec: str) -> float:
        d = self.ts.get(sec)
        if not d:
            return -3.0
        return math.log((d[tag] + 0.5) / (self.ts_n[sec] + 15.0))

    def seen(self, c: str) -> bool:
        return c in self.w


def _gaps(lst, keys):
    for k in keys:
        mx = max((f[k] for _, f in lst), default=0.0)
        for _, f in lst:
            f[k.split("_")[0] + "_gap"] = f[k] - mx


def _pack(rows, labels, gix, n_feat):
    X = np.array(rows, np.float32).reshape(-1, n_feat)
    return X, np.array(labels, np.int8), np.array(gix, np.int64)


# --------------------------------------------------------------------------
# Ranker
# --------------------------------------------------------------------------
def fit_ranker(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                          random_state=0).fit(X, y)


def pick(model, X, gix, cand_lists) -> list[tuple[str | None, float]]:
    """Best candidate per mention and its probability (used for abstention)."""
    out: list[tuple[str | None, float]] = [(None, 0.0)] * len(cand_lists)
    if len(X) == 0:
        return out
    p = model.predict_proba(X)[:, 1]
    starts = np.r_[0, np.flatnonzero(np.diff(gix)) + 1]  # gix is sorted, one run per mention
    for s, e in zip(starts, np.r_[starts[1:], len(gix)]):
        j = s + int(np.argmax(p[s:e]))
        g = int(gix[s])
        out[g] = (cand_lists[g][j - s], float(p[j]))
    return out


def load_concepts_for(out_dir: str) -> dict:
    return load_concepts(str(Path(out_dir) / "index"))
