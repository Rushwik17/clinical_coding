"""End-to-end building blocks shared by 06_tune_on_dev.py and 07_run_pipeline.py."""
from __future__ import annotations

import numpy as np

from common import find_sections, progress
from linking import choose, concept_text, mention_record  # noqa: F401
from spanner import add_gazetteer, decode_spans


def ner_unit_probs(ens, texts: dict):
    """note_id -> (units, [per-model span probs P[unit, width]])  (cached so subsets can be compared)."""
    cache = {}
    for nid, text in progress(texts.items(), "NER (notes)", total=len(texts), unit="note"):
        us, _, per = ens.unit_probs(text)
        cache[nid] = (us, per)
    return cache


def spans_from_cache(cache, texts, members, gaz_forms=None, gaz_rate=None, thr=0.5):
    out = {}
    for nid, (us, per) in cache.items():
        avg = np.mean([per[i] for i in members], axis=0) if len(us) else np.zeros((0, 1))
        spans = [(s, e, c, "ner") for s, e, c in decode_spans(us, avg, thr)]
        if gaz_forms is not None and gaz_rate is not None:
            base = [(s, e, c) for s, e, c, _ in spans]
            added = add_gazetteer(base, texts[nid], gaz_forms, gaz_rate)
            ner_set = {(s, e) for s, e, _ in base}
            spans = [(s, e, c, "ner" if (s, e) in ner_set else "gazetteer") for s, e, c in added]
        out[nid] = spans
    return out


def build_records(spans_by_note, texts):
    recs = []
    for nid, spans in spans_by_note.items():
        secs = find_sections(texts[nid])
        for s, e, conf, src in spans:
            recs.append(mention_record(nid, texts[nid], s, e, secs, ner_conf=round(float(conf), 4),
                                       source=src))
    return recs


def attach_candidates(recs, gen, reranker, concepts, n_cand):
    """Fill rec['cands'] and rec['ce'] in place (deduplicated by span)."""
    todo = [r for r in recs if "cands" not in r]
    cands = gen.generate([r["text"] for r in todo])
    for r, c in zip(todo, cands):
        r["cands"] = c
    if reranker is not None:
        ce = reranker.score(todo, concepts, n_cand)
        for r, s in zip(todo, ce):
            r["ce"] = s


def link_records(recs, fusion, tau, code2cui, concepts):
    for r in recs:
        code, conf = choose(r.get("cands", []), r.get("ce"), fusion)
        r["snomed_id_raw"] = code or ""
        r["link_score"] = round(conf, 4)
        keep = code is not None and conf >= tau
        r["snomed_id"] = code if keep else ""
        r["cui"] = code2cui.get(code, "") if keep else ""
        c = concepts.get(code) if code else None
        r["concept_name"] = c["name"] if c else ""
        r["semantic_tag"] = c["tag"] if c else ""
    return recs


def prf(gold: set, pred: set):
    tp = len(gold & pred)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f
