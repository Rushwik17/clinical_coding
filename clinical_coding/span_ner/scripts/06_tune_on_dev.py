"""Step 6 - tune everything that is not learned by gradient descent, on DEV notes only.

    python scripts/06_tune_on_dev.py --ner-models outputs/ner/bioclinicalbert outputs/ner/biomedbert

  0. span-score threshold                     (dev exact-span F1, jointly with 1.)

  1. which NER models to ensemble            (dev exact-span F1)
  2. fusion weights reranker vs dictionary   (dev linking accuracy on gold spans)
  3. gazetteer annotation-rate threshold     (dev end-to-end F1)
  4. link-confidence abstention threshold    (dev end-to-end F1)
Writes outputs/tuned.json, used by 07_run_pipeline.py. Single GPU is enough.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from common import DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, load_splits, notes_for, progress, read_jsonl
from linking import (DEFAULT_FUSION, FEATURES, CandidateGenerator, MentionDictionary, Reranker,
                     load_concepts)
from spanner import NEREnsemble
from pipeline import (attach_candidates, build_records, link_records, ner_unit_probs, prf,
                      spans_from_cache)


def fusion_grid(recs, use_ce: bool):
    R = len(recs)
    N = max(len(r["cands"]) for r in recs)
    F = np.zeros((R, N, len(FEATURES)), dtype=np.float32)
    CE = np.zeros((R, N), dtype=np.float32)
    mask = np.full((R, N), -1e9, dtype=np.float32)
    gold = np.full(R, -1)
    for i, r in enumerate(recs):
        for j, c in enumerate(r["cands"]):
            F[i, j] = [c[k] for k in FEATURES]
            if c["code"] == r["gold"]:
                gold[i] = j
        n_valid = len(r["ce"]) if use_ce else len(r["cands"])
        mask[i, :n_valid] = 0
        if use_ce:
            CE[i, :len(r["ce"])] = r["ce"]
    fi = {k: i for i, k in enumerate(FEATURES)}

    def acc(w):
        s = mask + (w.get("ce", 0) * CE if use_ce else 0)
        for k, v in w.items():
            if k != "ce" and v:
                s = s + v * F[:, :, fi[k]]
        return float((s.argmax(1) == gold).mean())

    report = {
        "dictionary_then_sapbert": acc({"dict_prob": 10, "dict_logcnt": 1, "sap": 1}),
        "sapbert_only": acc({"sap": 1}),
    }
    if use_ce:
        report["reranker_only"] = acc({"ce": 1})
    grid = {"dict_prob": [0, 1, 2, 4, 8, 16], "dict_logcnt": [0, 0.5, 1, 2, 4], "sap": [0, 2, 5, 10],
            "fuzzy": [0, 1, 2, 4], "prior": [0, 0.25, 0.5]}
    best, best_w = -1, None
    n_grid = int(np.prod([len(v) for v in grid.values()]))
    for vals in progress(itertools.product(*grid.values()), "fusion-weight grid", total=n_grid):
        w = dict(zip(grid.keys(), vals))
        w["ce"] = 1.0 if use_ce else 0.0
        if not use_ce and not any(vals):
            continue
        a = acc(w)
        if a > best:
            best, best_w = a, w
    report["fused_best"] = best
    report["gold_in_candidates"] = float((gold >= 0).mean())
    return best_w, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--ner-models", nargs="+", required=True)
    ap.add_argument("--reranker", default=None, help="default outputs/reranker ('none' to disable)")
    ap.add_argument("--sapbert", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
    ap.add_argument("--n-cand", type=int, default=24)
    a = ap.parse_args()
    out = Path(a.out_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sp = load_splits(a.out_dir)
    train_groups = [f"f{i}" for i in range(sp["n_folds"])]
    concepts = load_concepts(str(out / "index"))
    code2cui = json.loads((out / "index/snomed_to_cui.json").read_text())

    rr_path = a.reranker or str(out / "reranker")
    reranker = None if rr_path == "none" or not Path(rr_path).exists() else Reranker(rr_path, device)
    if reranker is not None and (Path(rr_path) / "rerank_config.json").exists():
        a.n_cand = json.loads((Path(rr_path) / "rerank_config.json").read_text())["n_cand"]

    # ---- 2. fusion on dev gold spans ------------------------------------
    dev_gold_recs = read_jsonl(out / "linker/dev_cands.jsonl")
    if reranker is not None:
        ce = reranker.score(dev_gold_recs, concepts, a.n_cand)
        for r, s in zip(dev_gold_recs, ce):
            r["ce"] = s
    fusion, link_report = fusion_grid(dev_gold_recs, reranker is not None)
    print("dev linking accuracy on gold spans:", json.dumps(link_report, indent=1))
    print("fusion weights:", fusion)

    # ---- 1. NER ensemble subset -----------------------------------------
    texts, ann = notes_for(a.data_dir, a.out_dir, "dev")
    gold_spans = {(r.note_id, int(r.start), int(r.end)) for r in ann.itertuples()}
    gold_e2e = {(r.note_id, int(r.start), int(r.end), str(r.concept_id)) for r in ann.itertuples()}
    md = MentionDictionary(out / "mention_dict.json", train_groups)
    ens = NEREnsemble(a.ner_models, device, forms=md.gazetteer_forms())
    cache = ner_unit_probs(ens, texts)
    best_m, best_f, best_thr = None, -1, 0.5
    for k in range(1, len(a.ner_models) + 1):
        for members in itertools.combinations(range(len(a.ner_models)), k):
            for thr in [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]:
                sp_ = spans_from_cache(cache, texts, list(members), thr=thr)
                pred = {(n, s, e) for n, lst in sp_.items() for s, e, *_ in lst}
                p, r, f = prf(gold_spans, pred)
                print(f"NER members {[Path(a.ner_models[i]).name for i in members]} thr {thr}: "
                      f"P {p:.4f} R {r:.4f} F1 {f:.4f}")
                if f > best_f:
                    best_f, best_m, best_thr = f, list(members), thr
    print(f"best NER: members {best_m} span threshold {best_thr} dev F1 {best_f:.4f}")
    del ens
    torch.cuda.empty_cache()

    # ---- 3+4. gazetteer + abstention on dev e2e ---------------------------
    forms = md.gazetteer_forms()
    gen = CandidateGenerator(str(out / "index"), a.sapbert, device, md)
    rates = [None, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    span_sets = {rt: spans_from_cache(cache, texts, best_m, forms, rt, best_thr) for rt in rates}
    all_recs = {}
    for rt, sp_ in span_sets.items():
        for r in build_records(sp_, texts):
            all_recs.setdefault((r["note_id"], r["start"], r["end"]), r)
    recs = list(all_recs.values())
    attach_candidates(recs, gen, reranker, concepts, a.n_cand)
    link_records(recs, fusion, 0.0, code2cui, concepts)
    by_key = {(r["note_id"], r["start"], r["end"]): r for r in recs}

    best = (-1, None, None)
    for rt, sp_ in progress(span_sets.items(), "gazetteer x abstention grid", total=len(span_sets)):
        keys = [(n, s, e) for n, lst in sp_.items() for s, e, *_ in lst]
        p, r, f = prf(gold_spans, set(keys))
        for tau in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            pe = {(k[0], k[1], k[2], by_key[k]["snomed_id_raw"]) for k in keys
                  if by_key[k]["snomed_id_raw"] and by_key[k]["link_score"] >= tau}
            ep, er, ef = prf(gold_e2e, pe)
            if tau == 0.0:
                tqdm.write(f"gazetteer rate {rt}: NER F1 {f:.4f} | E2E P {ep:.4f} R {er:.4f} F1 {ef:.4f}")
            if ef > best[0]:
                best = (ef, rt, tau)
    print(f"best dev E2E F1 {best[0]:.4f} with gazetteer rate {best[1]} and abstention tau {best[2]}")

    tuned = {"ner_models": [a.ner_models[i] for i in best_m], "span_threshold": best_thr,
             "gazetteer_rate": best[1],
             "abstain_tau": best[2], "fusion": fusion, "n_cand": a.n_cand,
             "reranker": rr_path if reranker is not None else None, "sapbert": a.sapbert,
             "dev_linking": link_report, "dev_ner_f1": best_f, "dev_e2e_f1": best[0]}
    (out / "tuned.json").write_text(json.dumps(tuned, indent=1))
    print(f"wrote {out / 'tuned.json'}")


if __name__ == "__main__":
    main()
