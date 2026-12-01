"""Step 3 - train the CRF NER model (CPU only, no GPU).

    python scripts/03_train_crf_ner.py --output-dir outputs/ner/crf
    python scripts/03_train_crf_ner.py --output-dir outputs/ner/crf --grid      # pick c1/c2 on dev
    python scripts/03_train_crf_ner.py --output-dir outputs/ner/crf_nodict --no-dictionary

Low-compute replacement for the BERT NER of look_back_ner / normal_ner (see crf.py).
Train notes in fold k get dictionary features from a dictionary built on the
other folds only; dev notes from all train folds (as in 06_tune_on_dev.py).
The model is selected by exact-span F1 on the dev notes, decoded exactly as the
pipeline decodes it.
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import sklearn_crfsuite

from common import DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, load_splits, notes_for, progress, units
from crf import CONFIG_NAME, MODEL_NAME, marginals_to_array, note_features, unit_labels
from decode import decode_units
from linking import MentionDictionary


def strip_dict(x):
    return [{k: v for k, v in f.items() if not k.startswith(("dict", "urate"))} for f in x]


def build(split, a, sp, train_folds, use_dict):
    texts, ann = notes_for(a.data_dir, a.out_dir, split)
    spans = {}
    for r in ann.itertuples():
        spans.setdefault(r.note_id, []).append((int(r.start), int(r.end)))
    forms_cache = {}

    def forms_for(nid):
        fold = sp["fold_of"][nid] if split == "train" else "dev"
        if fold not in forms_cache:
            groups = [g for g in train_folds if g != fold]
            forms_cache[fold] = MentionDictionary(Path(a.out_dir) / "mention_dict.json", groups).gazetteer_forms()
        return forms_cache[fold]

    X, Y, meta = [], [], []
    for nid, text in progress(texts.items(), f"features {split}", total=len(texts), unit="note"):
        us = units(text)
        if not us:
            continue
        x = note_features(text, forms_for(nid), us)
        X.append(x if use_dict else strip_dict(x))
        Y.append(unit_labels(us, spans.get(nid, [])))
        meta.append((nid, text, us, set(spans.get(nid, []))))
    return X, Y, meta


def dev_f1(crf, Xd, meta):
    tp = n_pred = n_gold = 0
    for x, (nid, text, us, gold) in zip(Xd, meta):
        up = marginals_to_array(crf.predict_marginals_single(x))
        pred = {(s, e) for s, e, _ in decode_units(text, us, up)}
        tp += len(pred & gold)
        n_pred += len(pred)
        n_gold += len(gold)
    p = tp / max(1, n_pred)
    r = tp / max(1, n_gold)
    return p, r, 2 * p * r / max(1e-9, p + r)


_G = {}


def _fit(args):
    c1, c2, max_it = args
    t = time.time()
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_it,
                               all_possible_transitions=True)
    crf.fit(_G["X"], _G["Y"])
    p, r, f = dev_f1(crf, _G["Xd"], _G["meta"])
    return c1, c2, (p, r, f), time.time() - t, crf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--c1", type=float, default=0.25)
    ap.add_argument("--c2", type=float, default=0.05)
    ap.add_argument("--max-iterations", type=int, default=200)
    ap.add_argument("--grid", action="store_true", help="c1 x c2 grid on dev, one CPU process per point")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-dictionary", action="store_true", help="ablation: no dictionary features")
    ap.add_argument("--limit-notes", type=int, default=0, help=argparse.SUPPRESS)  # smoke tests
    a = ap.parse_args()
    use_dict = not a.no_dictionary
    sp = load_splits(a.out_dir)
    train_folds = [f"f{i}" for i in range(sp["n_folds"])]

    X, Y, _ = build("train", a, sp, train_folds, use_dict)
    Xd, _, meta = build("dev", a, sp, train_folds, use_dict)
    if a.limit_notes:
        X, Y, Xd, meta = X[:a.limit_notes], Y[:a.limit_notes], Xd[:2], meta[:2]
    print(f"train notes {len(X)} ({sum(map(len, X))} units) | dev notes {len(Xd)}", flush=True)
    _G.update(X=X, Y=Y, Xd=Xd, meta=meta)

    points = (list(itertools.product([0.01, 0.05, 0.1, 0.25], [0.01, 0.05, 0.1]))
              if a.grid else [(a.c1, a.c2)])
    jobs = [(c1, c2, a.max_iterations) for c1, c2 in points]
    if len(jobs) > 1:
        with Pool(min(a.workers, len(jobs))) as pool:  # fork: workers share the features
            results = list(progress(pool.imap_unordered(_fit, jobs), "CRF grid", total=len(jobs)))
    else:
        print(f"training CRF c1={a.c1} c2={a.c2} (single CPU core, a few minutes)", flush=True)
        results = [_fit(jobs[0])]
    for c1, c2, (p, r, f), dt, _ in sorted(results, key=lambda x: (x[0], x[1])):
        print(f"c1={c1:<5} c2={c2:<5} dev P {p:.4f} R {r:.4f} F1 {f:.4f}  ({dt / 60:.1f} min)")
    c1, c2, (p, r, f), dt, crf = max(results, key=lambda x: x[2][2])

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / MODEL_NAME, "wb") as fh:
        pickle.dump(crf, fh)
    cfg = {"model": "crf", "c1": c1, "c2": c2, "max_iterations": a.max_iterations,
           "use_dictionary": use_dict, "dev_precision": p, "dev_recall": r, "dev_f1": f,
           "train_minutes": round(dt / 60, 2), "n_features": len(crf.state_features_)}
    (out / CONFIG_NAME).write_text(json.dumps(cfg, indent=1))
    print(f"best c1={c1} c2={c2}: dev exact-span P {p:.4f} R {r:.4f} F1 {f:.4f} -> {out}")


if __name__ == "__main__":
    main()
