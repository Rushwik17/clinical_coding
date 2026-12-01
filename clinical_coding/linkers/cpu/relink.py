"""Stage 10 - re-link a pipeline's predicted mentions with the CPU linker (no neural network).

Run from a pipeline root (look_back_ner/, normal_ner/, span_ner/ or crf_ner/):

    python ../linkers/cpu/relink.py                  # no neural network, CPU only
    python scripts/08_evaluate.py --split test --pred outputs/predictions_cpu/test.jsonl

NER, gazetteer and negation are NOT re-run: the mentions (spans, sources,
assertion flags) are read from stage 7's outputs/predictions/{dev,test}.jsonl
and only the concept fields are replaced (snomed_id, snomed_id_raw, cui,
link_score, concept_name, semantic_tag, snomed_postcoordinated).  So the
comparison with the shared linker is on exactly the same mentions.

  1. train the ranker out-of-fold on outputs/linker/train_cands.jsonl
     (cached in outputs/cpu_linker/ranker.pkl; --retrain to redo)
  2. tune the abstention threshold tau on the dev notes' predicted mentions
     (outputs/predictions/dev.jsonl, from `07_run_pipeline.py --split dev`),
     dictionary and context counts from the train folds only
  3. link the test mentions (dictionary and context counts from train + dev,
     as stage 7 does) and write outputs/predictions_<linker>/test.jsonl/.csv
     plus tuned.json with tau and the dev scores
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--linker", default="cpu", choices=["cpu"], help="names the output folder predictions_<linker>/")
ap.add_argument("--scripts-dir", default="scripts", help="the pipeline's scripts/ (default: ./scripts)")
ap.add_argument("--out-dir", default=None, help="default: <pipeline>/outputs")
ap.add_argument("--data-dir", default=None, help="default: clinical_coding/Data")
ap.add_argument("--test-data-dir", default=None,
                help="notes of the split to write, if not --data-dir (e.g. ../Data_Radiology/pipeline)")
ap.add_argument("--pred-name", default="predictions",
                help="stage-7 folder to re-link; output goes to <pred-name>_<linker>/")
ap.add_argument("--split", default="test", choices=["test", "dev"], help="split to write (dev is always used for tau)")
ap.add_argument("--tau", type=float, default=None, help="fixed abstention threshold instead of tuning it on dev")
ap.add_argument("--retrain", action="store_true", help="refit the ranker even if a cached one exists")
ap.add_argument("--n-cand", type=int, default=24)
ap.add_argument("--limit-notes", type=int, default=0, help=argparse.SUPPRESS)  # smoke tests
a = ap.parse_args()
sys.path.insert(0, str(Path(a.scripts_dir).resolve()))
_LINKERS = Path(__file__).resolve().parent.parent  # clinical_coding/linkers
for _d in ("cpu", "sapbert_ce"):
    sys.path.append(str(_LINKERS / _d))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import (DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, find_sections, load_splits, notes_for,  # noqa: E402
                    read_jsonl, write_jsonl)
from linking import mention_record  # noqa: E402
from negation import postcoordinate  # noqa: E402

from cpu_features import CPUFeatures  # noqa: E402
from gbdt_common import ContextCounts, fit_ranker, load_concepts_for, pick  # noqa: E402

T0 = time.time()


def log(*x):
    print(f"[{time.time() - T0:6.0f}s]", *x, flush=True)


OUT = Path(a.out_dir or DEFAULT_OUT_DIR)
DATA = a.data_dir or DEFAULT_DATA_DIR
TAUS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CSV_COLS = ["note_id", "start", "end", "text", "snomed_id", "cui", "concept_name", "semantic_tag",
            "link_score", "ner_conf", "source", "assertion", "negated", "neg_cue", "negation_score",
            "intrinsic_negative", "historical", "hypothetical", "possible", "family",
            "snomed_postcoordinated", "snomed_id_raw", "section"]


def prf(gold: set, pred: set):
    tp = len(gold & pred)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


class AltLinker:
    def __init__(self, kind: str):
        self.kind = kind
        self.concepts = load_concepts_for(str(OUT))
        log("counting context words / sections per code and fold")
        self.counts = ContextCounts(DATA, str(OUT), self.concepts)
        self.feat = CPUFeatures(str(OUT), self.concepts, self.counts, a.n_cand, log)
        self.model = None

    def train(self, folds):
        import sklearn
        path = OUT / "cpu_linker" / "ranker.pkl"
        ver = path.with_name("sklearn_version.txt")
        if path.exists() and not a.retrain and ver.exists() and ver.read_text().strip() == sklearn.__version__:
            self.model = pickle.loads(path.read_bytes())  # our own file
            log(f"loaded cached ranker {path}")
            return
        train = read_jsonl(OUT / "linker" / "train_cands.jsonl")
        for r in train:
            r.pop("cands", None)  # stored SapBERT candidates are not used
        Xs, ys = [], []
        for f in folds:  # out-of-fold: fold f only sees dictionary/context counts of the other folds
            sub = [r for r in train if r["fold"] == f]
            (X, y, _), cl = self.feat.build(sub, [g for g in folds if g != f])
            Xs.append(X)
            ys.append(y)
            log(f"fold {f}: {len(sub)} mentions, {len(X):,} candidate rows, "
                f"gold in candidates {np.mean([r['gold'] in c for r, c in zip(sub, cl)]):.4f}")
        t = time.time()
        self.model = fit_ranker(np.concatenate(Xs), np.concatenate(ys))
        log(f"ranker fitted on {sum(map(len, Xs)):,} rows in {time.time() - t:.0f}s")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(self.model))
        ver.write_text(sklearn.__version__)  # a cached ranker is only reused with the same scikit-learn

    def link(self, recs, groups):
        (X, _, gix), cl = self.feat.build(recs, groups)
        return pick(self.model, X, gix, cl), cl


def records(rows, texts):
    recs = []
    for row in rows:
        t = texts[row["note_id"]]
        secs = find_sections(t)
        for e in row["entities"]:
            recs.append(mention_record(row["note_id"], t, int(e["start"]), int(e["end"]), secs))
    return recs


def apply(rows, recs, linked, tau, code2cui, concepts):
    i = 0
    for row in rows:
        for e in row["entities"]:
            code, p = linked[i]
            assert (recs[i]["note_id"], recs[i]["start"]) == (row["note_id"], int(e["start"]))
            keep = code is not None and p >= tau
            c = concepts.get(code) if code else None
            e.update({"snomed_id_raw": code or "", "link_score": round(p, 4),
                      "snomed_id": code if keep else "", "cui": code2cui.get(code, "") if keep else "",
                      "concept_name": c["name"] if c else "", "semantic_tag": c["tag"] if c else ""})
            if "negated" in e:
                e["snomed_postcoordinated"] = postcoordinate(e["snomed_id"]) if e["negated"] else None
            i += 1
    return rows


def main():
    sp = load_splits(str(OUT))
    folds = [f"f{i}" for i in range(sp["n_folds"])]
    code2cui = json.loads((OUT / "index" / "snomed_to_cui.json").read_text())
    pred_dir = OUT / a.pred_name
    dst = OUT / (f"{a.pred_name}_{a.linker}" + ("_smoke" if a.limit_notes else ""))  # never overwrite a full run
    for need in (pred_dir / f"{a.split}.jsonl", OUT / "linker" / "train_cands.jsonl"):
        if not need.exists():
            sys.exit(f"missing {need}: run stages 1-7 of this pipeline first")

    L = AltLinker(a.linker)
    L.train(folds)
    report = {"linker": a.linker}

    # ---- dev: linking accuracy on gold spans + abstention threshold ----------------
    dev_gold = read_jsonl(OUT / "linker" / "dev_cands.jsonl")
    for r in dev_gold:
        r.pop("cands", None)
    (X, _, gix), cl = L.feat.build(dev_gold, folds)
    pdg = pick(L.model, X, gix, cl)
    report["dev_link_acc_gold_spans"] = float(np.mean([c == r["gold"] for (c, _), r in zip(pdg, dev_gold)]))
    report["dev_gold_in_candidates"] = float(np.mean([r["gold"] in c for r, c in zip(dev_gold, cl)]))
    log(f"dev linking accuracy on gold spans {report['dev_link_acc_gold_spans']:.4f} "
        f"(gold in candidates {report['dev_gold_in_candidates']:.4f})")

    tau = a.tau
    if tau is None:
        dtexts, dann = notes_for(DATA, str(OUT), "dev")
        gold_e2e = {(r.note_id, int(r.start), int(r.end), str(r.concept_id)) for r in dann.itertuples()}
        dev_path = OUT / "predictions" / "dev.jsonl"
        if dev_path.exists():
            drows = read_jsonl(dev_path)
            report["tau_tuned_on"] = "dev predicted mentions"
        else:
            log(f"WARNING: {dev_path} missing (run `python scripts/07_run_pipeline.py --split dev`); "
                "tuning tau on dev GOLD spans instead, which ignores false-positive spans")
            drows = [{"note_id": n, "entities": [{"start": s, "end": e} for n2, s, e, _ in sorted(gold_e2e)
                                                 if n2 == n]} for n in dtexts]
            report["tau_tuned_on"] = "dev gold spans (fallback)"
        drecs = records(drows, dtexts)
        dlinked, _ = L.link(drecs, folds)
        best = (-1.0, 0.0)
        for t in TAUS:
            pe = {(r["note_id"], r["start"], r["end"], c) for r, (c, p) in zip(drecs, dlinked) if c and p >= t}
            f = prf(gold_e2e, pe)[2]
            log(f"  dev tau {t:<4}: E2E SNOMED F1 {f:.4f}")
            if f > best[0]:
                best = (f, t)
        report["dev_e2e_f1"], tau = best
        log(f"best dev E2E F1 {best[0]:.4f} at tau {tau}")
    report["abstain_tau"] = tau

    # ---- link the requested split ------------------------------------------------
    groups = folds + (["dev"] if a.split == "test" else [])
    texts, _ = notes_for(a.test_data_dir or DATA, str(OUT), a.split)
    rows = read_jsonl(pred_dir / f"{a.split}.jsonl")
    if a.limit_notes:
        rows = rows[:a.limit_notes]
    recs = records(rows, texts)
    log(f"linking {len(recs)} {a.split} mentions from {pred_dir / f'{a.split}.jsonl'}")
    linked, _ = L.link(recs, groups)
    rows = apply(rows, recs, linked, tau, code2cui, L.concepts)

    write_jsonl(dst / f"{a.split}.jsonl", rows)
    flat = [{"note_id": r["note_id"], **e} for r in rows for e in r["entities"]]
    pd.DataFrame(flat).reindex(columns=CSV_COLS).to_csv(dst / f"{a.split}.csv", index=False)
    (dst / "tuned.json").write_text(json.dumps(report, indent=1))
    log(f"wrote {len(flat)} entities to {dst}/{a.split}.jsonl/.csv  ({json.dumps(report)})")
    print(f"next: python scripts/08_evaluate.py --split {a.split} --pred {dst / f'{a.split}.jsonl'}")


if __name__ == "__main__":
    main()
