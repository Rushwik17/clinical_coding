"""Step 1 - splits, gold files and the out-of-fold mention dictionary (CPU only).

Outputs (in outputs/):
  splits.json            train / dev note ids (dev = 10% of the official training
                         notes, used for early stopping and tuning) + folds
  gold/{train,dev,test}.jsonl
  mention_dict.json      per-group surface-form -> code counts, plus how often
                         each form occurs in the text and how often it is annotated
                         (annotation rate, used by the gazetteer)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from common import (DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, load_raw, norm, progress, split_ids, unit_strings,
                    units, write_jsonl)


def gold_rows(notes, ann):
    by = defaultdict(list)
    for r in ann.itertuples():
        by[r.note_id].append({"start": int(r.start), "end": int(r.end), "text": r.text,
                              "snomed_id": str(r.concept_id)})
    return [{"note_id": nid, "entities": sorted(by.get(nid, []), key=lambda x: x["start"])}
            for nid in sorted(notes.note_id)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--dev-frac", type=float, default=0.1)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-n", type=int, default=8, help="max units of a gazetteer form")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tr_notes, tr_ann = load_raw(a.data_dir, "train")
    te_notes, te_ann = load_raw(a.data_dir, "test")
    train_ids, dev_ids = split_ids(tr_notes.note_id.tolist(), a.dev_frac, a.seed)
    fold_of = {nid: f"f{i % a.n_folds}" for i, nid in enumerate(train_ids)}
    for nid in dev_ids:
        fold_of[nid] = "dev"
    (out / "splits.json").write_text(json.dumps(
        {"train": train_ids, "dev": dev_ids, "test": sorted(te_notes.note_id),
         "fold_of": fold_of, "n_folds": a.n_folds}, indent=1))
    print(f"train notes {len(train_ids)} | dev notes {len(dev_ids)} | test notes {len(te_notes)}")

    tr_set, dev_set = set(train_ids), set(dev_ids)
    write_jsonl(out / "gold/train.jsonl", gold_rows(tr_notes[tr_notes.note_id.isin(tr_set)],
                                                     tr_ann[tr_ann.note_id.isin(tr_set)]))
    write_jsonl(out / "gold/dev.jsonl", gold_rows(tr_notes[tr_notes.note_id.isin(dev_set)],
                                                   tr_ann[tr_ann.note_id.isin(dev_set)]))
    write_jsonl(out / "gold/test.jsonl", gold_rows(te_notes, te_ann))

    # ---- per-group dictionary -------------------------------------------
    groups = sorted(set(fold_of.values()))
    codes = {g: defaultdict(Counter) for g in groups}
    occ = {g: Counter() for g in groups}
    ann_cnt = {g: Counter() for g in groups}
    for r in tr_ann.itertuples():
        f = norm(r.text)
        if f:
            codes[fold_of[r.note_id]][f][str(r.concept_id)] += 1

    # how often does each form appear in the text, and how often is that
    # exact occurrence annotated?
    forms_by_key = {}
    for g in groups:
        for f in codes[g]:
            k = unit_strings(f)
            if k and len(k) <= a.max_n:
                forms_by_key[k] = f
    gold_spans = defaultdict(set)
    for r in tr_ann.itertuples():
        gold_spans[r.note_id].add((int(r.start), int(r.end)))
    for nid, text in progress(zip(tr_notes.note_id, tr_notes.text), "counting surface forms",
                              total=len(tr_notes), unit="note"):
        g = fold_of[nid]
        us = units(text)
        toks = [text[s:e].lower() for s, e in us]
        for i in range(len(us)):
            for n in range(1, min(a.max_n, len(us) - i) + 1):
                f = forms_by_key.get(tuple(toks[i:i + n]))
                if f is None:
                    continue
                occ[g][f] += 1
                if (us[i][0], us[i + n - 1][1]) in gold_spans[nid]:
                    ann_cnt[g][f] += 1

    obj = {"codes": {g: {f: dict(c) for f, c in codes[g].items()} for g in groups},
           "occ": {g: dict(occ[g]) for g in groups},
           "ann": {g: dict(ann_cnt[g]) for g in groups}}
    (out / "mention_dict.json").write_text(json.dumps(obj))
    n_forms = len({f for g in groups for f in codes[g]})
    print(f"dictionary: {n_forms} surface forms over groups {groups}")

    # quick sanity number: dictionary-only linking accuracy on dev gold spans
    from linking import MentionDictionary
    md = MentionDictionary(out / "mention_dict.json", [g for g in groups if g != "dev"])
    dev = tr_ann[tr_ann.note_id.isin(dev_set)]
    hit = sum(1 for r in dev.itertuples()
              if (c := md.lookup(r.text)) and c.most_common(1)[0][0] == str(r.concept_id))
    print(f"dictionary-only linking accuracy on dev gold spans: {hit / max(1, len(dev)):.4f}")


if __name__ == "__main__":
    main()
