"""Step 7 - full pipeline on the official TEST notes (or dev).

    python scripts/07_run_pipeline.py --split test

look-back span NER ensemble -> gazetteer recall boost -> candidates (dictionary +
fuzzy dictionary + SapBERT/UMLS-synonym retrieval) -> context reranker ->
fusion -> abstention -> negation/assertion -> SNOMED CT id + UMLS CUI.

Outputs (outputs/predictions/):
  {split}.jsonl   one line per note, entities with snomed_id, cui, assertion ...
  {split}.csv     flat table (Task 2 + Task 3 deliverable)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from common import (DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, find_sections, load_splits, notes_for, progress,
                    section_at, write_jsonl)
from linking import CandidateGenerator, MentionDictionary, Reranker, load_concepts
from spanner import NEREnsemble
from negation import AssertionEngine
from pipeline import attach_candidates, build_records, link_records, ner_unit_probs, spans_from_cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--pred-name", default="predictions",
                    help="output folder under outputs/, e.g. predictions_radiology with --data-dir ../Data_Radiology/pipeline")
    ap.add_argument("--no-assertion-model", action="store_true", help="rules only for negation")
    ap.add_argument("--no-gazetteer", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir)
    tuned = json.loads((out / "tuned.json").read_text())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sp = load_splits(a.out_dir)
    groups = [f"f{i}" for i in range(sp["n_folds"])] + (["dev"] if a.split == "test" else [])

    texts, _ = notes_for(a.data_dir, a.out_dir, a.split)
    concepts = load_concepts(str(out / "index"))
    code2cui = json.loads((out / "index/snomed_to_cui.json").read_text())

    print(f"[1/5] look-back span NER on {len(texts)} notes with {tuned['ner_models']}")
    md = MentionDictionary(out / "mention_dict.json", groups)
    ens = NEREnsemble(tuned["ner_models"], device, forms=md.gazetteer_forms())
    cache = ner_unit_probs(ens, texts)
    del ens
    torch.cuda.empty_cache()

    rate = None if a.no_gazetteer else tuned["gazetteer_rate"]
    spans = spans_from_cache(cache, texts, list(range(len(tuned["ner_models"]))),
                             md.gazetteer_forms(), rate, tuned.get("span_threshold", 0.5))
    recs = build_records(spans, texts)
    print(f"[2/5] {len(recs)} mentions (gazetteer rate {rate})")

    print("[3/5] candidate generation + reranking")
    gen = CandidateGenerator(str(out / "index"), tuned["sapbert"], device, md)
    reranker = Reranker(tuned["reranker"], device) if tuned.get("reranker") else None
    attach_candidates(recs, gen, reranker, concepts, tuned["n_cand"])
    link_records(recs, tuned["fusion"], tuned["abstain_tau"], code2cui, concepts)
    del gen, reranker
    torch.cuda.empty_cache()

    print("[4/5] negation / assertion")
    engine = AssertionEngine(use_model=not a.no_assertion_model, device=device)
    by_note = {}
    for r in recs:
        by_note.setdefault(r["note_id"], []).append(r)
    rows = []
    for nid in progress(sorted(texts), "negation / assertion", unit="note"):
        ents = sorted(by_note.get(nid, []), key=lambda x: x["start"])
        secs = find_sections(texts[nid])
        engine.annotate(texts[nid], ents, sections_fn=lambda p, s=secs: section_at(s, p))
        clean = []
        for e in ents:
            d = {k: v for k, v in e.items() if k not in ("cands", "ce", "left", "right", "note_id")}
            clean.append(d)
        rows.append({"note_id": nid, "entities": clean})

    print("[5/5] writing outputs")
    pred_dir = out / a.pred_name
    write_jsonl(pred_dir / f"{a.split}.jsonl", rows)
    flat = [{"note_id": r["note_id"], **e} for r in rows for e in r["entities"]]
    cols = ["note_id", "start", "end", "text", "snomed_id", "cui", "concept_name", "semantic_tag",
            "link_score", "ner_conf", "source", "assertion", "negated", "neg_cue", "negation_score",
            "intrinsic_negative", "historical", "hypothetical", "possible", "family",
            "snomed_postcoordinated", "snomed_id_raw", "section"]
    pd.DataFrame(flat).reindex(columns=cols).to_csv(pred_dir / f"{a.split}.csv", index=False)
    n_neg = sum(e.get("negated", False) for e in flat)
    print(f"wrote {len(flat)} entities ({n_neg} negated) to {pred_dir}/{a.split}.jsonl/.csv")


if __name__ == "__main__":
    main()
