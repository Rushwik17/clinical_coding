"""Step 8 - evaluation in the assignment's format (same metrics as report.pdf).

    python scripts/08_evaluate.py --split test

  Entity Recognition : exact-span P / R / F1   (+ lenient overlap F1 for analysis)
  Concept Linking    : accuracy on exactly-matched spans, SNOMED CT id and UMLS CUI
  End-to-End         : P / R / F1 where span AND id must match (SNOMED and CUI)
Also: metrics without abstention, a breakdown by source (NER vs gazetteer),
and recall on gold mentions that are negated vs affirmed (negation determined
by the rule engine on the gold span, since the dataset has no negation labels).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from common import DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, find_sections, notes_for, read_jsonl, section_at
from negation import RuleAssertion
from pipeline import prf

REPORT = {  # numbers from report.pdf for comparison
    "A  Encoder+Linker (SNOMED)": (0.8079, 0.5193, None, 0.4196),
    "C  Full UMLS pipeline": (0.8137, 0.5660, 0.6096, 0.4965),
}


def overlap_f1(gold, pred):
    g_by, p_by = defaultdict(list), defaultdict(list)
    for n, s, e in gold:
        g_by[n].append((s, e))
    for n, s, e in pred:
        p_by[n].append((s, e))
    tp_p = sum(any(s < ge and gs < e for gs, ge in g_by[n]) for n, s, e in pred)
    tp_g = sum(any(s < pe and ps < e for ps, pe in p_by[n]) for n, s, e in gold)
    p = tp_p / max(1, len(pred))
    r = tp_g / max(1, len(gold))
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--pred", default=None)
    a = ap.parse_args()
    out = Path(a.out_dir)
    pred_path = a.pred or out / "predictions" / f"{a.split}.jsonl"
    code2cui = json.loads((out / "index/snomed_to_cui.json").read_text())
    texts, ann = notes_for(a.data_dir, a.out_dir, a.split)

    G = [(r.note_id, int(r.start), int(r.end), str(r.concept_id)) for r in ann.itertuples()]
    P = []
    for row in read_jsonl(pred_path):
        for e in row["entities"]:
            P.append((row["note_id"], int(e["start"]), int(e["end"]), e.get("snomed_id") or "",
                      e.get("cui") or "", e.get("snomed_id_raw") or "", e.get("source", "ner"),
                      bool(e.get("negated", False))))

    gs = {(n, s, e) for n, s, e, _ in G}
    ps = {(n, s, e) for n, s, e, *_ in P}
    gmap = {(n, s, e): c for n, s, e, c in G}
    pmap = {(p[0], p[1], p[2]): p for p in P}
    common = gs & ps

    ner = prf(gs, ps)
    ner_len = overlap_f1(gs, ps)
    acc_sn = sum(pmap[k][3] == gmap[k] for k in common) / max(1, len(common))
    acc_sn_raw = sum(pmap[k][5] == gmap[k] for k in common) / max(1, len(common))
    acc_cui = sum(bool(pmap[k][4]) and pmap[k][4] == code2cui.get(gmap[k]) for k in common) / max(1, len(common))
    e2e_sn = prf({(n, s, e, c) for n, s, e, c in G}, {(p[0], p[1], p[2], p[3]) for p in P if p[3]})
    e2e_sn_raw = prf({(n, s, e, c) for n, s, e, c in G}, {(p[0], p[1], p[2], p[5]) for p in P if p[5]})
    gc = {(n, s, e, code2cui.get(c, "")) for n, s, e, c in G if code2cui.get(c)}
    e2e_cui = prf(gc, {(p[0], p[1], p[2], p[4]) for p in P if p[4]})

    print(f"Split: {a.split} | gold entities {len(G)} | predicted entities {len(P)}\n")
    print("Entity Recognition (exact span)")
    print(f"  Precision {ner[0]:.4f}  Recall {ner[1]:.4f}  F1 {ner[2]:.4f}")
    print(f"  (lenient overlap: P {ner_len[0]:.4f} R {ner_len[1]:.4f} F1 {ner_len[2]:.4f})\n")
    print("Concept Linking (on exactly matched spans)")
    print(f"  Accuracy SNOMED CT id : {acc_sn:.4f}   (no abstention: {acc_sn_raw:.4f})")
    print(f"  Accuracy UMLS CUI     : {acc_cui:.4f}\n")
    print("End-to-End (span + id)")
    print(f"  SNOMED : P {e2e_sn[0]:.4f}  R {e2e_sn[1]:.4f}  F1 {e2e_sn[2]:.4f}")
    print(f"  SNOMED (no abstention): P {e2e_sn_raw[0]:.4f}  R {e2e_sn_raw[1]:.4f}  F1 {e2e_sn_raw[2]:.4f}")
    print(f"  CUI    : P {e2e_cui[0]:.4f}  R {e2e_cui[1]:.4f}  F1 {e2e_cui[2]:.4f}\n")

    # ---- by source -------------------------------------------------------
    for src in ("ner", "gazetteer"):
        sub = {(p[0], p[1], p[2]) for p in P if p[6] == src}
        if sub:
            tp = len(sub & gs)
            print(f"  spans from {src:9s}: {len(sub):6d} | span precision {tp / len(sub):.4f}")

    # ---- negation breakdown (rule-tagged gold mentions) ---------------------
    ra = RuleAssertion()
    secs = {n: find_sections(t) for n, t in texts.items()}
    neg_g, aff_g = set(), set()
    for n, s, e, c in G:
        tag = ra(texts[n], s, e, section_at(secs[n], s))
        (neg_g if tag["rule_negated"] else aff_g).add((n, s, e, c))
    pe = {(p[0], p[1], p[2], p[3]) for p in P if p[3]}
    pspan = {(p[0], p[1], p[2]) for p in P}
    print("\nNegation breakdown (gold mentions tagged by the rule engine)")
    for name, sub in (("negated", neg_g), ("affirmed", aff_g)):
        if sub:
            r_span = sum((n, s, e) in pspan for n, s, e, _ in sub) / len(sub)
            r_e2e = len(sub & pe) / len(sub)
            print(f"  {name:9s} gold {len(sub):6d} | span recall {r_span:.4f} | e2e recall {r_e2e:.4f}")
    agree = [pmap[(n, s, e)][7] for n, s, e, _ in neg_g if (n, s, e) in pmap]
    if agree:
        print(f"  pipeline flags {sum(agree) / len(agree):.4f} of rule-negated matched gold spans as negated")

    print("\nComparison with report.pdf (NER F1 | link acc SNOMED | link acc CUI | E2E F1)")
    for k, v in REPORT.items():
        print(f"  {k:28s} {v[0]:.4f} | {v[1]:.4f} | {v[2] if v[2] else '  -   '} | {v[3]:.4f}")
    label = "look_back_ner " + Path(pred_path).parent.name
    print(f"  {label:28s} {ner[2]:.4f} | {acc_sn:.4f} | {acc_cui:.4f} | {e2e_sn[2]:.4f} (CUI {e2e_cui[2]:.4f})")
    print("  NOTE: report numbers may come from a held-out slice of the training notes; these are on the "
          f"official {a.split} notes.")

    res = {"ner": ner, "ner_lenient": ner_len, "link_acc_snomed": acc_sn, "link_acc_snomed_raw": acc_sn_raw,
           "link_acc_cui": acc_cui, "e2e_snomed": e2e_sn, "e2e_snomed_raw": e2e_sn_raw, "e2e_cui": e2e_cui}
    # metrics go next to the evaluated predictions (outputs/predictions/ by default,
    # outputs/predictions_<linker>/ for the alternative linkers)
    (Path(pred_path).parent / f"metrics_{a.split}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
