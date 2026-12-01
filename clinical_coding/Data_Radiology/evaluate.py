"""Score the pipelines on the synthetic radiology reports.

    python Data_Radiology/evaluate.py          # from clinical_coding/, after run_radiology.sh

The radiology gold is NOT exhaustive like the MIMIC gold: only diagnoses (and negated
diagnoses) are annotated, not anatomy ("liver", "kidneys"), procedures ("ultrasonography")
or other findings, which the pipelines are trained to extract. So plain precision (what
08_evaluate.py prints) is meaningless here. Reported instead:

  recall      NER exact / overlap span recall, E2E SNOMED recall (exact span + right code),
              code recall (right code anywhere overlapping the gold mention)
  link acc    SNOMED accuracy on gold mentions whose exact span was found
  disorder P  precision of predicted spans tagged (disorder) - the generator was audited for
              "no extra diagnoses", so unannotated disorders are mostly real false positives
  negation    accuracy of the predicted `negated` flag on found gold mentions
              (gold NEGATED vs PRESENT/UNCERTAIN)

Writes Data_Radiology/results.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GOLD = Path(__file__).resolve().parent / "pipeline" / "test-assertions.csv"
PIPELINES = ["span_ner", "look_back_ner", "normal_ner", "crf_ner"]
LINKERS = [("predictions_radiology", "shared (SapBERT + CE)"), ("predictions_radiology_cpu", "CPU (TF-IDF + GBDT)")]


def score(gold: pd.DataFrame, pred_path: Path) -> dict:
    P = []
    for x in open(pred_path, encoding="utf-8"):
        r = json.loads(x)
        for e in r["entities"]:
            P.append((r["note_id"], int(e["start"]), int(e["end"]), e.get("snomed_id") or "",
                      e.get("semantic_tag") or "", bool(e.get("negated", False))))
    pmap = {(n, s, e): (c, t, ng) for n, s, e, c, t, ng in P}
    by_note = {}
    for n, s, e, c, t, ng in P:
        by_note.setdefault(n, []).append((s, e, c))

    G = list(gold.itertuples())
    exact = [g for g in G if (g.note_id, g.start, g.end) in pmap]
    overlap = [g for g in G if any(s < g.end and g.start < e for s, e, _ in by_note.get(g.note_id, []))]
    e2e = [g for g in exact if pmap[(g.note_id, g.start, g.end)][0] == g.concept_id]
    code_any = [g for g in G if any(s < g.end and g.start < e and c == g.concept_id
                                    for s, e, c in by_note.get(g.note_id, []))]
    neg_ok = [pmap[(g.note_id, g.start, g.end)][2] == (g.assertion == "NEGATED") for g in exact]
    gold_spans = {(g.note_id, g.start, g.end) for g in G}
    dis = [(n, s, e) for n, s, e, c, t, _ in P if t == "disorder"]
    dis_tp = sum(k in gold_spans for k in dis)
    n = len(G)
    return {"n_gold": n, "n_pred": len(P), "ner_R": len(exact) / n, "ner_R_overlap": len(overlap) / n,
            "link_acc": len(e2e) / max(1, len(exact)), "e2e_R": len(e2e) / n, "code_R_overlap": len(code_any) / n,
            "disorder_P": dis_tp / max(1, len(dis)), "n_disorder_pred": len(dis),
            "neg_acc": sum(neg_ok) / max(1, len(neg_ok)),
            "misses": [(g.note_id, g.text, g.concept_id,
                        pmap.get((g.note_id, g.start, g.end), ("not found",))[0]) for g in G if g not in e2e]}


def main():
    gold = pd.read_csv(GOLD, dtype={"note_id": str, "concept_id": str})
    lines = [f"Synthetic radiology reports: {gold.note_id.nunique()} notes, {len(gold)} gold diagnosis mentions "
             f"({(gold.assertion == 'NEGATED').sum()} negated). Gold covers diagnoses only, so no overall precision.",
             "",
             "| NER | linker | NER R (exact / overlap) | link acc | E2E SNOMED R | code R (overlap) | disorder P | negation acc |",
             "|---|---|---|---|---|---|---|---|"]
    misses = {}
    for p in PIPELINES:
        for folder, name in LINKERS:
            f = ROOT / p / "outputs" / folder / "test.jsonl"
            if not f.exists():
                continue
            m = score(gold, f)
            misses[f"{p} / {name}"] = m.pop("misses")
            (f.parent / "metrics_radiology.json").write_text(json.dumps(m, indent=1))
            lines.append(f"| {p} | {name} | {m['ner_R']:.3f} / {m['ner_R_overlap']:.3f} | {m['link_acc']:.3f} | "
                         f"**{m['e2e_R']:.3f}** | {m['code_R_overlap']:.3f} | {m['disorder_P']:.3f} "
                         f"({m['n_disorder_pred']}) | {m['neg_acc']:.3f} |")
    lines += ["", "Misses (gold mention, gold code, predicted code) per run:", ""]
    for k, v in misses.items():
        lines.append(f"- **{k}** ({len(v)}): " + "; ".join(f"`{t}` {g}->{pc}" for _, t, g, pc in v))
    out = Path(__file__).resolve().parent / "results.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4 + 2 * len(PIPELINES)]))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
