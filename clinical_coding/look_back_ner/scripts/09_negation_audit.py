"""Step 9 (optional) - measure negation quality with a small manual audit.

The dataset has no negation labels, so:
  python scripts/09_negation_audit.py sample --n 200      # writes outputs/negation_audit.csv
  # fill the `gold_negated` column with 1/0 by hand (takes ~20 min for 200 rows)
  python scripts/09_negation_audit.py score               # P/R/F1 of rules, model and combined
The sample is stratified: half predicted-negated, half not.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from common import DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, notes_for, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sample", "score"])
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    path = Path(a.out_dir) / "negation_audit.csv"

    if a.mode == "sample":
        texts, _ = notes_for(a.data_dir, a.out_dir, a.split)
        rows = []
        for r in read_jsonl(Path(a.out_dir) / "predictions" / f"{a.split}.jsonl"):
            t = texts[r["note_id"]]
            for e in r["entities"]:
                rows.append({"note_id": r["note_id"], "start": e["start"], "end": e["end"],
                             "context": " ".join((t[max(0, e["start"] - 80):e["start"]] + " [[" + e["text"] + "]] "
                                                  + t[e["end"]:e["end"] + 40]).split()),
                             "pred_negated": int(e.get("negated", False)),
                             "rule_cue": e.get("neg_cue"), "model_p_absent": e.get("model_p_absent"),
                             "negation_score": e.get("negation_score"), "gold_negated": ""})
        rng = random.Random(a.seed)
        neg = [r for r in rows if r["pred_negated"]]
        pos = [r for r in rows if not r["pred_negated"]]
        k = a.n // 2
        sample = rng.sample(neg, min(k, len(neg))) + rng.sample(pos, min(a.n - min(k, len(neg)), len(pos)))
        rng.shuffle(sample)
        pd.DataFrame(sample).to_csv(path, index=False)
        print(f"wrote {len(sample)} rows to {path}; fill `gold_negated` with 1/0")
        return

    df = pd.read_csv(path)
    df = df[df.gold_negated.astype(str).str.strip().isin(["0", "1", "0.0", "1.0"])]
    g = df.gold_negated.astype(float).astype(int)
    systems = {"combined": df.pred_negated.astype(int), "rules": df.rule_cue.notna().astype(int)}
    if df.model_p_absent.notna().any():
        systems["model"] = (df.model_p_absent.fillna(0) >= 0.5).astype(int)
    print(f"{len(df)} labelled rows ({g.sum()} negated)")
    for name, p in systems.items():
        tp = int(((p == 1) & (g == 1)).sum())
        fp = int(((p == 1) & (g == 0)).sum())
        fn = int(((p == 0) & (g == 1)).sum())
        P = tp / max(1, tp + fp)
        R = tp / max(1, tp + fn)
        F = 2 * P * R / max(1e-9, P + R)
        print(f"  {name:9s} P {P:.3f} R {R:.3f} F1 {F:.3f}  (note: sample is stratified on 'combined')")


if __name__ == "__main__":
    main()
