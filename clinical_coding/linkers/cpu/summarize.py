"""Collect metrics_test.json of every pipeline x linker into one table.

    python linkers/cpu/summarize.py            # from clinical_coding/
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # clinical_coding/
PIPES = ["span_ner", "look_back_ner", "normal_ner", "crf_ner"]
LINKERS = [("predictions", "shared (SapBERT + cross-encoder)"), ("predictions_cpu", "CPU (TF-IDF + GBDT)")]

rows = ["| NER | linker | NER F1 | link acc | link acc (no abst.) | E2E SNOMED P / R / F1 | E2E CUI F1 | tau |",
        "|---|---|---|---|---|---|---|---|"]
missing = []
for p in PIPES:
    for d, name in LINKERS:
        f = ROOT / p / "outputs" / d / "metrics_test.json"
        if not f.exists():
            missing.append(str(f.relative_to(ROOT)))
            continue
        m = json.loads(f.read_text())
        tf = ROOT / p / "outputs" / d / "tuned.json"
        tau = json.loads(tf.read_text()).get("abstain_tau") if d != "predictions" else \
            json.loads((ROOT / p / "outputs" / "tuned.json").read_text()).get("abstain_tau")
        e = m["e2e_snomed"]
        rows.append(f"| {p} | {name} | {m['ner'][2]:.4f} | {m['link_acc_snomed']:.4f} | "
                    f"{m['link_acc_snomed_raw']:.4f} | {e[0]:.4f} / {e[1]:.4f} / **{e[2]:.4f}** | "
                    f"{m['e2e_cui'][2]:.4f} | {tau} |")
print("\n".join(rows))
if missing:
    print("\nmissing (not run yet):", *missing, sep="\n  ", file=sys.stderr)
