"""Convert the synthetic radiology reports (synth.jsonl) to the pipelines' test format.

    python Data_Radiology/convert.py            # from clinical_coding/

Writes Data_Radiology/pipeline/:
    test-notes.csv         note_id,text                       (same as Data/test-notes.csv)
    test-annotations.csv   note_id,start,end,concept_id       (SNOMED CT, same as Data/test-annotations.csv)
    test-assertions.csv    the same mentions + icd10, assertion (PRESENT/NEGATED/UNCERTAIN), section
    icd10_to_snomed.json   the code map used

The reports are coded in ICD-10-CM; the pipelines predict SNOMED CT. ICD-10 -> SNOMED goes
through UMLS CUIs (ICD10CM and SNOMEDCT_US rows of Data/UMLS.csv). Where a CUI has no SNOMED
row, or several, the concept MIMIC annotators use for the same words is taken (checked in
Data/train-annotations.csv). The gold mention is `mention_start:mention_end` (the disease
words), not the whole sentence; evidence-only spans (mention_start null) and duplicates are
dropped. Negated findings stay in the gold, as in the MIMIC annotations.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

# ICD-10-CM -> SNOMED CT (UMLS CUI link, ambiguous ones resolved by hand, see comments)
ICD10_TO_SNOMED = {
    "K80.20": "235919008",   # Gallstone (no SNOMED row on the ICD CUI; "gallstones", "cholelithiasis")
    "K81.9": "76581006",     # Cholecystitis
    "K76.0": "197321007",    # Steatosis of liver ("fatty liver"; UMLS CUI only gives MASLD)
    "K74.60": "19943007",    # Cirrhosis of liver (not the morphologic abnormality)
    "R16.0": "80515008",     # Large liver (hepatomegaly)
    "R16.1": "16294009",     # Splenomegaly
    "R18.8": "389026000",    # Ascites ("free intraperitoneal fluid")
    "N13.30": "43064006",    # Hydronephrosis
    "N20.0": "95570007",     # Kidney stone ("renal calculus"), not staghorn calculus
    "N20.1": "31054009",     # Ureteric stone
    "N21.0": "70650003",     # Urinary bladder stone ("vesical calculus")
    "N28.1": "722223000",    # Cyst of kidney ("simple renal cyst"; CUI gives acquired cystic disease)
    "N40.0": "266569009",    # Benign prostatic hyperplasia (CUI gives "Large prostate")
    "N83.209": "79883001",   # Cyst of ovary
    "D25.9": "95315005",     # Uterine leiomyoma ("uterine fibroid")
    "Z96.0": "763659007",    # Double J stent present ("DJ stent"; no SNOMED row on the ICD CUI)
}


def main():
    recs = [json.loads(x) for x in open(HERE / "synth.jsonl", encoding="utf-8") if x.strip()]
    notes, rows, unmapped = [], [], set()
    for r in recs:
        text = r["text"]
        notes.append({"note_id": r["id"], "text": text})
        seen = set()
        for an in r["annotations"]:
            code = ICD10_TO_SNOMED.get(an["code"])
            if code is None:
                unmapped.add(an["code"])
                continue
            for s in an["spans"]:
                if s.get("mention_start") is None:
                    continue
                st, en = int(s["mention_start"]), int(s["mention_end"])
                assert text[st:en] == s["mention_text"], (r["id"], st, en, s["mention_text"])
                if (st, en) in seen:
                    continue
                seen.add((st, en))
                rows.append({"note_id": r["id"], "start": st, "end": en, "concept_id": code,
                             "icd10": an["code"], "assertion": an["assertion"], "coded": an["coded"],
                             "section": s.get("section", ""), "text": text[st:en]})
    if unmapped:
        raise SystemExit(f"ICD-10 codes without a SNOMED mapping: {sorted(unmapped)}")

    out = HERE / "pipeline"
    out.mkdir(exist_ok=True)
    ann = pd.DataFrame(rows).sort_values(["note_id", "start"])
    pd.DataFrame(notes).to_csv(out / "test-notes.csv", index=False)
    ann[["note_id", "start", "end", "concept_id"]].to_csv(out / "test-annotations.csv", index=False)
    ann.to_csv(out / "test-assertions.csv", index=False)
    (out / "icd10_to_snomed.json").write_text(json.dumps(ICD10_TO_SNOMED, indent=1))
    print(f"{len(notes)} notes, {len(ann)} gold mentions "
          f"({ann.assertion.value_counts().to_dict()}) -> {out}")


if __name__ == "__main__":
    main()
