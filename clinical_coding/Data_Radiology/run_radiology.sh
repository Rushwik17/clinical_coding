#!/usr/bin/env bash
# Run all four pipelines x both linkers on the synthetic radiology reports (test only, no training).
#   bash Data_Radiology/run_radiology.sh            # from clinical_coding/
# Needs the trained models of each pipeline (stages 1-6 done). Uses the MIMIC-tuned abstention
# thresholds; the CPU linker uses tau from the MIMIC run (outputs/predictions_cpu/tuned.json).
# Writes <pipeline>/outputs/predictions_radiology{,_cpu}/ and Data_Radiology/results.md.
set -euo pipefail
cd "$(dirname "$0")/.."
python Data_Radiology/convert.py
RAD=../Data_Radiology/pipeline
for p in ${PIPELINES:-span_ner look_back_ner normal_ner crf_ner}; do
  echo "=== $p"
  ( cd "$p"
    python scripts/07_run_pipeline.py --data-dir $RAD --pred-name predictions_radiology
    TAU=$(python -c "import json;print(json.load(open('outputs/predictions_cpu/tuned.json'))['abstain_tau'])" 2>/dev/null || echo 0.4)
    python ../linkers/cpu/relink.py --test-data-dir $RAD --pred-name predictions_radiology --tau "$TAU"
  )
done
python Data_Radiology/evaluate.py
