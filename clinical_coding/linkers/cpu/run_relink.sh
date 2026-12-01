#!/usr/bin/env bash
# Re-link every pipeline's predictions with the CPU linker and evaluate:
# 4 NER approaches x {shared, cpu} linker = 8 end-to-end scores.
#
#   bash linkers/cpu/run_relink.sh                       # all pipelines
#   bash linkers/cpu/run_relink.sh span_ner crf_ner      # some pipelines only
#
# Needs each pipeline's stages 1-7 done (outputs/predictions/test.jsonl, outputs/linker/,
# outputs/index/, outputs/tuned.json).  If outputs/predictions/dev.jsonl is missing it is
# made first with `07_run_pipeline.py --split dev` (20 notes, a few minutes on one GPU); it is
# used to tune the abstention threshold of the new linkers on predicted (not gold) mentions.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)   # clinical_coding/
PIPES=("$@")
[ ${#PIPES[@]} -gt 0 ] || PIPES=(look_back_ner normal_ner span_ner crf_ner)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TOKENIZERS_PARALLELISM=false

for p in "${PIPES[@]}"; do
  cd "$ROOT/$p"
  echo "=================== $p ==================="
  [ -f outputs/predictions/test.jsonl ] || { echo "missing $p/outputs/predictions/test.jsonl (run stage 7)" >&2; exit 1; }
  if [ ! -f outputs/predictions/dev.jsonl ]; then
    echo "--- $p: stage 7 on dev notes (for tau tuning)"
    python scripts/07_run_pipeline.py --split dev
  fi
  echo "--- $p: relink with the CPU linker"
  python ../linkers/cpu/relink.py 2>&1 | tee outputs/relink_cpu.log
  python scripts/08_evaluate.py --split test --pred outputs/predictions_cpu/test.jsonl \
    | tee outputs/predictions_cpu/metrics_test.txt
done
cd "$ROOT"
python linkers/cpu/summarize.py | tee linkers/results_test.md
