#!/usr/bin/env bash
# Full look-back NER pipeline on 4x RTX 2080 Ti (11 GB each).
# Run from anywhere:      bash look_back_ner/run_all.sh          (all stages)
#                         bash run_all.sh 5          (start from stage 5)
# Rough wall-clock on 4x 2080 Ti: index ~30-40 min (one-off), each NER model
# ~15-25 min, linker data ~10 min, reranker ~40-60 min, tuning+test ~15 min.
set -euo pipefail
cd "$(dirname "$0")"

START=${1:-1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
TR="torchrun --standalone --nproc_per_node $NGPU"

OUT=outputs
SAPBERT=cambridgeltl/SapBERT-from-PubMedBERT-fulltext
# NER ensemble members: name|hf-model|lr
NER_MODELS=(
  "bioclinicalbert|emilyalsentzer/Bio_ClinicalBERT|4e-5"
  "biomedbert|microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext|5e-5"
)
RERANK_BASE=microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext

stage() { [ "$START" -le "$1" ]; }

if stage 1; then
  echo "=== 1. splits, gold, out-of-fold mention dictionary ==="
  python scripts/01_prepare_data.py
fi

if stage 2; then
  echo "=== 2. SNOMED CT + UMLS-synonym SapBERT index ==="
  $TR ../linkers/sapbert_ce/02_build_snomed_index.py --sapbert $SAPBERT
fi

if stage 3; then
  echo "=== 3. look-back NER models ==="
  for spec in "${NER_MODELS[@]}"; do
    IFS='|' read -r name hf lr <<< "$spec"
    $TR scripts/03_train_lookback_ner.py --model "$hf" --lr "$lr" --output-dir $OUT/ner/$name
    rm -rf $OUT/ner/$name/checkpoint-*
  done
fi

if stage 4; then
  echo "=== 4. linker training data (hard-negative candidates) ==="
  $TR ../linkers/sapbert_ce/04_make_linker_data.py --sapbert $SAPBERT
fi

if stage 5; then
  echo "=== 5. listwise context reranker ==="
  $TR ../linkers/sapbert_ce/05_train_reranker.py --model $RERANK_BASE
fi

NER_DIRS=()
for spec in "${NER_MODELS[@]}"; do IFS='|' read -r name _ _ <<< "$spec"; NER_DIRS+=("$OUT/ner/$name"); done

if stage 6; then
  echo "=== 6. tune ensemble / fusion / gazetteer / abstention on dev ==="
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} python scripts/06_tune_on_dev.py --ner-models "${NER_DIRS[@]}" --sapbert $SAPBERT
fi

if stage 7; then
  echo "=== 7. end-to-end on official test notes ==="
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} python scripts/07_run_pipeline.py --split test
fi

if stage 8; then
  echo "=== 8. evaluation ==="
  python scripts/08_evaluate.py --split test | tee $OUT/predictions/metrics_test.txt
fi
