#!/usr/bin/env bash
# Standard (chunked) NER pipeline -- ablation of look_back_ner -- on 4x RTX 2080 Ti.
# Run from anywhere:   bash normal_ner/run_all.sh          (all stages)
#                      bash normal_ner/run_all.sh 5        (start from stage 5)
#
# Stages 1, 2, 4 and 5 (splits/dictionary, SNOMED index, linker candidates,
# reranker) do not depend on the NER model and are byte-for-byte the same code
# as in look_back_ner. To reuse look_back_ner's artifacts instead of rebuilding
# them (saves ~1.5-2 h and guarantees an identical linker for the ablation):
#     SHARED_OUT=../look_back_ner/outputs bash normal_ner/run_all.sh
# They are symlinked into normal_ner/outputs and those stages are skipped.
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
# NER ensemble members (same encoders and lrs as look_back_ner): name|hf-model|lr
NER_MODELS=(
  "bioclinicalbert|emilyalsentzer/Bio_ClinicalBERT|4e-5"
  "biomedbert|microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext|5e-5"
)
RERANK_BASE=microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext
SHARED_OUT=${SHARED_OUT:-}

stage() { [ "$START" -le "$1" ]; }
shared() { [ -n "$SHARED_OUT" ]; }

mkdir -p $OUT
if shared; then
  SRC=$(cd "$SHARED_OUT" && pwd)
  echo "=== reusing NER-independent artifacts from $SRC ==="
  for x in splits.json gold mention_dict.json index linker reranker; do
    [ -e "$SRC/$x" ] || { echo "missing $SRC/$x" >&2; exit 1; }
    [ -e "$OUT/$x" ] || ln -s "$SRC/$x" "$OUT/$x"
  done
fi

if stage 1 && ! shared; then
  echo "=== 1. splits, gold, out-of-fold mention dictionary ==="
  python scripts/01_prepare_data.py
fi

if stage 2 && ! shared; then
  echo "=== 2. SNOMED CT + UMLS-synonym SapBERT index ==="
  $TR ../linkers/sapbert_ce/02_build_snomed_index.py --sapbert $SAPBERT
fi

if stage 3; then
  echo "=== 3. standard (chunked) NER models ==="
  for spec in "${NER_MODELS[@]}"; do
    IFS='|' read -r name hf lr <<< "$spec"
    $TR scripts/03_train_ner.py --model "$hf" --lr "$lr" --output-dir $OUT/ner/$name
    rm -rf $OUT/ner/$name/checkpoint-*
  done
fi

if stage 4 && ! shared; then
  echo "=== 4. linker training data (hard-negative candidates) ==="
  $TR ../linkers/sapbert_ce/04_make_linker_data.py --sapbert $SAPBERT
fi

if stage 5 && ! shared; then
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
