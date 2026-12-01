# normal_ner: commands

Run everything from `clinical_coding/normal_ner/` (the pipeline root). All outputs land in `normal_ner/outputs/`.

## One shot
```bash
# (a) recommended for the ablation: reuse look_back_ner's NER-independent artifacts
#     (splits, gold, mention dictionary, SNOMED index, linker candidates, reranker)
#     -> only stages 3, 6, 7, 8 run, and the linker is identical in both pipelines
SHARED_OUT=../look_back_ner/outputs bash run_all.sh

# (b) fully independent rebuild of every stage
bash run_all.sh

bash run_all.sh 6     # resume from stage 6 (keep SHARED_OUT set if you used it)
```

## Stage by stage
```bash
# 0. environment (once, shared with look_back_ner)
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r ../requirements.txt
export CUDA_VISIBLE_DEVICES=0,1,2,3 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4

# --- EITHER reuse the NER-independent artifacts (skip stages 1, 2, 4, 5) ---
mkdir -p outputs
for x in splits.json gold mention_dict.json index linker reranker; do ln -s "$(cd ../look_back_ner/outputs && pwd)/$x" outputs/$x; done

# --- OR build them here (identical code to look_back_ner) ---
python scripts/01_prepare_data.py
torchrun --standalone --nproc_per_node 4 ../linkers/sapbert_ce/02_build_snomed_index.py --sapbert cambridgeltl/SapBERT-from-PubMedBERT-fulltext
torchrun --standalone --nproc_per_node 4 ../linkers/sapbert_ce/04_make_linker_data.py --sapbert cambridgeltl/SapBERT-from-PubMedBERT-fulltext
torchrun --standalone --nproc_per_node 4 ../linkers/sapbert_ce/05_train_reranker.py --model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext

# 3. standard (chunked) NER, ensemble member 1                        (~10-20 min)
torchrun --standalone --nproc_per_node 4 scripts/03_train_ner.py --model emilyalsentzer/Bio_ClinicalBERT --lr 4e-5 --output-dir outputs/ner/bioclinicalbert
rm -rf outputs/ner/bioclinicalbert/checkpoint-*

# 3b. standard (chunked) NER, ensemble member 2                       (~10-20 min)
torchrun --standalone --nproc_per_node 4 scripts/03_train_ner.py --model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext --lr 5e-5 --output-dir outputs/ner/biomedbert
rm -rf outputs/ner/biomedbert/checkpoint-*

# 6. tune ensemble / fusion / gazetteer / abstention on dev (1 GPU)
CUDA_VISIBLE_DEVICES=0 python scripts/06_tune_on_dev.py --ner-models outputs/ner/bioclinicalbert outputs/ner/biomedbert --sapbert cambridgeltl/SapBERT-from-PubMedBERT-fulltext

# 7. end-to-end on the official test notes (1 GPU)
CUDA_VISIBLE_DEVICES=0 python scripts/07_run_pipeline.py --split test

# 8. metrics (CPU)
python scripts/08_evaluate.py --split test | tee outputs/predictions/metrics_test.txt

# 9. optional: negation audit
python scripts/09_negation_audit.py sample --n 200
python scripts/09_negation_audit.py score
```

Optional data-matched variant: the look-back run tiles training windows at two offsets (2x windows). To control for that, add `--train-offsets 0,255` to both stage-3 commands.

## 10. CPU linker (optional, after stage 7)

Re-link this pipeline's predicted mentions with the CPU linker (no neural network); NER and negation are
reused unchanged. See `../linkers/README.md`. Needs `pip install scikit-learn==1.5.2`.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/07_run_pipeline.py --split dev          # once: dev mentions for tau tuning
python ../linkers/cpu/relink.py                                                 # no GPU, ~4 min
python scripts/08_evaluate.py --split test --pred outputs/predictions_cpu/test.jsonl | tee outputs/predictions_cpu/metrics_test.txt
```
