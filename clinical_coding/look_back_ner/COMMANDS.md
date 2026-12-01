# look_back_ner: commands

Run everything from `clinical_coding/look_back_ner/` (the pipeline root). Relative paths such as `outputs/ner/...` (also stored in `outputs/tuned.json`) resolve against it. All outputs land in `look_back_ner/outputs/`.

## One shot
```bash
bash run_all.sh       # all stages
bash run_all.sh 6     # resume from stage 6
```

## Stage by stage (same as run_all.sh)
```bash
# 0. environment (once, shared with normal_ner)
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r ../requirements.txt
export CUDA_VISIBLE_DEVICES=0,1,2,3 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4

# 1. splits, gold files, out-of-fold dictionary                       (~1 min, CPU)
python scripts/01_prepare_data.py

# 2. SNOMED CT + UMLS-synonym SapBERT index (one-off)                 (~30-40 min)
torchrun --standalone --nproc_per_node 4 ../linkers/sapbert_ce/02_build_snomed_index.py --sapbert cambridgeltl/SapBERT-from-PubMedBERT-fulltext

# 3. look-back NER, ensemble member 1                                 (~15-25 min)
torchrun --standalone --nproc_per_node 4 scripts/03_train_lookback_ner.py --model emilyalsentzer/Bio_ClinicalBERT --lr 4e-5 --output-dir outputs/ner/bioclinicalbert
rm -rf outputs/ner/bioclinicalbert/checkpoint-*

# 3b. look-back NER, ensemble member 2                                (~15-25 min)
torchrun --standalone --nproc_per_node 4 scripts/03_train_lookback_ner.py --model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext --lr 5e-5 --output-dir outputs/ner/biomedbert
rm -rf outputs/ner/biomedbert/checkpoint-*

# 4. out-of-fold linker candidates (prints candidate recall@K)        (~10 min)
torchrun --standalone --nproc_per_node 4 ../linkers/sapbert_ce/04_make_linker_data.py --sapbert cambridgeltl/SapBERT-from-PubMedBERT-fulltext

# 5. listwise context reranker                                        (~40-60 min)
torchrun --standalone --nproc_per_node 4 ../linkers/sapbert_ce/05_train_reranker.py --model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext

# 6. tune ensemble / fusion / gazetteer / abstention on dev (1 GPU)  (~5-10 min)
CUDA_VISIBLE_DEVICES=0 python scripts/06_tune_on_dev.py --ner-models outputs/ner/bioclinicalbert outputs/ner/biomedbert --sapbert cambridgeltl/SapBERT-from-PubMedBERT-fulltext

# 7. end-to-end on the official test notes (1 GPU)                   (~5-10 min)
CUDA_VISIBLE_DEVICES=0 python scripts/07_run_pipeline.py --split test

# 8. metrics (CPU)
python scripts/08_evaluate.py --split test | tee outputs/predictions/metrics_test.txt

# 9. optional: negation audit (label the CSV by hand, then score it)
python scripts/09_negation_audit.py sample --n 200
python scripts/09_negation_audit.py score
```


## 10. CPU linker (optional, after stage 7)

Re-link this pipeline's predicted mentions with the CPU linker (no neural network); NER and negation are
reused unchanged. See `../linkers/README.md`. Needs `pip install scikit-learn==1.5.2`.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/07_run_pipeline.py --split dev          # once: dev mentions for tau tuning
python ../linkers/cpu/relink.py                                                 # no GPU, ~4 min
python scripts/08_evaluate.py --split test --pred outputs/predictions_cpu/test.jsonl | tee outputs/predictions_cpu/metrics_test.txt
```
