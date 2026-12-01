# crf_ner: commands

Run from `clinical_coding/crf_ner/`. All outputs land in `crf_ner/outputs/`.

## One shot
```bash
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt                 # NOTE: this folder's own requirements (adds sklearn-crfsuite)

SHARED_OUT=../look_back_ner/outputs bash run_all.sh                 # recommended: identical linker
SHARED_OUT=../look_back_ner/outputs GRID=1 bash run_all.sh          # also pick CRF c1/c2 on dev
SHARED_OUT=../look_back_ner/outputs RERANKER=none bash run_all.sh   # fully light: no cross-encoder
```

## Stage by stage
```bash
mkdir -p outputs
for x in splits.json gold mention_dict.json index linker reranker; do ln -s "$(cd ../look_back_ner/outputs && pwd)/$x" outputs/$x; done

# 3. CRF NER on CPU                                                   (~1 min, 1 core, 1.5 GB)
python scripts/03_train_crf_ner.py --output-dir outputs/ner/crf
#    optional: c1/c2 grid on dev (12 fits in parallel)                (~5-10 min on 4 cores)
python scripts/03_train_crf_ner.py --output-dir outputs/ner/crf --grid --workers 4
#    optional ablation: no dictionary features
python scripts/03_train_crf_ner.py --output-dir outputs/ner/crf_nodict --no-dictionary

# 6. tune fusion / gazetteer / abstention on dev (1 GPU for the linker; add --reranker none for the light variant)
CUDA_VISIBLE_DEVICES=0 python scripts/06_tune_on_dev.py --ner-models outputs/ner/crf --sapbert cambridgeltl/SapBERT-from-PubMedBERT-fulltext

# 7. test notes
CUDA_VISIBLE_DEVICES=0 python scripts/07_run_pipeline.py --split test

# 8. metrics
python scripts/08_evaluate.py --split test | tee outputs/predictions/metrics_test.txt
```

## 10. CPU linker (optional, after stage 7)

Re-link this pipeline's predicted mentions with the CPU linker (no neural network); NER and negation are
reused unchanged. See `../linkers/README.md`. Needs `pip install scikit-learn==1.5.2`.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/07_run_pipeline.py --split dev          # once: dev mentions for tau tuning
python ../linkers/cpu/relink.py                                                 # no GPU, ~4 min
python scripts/08_evaluate.py --split test --pred outputs/predictions_cpu/test.jsonl | tee outputs/predictions_cpu/metrics_test.txt
```
