# span_ner: commands

Run from `clinical_coding/span_ner/`. All outputs land in `span_ner/outputs/`.

## One shot
```bash
# recommended: reuse look_back_ner's NER-independent artifacts (identical linker), runs stages 3, 6, 7, 8
SHARED_OUT=../look_back_ner/outputs bash run_all.sh

# or rebuild everything
bash run_all.sh
```

## Stage by stage
```bash
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r ../requirements.txt
export CUDA_VISIBLE_DEVICES=0,1,2,3 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4

# shared artifacts (or run stages 1, 2, 4, 5 exactly as in ../look_back_ner/COMMANDS.md)
mkdir -p outputs
for x in splits.json gold mention_dict.json index linker reranker; do ln -s "$(cd ../look_back_ner/outputs && pwd)/$x" outputs/$x; done

# 3. look-back span NER, ensemble member 1                            (~20-30 min)
torchrun --standalone --nproc_per_node 4 scripts/03_train_span_ner.py --model emilyalsentzer/Bio_ClinicalBERT --lr 4e-5 --output-dir outputs/ner/bioclinicalbert
rm -rf outputs/ner/bioclinicalbert/checkpoint-*

# 3b. look-back span NER, ensemble member 2                           (~20-30 min)
torchrun --standalone --nproc_per_node 4 scripts/03_train_span_ner.py --model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext --lr 5e-5 --output-dir outputs/ner/biomedbert
rm -rf outputs/ner/biomedbert/checkpoint-*

# 6. tune members + span threshold + fusion + gazetteer + abstention on dev (1 GPU)
CUDA_VISIBLE_DEVICES=0 python scripts/06_tune_on_dev.py --ner-models outputs/ner/bioclinicalbert outputs/ner/biomedbert --sapbert cambridgeltl/SapBERT-from-PubMedBERT-fulltext

# 7. test notes (1 GPU)
CUDA_VISIBLE_DEVICES=0 python scripts/07_run_pipeline.py --split test

# 8. metrics
python scripts/08_evaluate.py --split test | tee outputs/predictions/metrics_test.txt
```

If you run out of memory: lower `--batch-size` (default 8 per GPU) or `--max-width` (default 8; 6 still covers 99.7 % of gold).

## 10. CPU linker (optional, after stage 7)

Re-link this pipeline's predicted mentions with the CPU linker (no neural network); NER and negation are
reused unchanged. See `../linkers/README.md`. Needs `pip install scikit-learn==1.5.2`.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/07_run_pipeline.py --split dev          # once: dev mentions for tau tuning
python ../linkers/cpu/relink.py                                                 # no GPU, ~4 min
python scripts/08_evaluate.py --split test --pred outputs/predictions_cpu/test.jsonl | tee outputs/predictions_cpu/metrics_test.txt
```
