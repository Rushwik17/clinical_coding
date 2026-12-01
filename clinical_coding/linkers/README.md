# Concept linkers

```
linkers/
├── sapbert_ce/       main linker, used by stage 7 of every pipeline: SapBERT retrieval + BERT cross-encoder
│                     + fusion (linking.py, abbreviations.py, stages 02, 04, 05)
├── cpu/              CPU linker, no neural network (stage 10): cpu_features.py, gbdt_common.py, relink.py,
│                     run_relink.sh (all pipelines), summarize.py (results table)
├── prototypes/       earlier gold-span experiments
├── requirements.txt  ../requirements.txt + scikit-learn (for cpu/)
└── results_test.md   latest table written by cpu/summarize.py
```

The code lives here. Each pipeline keeps its own outputs:
- `outputs/{index,linker,reranker}`: sapbert_ce, stages 2, 4, 5
- `outputs/predictions/`: stage 7, linked with sapbert_ce
- `outputs/predictions_cpu/`: stage 10, the same mentions linked with the CPU linker

## The two linkers

| linker | candidates | ranking | neural parts | cost |
|---|---|---|---|---|
| `sapbert_ce` | mention dictionary + fuzzy SapBERT over training forms + SapBERT dense retrieval | listwise BERT cross-encoder + linear fusion | SapBERT, cross-encoder | index ~35 min + reranker ~50 min on 4 GPUs, GPU inference |
| `cpu` | mention dictionary + char 3-4-gram TF-IDF over training forms and over the 697k SNOMED CT / UMLS strings (raw + abbreviation-expanded) | GBDT (scikit-learn `HistGradientBoostingClassifier`) over string, dictionary, prior and context features | **none** | ~4 min per pipeline on one CPU core, ~3.5 GB RAM |

The CPU linker's context features are:
- the naive-Bayes log-likelihood ratio of the ±8 context words given the code;
- P(section | code);
- P(semantic tag | section);
- gaps to the best value in the candidate list.

Training is out-of-fold on `outputs/linker/train_cands.jsonl`: train fold *k* only sees dictionary and context counts from the other folds, the same leakage control as stages 1 and 4.

The abstention threshold tau is tuned on the dev notes' predicted mentions (`outputs/predictions/dev.jsonl`), as stage 6 does for `sapbert_ce`. Test linking uses counts from train + dev, like stage 7.

`relink.py` re-links stage 7's mentions and changes only the concept fields. NER, gazetteer and negation are not re-run, so both linkers are compared on exactly the same spans.

## Run

```bash
cd clinical_coding
pip install scikit-learn==1.5.2
bash linkers/cpu/run_relink.sh       # all 4 pipelines -> linkers/results_test.md
```

For each pipeline the script runs three steps:
1. `07_run_pipeline.py --split dev`, only if `outputs/predictions/dev.jsonl` is missing (one GPU, a few minutes).
2. `relink.py`.
3. `08_evaluate.py --pred outputs/predictions_cpu/test.jsonl`.

Single pipeline: section 10 of its `COMMANDS.md`.

`relink.py` flags:
- `--tau 0.5`: fixed threshold, no dev tuning.
- `--retrain`: refit the ranker even if a cached one exists.
- `--split dev`: link the dev mentions instead of test.

The ranker is cached in `outputs/cpu_linker/ranker.pkl`. It is reused only with the same scikit-learn version.

## Results (official test notes)

| NER | linker | NER F1 | link acc | link acc (no abst.) | E2E SNOMED P / R / F1 | E2E CUI F1 | tau |
|---|---|---|---|---|---|---|---|
| span_ner | shared (SapBERT + cross-encoder) | 0.8039 | 0.8974 | 0.9287 | 0.8107 / 0.7051 / **0.7542** | 0.7558 | 0.9 |
| span_ner | CPU (TF-IDF + GBDT) | 0.8039 | 0.8926 | 0.9052 | 0.7863 / 0.7014 / **0.7414** | 0.7447 | 0.4 |
| look_back_ner | shared (SapBERT + cross-encoder) | 0.7801 | 0.8911 | 0.9249 | 0.7845 / 0.6988 / **0.7392** | 0.7407 | 0.9 |
| look_back_ner | CPU (TF-IDF + GBDT) | 0.7801 | 0.8842 | 0.8986 | 0.7624 / 0.6934 / **0.7262** | 0.7297 | 0.4 |
| normal_ner | shared (SapBERT + cross-encoder) | 0.7580 | 0.8899 | 0.9238 | 0.7754 / 0.6779 / **0.7234** | 0.7251 | 0.9 |
| normal_ner | CPU (TF-IDF + GBDT) | 0.7580 | 0.8820 | 0.8970 | 0.7546 / 0.6719 / **0.7108** | 0.7144 | 0.4 |
| crf_ner | shared (SapBERT + cross-encoder) | 0.7584 | 0.9095 | 0.9377 | 0.7781 / 0.6744 / **0.7226** | 0.7240 | 0.9 |
| crf_ner | CPU (TF-IDF + GBDT) | 0.7584 | 0.9086 | 0.9185 | 0.7571 / 0.6738 / **0.7130** | 0.7155 | 0.4 |

- The CPU linker is **1.0–1.3 E2E F1 points** below `sapbert_ce` in every pipeline, and the NER ranking is unchanged (span > look-back > normal ≈ crf).
- crf_ner + CPU linker needs no GPU for NER or linking (0.713 E2E).
- **These are local runs.** Without `dev.jsonl`, tau was tuned on dev gold spans (the fallback, which picked 0.4). The server run tunes it on dev predicted mentions.
- Dev linking accuracy on gold spans: 0.904 for `sapbert_ce`, 0.879 for `cpu` (scikit-learn 1.6.1; 0.875 with 1.5.2).

A third option, SapBERT candidates + the GBDT ranker without the cross-encoder, reached 0.893 on dev (0.904 for `sapbert_ce`). It was dropped: it can't beat `sapbert_ce` (same candidates, weaker ranker) and it isn't much cheaper than the CPU linker's no-GPU option. The experiment is in `prototypes/README.md`.
