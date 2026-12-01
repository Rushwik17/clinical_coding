# Linking prototypes (CPU, evaluated on gold spans)

These prototype scripts (superseded by ../cpu/relink.py, which runs them end to end) test alternatives to the shared linker (SapBERT retrieval + BERT cross-encoder + linear fusion). `relink.py` is the pipeline-ready version. They read the existing `look_back_ner/outputs` (dictionary, index, out-of-fold candidate files) and write nothing there.

```bash
cd look_back_ner      # needs scikit-learn on top of ../requirements.txt
python ../linkers/prototypes/cpu_linker.py scripts outputs ../Data ../linkers/prototypes/cpu_linker_results_full.json
```

| linker | neural parts | dev acc | test acc* | cost |
|---|---|---|---|---|
| current: SapBERT + cross-encoder + linear fusion | SapBERT index, BERT cross-encoder | 0.904 | 0.925 | index ~35 min + reranker training ~50 min on 4 GPUs, plus GPU inference |
| cross-encoder only | same | 0.888 | – | same |
| dictionary then SapBERT (no learning) | SapBERT | 0.879 | – | index + query encoding |
| **SapBERT candidates + context GBDT** (script removed; not kept as a linker) | SapBERT only | **0.892** | not run (needs SapBERT on test mentions) | no reranker; ranker fits in 4 s on CPU |
| **dictionary + char TF-IDF + context GBDT** (`cpu_linker.py`) | none | **0.875** | **0.898** | ~3.5 min total on a laptop CPU, 3.5 GB RAM |

\*Test acc is on the 18,220 test gold spans that look-back NER matched exactly, without abstention (the same spans as the 0.925).

CPU linker breakdown on test: forms seen in training (91 % of mentions) 0.930 vs 0.942 for BERT; unseen forms (9 %) 0.568 vs 0.755. String similarity can't replace SapBERT's semantic matching for new phrasings.

Context GBDT features: dictionary probability, count and rank; fuzzy similarity to training forms; TF-IDF or SapBERT similarity (raw and abbreviation-expanded); code prior; naive-Bayes context-word log-likelihood ratio of the code; P(section | code); P(semantic tag | section); and gaps to the best value in the list. Everything is out-of-fold: train fold *k* uses dictionary and context counts from the other folds only.
