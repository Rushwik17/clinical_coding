# cpu: concept linker with no neural network (stage 10)

| file | what |
|---|---|
| `cpu_features.py` | candidates and features: exact/loose mention dictionary, char 3-4-gram TF-IDF over training forms (fuzzy) and over the SNOMED CT / UMLS strings of the index |
| `gbdt_common.py` | out-of-fold context model (context words, section, semantic tag) and the GBDT ranker |
| `relink.py` | stage 10: train the ranker, tune tau on dev, re-link `outputs/predictions/test.jsonl` → `outputs/predictions_cpu/` |
| `run_relink.sh` | all four pipelines, then `summarize.py` |
| `summarize.py` | the results table: every pipeline × {sapbert_ce, cpu} |

From a pipeline root: `python ../linkers/cpu/relink.py`. See `../README.md` for details and results.
