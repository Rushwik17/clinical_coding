# normal_ner: standard-NER ablation of look_back_ner

Same Task 2 (SNOMED CT) + Task 3 (UMLS CUI) pipeline as `../look_back_ner`, with exactly one component swapped: the NER windowing.

```
note ─► standard chunked NER ensemble ─► + gazetteer ─► candidates ─► context reranker ─► fusion ─► abstain? ─► negation/assertion
        (Bio_ClinicalBERT + BiomedBERT,                 (identical to look_back_ner from here on)
         512-token chunks, no header)
```

## What differs from look_back_ner

| | look_back_ner (`lookback.py`) | normal_ner (`ner.py`) |
|---|---|---|
| window | `[CLS] header [SEP] look-back │ FOCUS 256 │ look-ahead [SEP]` | `[CLS] chunk of 510 tokens [SEP]` |
| left context per token | ≥ 128 tokens | 0 to 509 (none at a chunk start) |
| section header prepended | yes | no |
| tokens with loss / kept at inference | focus only | all tokens of the chunk |
| each token predicted | once | once (chunks don't overlap, nothing is overwritten) |
| training tilings | offsets 0,128 | offset 0 (`--train-offsets 0,255` for a data-matched control) |
| saved config | `lookback_config.json` | `ner_config.json` |

Everything else is the same code: BIO labels, the projection onto word "units", ensemble averaging and decoding, the gazetteer, the dictionary, the SapBERT index, the candidates, the reranker, fusion, abstention, negation and evaluation. The encoders, learning rates, epochs, batch size, seed and Trainer settings also match. `NEREnsemble` refuses to load a look-back model, so the two can't be mixed up by accident.

Stages 1, 2, 4 and 5 don't depend on NER. With `SHARED_OUT=../look_back_ner/outputs` they are symlinked from the look-back run instead of rebuilt, so both pipelines use the very same linker and the comparison isolates NER. See `COMMANDS.md`.

## Layout
* `run_all.sh`, `COMMANDS.md`: how to run, from this folder.
* `scripts/`: all code. `03_train_ner.py` and `ner.py` are new. The rest are copies of `look_back_ner/scripts`, changed only in imports and labels. The linker (stages 2, 4, 5, `linking.py`) is shared: `../linkers/sapbert_ce/`.
* `outputs/`: everything this pipeline writes.
* Data comes from `../Data`. Requirements are in `../requirements.txt` (identical for both pipelines).

## Comparing with look_back_ner
After both runs, compare `look_back_ner/outputs/predictions/metrics_test.txt` with `normal_ner/outputs/predictions/metrics_test.txt` (or the `.json`). The look-back run's test numbers: NER F1 0.7801, SNOMED link acc 0.8911, E2E SNOMED F1 0.7392. `outputs/tuned.json` also records dev NER F1 and dev E2E F1 for each run.
