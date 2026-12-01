# crf_ner: low-compute CRF NER

Same Task 2 + Task 3 pipeline as `../look_back_ner`, except the two fine-tuned BERT taggers are replaced by **one linear-chain CRF** that trains and runs on a single CPU core. There's no GPU, no transformer and no pretraining on the NER side. Linking, negation, tuning and evaluation are unchanged.

```
note ─► word units ─► hand-built + dictionary features ─► CRF marginals P(O/B/I) ─► (identical to look_back_ner)
```

## Measured on this laptop (CPU; c1 = 0.25, c2 = 0.05 picked on dev from a 14-point grid)
| | look_back_ner (2× BERT, 4 GPUs) | normal_ner (2× BERT, 4 GPUs) | **crf_ner (1 CPU core)** |
|---|---|---|---|
| NER training time | ~30–50 min on 4× 2080 Ti | ~20–40 min on 4× 2080 Ti | **~1 min, 1 core, 1.5 GB RAM** |
| NER on 68 test notes | GPU | GPU | **3 s on CPU** |
| dev exact-span F1 | 0.794 | 0.777 | **0.785** |
| test exact-span P / R / F1 | 0.776 / 0.784 / 0.780 | 0.754 / 0.762 / 0.758 | **0.781 / 0.736 / 0.758** |

End-to-end test numbers come from stages 6–8 (GPU recommended for the linker). On test the CRF **ties the chunked BERT ensemble on F1 (0.758)**, at about 1/1000 of the compute, and has the **highest NER precision of the three**. Its gap to look-back is recall.

Dictionary-feature ablation (`--no-dictionary`): dev 0.779, test P 0.775 / R 0.725 / F1 **0.749**. So the out-of-fold dictionary features add about 0.9 test F1.

## Features (`scripts/crf.py`)
* The unit itself, its shape (`Xxx`, `dd`), 2–3 character prefixes and suffixes, and case, digit and punctuation flags.
* ±2 neighbouring words and shapes, and bigrams.
* Layout: start or end of line, blank line before, colon after, and the nearest **section header** (the same look-back-to-header idea as look_back_ner).
* **Dictionary features from the out-of-fold mention dictionary:** the longest training surface form covering the unit (B/I position, annotation-rate bucket, occurrence bucket, length), plus the unit's own annotation rate. Notes in train fold *k* only see a dictionary built from the other folds, as in the linker. `--no-dictionary` trains the ablation without them.

## Fully low-compute variant
NER is already CPU-only. With `RERANKER=none`, the cross-encoder is dropped too, so linking is dictionary + fuzzy dictionary + SapBERT retrieval. The look-back dev results showed dictionary-then-SapBERT alone gets 0.879 linking accuracy, against 0.904 with the reranker. Only SapBERT's encoding of the mentions needs a model then, and that runs on CPU in minutes.

## Layout
`run_all.sh`, `COMMANDS.md`, `scripts/` (new: `crf.py`, `decode.py`, `03_train_crf_ner.py`), `outputs/`. The linker (stages 2, 4, 5) is shared: `../linkers/sapbert_ce/`.
**`requirements.txt` is separate:** it's the shared one plus `sklearn-crfsuite` / `python-crfsuite`.

`outputs/ner/crf/` (dev-selected c1/c2) and `outputs/ner/crf_nodict/` (ablation) already hold the CRFs trained on this laptop. Stage 3 overwrites `crf/` if you re-run it; the default `--c1` is now 0.25.
