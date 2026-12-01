# span_ner: look-back span NER (aims for better metrics at the same compute)

Same Task 2 + Task 3 pipeline as `../look_back_ner`, with one component swapped: the NER *head*. The encoders, look-back windows, section headers, training tilings, epochs, seed and the whole linking, negation and evaluation side are all unchanged.

```
note ─► look-back windows ─► encoder ─► SPAN classifier over all ≤8-word spans ─► greedy non-overlap ─► (identical to look_back_ner)
        (same as look_back_ner)          [h_start ; h_end ; width ; dictionary features]   threshold tuned on dev
```

## Why
Comparing look_back_ner with normal_ner showed that most NER errors are **boundary** errors. Lenient-overlap F1 is about 0.90 but exact-span F1 is about 0.78, and 63 % of the spans that only look-back got right had been found by chunked NER with the wrong edges. A BIO tagger decides each edge one token at a time. A span model scores each whole candidate at once and keeps the best non-overlapping ones, and it can use span-level evidence that a token tagger can't:

* **Dictionary features (out-of-fold):** whether this exact span was a training mention, its annotation rate, how often it occurs, and whether it crosses a newline. This dataset follows fixed boundary conventions (for example "No Known Allergies" as one span), and the training annotations already encode them. Notes in train fold *k* only see a dictionary built from the other folds, the same leakage control the linker uses.
* **Exact enumeration:** gold spans never overlap and 99.9 % are ≤ 8 word units, so `max_width = 8` covers essentially everything. The oracle ceiling on dev is R 0.989, and the 1.1 % lost are spans not aligned to word units or longer than 8 words, which BIO can't produce either.

## Compute
About the same as look_back_ner: one encoder pass per window plus a small MLP over roughly 1.6k spans per window. Training data is stored as compact numpy arrays (about 14 bytes per span, around 110 MB in total).

## What is new
* `scripts/spanner.py`: span enumeration, features, model, decoding and ensemble.
* `scripts/03_train_span_ner.py`: training. The head has its own learning rate (`--head-lr 1e-3`); the encoder keeps its usual one.
* `06_tune_on_dev.py` also tunes the span threshold (saved as `span_threshold` in `tuned.json`), and `07` uses it. `pipeline.py` decodes spans instead of BIO.
* Everything else is copied from `look_back_ner/scripts` unchanged.

## Layout
`run_all.sh`, `COMMANDS.md`, `scripts/`, `outputs/` (written by this pipeline). The linker (stages 2, 4, 5) is shared: `../linkers/sapbert_ce/`. Data is read from `../Data`. Requirements are `../requirements.txt`, the same as look_back_ner.

## Tested
Smoke-tested on CPU with the pinned package versions: training, eval, checkpointing, best-model reload, saving, reloading, 2-model ensemble inference and the `pipeline.py` glue. Token indices were asserted against the encoder input, and the oracle decode was checked. It has **not** yet been trained at full scale on GPU, so there are no real metrics yet.
