# look_back_ner: improved Task 2 (SNOMED CT) and Task 3 (UMLS CUI) pipeline

This folder holds one pipeline that produces both SNOMED CT ids (Task 2) and UMLS CUIs (Task 3). It reuses the methods from `task2a` and `task3` and adds fixes for the errors listed in `report.pdf`.

```
note ─► look-back NER ensemble ─► + gazetteer spans ─► candidates ─► context reranker ─► fusion ─► abstain? ─► negation/assertion
        (Bio_ClinicalBERT +        (train surface     (train dict + fuzzy dict +      (listwise      (dict / SapBERT     (NegEx/ConText rules +
         BiomedBERT, section        forms with high    SapBERT over SNOMED names +      cross-encoder,  features, weights   bvanaken assertion BERT,
         header + look-back ctx)    annotation rate)   all UMLS synonyms of the CUI,    mention in      tuned on dev)        SNOMED post-coordination)
                                                       raw + abbreviation-expanded)     context)
                                                                       └──► SNOMED CT id ──► UMLS CUI
```

## Why look-back NER should help

The old NER cut each note into overlapping 512-token chunks, and later chunks overwrote earlier predictions. A token near a chunk edge was predicted with almost no left context, and the report lists "chunked NER splits entities across chunk edges" as an error class. Look-back windowing (see `lookback.py`) changes this:

* Each window is laid out as `[CLS] section header [SEP] look-back context | FOCUS | look-ahead context [SEP]`.
* Only FOCUS tokens get a loss and only FOCUS predictions are kept, so every token is predicted exactly once. Each token has at least 128 tokens of left context, and the rest of the 512-token budget goes to right context.
* The nearest section header ("Physical Exam", "Pertinent Results" …) is prepended even when it is far behind. Short ambiguous tokens such as `ra`, `cl`, `mg` and `pt` are much easier to tag when the model knows it is in a lab table or an exam.
* Training uses all windows of every note, tiled at two offsets. The old script kept only 12 chunks per note.
* The dev split is by note. The old split was by chunk, which leaked overlapping text into model selection.

NER F1 was already about 0.81, so expect a modest NER gain from look-back alone (roughly +1–3 F1, from boundary and context fixes). The largest end-to-end gain comes from the linking side:

* On the official test set, a dictionary built from the training annotations (normalised surface form → most frequent code) links **77.5 %** of gold mentions correctly. The report's SapBERT + cross-encoder linker got 0.57.
* 85 % of test mentions have a surface form seen in training, and for those the dictionary is 90.7 % accurate.
* The dictionary is combined with SapBERT retrieval (raw query plus an abbreviation-expanded query, over SNOMED names enriched with every UMLS synonym of the CUI) and with a context-aware listwise reranker. The fusion weights are tuned on dev.

## Explicit negation handling (`negation.py`)

* **Rules (NegEx/ConText style):** pre-triggers (`no`, `denies`, `negative for`, `without` …), post-triggers (`… was ruled out`, `… negative`, `(-)`), pseudo-negations (`no change`, `gram negative`, `no acute distress` …) and terminators (`but`, `however`, `aside from` …).
* **Discharge-summary-aware sentence splitter:** wrapped lines (a single trailing space before `\n`) are not boundaries. Blank lines, bullets, `CV:` / `Ext-` sub-headers and hard line ends are.
* **Model:** `bvanaken/clinical-assertion-negation-bert` (PRESENT/ABSENT/POSSIBLE), combined with the rules: a rule-detected negation stands unless the model strongly disagrees (p_absent < 0.2), and the model alone negates only when very confident (p_absent ≥ 0.95).
* **Intrinsically negative findings** such as "no acute distress", "afebrile", "non-tender" and "No abnormality detected" are flagged `intrinsic_negative` and are not negated a second time.
* **Each entity gets:** `negated`, `neg_cue`, `negation_score`, `assertion` ∈ {present, absent, possible, hypothetical, historical, family}, and for negated findings a SNOMED CT post-coordinated expression: `413350009 : { 246090004 = <code>, 408729009 = 410516002 |Known absent| }`.
* **Negated mentions are tagged, not dropped.** The gold annotations of this dataset link "no [chest pain]" to the chest-pain code (854 immediately-negated gold mentions in test), so dropping them would lower recall.
* `09_negation_audit.py` creates a 200-row stratified sample to label by hand and scores the rules, the model and the combination.

## Run

```bash
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121   # or cu118
pip install -r ../requirements.txt
bash run_all.sh          # all stages; `bash run_all.sh 5` resumes from stage 5 (from look_back_ner/)
```

| stage | script | GPUs | notes |
|---|---|---|---|
| 1 | `scripts/01_prepare_data.py` | CPU | splits (dev = 10 % of training notes), gold files, out-of-fold dictionary |
| 2 | `../linkers/sapbert_ce/02_build_snomed_index.py` | 4 (torchrun) | reads `Data/UMLS.csv` once and caches the result; about 3 GB fp16 index |
| 3 | `scripts/03_train_lookback_ner.py` | 4 (torchrun) | run once per ensemble member |
| 4 | `../linkers/sapbert_ce/04_make_linker_data.py` | 4 (torchrun) | hard-negative candidates; prints candidate recall@K |
| 5 | `../linkers/sapbert_ce/05_train_reranker.py` | 4 (torchrun, DDP) | listwise cross-encoder |
| 6 | `scripts/06_tune_on_dev.py` | 1 | ensemble subset, fusion weights, gazetteer rate, abstention threshold |
| 7 | `scripts/07_run_pipeline.py --split test` | 1 | writes `outputs/predictions/test.{jsonl,csv}` |
| 8 | `scripts/08_evaluate.py --split test` | CPU | the report's metrics plus ablations and a negation breakdown |

### The same thing, one command at a time
Run these from `clinical_coding/look_back_ner` (the pipeline root, so the relative `outputs/...` paths resolve), in this order. They are also in `COMMANDS.md`. They are exactly what `run_all.sh` does. Every stage shows a tqdm bar with elapsed time and ETA; under `torchrun`, only rank 0 draws it, and since every GPU gets an equal shard its ETA is the stage's ETA. Times are rough estimates for 4× 2080 Ti.

```bash
# 0. environment (once)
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

Memory: all defaults fit in 11 GB with fp16 and gradient checkpointing. If you hit OOM, lower `--batch-size` (NER) or `--mentions-per-gpu` (reranker). Everything is tuned on dev. The test notes are only used in stages 7–8.

**Evaluation caveat:** `task2a/e2e_ner.py` scored on 10 % of the *training* notes. This pipeline scores on the official `test-notes.csv` / `test-annotations.csv`, as the assignment asks. Compare like with like.

## Layout
* `run_all.sh`, `COMMANDS.md`: how to run. `scripts/`: this pipeline's code (the shared linker is in `../linkers/sapbert_ce/`). `outputs/`: everything this pipeline writes (models, index, predictions, metrics). Data is read from `../Data`, requirements are `../requirements.txt` (shared with `normal_ner`).

## Files (in `scripts/`)
* `common.py`: data, splits, normalisation, units, sections, sentence splitter, DDP helpers.
* `lookback.py`: look-back windows, BIO labels, inference, unit-level ensemble decoding, gazetteer.
* The linker (`linking.py`, `abbreviations.py`, stages 2, 4, 5) is shared by all pipelines and lives in `../linkers/sapbert_ce/`; `common.py` puts that folder on the import path. Alternative linkers: `../linkers/README.md`.
* `negation.py`: rule engine, assertion model, combination, SNOMED post-coordination.
* `pipeline.py`: glue shared by tuning and inference.
