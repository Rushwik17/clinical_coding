# Clinical coding (SNOMED CT + UMLS CUI): four NER approaches, one shared linker

```
clinical_coding/
├── Data/                 shared inputs (notes, annotations, UMLS.csv), read-only
├── requirements.txt      shared by look_back_ner, normal_ner, span_ner
├── look_back_ner/        main pipeline: look-back BIO NER (2x BERT ensemble)
├── normal_ner/           ablation: standard chunked BIO NER, everything else the same
├── span_ner/             look-back windows + span classifier with dictionary features (same compute)
├── crf_ner/              low-compute: CPU linear-chain CRF NER (own requirements.txt)
│     each pipeline: README.md  COMMANDS.md  run_all.sh  scripts/  outputs/
└── linkers/              concept linking, shared by all four pipelines (own requirements.txt)
    ├── sapbert_ce/       the main linker: SapBERT + cross-encoder + fusion (linking.py, stages 2, 4, 5)
    ├── cpu/              stage 10: TF-IDF candidates + GBDT ranker, no neural network
    └── prototypes/       earlier gold-span experiments
```

Stages 1, 2, 4 and 5 (splits, dictionary, SNOMED index, linker candidates, reranker) do not depend on NER; the code of 2, 4 and 5 is in `linkers/sapbert_ce/`, the files they write stay in each pipeline's `outputs/`. Every pipeline can reuse look_back_ner's copies with `SHARED_OUT=../look_back_ner/outputs bash run_all.sh`, so all four share an identical linker and differ only in NER.

Official test notes (68 notes, 23,234 gold mentions), same linker for all:

| pipeline | NER | NER compute | NER P / R / F1 | E2E SNOMED P / R / F1 | E2E CUI F1 |
|---|---|---|---|---|---|
| **span_ner** | look-back span + dictionary, 2x BERT | 4 GPUs | **0.823** / **0.786** / **0.804** | **0.811** / **0.705** / **0.754** | **0.756** |
| look_back_ner | look-back BIO, 2x BERT | 4 GPUs | 0.776 / 0.784 / 0.780 | 0.785 / 0.699 / 0.739 | 0.741 |
| normal_ner | chunked BIO, 2x BERT | 4 GPUs | 0.754 / 0.762 / 0.758 | 0.775 / 0.678 / 0.723 | 0.725 |
| crf_ner | CRF + dictionary features | 1 CPU core, ~1 min | 0.776 / 0.742 / 0.758 | 0.778 / 0.674 / 0.723 | 0.724 |

Paired bootstrap over notes (5000 resamples): span > look-back > normal are all significant (95 % CIs exclude 0); crf vs normal is a tie (E2E diff -0.0008, CI [-0.0075, +0.0060]).

Quick start:
```bash
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt                 # crf_ner: pip install -r crf_ner/requirements.txt
bash look_back_ner/run_all.sh
SHARED_OUT=../look_back_ner/outputs bash normal_ner/run_all.sh
SHARED_OUT=../look_back_ner/outputs bash span_ner/run_all.sh
SHARED_OUT=../look_back_ner/outputs bash crf_ner/run_all.sh
```

CPU linker (no neural network) on the same mentions, for all four pipelines: 1.0-1.3 E2E F1 below the shared linker in every pipeline (local run, see `linkers/README.md`).
```bash
pip install scikit-learn==1.5.2
bash linkers/cpu/run_relink.sh      # 4 more end-to-end scores -> linkers/results_test.md
```
