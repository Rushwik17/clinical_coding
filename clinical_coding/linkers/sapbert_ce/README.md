# sapbert_ce: the shared linker (used by stage 7 of every pipeline)

SapBERT candidate retrieval, then a listwise BERT cross-encoder reranker, then linear fusion with dictionary features, then abstention.

| file | what |
|---|---|
| `linking.py` | mention dictionary, SapBERT encoder and index, `CandidateGenerator`, `Reranker`, fusion (`fuse`, `choose`) |
| `abbreviations.py` | curated clinical abbreviations plus abbreviations mined from training |
| `02_build_snomed_index.py` | stage 2: SapBERT index over 697k SNOMED CT + UMLS-synonym strings → `outputs/index/` |
| `04_make_linker_data.py` | stage 4: out-of-fold candidate lists for train/dev gold mentions → `outputs/linker/` |
| `05_train_reranker.py` | stage 5: listwise cross-encoder → `outputs/reranker/` |

The fusion weights and abstention threshold are tuned in each pipeline's stage 6 (`scripts/06_tune_on_dev.py`) and applied in stage 7 (`scripts/07_run_pipeline.py`); both import `linking.py` from here.

Run the stage scripts from a pipeline root, so they pick up that pipeline's `scripts/common.py` and write to its `outputs/`:

```bash
cd look_back_ner
torchrun --standalone --nproc_per_node 4 ../linkers/sapbert_ce/02_build_snomed_index.py --sapbert cambridgeltl/SapBERT-from-PubMedBERT-fulltext
torchrun --standalone --nproc_per_node 4 ../linkers/sapbert_ce/04_make_linker_data.py --sapbert cambridgeltl/SapBERT-from-PubMedBERT-fulltext
torchrun --standalone --nproc_per_node 4 ../linkers/sapbert_ce/05_train_reranker.py --model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext
```

`run_all.sh` does this. With `SHARED_OUT=../look_back_ner/outputs`, the other pipelines symlink look-back's index, linker and reranker instead of rebuilding them.
