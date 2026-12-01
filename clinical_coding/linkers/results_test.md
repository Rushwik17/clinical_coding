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
