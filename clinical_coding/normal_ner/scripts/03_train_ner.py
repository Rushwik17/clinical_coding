"""Step 3 - train a standard (chunked) NER model (run once per encoder for the ensemble).

    torchrun --nproc_per_node 4 scripts/03_train_ner.py \
        --model emilyalsentzer/Bio_ClinicalBERT --output-dir outputs/ner/bioclinicalbert

Ablation of look_back_ner/scripts/03_train_lookback_ner.py. The ONLY change is
the windowing (see ner.py): consecutive non-overlapping 512-token chunks, loss
on every token, no section header, no look-back / look-ahead context.
Everything else is the same: train/dev split by note, all chunks of every note,
hyper-parameters, seed, Trainer settings, best-on-dev-F1 checkpoint.

--train-offsets defaults to "0" (one tiling, the standard setup). The look-back
run tiles twice ("0,128"); pass e.g. --train-offsets 0,255 to match its amount
of training data if you want to separate that effect from the windowing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from seqeval.metrics import f1_score, precision_score, recall_score
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          DataCollatorForTokenClassification, Trainer, TrainingArguments, set_seed)

from common import DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, notes_for, progress
from ner import CONFIG_NAME, LABELS, NERConfig, build_training_chunks


def chunks_for(split, tok, cfg, offsets, data_dir, out_dir):
    texts, ann = notes_for(data_dir, out_dir, split)
    spans = {}
    for r in ann.itertuples():
        spans.setdefault(r.note_id, []).append((int(r.start), int(r.end)))
    rows = []
    for nid, text in progress(texts.items(), f"building {split} chunks", total=len(texts), unit="note"):
        rows.extend(build_training_chunks(tok, text, spans.get(nid, []), cfg, offsets))
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--model", default="emilyalsentzer/Bio_ClinicalBERT")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--train-offsets", default="0",
                    help='comma list of chunk-tiling offsets, e.g. "0,255" for 2x data')
    ap.add_argument("--train-on-all", action="store_true",
                    help="also train on the dev notes (final refit; dev metrics become optimistic)")
    ap.add_argument("--epochs", type=float, default=8)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--batch-size", type=int, default=8, help="per GPU")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    set_seed(a.seed)

    cfg = NERConfig(max_length=a.max_length)
    tok = AutoTokenizer.from_pretrained(a.model, use_fast=True)
    offsets = tuple(int(x) for x in a.train_offsets.split(","))
    train = chunks_for("alltrain" if a.train_on_all else "train", tok, cfg, offsets, a.data_dir, a.out_dir)
    dev = chunks_for("dev", tok, cfg, (0,), a.data_dir, a.out_dir)
    print(f"train chunks {len(train)} | dev chunks {len(dev)}")

    model = AutoModelForTokenClassification.from_pretrained(
        a.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)})
    for prm in model.parameters():  # some checkpoints ship non-contiguous weights -> safetensors error
        prm.data = prm.data.contiguous()

    def metrics(p):
        logits, labels = p
        pred = logits.argmax(-1)
        T, P = [], []
        for pr, lb in zip(pred, labels):
            m = lb != -100
            T.append([LABELS[x] for x in lb[m]])
            P.append([LABELS[x] for x in pr[m]])
        return {"precision": precision_score(T, P), "recall": recall_score(T, P), "f1": f1_score(T, P)}

    args = TrainingArguments(
        output_dir=a.output_dir, eval_strategy="epoch", save_strategy="epoch",
        learning_rate=a.lr, warmup_ratio=0.1, weight_decay=0.01, lr_scheduler_type="linear",
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size * 2,
        gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True, logging_steps=25, save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1", greater_is_better=True,
        report_to="none", disable_tqdm=False, seed=a.seed, ddp_find_unused_parameters=False, dataloader_num_workers=2)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=dev,
                      data_collator=DataCollatorForTokenClassification(tok, label_pad_token_id=-100),
                      tokenizer=tok, compute_metrics=metrics)
    trainer.train()
    final = trainer.evaluate()  # all ranks must take part under DDP
    trainer.save_model(a.output_dir)
    if trainer.is_world_process_zero():
        tok.save_pretrained(a.output_dir)
        (Path(a.output_dir) / CONFIG_NAME).write_text(json.dumps(cfg.to_dict(), indent=1))
        print("dev (chunk-level seqeval):", final)


if __name__ == "__main__":
    main()
