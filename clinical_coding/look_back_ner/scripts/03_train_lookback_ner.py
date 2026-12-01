"""Step 3 - train a look-back NER model (run once per encoder for the ensemble).

    torchrun --nproc_per_node 4 scripts/03_train_lookback_ner.py \
        --model emilyalsentzer/Bio_ClinicalBERT --output-dir outputs/ner/bioclinicalbert

Fixes w.r.t. task2a/train_ner.py:
  * look-back windows (loss only on the focus part, see lookback.py) + section header;
  * ALL windows of every note are used (the old script sub-sampled 12 chunks/note);
  * train/dev split is by NOTE (the old split was by chunk, so overlapping chunks
    of the same note leaked into the eval set and model selection was optimistic);
  * windows are tiled at two offsets as augmentation.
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
from lookback import LABELS, LBConfig, build_training_windows


def windows_for(split, tok, cfg, offsets, data_dir, out_dir):
    texts, ann = notes_for(data_dir, out_dir, split)
    spans = {}
    for r in ann.itertuples():
        spans.setdefault(r.note_id, []).append((int(r.start), int(r.end)))
    rows = []
    for nid, text in progress(texts.items(), f"building {split} windows", total=len(texts), unit="note"):
        rows.extend(build_training_windows(tok, text, spans.get(nid, []), cfg, offsets))
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--model", default="emilyalsentzer/Bio_ClinicalBERT")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--focus", type=int, default=256)
    ap.add_argument("--lookback", type=int, default=128)
    ap.add_argument("--no-section", action="store_true")
    ap.add_argument("--train-offsets", default="0,128")
    ap.add_argument("--train-on-all", action="store_true",
                    help="also train on the dev notes (final refit; dev metrics become optimistic)")
    ap.add_argument("--epochs", type=float, default=8)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--batch-size", type=int, default=8, help="per GPU")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    set_seed(a.seed)

    cfg = LBConfig(max_length=a.max_length, focus=a.focus, lookback=a.lookback,
                   use_section=not a.no_section)
    tok = AutoTokenizer.from_pretrained(a.model, use_fast=True)
    offsets = tuple(int(x) for x in a.train_offsets.split(","))
    train = windows_for("alltrain" if a.train_on_all else "train", tok, cfg, offsets, a.data_dir, a.out_dir)
    dev = windows_for("dev", tok, cfg, (0,), a.data_dir, a.out_dir)
    print(f"train windows {len(train)} | dev windows {len(dev)}")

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
        (Path(a.output_dir) / "lookback_config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
        print("dev (window-level seqeval):", final)


if __name__ == "__main__":
    main()
