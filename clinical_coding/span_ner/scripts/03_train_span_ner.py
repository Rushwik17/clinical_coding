"""Step 3 - train a look-back SPAN NER model (run once per encoder for the ensemble).

    torchrun --nproc_per_node 4 scripts/03_train_span_ner.py \
        --model emilyalsentzer/Bio_ClinicalBERT --lr 4e-5 --output-dir outputs/ner/bioclinicalbert

Same encoders, look-back windows, section headers, tiling offsets, epochs,
batch size, seed and Trainer settings as look_back_ner/scripts/03_train_lookback_ner.py.
What changes (see spanner.py): a span classifier over every <= 8-unit span whose
first unit is in the window focus, with out-of-fold dictionary features.
Train notes of fold k see a dictionary built from the other folds only; dev
notes see all train folds (exactly what 06_tune_on_dev.py uses).
Model selection: best span-level F1 (threshold 0.5) on the dev windows.
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

from common import DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, is_main_process, load_splits, notes_for, progress
from linking import MentionDictionary
from lookback import LBConfig
from spanner import build_training_windows, collate, make_model, save_model


class Windows(torch.utils.data.Dataset):
    """Plain list of numpy rows (far smaller than an Arrow table of nested Python lists)."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def windows_for(split, tok, cfg, offsets, a, max_w, limit=0):
    sp = load_splits(a.out_dir)
    train_folds = [f"f{i}" for i in range(sp["n_folds"])]
    texts, ann = notes_for(a.data_dir, a.out_dir, split)
    spans = {}
    for r in ann.itertuples():
        spans.setdefault(r.note_id, []).append((int(r.start), int(r.end)))
    forms_cache = {}
    rows = []
    items = list(texts.items())[:limit] if limit else list(texts.items())
    for nid, text in progress(items, f"building {split} span windows", total=len(items), unit="note"):
        fold = sp["fold_of"][nid] if split in ("train", "alltrain") else "dev"
        if fold not in forms_cache:  # out-of-fold dictionary for this note
            groups = [g for g in train_folds if g != fold]
            forms_cache[fold] = MentionDictionary(Path(a.out_dir) / "mention_dict.json", groups).gazetteer_forms()
        rows.extend(build_training_windows(tok, text, spans.get(nid, []), forms_cache[fold], cfg, max_w, offsets))
    return Windows(rows)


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
    ap.add_argument("--max-width", type=int, default=8, help="max span length in word units")
    ap.add_argument("--hidden", type=int, default=256, help="span MLP hidden size")
    ap.add_argument("--epochs", type=float, default=8)
    ap.add_argument("--lr", type=float, default=4e-5, help="encoder learning rate")
    ap.add_argument("--head-lr", type=float, default=1e-3, help="span head learning rate")
    ap.add_argument("--batch-size", type=int, default=8, help="per GPU")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-notes", type=int, default=0, help=argparse.SUPPRESS)  # smoke tests
    ap.add_argument("--max-steps", type=int, default=-1, help=argparse.SUPPRESS)
    a = ap.parse_args()
    set_seed(a.seed)

    cfg = LBConfig(max_length=a.max_length, focus=a.focus, lookback=a.lookback,
                   use_section=not a.no_section)
    tok = AutoTokenizer.from_pretrained(a.model, use_fast=True)
    offsets = tuple(int(x) for x in a.train_offsets.split(","))
    train = windows_for("train", tok, cfg, offsets, a, a.max_width, a.limit_notes)
    dev = windows_for("dev", tok, cfg, (0,), a, a.max_width, max(0, a.limit_notes // 4))
    if is_main_process():
        n_sp = sum(len(r["span_start"]) for r in train.rows)
        n_pos = int(sum(r["labels"].sum() for r in train.rows))
        print(f"train windows {len(train)} ({n_sp} spans, {n_pos} positive) | dev windows {len(dev)}")

    model = make_model(a.model, a.max_width, a.hidden)
    for prm in model.parameters():  # some checkpoints ship non-contiguous weights -> safetensors error
        prm.data = prm.data.contiguous()
    if torch.cuda.is_available():
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    no_decay = ("bias", "LayerNorm.weight", "layer_norm")
    enc = [(n, p) for n, p in model.named_parameters() if n.startswith("encoder.")]
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([
        {"params": [p for n, p in enc if not any(x in n for x in no_decay)], "lr": a.lr, "weight_decay": 0.01},
        {"params": [p for n, p in enc if any(x in n for x in no_decay)], "lr": a.lr, "weight_decay": 0.0},
        {"params": head, "lr": a.head_lr, "weight_decay": 0.01},
    ])

    def metrics(p):
        logits, labels = p
        m = labels != -100
        pred = (logits[m] > 0) & True
        gold = labels[m] == 1
        tp = int((pred & gold).sum())
        P = tp / max(1, int(pred.sum()))
        R = tp / max(1, int(gold.sum()))
        return {"precision": P, "recall": R, "f1": 2 * P * R / max(1e-9, P + R)}

    args = TrainingArguments(
        output_dir=a.output_dir, eval_strategy="epoch", save_strategy="epoch",
        learning_rate=a.lr, warmup_ratio=0.1, weight_decay=0.01, lr_scheduler_type="linear",
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size * 2,
        gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs, max_steps=a.max_steps,
        fp16=torch.cuda.is_available(), logging_steps=25, save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1", greater_is_better=True,
        report_to="none", disable_tqdm=False, seed=a.seed, ddp_find_unused_parameters=False,
        dataloader_num_workers=2, remove_unused_columns=False, label_names=["labels"],
        save_safetensors=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=dev,
                      data_collator=partial(collate, pad_id=pad), compute_metrics=metrics,
                      optimizers=(opt, None))
    trainer.train()
    final = trainer.evaluate()  # all ranks must take part under DDP
    if trainer.is_world_process_zero():
        save_model(trainer.model, tok, a.output_dir, cfg,
                   {"max_width": a.max_width, "hidden": a.hidden, "base_model": a.model,
                    "dev_window_metrics": {k: float(v) for k, v in final.items() if isinstance(v, (int, float, np.floating))}})
        print("dev (span-level, window, thr 0.5):", final)


if __name__ == "__main__":
    main()
