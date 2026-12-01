"""Step 5 - listwise context-aware cross-encoder reranker (DDP).

    torchrun --nproc_per_node 4 ../linkers/sapbert_ce/05_train_reranker.py

For each gold mention the model scores (mention-in-context, candidate) pairs
for its N candidates and is trained with softmax cross-entropy over the list
(gold forced into the list).  Compared with the old linker (pointwise BCE,
entity string only, random negatives) this sees the section header and ±120
characters of context and learns to separate hard negatives.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Run from a pipeline root (e.g. look_back_ner/): common.py comes from ./scripts and
# outputs go to ./outputs, as for the pipeline's own stages.
if not (_Path.cwd() / "scripts" / "common.py").exists():
    _sys.exit("run this from a pipeline root, e.g. `cd look_back_ner && python ../linkers/sapbert_ce/<script>`")
_sys.path.insert(0, str(_Path.cwd() / "scripts"))

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from common import DEFAULT_OUT_DIR, dist_cleanup, dist_setup, progress, read_jsonl
from linking import concept_text, load_concepts, query_text


class Scorer(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, 1)
        for prm in self.enc.parameters():
            prm.data = prm.data.contiguous()

    def forward(self, **kw):
        return self.head(self.enc(**kw).last_hidden_state[:, 0]).squeeze(-1)


def build_examples(recs, concepts, n_cand, force_gold, max_per_key=None, rng=None):
    ex, seen = [], Counter()
    for r in recs:
        if r["gold"] not in concepts:
            continue
        if max_per_key:
            key = (r["text_norm"], r["gold"], r.get("section", ""))
            seen[key] += 1
            if seen[key] > max_per_key:
                continue
        codes = [c["code"] for c in r["cands"][:n_cand]]
        if r["gold"] not in codes:
            if not force_gold:
                ex.append((query_text(r), [concept_text(c, concepts) for c in codes], -1))
                continue
            codes = codes[: n_cand - 1] + [r["gold"]]
            if rng:
                rng.shuffle(codes)
        if not codes:
            continue
        ex.append((query_text(r), [concept_text(c, concepts) for c in codes], codes.index(r["gold"])))
    return ex


def batches(ex, bs, shuffle, rng):
    idx = list(range(len(ex)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [ex[j] for j in idx[i:i + bs]]


def step_scores(model, tok, batch, device, max_length):
    qs, cs, owners = [], [], []
    for k, (q, cands, _) in enumerate(batch):
        for c in cands:
            qs.append(q)
            cs.append(c)
            owners.append(k)
    enc = tok(qs, cs, padding=True, truncation="longest_first", max_length=max_length,
              return_tensors="pt").to(device)
    flat = model(**enc).float()
    out, pos = [], 0
    for q, cands, _ in batch:
        out.append(flat[pos:pos + len(cands)])
        pos += len(cands)
    return out


@torch.no_grad()
def evaluate(model, tok, ex, device, bs, max_length, world):
    model.eval()
    correct = total = in_list = 0
    for batch in progress(batches(ex, bs, False, None), "reranker dev eval", total=math.ceil(len(ex) / bs),
                          leave=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            scores = step_scores(model, tok, batch, device, max_length)
        for s, (_, _, lab) in zip(scores, batch):
            total += 1
            if lab >= 0:
                in_list += 1
                correct += int(int(s.argmax()) == lab)
    t = torch.tensor([correct, total, in_list], device=device, dtype=torch.long)
    if world > 1:
        dist.all_reduce(t)
    c, n, il = t.tolist()
    model.train()
    return {"acc_all": c / max(1, n), "acc_in_list": c / max(1, il), "gold_in_list": il / max(1, n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--model", default="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--n-cand", type=int, default=24)
    ap.add_argument("--mentions-per-gpu", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=160)
    ap.add_argument("--max-per-key", type=int, default=8,
                    help="cap identical (mention, gold, section) examples, e.g. 400x 'wbc'")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)  # smoke tests
    a = ap.parse_args()
    out = Path(a.out_dir)
    save_dir = Path(a.output_dir or out / "reranker")
    rank, world, local, device = dist_setup()
    rng = random.Random(a.seed + rank)
    torch.manual_seed(a.seed)

    concepts = load_concepts(str(out / "index"))
    train = build_examples(read_jsonl(out / "linker/train_cands.jsonl"), concepts, a.n_cand, True,
                           a.max_per_key, random.Random(a.seed))
    dev = build_examples(read_jsonl(out / "linker/dev_cands.jsonl"), concepts, a.n_cand, False)
    random.Random(a.seed).shuffle(train)
    if a.limit:
        train, dev = train[: a.limit], dev[: a.limit]
    train = train[rank::world]
    dev = dev[rank::world]
    if rank == 0:
        print(f"train examples/rank {len(train)} | dev examples/rank {len(dev)}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = Scorer(a.model).to(device)
    model.enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ddp = DDP(model, device_ids=[local], find_unused_parameters=True) if world > 1 else model
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    # same number of steps on every rank (avoid DDP hangs on uneven shards)
    n = torch.tensor([len(train)], device=device)
    if world > 1:
        dist.all_reduce(n, op=dist.ReduceOp.MIN)
    n_min = int(n.item())
    steps_per_epoch = math.ceil(n_min / a.mentions_per_gpu)
    total = steps_per_epoch * a.epochs // a.grad_accum
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    use_amp = torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best = -1.0
    for ep in range(a.epochs):
        ddp.train()
        rng.shuffle(train)
        ep_train = train[:n_min]
        run_loss, n_loss = 0.0, 0
        bar = progress(batches(ep_train, a.mentions_per_gpu, False, rng), f"reranker epoch {ep + 1}/{a.epochs}",
                       total=steps_per_epoch, unit="step")
        for it, batch in enumerate(bar):
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                scores = step_scores(ddp, tok, batch, device, a.max_length)
            loss = torch.stack([torch.nn.functional.cross_entropy(s.unsqueeze(0), torch.tensor([lab], device=device))
                                for s, (_, _, lab) in zip(scores, batch)]).mean() / a.grad_accum
            scaler.scale(loss).backward()
            if (it + 1) % a.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            run_loss += loss.item() * a.grad_accum
            n_loss += 1
            if (it + 1) % 25 == 0:
                bar.set_postfix(loss=f"{run_loss / n_loss:.4f}", lr=f"{sched.get_last_lr()[0]:.2e}")
                run_loss, n_loss = 0.0, 0
        bar.close()
        m = evaluate(model, tok, dev, device, a.mentions_per_gpu * 4, a.max_length, world)
        if rank == 0:
            print(f"epoch {ep} dev {m}", flush=True)
            if m["acc_all"] > best:
                best = m["acc_all"]
                save_dir.mkdir(parents=True, exist_ok=True)
                model.enc.save_pretrained(save_dir)
                tok.save_pretrained(save_dir)
                torch.save(model.head.state_dict(), save_dir / "rerank_head.pt")
                (save_dir / "rerank_config.json").write_text(json.dumps({"n_cand": a.n_cand,
                                                                         "max_length": a.max_length,
                                                                         "dev": m}, indent=1))
                print(f"  saved -> {save_dir}", flush=True)
        if world > 1:
            dist.barrier()
    dist_cleanup(world)


if __name__ == "__main__":
    main()
