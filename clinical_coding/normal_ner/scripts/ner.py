"""Standard (chunked) NER: the ablation baseline for look_back_ner/scripts/lookback.py.

This is the usual way to run a BERT token classifier over long notes:

    [CLS] <chunk of max_length-2 tokens> [SEP]
           ^ every token gets a loss and keeps its prediction

* The note is tokenised once and cut into consecutive, NON-overlapping chunks
  of `max_length - 2` sub-word tokens. Every token belongs to exactly one chunk,
  so every token is predicted exactly once (no overwriting), but a token at the
  start of a chunk has no left context and one at the end has no right context.
* No section header is prepended.
* Training uses every chunk of every note, tiled once (offset 0) by default.

What is deliberately IDENTICAL to lookback.py, so the ablation only changes the
windowing:  BIO labels, sub-word -> unit projection, unit-level ensemble
decoding with BIO repair, the NEREnsemble interface and the gazetteer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common import units

LABELS = ["O", "B-ENT", "I-ENT"]
L2I = {l: i for i, l in enumerate(LABELS)}
CONFIG_NAME = "ner_config.json"


@dataclass
class NERConfig:
    max_length: int = 512

    @property
    def budget(self) -> int:  # tokens per chunk after [CLS] ... [SEP]
        return self.max_length - 2

    def to_dict(self):
        return {"max_length": self.max_length, "windowing": "chunked"}


def tokenize_note(tok, text: str):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False,
              verbose=False)
    return enc["input_ids"], enc["offset_mapping"]


def make_chunks(n: int, cfg: NERConfig, offset: int = 0):
    """Yield (start, end) token indices of consecutive non-overlapping chunks.
    offset > 0 shifts the tiling (the first chunk is then [0, offset))."""
    b = cfg.budget
    starts = list(range(offset % b, n, b)) if offset else list(range(0, n, b))
    if starts and starts[0] > 0:
        starts = [0] + starts
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else min(n, s + b)
        yield s, e


def build_inputs(tok, ids, chunk):
    s, e = chunk
    cls_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    input_ids = [cls_id] + list(ids[s:e]) + [sep_id]
    pos = list(range(1, 1 + (e - s)))
    return input_ids, pos


def char_bio(text_len: int, spans) -> tuple[np.ndarray, np.ndarray]:
    """Per-char span id (-1 outside) and span start lookup."""
    sid = np.full(text_len, -1, dtype=np.int64)
    starts = []
    for k, (s, e) in enumerate(sorted(spans)):
        sid[s:e] = k
        starts.append(s)
    return sid, np.array(starts, dtype=np.int64)


def token_labels(offsets, sid, starts) -> list[int]:
    labs = []
    for a, b in offsets:
        if b <= a:
            labs.append(L2I["O"])
            continue
        seg = sid[a:b]
        inside = np.nonzero(seg >= 0)[0]
        if len(inside) == 0:
            labs.append(L2I["O"])
            continue
        k = seg[inside[0]]
        first_char = a + inside[0]
        labs.append(L2I["B-ENT"] if first_char == starts[k] else L2I["I-ENT"])
    return labs


def build_training_chunks(tok, text: str, spans, cfg: NERConfig, offsets_list=(0,)):
    """Return list of dicts(input_ids, attention_mask, labels) for one note."""
    ids, offs = tokenize_note(tok, text)
    n = len(ids)
    if n == 0:
        return []
    sid, starts = char_bio(len(text), spans)
    tok_lab = token_labels(offs, sid, starts)
    rows = []
    for off in offsets_list:
        for ch in make_chunks(n, cfg, offset=off):
            inp, pos = build_inputs(tok, ids, ch)
            labels = [-100] * len(inp)
            for p, t in zip(pos, range(ch[0], ch[1])):
                labels[p] = tok_lab[t]
            rows.append({"input_ids": inp, "attention_mask": [1] * len(inp), "labels": labels})
    return rows


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------
def predict_token_probs(model, tok, text: str, cfg: NERConfig, device, batch_size: int = 16):
    """Return (probs[n_tokens,3], offsets) with each token predicted once."""
    import torch

    ids, offs = tokenize_note(tok, text)
    n = len(ids)
    probs = np.zeros((n, 3), dtype=np.float32)
    probs[:, 0] = 1.0
    if n == 0:
        return probs, offs
    items = []
    for ch in make_chunks(n, cfg, offset=0):
        inp, pos = build_inputs(tok, ids, ch)
        items.append((inp, pos, ch))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        L = max(len(x[0]) for x in chunk)
        inp = torch.tensor([x[0] + [pad] * (L - len(x[0])) for x in chunk], device=device)
        att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in chunk], device=device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                             enabled=str(device).startswith("cuda")):
            logits = model(input_ids=inp, attention_mask=att).logits.float()
        p = torch.softmax(logits, -1).cpu().numpy()
        for b, (_, pos, ch) in enumerate(chunk):
            probs[ch[0]:ch[1]] = p[b, pos]
    return probs, offs


def unit_probs(text: str, tok_probs: np.ndarray, offs, us) -> np.ndarray:
    """Project token O/B/I probs onto units."""
    char_tok = np.full(len(text) + 1, -1, dtype=np.int64)
    for t, (a, b) in enumerate(offs):
        if b > a:
            char_tok[a:b] = t
    out = np.zeros((len(us), 3), dtype=np.float32)
    for u, (a, b) in enumerate(us):
        t = char_tok[a]
        if t < 0:
            out[u] = (1.0, 0.0, 0.0)
        elif offs[t][0] == a:
            out[u] = tok_probs[t]
        else:  # unit starts inside a token -> it can only continue that token's label
            p = tok_probs[t]
            out[u] = (p[0], 0.0, p[1] + p[2])
    return out


def decode_units(text: str, us, up: np.ndarray):
    """BIO decode with repair (I after O -> B). Returns [(start,end,conf)]."""
    lab = up.argmax(1)
    spans, cur = [], None
    for u, l in enumerate(lab):
        if l == 1 or (l == 2 and cur is None):
            if cur is not None:
                spans.append(cur)
            cur = [us[u][0], us[u][1], [1.0 - up[u, 0]]]
        elif l == 2:
            cur[1] = us[u][1]
            cur[2].append(1.0 - up[u, 0])
        else:
            if cur is not None:
                spans.append(cur)
                cur = None
    if cur is not None:
        spans.append(cur)
    return [(s, e, float(np.mean(c))) for s, e, c in spans]


class NEREnsemble:
    def __init__(self, model_dirs: list[str], device):
        import json
        from pathlib import Path

        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.members = []
        for d in model_dirs:
            if (Path(d) / "lookback_config.json").exists() and not (Path(d) / CONFIG_NAME).exists():
                raise ValueError(f"{d} is a look-back NER model; this pipeline expects standard NER models")
            tok = AutoTokenizer.from_pretrained(d, use_fast=True)
            model = AutoModelForTokenClassification.from_pretrained(d).to(device).eval()
            cfgp = Path(d) / CONFIG_NAME
            ml = json.loads(cfgp.read_text()).get("max_length", 512) if cfgp.exists() else 512
            self.members.append((tok, model, NERConfig(max_length=ml)))
        self.device = device

    def unit_probs(self, text: str):
        us = units(text)
        acc = np.zeros((len(us), 3), dtype=np.float32)
        per_model = []
        for tok, model, cfg in self.members:
            tp, offs = predict_token_probs(model, tok, text, cfg, self.device)
            up = unit_probs(text, tp, offs, us)
            per_model.append(up)
            acc += up
        return us, acc / max(1, len(self.members)), per_model

    def predict(self, text: str, members: list[int] | None = None):
        us, avg, per_model = self.unit_probs(text)
        if members is not None:
            avg = np.mean([per_model[i] for i in members], axis=0)
        return decode_units(text, us, avg)


# --------------------------------------------------------------------------
# Gazetteer recall boost: training surface forms with a high annotation rate
# (unchanged from lookback.py)
# --------------------------------------------------------------------------
def gazetteer_matches(text: str, forms: dict, min_rate: float, min_occ: int = 2,
                      max_n: int = 8):
    """forms: {unit_tuple: (rate, occ)} -> non-overlapping longest matches."""
    us = units(text)
    toks = [text[a:b].lower() for a, b in us]
    out = []
    i = 0
    while i < len(us):
        hit = None
        for n in range(min(max_n, len(us) - i), 0, -1):
            key = tuple(toks[i:i + n])
            v = forms.get(key)
            if v is not None and v[0] >= min_rate and v[1] >= min_occ:
                hit = (us[i][0], us[i + n - 1][1], v[0], n)
                break
        if hit:
            out.append(hit[:3])
            i += hit[3]
        else:
            i += 1
    return out


def add_gazetteer(spans, text, forms, min_rate):
    """Add dictionary matches that do not overlap NER spans."""
    if min_rate is None or min_rate > 1:
        return spans
    occupied = np.zeros(len(text) + 1, dtype=bool)
    for s, e, _ in spans:
        occupied[s:e] = True
    out = list(spans)
    for s, e, r in gazetteer_matches(text, forms, min_rate):
        if not occupied[s:e].any():
            out.append((s, e, float(r)))
            occupied[s:e] = True
    return sorted(out)
