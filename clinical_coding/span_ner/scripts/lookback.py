"""Look-back NER: windowing, BIO labelling, inference and unit-level decoding.

Why "look-back"?  The baseline (task2a / task3) cut every note into
overlapping 512-token chunks and let later chunks *overwrite* earlier
predictions.  Tokens near a chunk edge were therefore predicted with almost
no left context, and entities straddling an edge were split (one of the error
classes in the report).

Here every window has three parts:

    [CLS] <section header> [SEP]  <look-back ctx> <FOCUS> <look-ahead ctx>  [SEP]
                                   ^ no loss       ^ loss  ^ no loss

* FOCUS tokens (default 256) are the only tokens that receive a loss during
  training and the only tokens whose predictions are kept at inference, so
  every token of the note is predicted exactly once, from a window where it
  has >= `lookback` tokens of left context (default 128) and the rest of the
  512 budget as right context.
* The model also "looks back" beyond the window: the nearest preceding section
  header ("Physical Exam", "Pertinent Results", "Discharge Medications" ...) is
  prepended.  This disambiguates short tokens like "ra", "cl", "mg", "pt".
* At training time windows are tiled at several offsets (0 and focus/2) as
  augmentation, so each token is seen with different context lengths.

Decoding happens on *units* (words / punctuation marks, see common.units) so
models with different tokenizers can be ensembled by averaging per-unit
O/B/I probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common import find_sections, section_at, units

LABELS = ["O", "B-ENT", "I-ENT"]
L2I = {l: i for i, l in enumerate(LABELS)}


@dataclass
class LBConfig:
    max_length: int = 512
    focus: int = 256
    lookback: int = 128
    max_header: int = 16
    use_section: bool = True

    def to_dict(self):
        return dict(self.__dict__)


def tokenize_note(tok, text: str):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False,
              verbose=False)
    return enc["input_ids"], enc["offset_mapping"]


def header_ids(tok, header: str, cfg: LBConfig) -> list[int]:
    if not cfg.use_section or not header:
        return []
    return tok(f"section : {header}", add_special_tokens=False)["input_ids"][: cfg.max_header]


def make_windows(n: int, cfg: LBConfig, budget: int, offset: int = 0):
    """Yield (ctx_start, focus_start, focus_end, ctx_end) token indices."""
    focus = min(cfg.focus, budget)
    starts = list(range(offset, n, focus))
    if offset > 0:
        starts = [0] + starts if offset < focus else starts
    for i, fs in enumerate(starts):
        fe = min(n, starts[i + 1]) if i + 1 < len(starts) else min(n, fs + focus)
        fe = min(fe, fs + focus)
        flen = fe - fs
        lb = min(cfg.lookback, fs, budget - flen)
        cs = fs - lb
        ce = min(n, fe + (budget - flen - lb))
        # if we hit the end of the note, spend the unused budget looking further back
        spare = budget - (ce - cs)
        if spare > 0:
            cs = max(0, cs - spare)
        yield cs, fs, fe, ce


def build_inputs(tok, ids, win, hdr, cfg):
    cs, fs, fe, ce = win
    cls_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    prefix = [cls_id] + (hdr + [sep_id] if hdr else [])
    input_ids = prefix + list(ids[cs:ce]) + [sep_id]
    focus_pos = list(range(len(prefix) + (fs - cs), len(prefix) + (fe - cs)))
    return input_ids, focus_pos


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


def build_training_windows(tok, text: str, spans, cfg: LBConfig, offsets_list=(0,)):
    """Return list of dicts(input_ids, attention_mask, labels) for one note."""
    ids, offs = tokenize_note(tok, text)
    n = len(ids)
    if n == 0:
        return []
    sid, starts = char_bio(len(text), spans)
    tok_lab = token_labels(offs, sid, starts)
    sections = find_sections(text) if cfg.use_section else []
    rows = []
    for off in offsets_list:
        for win in make_windows(n, cfg, cfg.max_length - 3 - cfg.max_header if cfg.use_section
                                else cfg.max_length - 2, offset=off):
            hdr = header_ids(tok, section_at(sections, offs[win[1]][0]), cfg)
            inp, fpos = build_inputs(tok, ids, win, hdr, cfg)
            labels = [-100] * len(inp)
            for p, t in zip(fpos, range(win[1], win[2])):
                labels[p] = tok_lab[t]
            rows.append({"input_ids": inp, "attention_mask": [1] * len(inp), "labels": labels})
    return rows


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------
def predict_token_probs(model, tok, text: str, cfg: LBConfig, device, batch_size: int = 16):
    """Return (probs[n_tokens,3], offsets) with each token predicted once."""
    import torch

    ids, offs = tokenize_note(tok, text)
    n = len(ids)
    probs = np.zeros((n, 3), dtype=np.float32)
    probs[:, 0] = 1.0
    if n == 0:
        return probs, offs
    sections = find_sections(text) if cfg.use_section else []
    budget = cfg.max_length - 3 - cfg.max_header if cfg.use_section else cfg.max_length - 2
    items = []
    for win in make_windows(n, cfg, budget, offset=0):
        hdr = header_ids(tok, section_at(sections, offs[win[1]][0]), cfg)
        inp, fpos = build_inputs(tok, ids, win, hdr, cfg)
        items.append((inp, fpos, win))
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
        for b, (_, fpos, win) in enumerate(chunk):
            probs[win[1]:win[2]] = p[b, fpos]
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
            tok = AutoTokenizer.from_pretrained(d, use_fast=True)
            model = AutoModelForTokenClassification.from_pretrained(d).to(device).eval()
            cfgp = Path(d) / "lookback_config.json"
            cfg = LBConfig(**json.loads(cfgp.read_text())) if cfgp.exists() else LBConfig()
            self.members.append((tok, model, cfg))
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
