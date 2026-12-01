"""Look-back SPAN NER: score whole candidate spans instead of tagging tokens B/I/O.

Motivation (from the look_back_ner vs normal_ner comparison): lenient-overlap
NER F1 is ~0.90 but exact-span F1 is ~0.78, i.e. most NER errors are boundary
errors (the entity is found, its edges are wrong).  A BIO tagger decides every
boundary token by token; a span model looks at the whole candidate at once and
picks the best-scoring, non-overlapping spans.

Model (same encoders and same look-back windows as lookback.py):

    [CLS] section header [SEP] look-back | FOCUS | look-ahead [SEP]  -> encoder -> h
    for every span (i .. j) of <= max_width word units whose FIRST unit starts in FOCUS:
        score = MLP([ h[first token of unit i] ; h[last token of unit j] ;
                      width embedding ; dictionary features ])
    dictionary features (out-of-fold mention dictionary, no leakage):
        seen-in-training-as-a-mention, annotation rate, log occurrences, crosses-newline

* Gold spans in this data never overlap and 99.9 % are <= 8 units, so
  max_width = 8 loses ~0.1 % of recall (~0.2 % are not unit-aligned anyway).
* Every span is scored exactly once (its start unit lies in exactly one focus).
* Decoding: average span probabilities over ensemble members (spans are defined
  on units, so different tokenizers ensemble cleanly), then greedily take the
  highest-scoring spans above a threshold (tuned on dev) that do not overlap.
* Compute is the same as look-back NER: one encoder pass per window, plus a
  tiny MLP over ~1.6k spans per window.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from common import find_sections, section_at, units
from lookback import LBConfig, build_inputs, header_ids, make_windows, tokenize_note

CONFIG_NAME = "span_config.json"
HEAD_NAME = "span_head.pt"
FEATURES = ["dict_seen", "dict_rate", "dict_log_occ", "crosses_newline"]
N_FEAT = len(FEATURES)


# --------------------------------------------------------------------------
# Units <-> sub-word tokens, span features
# --------------------------------------------------------------------------
def unit_token_maps(text: str, us, offs):
    """first / last sub-word token index of every unit (-1 if the tokenizer dropped it)."""
    char_tok = np.full(len(text) + 1, -1, dtype=np.int64)
    for t, (a, b) in enumerate(offs):
        if b > a:
            char_tok[a:b] = t
    first = np.full(len(us), -1, dtype=np.int64)
    last = np.full(len(us), -1, dtype=np.int64)
    for u, (a, b) in enumerate(us):
        seg = char_tok[a:b]
        ok = seg[seg >= 0]
        if len(ok):
            first[u], last[u] = ok[0], ok[-1]
    return first, last


def span_features(text: str, us, forms: dict, max_w: int) -> np.ndarray:
    """F[n_units, max_w, N_FEAT] for span (i, i+w)."""
    toks = [text[a:b].lower() for a, b in us]
    n = len(us)
    F = np.zeros((n, max_w, N_FEAT), dtype=np.float32)
    for i in range(n):
        for w in range(min(max_w, n - i)):
            j = i + w
            v = forms.get(tuple(toks[i:j + 1]))
            if v is not None:
                r, o = v
                F[i, w, 0] = 1.0
                F[i, w, 1] = r
                F[i, w, 2] = math.log1p(o) / 5.0
            if w and "\n" in text[us[i][0]:us[j][1]]:
                F[i, w, 3] = 1.0
    return F


def window_spans(win, prefix_len, first, last, max_w):
    """(i, w, pos_start, pos_end) for spans whose first unit starts in the window focus."""
    cs, fs, fe, ce = win
    lo = np.searchsorted(first, fs, side="left") if (first >= 0).all() else None
    out = []
    idx = range(len(first)) if lo is None else range(lo, len(first))
    for i in idx:
        fi = first[i]
        if fi < 0:
            continue
        if fi >= fe:
            if lo is not None:
                break
            continue
        if fi < fs:
            continue
        for w in range(max_w):
            j = i + w
            if j >= len(last):
                break
            lj = last[j]
            if lj < 0:
                continue
            if lj >= ce:
                break
            out.append((i, w, prefix_len + fi - cs, prefix_len + lj - cs))
    return out


def _windows(tok, text, ids, offs, cfg: LBConfig, offset=0):
    sections = find_sections(text) if cfg.use_section else []
    budget = cfg.max_length - 3 - cfg.max_header if cfg.use_section else cfg.max_length - 2
    for win in make_windows(len(ids), cfg, budget, offset=offset):
        hdr = header_ids(tok, section_at(sections, offs[win[1]][0]), cfg)
        inp, _ = build_inputs(tok, ids, win, hdr, cfg)
        prefix_len = 1 + (len(hdr) + 1 if hdr else 0)
        yield win, inp, prefix_len


def build_training_windows(tok, text: str, spans, forms: dict, cfg: LBConfig, max_w: int,
                           offsets_list=(0,)):
    """Rows of numpy arrays (input_ids, span_start, span_end, span_width, span_feat, labels)."""
    ids, offs = tokenize_note(tok, text)
    us = units(text)
    if not ids or not us:
        return []
    first, last = unit_token_maps(text, us, offs)
    F = span_features(text, us, forms, max_w)
    gold = {(s, e) for s, e in spans}
    rows = []
    for off in offsets_list:
        for win, inp, plen in _windows(tok, text, ids, offs, cfg, off):
            sp = window_spans(win, plen, first, last, max_w)
            if not sp:
                continue
            a = np.asarray(sp, dtype=np.int32)  # compact: ~14 bytes per span
            rows.append({
                "input_ids": np.asarray(inp, dtype=np.int32),
                "span_start": a[:, 2].astype(np.int16), "span_end": a[:, 3].astype(np.int16),
                "span_width": a[:, 1].astype(np.int8),
                "span_feat": F[a[:, 0], a[:, 1]].astype(np.float16),
                "labels": np.array([(us[i][0], us[i + w][1]) in gold for i, w, _, _ in sp], dtype=np.int8),
            })
    return rows


def collate(batch, pad_id: int = 0):
    import torch

    B = len(batch)
    L = max(len(b["input_ids"]) for b in batch)
    S = max(1, max(len(b["span_start"]) for b in batch))
    out = {
        "input_ids": torch.full((B, L), pad_id, dtype=torch.long),
        "attention_mask": torch.zeros((B, L), dtype=torch.long),
        "span_start": torch.zeros((B, S), dtype=torch.long),
        "span_end": torch.zeros((B, S), dtype=torch.long),
        "span_width": torch.zeros((B, S), dtype=torch.long),
        "span_feat": torch.zeros((B, S, N_FEAT), dtype=torch.float),
    }
    has_labels = "labels" in batch[0]
    if has_labels:
        out["labels"] = torch.full((B, S), -100, dtype=torch.long)
    for k, b in enumerate(batch):
        n, m = len(b["input_ids"]), len(b["span_start"])
        out["input_ids"][k, :n] = torch.as_tensor(np.asarray(b["input_ids"], dtype=np.int64))
        out["attention_mask"][k, :n] = 1
        if m:
            for name in ("span_start", "span_end", "span_width"):
                out[name][k, :m] = torch.as_tensor(np.asarray(b[name], dtype=np.int64))
            out["span_feat"][k, :m] = torch.as_tensor(np.asarray(b["span_feat"], dtype=np.float32))
            if has_labels:
                out["labels"][k, :m] = torch.as_tensor(np.asarray(b["labels"], dtype=np.int64))
    return out


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def make_model(encoder: str, max_w: int = 8, hidden: int = 256, dropout: float = 0.1):
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    from transformers import AutoModel

    class SpanNER(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(encoder, add_pooling_layer=False)
            H = self.encoder.config.hidden_size
            self.width = nn.Embedding(max_w, 32)
            self.head = nn.Sequential(nn.Linear(2 * H + 32 + N_FEAT, hidden), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, input_ids, attention_mask, span_start, span_end, span_width, span_feat,
                    labels=None):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            b = torch.arange(h.size(0), device=h.device)[:, None]
            x = torch.cat([h[b, span_start], h[b, span_end],
                           self.width(span_width).to(h.dtype), span_feat.to(h.dtype)], -1)
            logits = self.head(x).squeeze(-1)
            if labels is None:
                return {"logits": logits}
            m = labels >= 0
            loss = Fn.binary_cross_entropy_with_logits(logits[m].float(), labels[m].float())
            return {"loss": loss, "logits": logits}

    return SpanNER()


def save_model(model, tok, out_dir, cfg: LBConfig, extra: dict):
    import torch

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(out, safe_serialization=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("encoder.")},
               out / HEAD_NAME)
    tok.save_pretrained(out)
    (out / CONFIG_NAME).write_text(json.dumps({**cfg.to_dict(), **extra, "features": FEATURES}, indent=1))


def load_model(model_dir, device):
    import torch

    d = Path(model_dir)
    cfg = json.loads((d / CONFIG_NAME).read_text())
    model = make_model(str(d), cfg["max_width"], cfg.get("hidden", 256))
    missing, unexpected = model.load_state_dict(torch.load(d / HEAD_NAME, map_location="cpu"), strict=False)
    assert not unexpected and all(k.startswith("encoder.") for k in missing), (missing, unexpected)
    lb = LBConfig(**{k: cfg[k] for k in ("max_length", "focus", "lookback", "max_header", "use_section")})
    return model.to(device).eval(), lb, cfg


# --------------------------------------------------------------------------
# Inference and decoding
# --------------------------------------------------------------------------
def predict_span_probs(model, tok, text, us, F, cfg: LBConfig, max_w, device, batch_size=16):
    """P[n_units, max_w]: probability that units i..i+w form an entity (0 if not scored)."""
    import torch

    ids, offs = tokenize_note(tok, text)
    P = np.zeros((len(us), max_w), dtype=np.float32)
    if not ids or not us:
        return P
    first, last = unit_token_maps(text, us, offs)
    items = []
    for win, inp, plen in _windows(tok, text, ids, offs, cfg, 0):
        sp = window_spans(win, plen, first, last, max_w)
        if sp:
            items.append({"input_ids": inp, "span_start": [x[2] for x in sp],
                          "span_end": [x[3] for x in sp], "span_width": [x[1] for x in sp],
                          "span_feat": [F[x[0], x[1]].tolist() for x in sp], "_iw": sp})
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for k in range(0, len(items), batch_size):
        chunk = items[k:k + batch_size]
        bt = {n: v.to(device) for n, v in collate(chunk, pad).items()}
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                             enabled=str(device).startswith("cuda")):
            p = torch.sigmoid(model(**bt)["logits"].float()).cpu().numpy()
        for b, it in enumerate(chunk):
            for s, (i, w, _, _) in enumerate(it["_iw"]):
                P[i, w] = p[b, s]
    return P


def decode_spans(us, P: np.ndarray, thr: float = 0.5):
    """Greedy non-overlapping selection of the highest-probability spans >= thr."""
    if P.size == 0:
        return []
    cand = np.argwhere(P >= thr)
    order = np.argsort(-P[cand[:, 0], cand[:, 1]], kind="stable")
    used = np.zeros(len(us), dtype=bool)
    out = []
    for k in order:
        i, w = cand[k]
        if not used[i:i + w + 1].any():
            used[i:i + w + 1] = True
            out.append((us[i][0], us[i + w][1], float(P[i, w])))
    return sorted(out)


class NEREnsemble:
    """Same role as lookback.NEREnsemble; `forms` = gazetteer_forms() of the dictionary
    groups allowed for the notes being tagged (no leakage)."""

    def __init__(self, model_dirs: list[str], device, forms: dict | None = None):
        self.members = [load_model(d, device) for d in model_dirs]
        from transformers import AutoTokenizer
        self.toks = [AutoTokenizer.from_pretrained(d, use_fast=True) for d in model_dirs]
        self.max_w = self.members[0][2]["max_width"]
        assert all(m[2]["max_width"] == self.max_w for m in self.members)
        self.forms = forms or {}
        self.device = device

    def unit_probs(self, text: str):
        """Returns (units, mean P, [P per member]); name kept for pipeline.py."""
        us = units(text)
        F = span_features(text, us, self.forms, self.max_w)
        per = [predict_span_probs(m, tok, text, us, F, lb, self.max_w, self.device)
               for (m, lb, _), tok in zip(self.members, self.toks)]
        return us, np.mean(per, axis=0), per


# gazetteer is unchanged from lookback.py
from lookback import add_gazetteer, gazetteer_matches  # noqa: E402,F401
