"""Shared helpers for the CRF NER pipeline (low-compute alternative to look_back_ner).

Everything here is plain Python (no GPU needed): data loading, splits,
normalisation, word "units", section headers, sentence boundaries, JSONL IO
and torch.distributed boilerplate.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
from bisect import bisect_right
from datetime import timedelta
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent          # <pipeline>/scripts
PIPELINE_DIR = HERE.parent                       # <pipeline>
DEFAULT_DATA_DIR = str(PIPELINE_DIR.parent / "Data")   # clinical_coding/Data (shared)
DEFAULT_OUT_DIR = str(PIPELINE_DIR / "outputs")
LINKERS_DIR = PIPELINE_DIR.parent / "linkers"          # clinical_coding/linkers (shared)
# the shared linker (linking.py, abbreviations.py) lives in linkers/sapbert_ce/, used by every pipeline
if str(LINKERS_DIR / "sapbert_ce") not in sys.path:
    sys.path.append(str(LINKERS_DIR / "sapbert_ce"))

SPLIT_FILES = {
    "train": ("training-notes.csv", "train-annotations.csv"),
    "test": ("test-notes.csv", "test-annotations.csv"),
}

# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------
_WS = re.compile(r"\s+")
_EDGE_PUNCT = re.compile(r"^[\W_]+|[\W_]+$")


def norm(s: str) -> str:
    """Lower-case + collapse whitespace (the dictionary key)."""
    return _WS.sub(" ", str(s)).strip().lower()


def norm2(s: str) -> str:
    """Looser key: also strips edge punctuation and a simple plural 's'."""
    t = _EDGE_PUNCT.sub("", norm(s))
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    return t


# "Units" = the words/punctuation marks a BERT basic tokenizer would produce.
# NER decoding happens at unit level so models with different sub-word
# tokenizers can be ensembled.  >99% of gold span boundaries are unit aligned.
UNIT_RE = re.compile(r"\w+|[^\w\s]")


def units(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in UNIT_RE.finditer(text)]


def unit_strings(text: str) -> tuple[str, ...]:
    return tuple(m.group(0).lower() for m in UNIT_RE.finditer(text))


# --------------------------------------------------------------------------
# Sections ("look back" to the nearest header)
# --------------------------------------------------------------------------
SECTION_RE = re.compile(r"(?m)^[ \t]*([A-Za-z][A-Za-z0-9 /&,\-\(\)\.]{1,60}?)[ \t]*:")


def find_sections(text: str) -> list[tuple[int, str]]:
    """Return sorted (char_pos, header) for every line that starts 'Header:'."""
    out = []
    for m in SECTION_RE.finditer(text):
        h = norm(m.group(1))
        if len(h.split()) <= 7:
            out.append((m.start(1), h))
    return out


def section_at(sections: list[tuple[int, str]], pos: int) -> str:
    """Nearest header that starts at or before `pos` ('' if none)."""
    if not sections:
        return ""
    keys = [p for p, _ in sections]
    i = bisect_right(keys, pos) - 1
    return sections[i][1] if i >= 0 else ""


# --------------------------------------------------------------------------
# Sentence-ish boundaries (discharge summaries wrap lines at ~70 chars, so a
# single newline is NOT a boundary; blank lines, list bullets, headers, '.'
# followed by space/newline and ';' are).
# --------------------------------------------------------------------------
_SENT_BREAK = re.compile(
    r"(\.\s+(?=\S)"                               # '. ' + next sentence
    r"|\n[ \t]*\n"                                # blank line
    r"|\n[ \t]*(?=[\-\*•#]|\d+[\.\)]\s)"          # list bullet / numbered item
    r"|;|_{4,}|={4,}"                             # ';' and separator lines
    r"|\n(?=[ \t]*[A-Za-z][A-Za-z0-9 /&]{0,30}[ \t]*(?::|-\s))"  # 'CV:' / 'Ext- ' sub-headers
    r"|[ \t]{2,}\n"                               # hard line end (2+ trailing spaces)
    r"|(?<=\S)\n(?=[ \t]*[A-Z]{2,}\b))"           # 'no mrg\nABD soft' style exam lines
# NB: wrapped lines in these notes end with exactly ONE space before '\n'
# (86% of newlines inside gold spans), so those are never treated as breaks.
)


def sentence_bounds(text: str, start: int, end: int, max_chars: int = 400) -> tuple[int, int]:
    lo = max(0, start - max_chars)
    hi = min(len(text), end + max_chars)
    s = lo
    # search past `start` so look-aheads in the pattern can see the mention itself
    for m in _SENT_BREAK.finditer(text, lo, min(hi, start + 64)):
        if m.end() <= start:
            s = m.end()
        else:
            break
    e = hi
    for m in _SENT_BREAK.finditer(text, end, hi):
        e = m.start()
        break
    return s, max(e, end)


def context(text: str, start: int, end: int, width: int = 120) -> tuple[str, str]:
    left = text[max(0, start - width):start]
    right = text[end:end + width]
    return norm(left), norm(right)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_raw(data_dir: str, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    nf, af = SPLIT_FILES[split]
    notes = pd.read_csv(Path(data_dir) / nf, dtype={"note_id": str})
    ann = pd.read_csv(Path(data_dir) / af, dtype={"note_id": str, "concept_id": str})
    text = dict(zip(notes.note_id, notes.text))
    ann["text"] = [text[r.note_id][int(r.start):int(r.end)] for r in ann.itertuples()]
    return notes, ann


def load_splits(out_dir: str) -> dict:
    return json.loads((Path(out_dir) / "splits.json").read_text())


def notes_for(data_dir: str, out_dir: str, split: str) -> tuple[dict, pd.DataFrame]:
    """split in {'train','dev','test','alltrain'} -> ({note_id: text}, annotations)."""
    sp = load_splits(out_dir)
    src = "test" if split == "test" else "train"
    notes, ann = load_raw(data_dir, src)
    if split in ("train", "dev"):
        keep = set(sp[split])
        notes = notes[notes.note_id.isin(keep)]
        ann = ann[ann.note_id.isin(keep)]
    return dict(zip(notes.note_id, notes.text)), ann.reset_index(drop=True)


def split_ids(ids, frac: float, seed: int):
    ids = sorted(ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = max(1, int(round(frac * len(ids))))
    return sorted(ids[n:]), sorted(ids[:n])


# --------------------------------------------------------------------------
# IO
# --------------------------------------------------------------------------
def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
# Progress bars
# --------------------------------------------------------------------------
def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def progress(iterable=None, desc: str | None = None, total: int | None = None, **kw):
    """tqdm bar with elapsed time and ETA. Under torchrun only rank 0 draws it
    (every rank gets an equal shard, so rank 0's ETA is the job's ETA)."""
    from tqdm import tqdm
    kw.setdefault("dynamic_ncols", True)
    kw.setdefault("disable", not is_main_process())
    return tqdm(iterable, desc=desc, total=total, **kw)


# --------------------------------------------------------------------------
# Distributed
# --------------------------------------------------------------------------
def dist_setup():
    """Returns (rank, world, local_rank, device). Works with or without torchrun."""
    import torch
    import torch.distributed as dist

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=120))
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        device = torch.device(f"cuda:{local}")
    else:
        device = torch.device("cpu")
    return rank, world, local, device


def barrier(world: int) -> None:
    if world > 1:
        import torch.distributed as dist
        dist.barrier()


def dist_cleanup(world: int) -> None:
    if world > 1:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()
