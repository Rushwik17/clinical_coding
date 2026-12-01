"""Concept linking: mention dictionary + SapBERT retrieval + context reranker.

Candidate generation (union of three sources, unit = SNOMED CT code):
  1. Mention dictionary built from training annotations
     (normalised surface form -> {code: count}).  On the official test set a
     plain dictionary already links ~77% of gold mentions correctly, versus
     0.57 for the SapBERT+cross-encoder linker in the report.
  2. Fuzzy dictionary: SapBERT nearest neighbours among the training surface
     forms (catches "wbcs", "b/l le edema", spelling/format variants).
  3. SapBERT dense retrieval over a SNOMED CT index whose names are enriched
     with every English UMLS synonym of the same CUI (MSH, NCI, MEDCIN, CHV,
     LNC, RXNORM, ...), queried with both the raw mention and its
     abbreviation-expanded form.

Ranking: a *listwise* cross-encoder sees the mention in context (section
header + 120 chars either side) against each candidate's FSN + synonyms, and
is trained with softmax over the candidate list (hard negatives from the same
generator) instead of the old pointwise BCE with random negatives.  Its logit
is then fused with dictionary / retrieval features using weights tuned on the
dev notes.

Leakage control: the dictionary is stored per note-group (5 folds of the train
split + dev).  Training-mention candidates use out-of-fold counts, dev uses the
train folds only, test uses everything.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from abbreviations import build_table, expand
from common import norm, norm2, progress

FEATURES = ["sap", "sap_raw", "sap_exp", "dict_prob", "dict_logcnt", "fuzzy", "fuzzy_logcnt", "prior"]


# --------------------------------------------------------------------------
# Mention dictionary
# --------------------------------------------------------------------------
class MentionDictionary:
    def __init__(self, path: str, groups: list[str]):
        raw = json.loads(Path(path).read_text())
        self.groups = list(groups)
        codes = defaultdict(Counter)
        occ, ann = Counter(), Counter()
        for g in groups:
            for form, cc in raw["codes"][g].items():
                codes[form].update(cc)
            occ.update(raw["occ"][g])
            ann.update(raw["ann"][g])
        self.codes = dict(codes)
        self.codes2 = defaultdict(Counter)
        for form, cc in self.codes.items():
            self.codes2[norm2(form)].update(cc)
        self.code_freq = Counter()
        for cc in self.codes.values():
            self.code_freq.update(cc)
        self.total = sum(self.code_freq.values()) or 1
        # annotation rate of each surface form (for the gazetteer)
        self.rate = {}
        for form in set(occ) | set(self.codes):
            o = occ.get(form, 0)
            a = ann.get(form, 0)
            if o > 0:
                self.rate[form] = (min(1.0, a / o), o)

    def lookup(self, text: str) -> Counter:
        c = self.codes.get(norm(text))
        if c:
            return c
        return self.codes2.get(norm2(text), Counter())

    def prior(self, code: str) -> float:
        return math.log1p(self.code_freq.get(code, 0))

    def gazetteer_forms(self) -> dict:
        from common import unit_strings
        out = {}
        for form, (r, o) in self.rate.items():
            key = unit_strings(form)
            if key:
                out[key] = (r, o)
        return out


# --------------------------------------------------------------------------
# Concept table / SapBERT encoder
# --------------------------------------------------------------------------
def load_concepts(index_dir: str) -> dict:
    import pandas as pd
    df = pd.read_parquet(Path(index_dir) / "concepts.parquet")
    return {r.code: {"cui": r.cui, "name": r.name, "tag": r.tag, "syns": r.syns}
            for r in df.itertuples()}


class SapEncoder:
    def __init__(self, name: str, device):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()
        if str(device).startswith("cuda"):
            self.model.half()
        self.device = device

    def encode(self, texts: list[str], bs: int = 256, max_length: int = 32, desc: str | None = None):
        torch = self.torch
        out = []
        steps = range(0, len(texts), bs)
        for i in (progress(steps, desc, unit="batch") if desc else steps):
            t = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_length,
                         return_tensors="pt").to(self.device)
            with torch.no_grad():
                h = self.model(**t).last_hidden_state[:, 0]  # SapBERT uses [CLS]
                out.append(torch.nn.functional.normalize(h.float(), dim=-1).half())
        if not out:
            return torch.zeros((0, self.model.config.hidden_size), dtype=torch.float16, device=self.device)
        return torch.cat(out)


class CandidateGenerator:
    def __init__(self, index_dir: str, sapbert: str, device, dictionary: MentionDictionary,
                 top_k: int = 32, n_out: int = 32, fuzzy_k: int = 10, fuzzy_min: float = 0.80):
        import pandas as pd
        import torch

        self.torch = torch
        self.device = device
        idx = Path(index_dir)
        self.concepts = load_concepts(index_dir)
        meta = pd.read_parquet(idx / "index_meta.parquet")
        self.row_code = meta["code"].tolist()
        self.code_rows = defaultdict(list)
        for i, c in enumerate(self.row_code):
            self.code_rows[c].append(i)
        self.emb = torch.load(idx / "index_emb.pt", map_location="cpu").half().to(device)
        self.enc = SapEncoder(sapbert, device)
        self.top_k, self.n_out = top_k, n_out
        self.fuzzy_k, self.fuzzy_min = fuzzy_k, fuzzy_min
        self.set_dictionary(dictionary)

    def set_dictionary(self, dictionary: MentionDictionary):
        """Swap the mention dictionary (e.g. per out-of-fold group) without
        reloading the dense index."""
        self.dict = dictionary
        code_name = {c: v["name"] for c, v in self.concepts.items()}
        self.abbrev = build_table(dictionary.codes, code_name)
        self.forms = list(dictionary.codes.keys())
        self.form_emb = self.enc.encode(self.forms) if self.forms else None

    def _dense(self, q, k):
        torch = self.torch
        scores = q @ self.emb.T
        v, j = scores.topk(min(k, scores.shape[1]), dim=1)
        return v.float().cpu().numpy(), j.cpu().numpy()

    def generate(self, texts: list[str], bs: int = 128, desc: str = "candidates") -> list[list[dict]]:
        torch = self.torch
        out = []
        for i in progress(range(0, len(texts), bs), f"{desc} ({len(texts)} mentions)", unit="batch"):
            batch = [norm(t) for t in texts[i:i + bs]]
            exp = [expand(t, self.abbrev) for t in batch]
            q_raw = self.enc.encode(batch)
            q_exp = self.enc.encode([e if e else t for e, t in zip(exp, batch)])
            M = self.top_k * 6
            vr, jr = self._dense(q_raw, M)
            ve, je = self._dense(q_exp, M)
            if self.form_emb is not None:
                fs = (q_raw @ self.form_emb.T)
                fv, fj = fs.topk(min(self.fuzzy_k, fs.shape[1]), dim=1)
                fv, fj = fv.float().cpu().numpy(), fj.cpu().numpy()
            for b, t in enumerate(batch):
                cand = defaultdict(lambda: dict.fromkeys(FEATURES, 0.0))
                # dense retrieval, max-pool by code
                seen = {}
                for sc, ix in zip(vr[b], jr[b]):
                    c = self.row_code[ix]
                    if c not in seen or sc > seen[c]:
                        seen[c] = sc
                raw_top = sorted(seen.items(), key=lambda x: -x[1])[: self.top_k]
                seen_e = {}
                if exp[b]:
                    for sc, ix in zip(ve[b], je[b]):
                        c = self.row_code[ix]
                        if c not in seen_e or sc > seen_e[c]:
                            seen_e[c] = sc
                exp_top = sorted(seen_e.items(), key=lambda x: -x[1])[: self.top_k]
                for c, sc in raw_top:
                    cand[c]["sap_raw"] = float(sc)
                for c, sc in exp_top:
                    cand[c]["sap_exp"] = float(sc)
                # exact dictionary
                dc = self.dict.lookup(t)
                tot = sum(dc.values())
                for c, n in dc.items():
                    cand[c]["dict_prob"] = n / tot
                    cand[c]["dict_logcnt"] = math.log1p(n)
                # fuzzy dictionary
                if self.form_emb is not None:
                    for sc, fi in zip(fv[b], fj[b]):
                        if sc < self.fuzzy_min:
                            break
                        for c, n in self.dict.codes[self.forms[fi]].items():
                            f = cand[c]
                            f["fuzzy"] = max(f["fuzzy"], float(sc))
                            f["fuzzy_logcnt"] = max(f["fuzzy_logcnt"], math.log1p(n))
                # fill missing similarity scores exactly for dictionary-only codes
                missing = [c for c, f in cand.items() if f["sap_raw"] == 0.0 and c in self.code_rows]
                if missing:
                    for c in missing:
                        rows = torch.tensor(self.code_rows[c], device=self.device)
                        e = self.emb[rows]
                        cand[c]["sap_raw"] = float((e @ q_raw[b]).max())
                        if exp[b]:
                            cand[c]["sap_exp"] = float((e @ q_exp[b]).max())
                res = []
                for c, f in cand.items():
                    f["sap"] = max(f["sap_raw"], f["sap_exp"])
                    f["prior"] = self.dict.prior(c)
                    pre = f["sap"] + 2.0 * f["dict_prob"] + 0.5 * f["fuzzy"] + 0.1 * f["prior"]
                    res.append({"code": c, "pre": round(pre, 5),
                                **{k: round(v, 5) for k, v in f.items()}})
                res.sort(key=lambda x: -x["pre"])
                out.append(res[: self.n_out])
        return out


def mention_record(note_id: str, text: str, s: int, e: int, sections, gold: str | None = None,
                   width: int = 120, **extra) -> dict:
    from common import context, section_at
    left, right = context(text, s, e, width)
    r = {"note_id": note_id, "start": int(s), "end": int(e), "text": text[s:e],
         "text_norm": norm(text[s:e]), "section": section_at(sections, s), "left": left, "right": right}
    if gold is not None:
        r["gold"] = gold
    r.update(extra)
    return r


# --------------------------------------------------------------------------
# Listwise cross-encoder reranker
# --------------------------------------------------------------------------
def query_text(rec: dict) -> str:
    sec = rec.get("section") or "none"
    return f"{rec['text_norm']} [SEP] section: {sec} [SEP] {rec['left']} << {rec['text_norm']} >> {rec['right']}"


def concept_text(code: str, concepts: dict) -> str:
    c = concepts.get(code)
    if c is None:
        return code
    syns = c.get("syns") or ""
    return f"{c['name']} | {syns}" if syns else c["name"]


class Reranker:
    """Encoder + linear head scoring (query, candidate) pairs."""

    def __init__(self, path_or_name: str, device, train: bool = False):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path_or_name)
        self.enc = AutoModel.from_pretrained(path_or_name)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, 1)
        hp = Path(path_or_name) / "rerank_head.pt"
        if hp.exists():
            self.head.load_state_dict(torch.load(hp, map_location="cpu"))
        self.enc.to(device)
        self.head.to(device)
        self.device = device
        if not train:
            self.enc.eval()
            self.head.eval()

    def parameters(self):
        return list(self.enc.parameters()) + list(self.head.parameters())

    def forward(self, queries, cands, max_length=160):
        enc = self.tok(queries, cands, padding=True, truncation="longest_first",
                       max_length=max_length, return_tensors="pt").to(self.device)
        h = self.enc(**enc).last_hidden_state[:, 0]
        return self.head(h).squeeze(-1)

    def save(self, out_dir: str):
        import torch
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        enc = self.enc.module if hasattr(self.enc, "module") else self.enc
        enc.save_pretrained(out_dir)
        self.tok.save_pretrained(out_dir)
        torch.save(self.head.state_dict(), Path(out_dir) / "rerank_head.pt")

    def score(self, recs: list[dict], concepts: dict, n_cand: int, bs_pairs: int = 256):
        torch = self.torch
        flat_q, flat_c, owner = [], [], []
        for i, r in enumerate(recs):
            q = query_text(r)
            for c in r["cands"][:n_cand]:
                flat_q.append(q)
                flat_c.append(concept_text(c["code"], concepts))
                owner.append(i)
        logits = np.zeros(len(flat_q), dtype=np.float32)
        for i in progress(range(0, len(flat_q), bs_pairs), f"reranking ({len(recs)} mentions)",
                          unit="batch"):
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                                 enabled=str(self.device).startswith("cuda")):
                logits[i:i + bs_pairs] = self.forward(flat_q[i:i + bs_pairs],
                                                      flat_c[i:i + bs_pairs]).float().cpu().numpy()
        out = [[] for _ in recs]
        for o, l in zip(owner, logits):
            out[o].append(float(l))
        return out


# --------------------------------------------------------------------------
# Fusion
# --------------------------------------------------------------------------
DEFAULT_FUSION = {"ce": 1.0, "dict_prob": 2.0, "dict_logcnt": 0.5, "sap": 2.0, "fuzzy": 1.0,
                  "fuzzy_logcnt": 0.0, "prior": 0.0}


def fuse(cands: list[dict], ce: list[float] | None, w: dict) -> np.ndarray:
    n = len(cands)
    s = np.zeros(n, dtype=np.float64)
    if ce is not None and len(ce):
        s[: len(ce)] += w.get("ce", 1.0) * np.asarray(ce)
        if len(ce) < n:  # candidates beyond the reranker's window get -inf
            s[len(ce):] = -1e9
    for k, v in w.items():
        if k == "ce" or v == 0:
            continue
        s += v * np.array([c.get(k, 0.0) for c in cands])
    return s


def choose(cands, ce, w, temperature: float = 1.0):
    if not cands:
        return None, 0.0
    s = fuse(cands, ce, w)
    j = int(np.argmax(s))
    z = (s - s.max()) / temperature
    p = np.exp(z) / np.exp(z).sum()
    return cands[j]["code"], float(p[j])
