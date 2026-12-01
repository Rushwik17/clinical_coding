"""cpu linker: candidates and features with NO neural network.

candidates = exact/loose mention dictionary
             + char 3-4-gram TF-IDF over training surface forms (fuzzy)
             + char 3-4-gram TF-IDF over the SNOMED CT + UMLS-synonym strings of the index
               (raw and abbreviation-expanded)
features   = dictionary, string-similarity, prior and context features (gbdt_common.py),
ranked by the GBDT in gbdt_common.py.  ~4 min on one CPU core.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from abbreviations import build_table, expand
from gbdt_common import ContextCounts, _gaps, _pack, ctx_words
from linking import MentionDictionary


# --------------------------------------------------------------------------
class Tfidf:
    def __init__(self, strings: list[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=1, sublinear_tf=True,
                                   dtype=np.float32)
        self.M = self.vec.fit_transform(strings).T.tocsr()  # features x rows

    def topk(self, queries: list[str], k: int, chunk: int = 64) -> list[list[tuple[int, float]]]:
        if not queries:
            return []
        Q = self.vec.transform(queries)
        out = []
        for i in range(0, Q.shape[0], chunk):
            S = (Q[i:i + chunk] @ self.M).toarray()
            kk = min(k, S.shape[1] - 1)
            j = np.argpartition(-S, kk, axis=1)[:, :k]
            for r in range(S.shape[0]):
                jj = j[r][np.argsort(-S[r, j[r]])]
                out.append([(int(x), float(S[r, x])) for x in jj if S[r, x] > 0])
        return out


class CPUFeatures:
    """Candidates + features with no neural network (see module docstring)."""
    FEATS = ["dict_prob", "dict_logcnt", "dict_rank", "loose", "fuzzy", "fuzzy_logcnt", "tf_raw", "tf_exp",
             "tf", "tf_rank", "prior", "ctx", "sec", "seen_code", "n_dict", "form_seen", "len", "is_abbr",
             "tf_gap", "dict_gap", "ctx_gap", "prior_gap", "sec_gap", "tag_sec", "n_cand"]

    def __init__(self, out_dir: str, concepts: dict, counts: ContextCounts, k: int = 24, log=print):
        import pandas as pd
        self.out_dir, self.concepts, self.counts, self.k = Path(out_dir), concepts, counts, k
        self.code_name = {c: v["name"] for c, v in concepts.items()}
        meta = pd.read_parquet(self.out_dir / "index" / "index_meta.parquet")
        log(f"building char TF-IDF over {len(meta):,} SNOMED CT / UMLS strings")
        self.idx = Tfidf(meta["str"].tolist())
        self.row_code = meta["code"].tolist()
        self.hit_cache: dict = {}

    def build(self, recs: list[dict], groups: list[str]):
        K = self.k
        md = MentionDictionary(self.out_dir / "mention_dict.json", groups)
        ctx = self.counts.model(groups)
        abbrev = build_table(md.codes, self.code_name)
        forms = list(md.codes)
        fz_index = Tfidf(forms)
        uq = sorted({r["text_norm"] for r in recs})
        ex = {t: expand(t, abbrev) or t for t in uq}
        todo = [q for q in uq + sorted(set(ex.values()) - set(uq)) if q not in self.hit_cache]
        self.hit_cache.update(zip(todo, self.idx.topk(todo, K * 4)))
        hits = self.hit_cache
        fz = dict(zip(uq, fz_index.topk(uq, 10)))
        rows, gix, labels, cand_lists = [], [], [], []
        for r in recs:
            t = r["text_norm"]
            cand = defaultdict(lambda: dict.fromkeys(self.FEATS, 0.0))

            def pool(lst, key):
                best = {}
                for ix, sc in lst:
                    c = self.row_code[ix]
                    if sc > best.get(c, 0):
                        best[c] = sc
                for c, sc in sorted(best.items(), key=lambda x: -x[1])[:K]:
                    cand[c][key] = sc

            pool(hits[t], "tf_raw")
            if ex[t] != t:
                pool(hits[ex[t]], "tf_exp")
            dc, loose = md.codes.get(t), 0.0
            if not dc:
                dc = md.lookup(t)
                loose = 1.0 if dc else 0.0
            tot = sum(dc.values()) if dc else 0
            for k, (c, n) in enumerate(sorted((dc or {}).items(), key=lambda x: -x[1])):
                f = cand[c]
                f["dict_prob"], f["dict_logcnt"], f["dict_rank"], f["loose"] = n / tot, math.log1p(n), 1 / (k + 1), loose
            for fi, sc in fz[t]:
                if sc < 0.5:
                    break
                for c, n in md.codes[forms[fi]].items():
                    f = cand[c]
                    f["fuzzy"] = max(f["fuzzy"], sc)
                    f["fuzzy_logcnt"] = max(f["fuzzy_logcnt"], math.log1p(n))
            words = ctx_words(r["left"], r["right"])
            lst = list(cand.items())
            order = sorted(range(len(lst)), key=lambda i: -max(lst[i][1]["tf_raw"], lst[i][1]["tf_exp"]))
            rank = {lst[i][0]: 1 / (k + 1) for k, i in enumerate(order)}
            for c, f in lst:
                f["tf"] = max(f["tf_raw"], f["tf_exp"])
                f["tf_rank"] = rank[c]
                f["prior"] = md.prior(c)
                f["ctx"] = ctx.word_llr(c, words)
                f["sec"] = ctx.sec_logp(c, r["section"])
                f["seen_code"] = float(ctx.seen(c))
                f["n_dict"] = len(dc or {})
                f["form_seen"] = float(bool(dc))
                f["len"] = min(len(t), 30)
                f["is_abbr"] = float(len(t) <= 4)
                f["tag_sec"] = ctx.tag_sec(self.concepts.get(c, {}).get("tag", ""), r["section"])
            _gaps(lst, ("tf", "dict_prob", "ctx", "prior", "sec"))
            for _, f in lst:
                f["n_cand"] = len(lst)
            cand_lists.append([c for c, _ in lst])
            for c, f in lst:
                rows.append([f[k] for k in self.FEATS])
                labels.append(int(c == r.get("gold")))
                gix.append(len(cand_lists) - 1)
        return _pack(rows, labels, gix, len(self.FEATS)), cand_lists


