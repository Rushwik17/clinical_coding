"""Prototype: CPU-only, non-neural concept linker, evaluated on gold spans.

candidates = exact/loose mention dictionary  U  char-n-gram TF-IDF over training surface forms (fuzzy)
             U  char-n-gram TF-IDF over SNOMED CT + UMLS-synonym strings (raw + abbreviation-expanded)
ranking    = gradient-boosted trees over dictionary, string-similarity, prior and CONTEXT features
             (naive-Bayes context-word and section compatibility of each code), trained out-of-fold.
Usage: python cpu_linker.py <scripts_dir> <outputs_dir> <data_dir>
"""
import json, math, re, sys, time
from collections import Counter, defaultdict

import numpy as np

SCRIPTS, OUT, DATA = sys.argv[1:4]
sys.path.insert(0, SCRIPTS)
sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "sapbert_ce"))  # linking.py
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from abbreviations import build_table, expand  # noqa: E402
from common import context, find_sections, load_splits, norm, notes_for, read_jsonl, section_at  # noqa: E402
from linking import MentionDictionary, load_concepts  # noqa: E402

T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
sp = load_splits(OUT)
FOLDS = [f"f{i}" for i in range(sp["n_folds"])]
concepts = load_concepts(f"{OUT}/index")
code_name = {c: v["name"] for c, v in concepts.items()}
WORD = re.compile(r"[a-z][a-z0-9]+")


# ---------------- TF-IDF retrieval ---------------------------------------------------------
class Tfidf:
    def __init__(self, strings, codes=None):
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=1, sublinear_tf=True,
                                   dtype=np.float32)
        self.M = self.vec.fit_transform(strings).T.tocsr()  # features x rows
        self.codes = codes

    def topk(self, queries, k, chunk=64):
        Q = self.vec.transform(queries)
        out = []
        for i in range(0, Q.shape[0], chunk):
            S = (Q[i:i + chunk] @ self.M).toarray()
            j = np.argpartition(-S, min(k, S.shape[1] - 1), axis=1)[:, :k]
            for r in range(S.shape[0]):
                jj = j[r][np.argsort(-S[r, j[r]])]
                out.append([(int(x), float(S[r, x])) for x in jj if S[r, x] > 0])
        return out


meta = pd.read_parquet(f"{OUT}/index/index_meta.parquet")
log(f"building TF-IDF over {len(meta):,} SNOMED/UMLS strings")
IDX = Tfidf(meta["str"].tolist())
ROW_CODE = meta["code"].tolist()
HIT_CACHE = {}
log("index ready")


# ---------------- context models (per group, combined out-of-fold) ---------------------------
def ctx_words(left, right, n=8):
    return WORD.findall(left)[-n:] + WORD.findall(right)[:n]


texts_all, ann_all = notes_for(DATA, OUT, "alltrain")
secs_all = {n: find_sections(t) for n, t in texts_all.items()}
G_WORD = {g: defaultdict(Counter) for g in FOLDS + ["dev"]}
G_SEC = {g: defaultdict(Counter) for g in FOLDS + ["dev"]}
for r in ann_all.itertuples():
    g = sp["fold_of"][r.note_id]
    left, right = context(texts_all[r.note_id], int(r.start), int(r.end), 120)
    c = str(r.concept_id)
    G_WORD[g][c].update(ctx_words(left, right))
    G_SEC[g][c][section_at(secs_all[r.note_id], int(r.start))] += 1


class Ctx:
    def __init__(self, groups):
        self.w = defaultdict(Counter); self.s = defaultdict(Counter)
        for g in groups:
            for c, cc in G_WORD[g].items(): self.w[c].update(cc)
            for c, cc in G_SEC[g].items(): self.s[c].update(cc)
        self.wn = {c: sum(v.values()) for c, v in self.w.items()}
        self.sn = {c: sum(v.values()) for c, v in self.s.items()}
        bg = Counter(); [bg.update(v) for v in self.w.values()]
        self.ts = defaultdict(Counter)
        for c, cc in self.s.items():
            tg = concepts.get(c, {}).get("tag", "")
            for sec, n in cc.items(): self.ts[sec][tg] += n
        self.bg, self.bgn, self.V = bg, sum(bg.values()), len(bg) + 1

    def word_llr(self, c, words):
        if c not in self.w or not words: return 0.0
        a = 0.1; n = self.wn[c]; s = 0.0
        for w in words:
            s += math.log((self.w[c][w] + a) / (n + a * self.V)) - math.log((self.bg[w] + a) / (self.bgn + a * self.V))
        return s / len(words)

    def tag_sec(self, tag, sec):
        d = self.ts.get(sec)
        if not d: return -3.0
        return math.log((d[tag] + 0.5) / (sum(d.values()) + 0.5 * 30))

    def sec_logp(self, c, sec):
        if c not in self.s: return -5.0
        return math.log((self.s[c][sec] + 0.5) / (self.sn[c] + 0.5 * 50))


# ---------------- candidates + features -----------------------------------------------------
FEATS = ["dict_prob", "dict_logcnt", "dict_rank", "loose", "fuzzy", "fuzzy_logcnt", "tf_raw", "tf_exp", "tf",
         "tf_rank", "prior", "ctx", "sec", "seen_code", "n_dict", "form_seen", "len", "is_abbr",
         "tf_gap", "dict_gap", "ctx_gap", "prior_gap", "sec_gap", "tag_sec", "n_cand"]


def build(recs, groups, K=24):
    md = MentionDictionary(f"{OUT}/mention_dict.json", groups)
    ctx = Ctx(groups)
    abbrev = build_table(md.codes, code_name)
    forms = list(md.codes)
    FZ = Tfidf(forms)
    uq = sorted({r["text_norm"] for r in recs})
    ex = {t: expand(t, abbrev) or t for t in uq}
    q_all = uq + sorted(set(ex.values()) - set(uq))
    todo = [q for q in q_all if q not in HIT_CACHE]
    HIT_CACHE.update(zip(todo, IDX.topk(todo, K * 4)))
    hits = HIT_CACHE
    fz = dict(zip(uq, FZ.topk(uq, 10)))
    rows, groups_ix, labels, cand_lists = [], [], [], []
    for r in recs:
        t = r["text_norm"]
        cand = defaultdict(lambda: dict.fromkeys(FEATS, 0.0))
        def pool(lst, key):
            best = {}
            for ix, sc in lst:
                c = ROW_CODE[ix]
                if sc > best.get(c, 0): best[c] = sc
            for c, sc in sorted(best.items(), key=lambda x: -x[1])[:K]:
                cand[c][key] = sc
        pool(hits[t], "tf_raw")
        if ex[t] != t: pool(hits[ex[t]], "tf_exp")
        dc = md.codes.get(t); loose = 0.0
        if not dc:
            dc = md.lookup(t); loose = 1.0 if dc else 0.0
        tot = sum(dc.values()) if dc else 0
        for k, (c, n) in enumerate(sorted((dc or {}).items(), key=lambda x: -x[1])):
            f = cand[c]; f["dict_prob"] = n / tot; f["dict_logcnt"] = math.log1p(n); f["dict_rank"] = 1 / (k + 1)
            f["loose"] = loose
        for fi, sc in fz[t]:
            if sc < 0.5: break
            for c, n in md.codes[forms[fi]].items():
                f = cand[c]; f["fuzzy"] = max(f["fuzzy"], sc); f["fuzzy_logcnt"] = max(f["fuzzy_logcnt"], math.log1p(n))
        words = ctx_words(r["left"], r["right"])
        lst = list(cand.items())
        order = sorted(range(len(lst)), key=lambda i: -max(lst[i][1]["tf_raw"], lst[i][1]["tf_exp"]))
        rank = {lst[i][0]: 1 / (k + 1) for k, i in enumerate(order)}
        for c, f in lst:
            f["tf"] = max(f["tf_raw"], f["tf_exp"]); f["tf_rank"] = rank[c]
            f["prior"] = md.prior(c); f["ctx"] = ctx.word_llr(c, words); f["sec"] = ctx.sec_logp(c, r["section"])
            f["seen_code"] = float(c in ctx.w); f["n_dict"] = len(dc or {}); f["form_seen"] = float(bool(dc))
            f["len"] = min(len(t), 30); f["is_abbr"] = float(len(t) <= 4)
            f["tag_sec"] = ctx.tag_sec(concepts.get(c, {}).get("tag", ""), r["section"])
        for k in ("tf", "dict_prob", "ctx", "prior", "sec"):
            mx = max((f[k] for _, f in lst), default=0.0)
            for _, f in lst: f[k.split("_")[0] + "_gap"] = f[k] - mx
        for _, f in lst: f["n_cand"] = len(lst)
        codes = [c for c, _ in lst]
        cand_lists.append(codes)
        for c, f in lst:
            rows.append([f[k] for k in FEATS]); labels.append(int(c == r.get("gold"))); groups_ix.append(len(cand_lists) - 1)
    return np.array(rows, np.float32), np.array(labels), np.array(groups_ix), cand_lists


def pick(model, X, gix, cand_lists):
    p = model.predict_proba(X)[:, 1]
    best = {}
    for i, (g, s) in enumerate(zip(gix, p)):
        if g not in best or s > best[g][1]: best[g] = (i, s)
    return [cand_lists[g][best[g][0] - np.searchsorted(gix, g)] if g in best else None for g in range(len(cand_lists))]


# ---------------- data -----------------------------------------------------------------------
train = read_jsonl(f"{OUT}/linker/train_cands.jsonl")
dev = read_jsonl(f"{OUT}/linker/dev_cands.jsonl")
for r in train + dev: r.pop("cands", None)
log(f"train mentions {len(train)} | dev mentions {len(dev)}")
Xs, ys, gs, cls = [], [], [], []
off = 0
for f in FOLDS:  # out-of-fold: fold f uses dictionary + context from the other train folds
    sub = [r for r in train if r["fold"] == f]
    X, y, g, cl = build(sub, [x for x in FOLDS if x != f])
    Xs.append(X); ys.append(y); gs.append(g + off); cls += cl; off += len(cl)
    log(f"fold {f}: {len(sub)} mentions, {len(X)} candidate rows, gold-in-cands {np.mean([r['gold'] in c for r, c in zip(sub, cl)]):.4f}")
Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
t = time.time(); model.fit(Xtr, ytr); log(f"ranker trained on {len(Xtr):,} rows in {time.time() - t:.0f}s")

Xd, yd, gd, cld = build(dev, FOLDS)
pd_ = pick(model, Xd, gd, cld)
gold_d = [r["gold"] for r in dev]
acc = lambda pred, gold: float(np.mean([p == g for p, g in zip(pred, gold)]))
res = {"dev_gold_in_cands": float(np.mean([g in c for g, c in zip(gold_d, cld)])), "dev_acc": acc(pd_, gold_d)}
# simple non-learned baselines on the same candidates
dict_first = []
for r, codes, g0 in zip(dev, cld, range(len(dev))):
    rows = Xd[gd == g0]
    if len(rows) == 0: dict_first.append(None); continue
    s = rows[:, FEATS.index("dict_prob")] * 10 + rows[:, FEATS.index("fuzzy")] + rows[:, FEATS.index("tf")]
    dict_first.append(codes[int(np.argmax(s))])
res["dev_acc_dict_then_tfidf"] = acc(dict_first, gold_d)
log("DEV:", json.dumps(res))

# ---------------- test gold spans --------------------------------------------------------------
tt, ta = notes_for(DATA, OUT, "test")
tsecs = {n: find_sections(x) for n, x in tt.items()}
test = []
for r in ta.itertuples():
    L, R = context(tt[r.note_id], int(r.start), int(r.end), 120)
    test.append({"note_id": r.note_id, "start": int(r.start), "end": int(r.end), "text_norm": norm(r.text),
                 "section": section_at(tsecs[r.note_id], int(r.start)), "left": L, "right": R, "gold": str(r.concept_id)})
Xt, yt, gt, clt = build(test, FOLDS + ["dev"])
pt = pick(model, Xt, gt, clt)
gold_t = [r["gold"] for r in test]
res["test_gold_in_cands"] = float(np.mean([g in c for g, c in zip(gold_t, clt)]))
res["test_acc_all_gold"] = acc(pt, gold_t)
# same spans as the BERT linker's number: look-back's exactly matched spans, no abstention (0.9249)
lb = {}
for l in open(f"{OUT}/predictions/test.jsonl"):
    rr = json.loads(l)
    for e in rr["entities"]: lb[(rr["note_id"], e["start"], e["end"])] = e["snomed_id_raw"]
keys = [(r["note_id"], r["start"], r["end"]) for r in test]
m = [i for i, k in enumerate(keys) if k in lb]
res["test_acc_on_lookback_matched"] = acc([pt[i] for i in m], [gold_t[i] for i in m])
res["bert_linker_acc_on_lookback_matched"] = acc([lb[keys[i]] for i in m], [gold_t[i] for i in m])
res["n_lookback_matched"] = len(m)
md_t = MentionDictionary(f"{OUT}/mention_dict.json", FOLDS + ["dev"])
seen = [bool(md_t.lookup(test[i]["text_norm"])) for i in m]
for name, flag in (("seen_form", True), ("unseen_form", False)):
    ii = [i for i, s in zip(m, seen) if s == flag]
    res[f"cpu_acc_{name}"] = acc([pt[i] for i in ii], [gold_t[i] for i in ii])
    res[f"bert_acc_{name}"] = acc([lb[keys[i]] for i in ii], [gold_t[i] for i in ii])
    res[f"n_{name}"] = len(ii)
log("TEST:", json.dumps(res))
json.dump({**res, "pred_test": {f"{k[0]}|{k[1]}|{k[2]}": p for k, p in zip(keys, pt)}},
          open(sys.argv[4] if len(sys.argv) > 4 else "light_linker_result.json", "w"))
