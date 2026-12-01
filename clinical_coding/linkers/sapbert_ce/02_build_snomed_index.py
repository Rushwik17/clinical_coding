"""Step 2 - SNOMED CT concept table + SapBERT index enriched with UMLS synonyms.

    torchrun --nproc_per_node 4 ../linkers/sapbert_ce/02_build_snomed_index.py

Differences to the earlier task2a/task3 indexes:
  * unit = SNOMED CT code (what the gold uses); CUI comes from the same table,
    so Task 2 (SNOMED) and Task 3 (UMLS CUI) are produced by one linker;
  * every code gets the English strings of its CUI from other vocabularies
    (MTH, MSH, NCI, CHV, MDR, MEDLINEPLUS, HPO, RXNORM, ICD10CM ...), which adds
    lay terms and abbreviations that SNOMED itself lacks;
  * restricted to the SNOMED hierarchies (semantic tags) that actually occur in
    the training gold, removing ~millions of irrelevant rows (organisms,
    products, geographic locations ...);
  * SapBERT [CLS] pooling (as in the SapBERT paper) in fp16.
Outputs in outputs/index/: concepts.parquet, index_meta.parquet, index_emb.pt,
snomed_to_cui.json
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
import gc
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import torch

from common import DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, barrier, dist_cleanup, dist_setup, norm, progress

SYN_SABS = ["MTH", "MSH", "NCI", "CHV", "MDR", "MEDLINEPLUS", "HPO", "RXNORM", "ICD10CM", "LCH_NW",
            "SNOMEDCT_VET", "RCD", "MEDCIN", "LNC"]
DEFAULT_SYN_SABS = "MTH,MSH,NCI,CHV,MDR,MEDLINEPLUS,HPO,RXNORM,ICD10CM,MEDCIN,RCD,LNC"
_TAG = re.compile(r"\s*\(([^()]+)\)\s*$")
TTY_RANK = {"PT": 0, "FN": 1, "SY": 2, "SYN": 2}


def build_meta(a, out: Path):
    syn_sabs = set(a.syn_sabs.split(",")) if a.syn_sabs else set()
    gold = pd.read_csv(Path(a.data_dir) / "train-annotations.csv", dtype={"concept_id": str})
    gold_codes = Counter(gold.concept_id.astype(str))

    sn_parts, syn_parts = [], []
    cols = ["CUI", "LAT", "SUPPRESS", "SAB", "TTY", "CODE", "STR"]
    # progress is measured in bytes of UMLS.csv read, so the ETA is meaningful
    fh = open(a.umls, "rb")
    bar = progress(desc="reading UMLS.csv", total=Path(a.umls).stat().st_size, unit="B",
                   unit_scale=True, unit_divisor=1024)
    reader = pd.read_csv(fh, usecols=cols, dtype=str, chunksize=1_000_000,
                         keep_default_na=False)
    for i, ch in enumerate(reader):
        ch = ch[ch.LAT == "ENG"]
        sn = ch[ch.SAB == "SNOMEDCT_US"]
        sn_parts.append(sn[["CUI", "CODE", "TTY", "STR", "SUPPRESS"]])
        sy = ch[ch.SAB.isin(syn_sabs) & (ch.SUPPRESS == "N")]
        syn_parts.append(sy[["CUI", "STR"]])
        bar.update(fh.tell() - bar.n)
    bar.close()
    fh.close()
    sn = pd.concat(sn_parts, ignore_index=True)
    syn = pd.concat(syn_parts, ignore_index=True)
    del sn_parts, syn_parts
    gc.collect()
    print(f"SNOMED rows {len(sn):,} | synonym rows {len(syn):,}")

    # ---- code -> CUI (all codes, used for Task 3 gold too) ----
    sn["active"] = sn.SUPPRESS == "N"
    sn["trank"] = sn.TTY.map(TTY_RANK).fillna(9)
    sn = sn.sort_values(["CODE", "active", "trank"], ascending=[True, False, True])
    code2cui = sn.drop_duplicates("CODE").set_index("CODE").CUI.to_dict()
    (out / "snomed_to_cui.json").write_text(json.dumps(code2cui))

    # ---- names and semantic tags ----
    fn = sn[sn.TTY == "FN"].drop_duplicates("CODE").set_index("CODE").STR.to_dict()
    pt = sn[sn.TTY == "PT"].drop_duplicates("CODE").set_index("CODE").STR.to_dict()
    tag = {c: (m.group(1) if (m := _TAG.search(s)) else "") for c, s in fn.items()}
    active = set(sn.loc[sn.active, "CODE"])

    tag_counts = Counter()
    for c, n in gold_codes.items():
        tag_counts[tag.get(c, "?")] += n
    print("semantic tags of training gold (mentions):")
    for t, n in tag_counts.most_common():
        print(f"  {t:35s} {n}")
    if a.all_hierarchies:
        allowed = set(tag.values())
    else:
        allowed = {t for t, n in tag_counts.items() if n >= a.min_tag_count}
    keep = {c for c in active if tag.get(c, "") in allowed} | set(gold_codes)
    if a.debug_max_codes:  # smoke tests only: gold codes + a random slice of the rest
        import random
        rest = sorted(keep - set(gold_codes))
        keep = set(gold_codes) | set(random.Random(0).sample(rest, min(a.debug_max_codes, len(rest))))
    print(f"codes kept: {len(keep):,} (allowed tags: {sorted(allowed)})")

    # ---- strings per code ----
    strings = defaultdict(list)
    sn_keep = sn[sn.CODE.isin(keep) & (sn.active | sn.CODE.isin(set(gold_codes)))]
    for r in sn_keep.itertuples():
        s = _TAG.sub("", r.STR) if r.TTY == "FN" else r.STR
        strings[r.CODE].append(s)
    cui2codes = defaultdict(set)
    for c in keep:
        if c in code2cui:
            cui2codes[code2cui[c]].add(c)
    syn = syn[syn.CUI.isin(set(cui2codes))]
    syn_by_cui = defaultdict(list)
    for r in syn.itertuples():
        syn_by_cui[r.CUI].append(r.STR)
    for cui, codes in cui2codes.items():
        if len(codes) > 3:
            continue
        for c in codes:
            strings[c].extend(syn_by_cui.get(cui, []))

    rows, concepts = [], []
    for c in sorted(keep):
        seen, lst = set(), []
        for s in strings.get(c, []):
            k = norm(s)
            if k and k not in seen and len(k) <= 120:
                seen.add(k)
                lst.append(k)
        lst = lst[: a.max_strings]  # SNOMED strings come first, then UMLS synonyms
        if not lst:
            name = fn.get(c) or pt.get(c) or c
            lst = [norm(_TAG.sub("", name))]
        rows.extend((c, s) for s in lst)
        name = fn.get(c) or pt.get(c) or (lst[0] if lst else c)
        syns = " ; ".join([s for s in lst if s != norm(_TAG.sub("", name))][:3])
        concepts.append((c, code2cui.get(c, ""), name, tag.get(c, ""), syns))
    meta = pd.DataFrame(rows, columns=["code", "str"])
    pd.DataFrame(concepts, columns=["code", "cui", "name", "tag", "syns"]).to_parquet(
        out / "concepts.parquet", index=False)
    meta.to_parquet(out / "index_meta.parquet", index=False)
    print(f"index strings: {len(meta):,} for {len(concepts):,} concepts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--umls", default=str(Path(DEFAULT_DATA_DIR) / "UMLS.csv"))
    ap.add_argument("--out-dir", default=str(Path(DEFAULT_OUT_DIR) / "index"))
    ap.add_argument("--sapbert", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
    ap.add_argument("--syn-sabs", default=DEFAULT_SYN_SABS,
                    help=f"comma list, options include {','.join(SYN_SABS)}")
    ap.add_argument("--max-strings", type=int, default=40, help="max index strings per code")
    ap.add_argument("--min-tag-count", type=int, default=5)
    ap.add_argument("--all-hierarchies", action="store_true")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--rebuild-meta", action="store_true")
    ap.add_argument("--debug-max-codes", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()

    rank, world, local, device = dist_setup()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if rank == 0 and (a.rebuild_meta or not (out / "index_meta.parquet").exists()):
        build_meta(a, out)
    barrier(world)

    from linking import SapEncoder
    meta = pd.read_parquet(out / "index_meta.parquet")
    s, e = len(meta) * rank // world, len(meta) * (rank + 1) // world
    enc = SapEncoder(a.sapbert, device)
    texts = meta.str.iloc[s:e].tolist()
    embs = []
    step = a.batch_size * 20
    bar = progress(desc=f"SapBERT-encoding index strings (rank 0 shard, x{world} GPUs)",
                   total=len(texts), unit="str", unit_scale=True)
    for i in range(0, len(texts), step):
        embs.append(enc.encode(texts[i:i + step], bs=a.batch_size).cpu())
        bar.update(len(texts[i:i + step]))
    bar.close()
    emb = torch.cat(embs) if embs else torch.zeros((0, 768), dtype=torch.float16)
    torch.save(emb, out / f"emb_part{rank}.pt")
    barrier(world)
    if rank == 0:
        parts = [torch.load(out / f"emb_part{r}.pt") for r in range(world)]
        full = torch.cat(parts)
        assert full.shape[0] == len(meta), (full.shape, len(meta))
        torch.save(full, out / "index_emb.pt")
        for r in range(world):
            (out / f"emb_part{r}.pt").unlink()
        print(f"index_emb {tuple(full.shape)} ({full.numel() * 2 / 1e9:.2f} GB fp16)")
    dist_cleanup(world)


if __name__ == "__main__":
    main()
