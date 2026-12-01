"""Step 4 - candidate lists (hard negatives) for gold mentions of train and dev.

    torchrun --nproc_per_node 4 ../linkers/sapbert_ce/04_make_linker_data.py

Train mentions in fold k use a dictionary built from the OTHER train folds
(out-of-fold), so the reranker / fusion never see a dictionary that already
contains the very mention being linked.  Dev mentions use all train folds.
Prints candidate recall@K - the ceiling for the linker (the report measured
~0.72 recall@20 for SapBERT alone).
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
from pathlib import Path

from common import (DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, barrier, dist_cleanup, dist_setup,
                    find_sections, load_splits, notes_for, progress, read_jsonl, write_jsonl)
from linking import CandidateGenerator, MentionDictionary, mention_record


def recall_report(recs, name):
    ks = [1, 5, 10, 16, 24, 32]
    n = len(recs)
    line = []
    for k in ks:
        h = sum(1 for r in recs if any(c["code"] == r["gold"] for c in r["cands"][:k]))
        line.append(f"R@{k}={h / max(1, n):.4f}")
    print(f"[{name}] {n} mentions | " + " ".join(line), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--sapbert", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
    ap.add_argument("--n-out", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out_dir)
    index_dir = a.index_dir or str(out / "index")
    rank, world, local, device = dist_setup()
    sp = load_splits(a.out_dir)
    train_folds = [f"f{i}" for i in range(sp["n_folds"])]

    # (split, groups-of-dictionary, note filter)
    jobs = [("dev", train_folds, None)]
    for f in train_folds:
        jobs.append(("train", [g for g in train_folds if g != f], f))

    gen = None
    for j, (split, groups, fold) in enumerate(jobs):
        texts, ann = notes_for(a.data_dir, a.out_dir, split)
        if fold is not None:
            keep = {n for n in texts if sp["fold_of"][n] == fold}
            ann = ann[ann.note_id.isin(keep)]
        md = MentionDictionary(out / "mention_dict.json", groups)
        if gen is None:
            gen = CandidateGenerator(index_dir, a.sapbert, device, md, n_out=a.n_out)
        else:
            gen.set_dictionary(md)
        secs = {n: find_sections(t) for n, t in texts.items()}
        recs = [mention_record(r.note_id, texts[r.note_id], int(r.start), int(r.end), secs[r.note_id],
                               gold=str(r.concept_id), fold=fold or "dev")
                for r in ann.itertuples()]
        recs = recs[rank::world]
        cands = gen.generate([r["text"] for r in recs],
                             desc=f"[job {j + 1}/{len(jobs)}] {split} {fold or 'dev'} candidates")
        for r, c in zip(recs, cands):
            r["cands"] = c
        tag = f"{split}_{fold or 'dev'}"
        write_jsonl(out / "linker" / f"part_{tag}_{rank}.jsonl", recs)
    barrier(world)

    if rank == 0:
        for split, tags in [("dev", ["dev_dev"]), ("train", [f"train_{f}" for f in train_folds])]:
            allr = []
            for t in tags:
                for r_ in range(world):
                    p = out / "linker" / f"part_{t}_{r_}.jsonl"
                    allr.extend(read_jsonl(p))
                    p.unlink()
            write_jsonl(out / "linker" / f"{split}_cands.jsonl", allr)
            recall_report(allr, split)
    dist_cleanup(world)


if __name__ == "__main__":
    main()
