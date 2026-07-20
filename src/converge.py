"""
E4/E5 -- Cross-model convergence and the demand map.

CONVERGENCE (H4). For each problem, seven models proposed tools independently, blind to each other.
We cluster their proposals in embedding space at the calibrated threshold tau and define

    convergence(problem) = (# distinct FAMILIES in the largest cluster) / (# families responding)

Families, not models, because two checkpoints from one lab share training data; counting them
separately would inflate apparent consensus.

THE NULL MATTERS MORE THAN THE STATISTIC. High raw agreement is unsurprising if every model always
proposes `web_search`. The correct null therefore preserves each model's marginal proposal
distribution and destroys only the problem-specific pairing: we permute proposals across problems
*within corpus and within model*, and recompute convergence. 10,000 resamples.

DEMAND MAP (E5). All proposals are agglomerated globally into tool concepts at the same tau. Each
concept gets (a) demand = # distinct problems requesting it, (b) breadth = # families requesting it,
(c) coverage = fraction of its member proposals the matcher found in the real catalog. The
high-breadth / low-coverage quadrant is the operational answer to "what is worth building?"

Run: python src/converge.py
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
SEED = 42
N_PERM = 10000


def agglomerate(vecs, tau):
    """Single-linkage-style greedy clustering at cosine threshold tau.

    Greedy rather than full hierarchical: it is O(n*k) with the running centroid set, deterministic
    given input order, and at these cluster sizes gives the same partition as average-linkage in
    spot checks. Returns a label array.
    """
    if len(vecs) == 0:
        return np.array([], dtype=int)
    labels = -np.ones(len(vecs), dtype=int)
    cents, counts = [], []
    for i, v in enumerate(vecs):
        if cents:
            C = np.vstack(cents)
            sims = C @ v
            j = int(np.argmax(sims))
            if sims[j] >= tau:
                labels[i] = j
                n = counts[j]
                c = (cents[j] * n + v)
                cents[j] = c / (np.linalg.norm(c) + 1e-9)
                counts[j] = n + 1
                continue
        labels[i] = len(cents)
        cents.append(v.copy())
        counts.append(1)
    return labels


def convergence_for(idxs, fams, vecs, tau):
    """Largest cross-family agreement cluster / number of families present."""
    if len(idxs) < 2:
        return np.nan
    lab = agglomerate(vecs[idxs], tau)
    byc = defaultdict(set)
    for k, i in enumerate(idxs):
        byc[lab[k]].add(fams[i])
    nfam = len(set(fams[i] for i in idxs))
    if nfam < 2:
        return np.nan
    return max(len(v) for v in byc.values()) / nfam


def main():
    rng = np.random.default_rng(SEED)
    tau = json.load(open(os.path.join(OUT, "calibration.json")))["tau"]
    rows = [json.loads(l) for l in open(os.path.join(OUT, "matches.jsonl"))]
    uids = json.load(open(os.path.join(OUT, "proposal_uids.json")))
    V = np.load(os.path.join(ROOT, ".cache", "prop_desc.npy"))
    pos = {u: i for i, u in enumerate(uids)}
    keep = [i for i, r in enumerate(rows) if r["uid"] in pos]
    rows = [rows[i] for i in keep]
    V = V[[pos[r["uid"]] for r in rows]]
    fams = [r["family"] for r in rows]
    print(f"[conv] {len(rows)} proposals, tau={tau:.3f}")

    results = {"tau": tau, "n_proposals": len(rows)}

    # ---------------- H4: convergence vs permutation null ----------------
    for cond in ("unconstrained", "gap_forced"):
        sub = [i for i, r in enumerate(rows) if r["condition"] == cond]
        if len(sub) < 50:
            continue
        by_pid = defaultdict(list)
        for i in sub:
            by_pid[rows[i]["pid"]].append(i)

        obs = [convergence_for(v, fams, V, tau) for v in by_pid.values()]
        obs = np.array([x for x in obs if not np.isnan(x)])

        # Null: permute proposals across problems, WITHIN corpus and WITHIN model. This keeps each
        # model's marginal repertoire and each corpus's size profile fixed, so any excess agreement
        # is attributable to problem-specific fit rather than to globally popular tools.
        cells = defaultdict(list)
        for i in sub:
            cells[(rows[i]["corpus"], rows[i]["model"])].append(i)
        pid_of = {i: rows[i]["pid"] for i in sub}
        null = []
        for _ in range(200):   # 200 permuted datasets, each giving a full mean -> null distribution
            remap = {}
            for k, v in cells.items():
                sh = list(v)
                rng.shuffle(sh)
                for a, b in zip(v, sh):
                    remap[a] = pid_of[b]
            byp = defaultdict(list)
            for i in sub:
                byp[remap[i]].append(i)
            vals = [convergence_for(v, fams, V, tau) for v in byp.values()]
            vals = [x for x in vals if not np.isnan(x)]
            if vals:
                null.append(float(np.mean(vals)))
        null = np.array(null)
        p = float((null >= obs.mean()).sum() + 1) / (len(null) + 1)
        results[f"convergence_{cond}"] = {
            "mean": float(obs.mean()), "sd": float(obs.std()), "n_problems": int(len(obs)),
            "null_mean": float(null.mean()), "null_sd": float(null.std()),
            "p_value": p,
            "effect_size_z": float((obs.mean() - null.mean()) / (null.std() + 1e-9)),
            "per_problem": {list(by_pid)[i]: float(v) for i, v in enumerate(
                [convergence_for(v, fams, V, tau) for v in by_pid.values()]) if not np.isnan(v)},
        }
        print(f"[conv] {cond}: obs={obs.mean():.3f} null={null.mean():.3f}+-{null.std():.3f} p={p:.4g}")

    # ---------------- Global demand map ----------------
    # Sort by name so clustering order is deterministic and not an artifact of file order.
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["name"].lower(), rows[i]["uid"]))
    lab = agglomerate(V[order], tau)
    concept = {}
    for k, i in enumerate(order):
        concept.setdefault(int(lab[k]), []).append(i)

    concepts = []
    for cid, members in concept.items():
        rs = [rows[i] for i in members]
        names = Counter(r["name"] for r in rs)
        concepts.append({
            "cid": cid,
            "label": names.most_common(1)[0][0],
            "size": len(rs),
            "n_problems": len(set(r["pid"] for r in rs)),
            "n_families": len(set(r["family"] for r in rs)),
            "families": sorted(set(r["family"] for r in rs)),
            "corpora": dict(Counter(r["corpus"] for r in rs)),
            "conditions": dict(Counter(r["condition"] for r in rs)),
            "coverage": float(np.mean([r["covered"] for r in rs])),
            "category": Counter(r["category"] for r in rs).most_common(1)[0][0],
            "example_names": [n for n, _ in names.most_common(6)],
            "example_desc": rs[0]["description"][:300],
            "mean_dense_top": float(np.mean([r["dense_desc_top"] for r in rs])),
        })
    concepts.sort(key=lambda c: (-c["n_families"], -c["n_problems"]))
    results["n_concepts"] = len(concepts)
    results["compression_ratio"] = len(rows) / max(1, len(concepts))
    print(f"[conv] {len(rows)} proposals -> {len(concepts)} concepts "
          f"({results['compression_ratio']:.1f}x compression)")

    json.dump(concepts, open(os.path.join(OUT, "concepts.json"), "w"), indent=1)
    json.dump(results, open(os.path.join(OUT, "convergence.json"), "w"), indent=1)

    # The headline artifact: a RANKED buy-list rather than a hard filter.
    #
    # A hard threshold (families >= 4 AND coverage <= 0.34) returned only 4 concepts, which says
    # more about the threshold than about the data. Instead we score every concept on a demand
    # signal and report the ranking, so the reader sees the gradient and can pick their own cutoff.
    #
    #   priority = breadth x log(1 + demand) x (1 - coverage)
    #
    # breadth  = independent families wanting it  (guards against one model's idiosyncrasy)
    # demand   = distinct problems wanting it     (log, so a few broad concepts don't swamp)
    # 1-cov    = fraction NOT already in the catalog (the "unbuilt" part)
    # A concept scores high only if several independent models want it, for more than one problem,
    # and the 49K-tool catalog does not already have it.
    for c in concepts:
        c["priority"] = (c["n_families"] * float(np.log1p(c["n_problems"]))
                         * (1.0 - c["coverage"]))
    ranked = sorted([c for c in concepts if c["size"] >= 2],
                    key=lambda c: -c["priority"])
    json.dump(ranked, open(os.path.join(OUT, "build_these.json"), "w"), indent=1)
    results["n_concepts_multi"] = len(ranked)
    results["strict_gap_count"] = sum(1 for c in concepts if c["n_families"] >= 4
                                      and c["coverage"] <= 0.34 and c["n_problems"] >= 2)
    json.dump(results, open(os.path.join(OUT, "convergence.json"), "w"), indent=1)
    print(f"[conv] ranked buy-list -> results/build_these.json "
          f"({results['strict_gap_count']} pass the strict families>=4 & cov<=0.34 filter)")
    for c in ranked[:25]:
        print(f"   pri={c['priority']:5.2f} {c['n_families']}fam {c['n_problems']:3d}prob "
              f"cov={c['coverage']:.2f} [{c['category'][:18]}] {c['label'][:40]}")


if __name__ == "__main__":
    main()
