"""
E7 -- Catalog-composition test: re-match every proposal against catalogs that include NON-WEB-API
tools, holding the matcher, the threshold and the proposals fixed.

The primary study concluded that the 7.8% "novel" residual is largely an artifact of *what the
reference catalog happens to contain* (96.6% RapidAPI endpoints). That claim was inferred from a
pattern (code_execution 25.4% unmatched vs web_browsing 0.0%), not tested. This experiment tests it
by manipulating the one variable the explanation names.

THREE CATALOG CONDITIONS
  A  base       49,047  RapidAPI/ToolEnv + Gorilla APIBench + MCPToolBench++      (the original)
  B  +real       ...    A plus stdlib / scientific-Python / BFCL / tau-bench / MetaTool plugins
  C  +synthetic  ...    B plus ToolACE + Hermes function-calling schemas

B is the PRIMARY comparison: every added tool demonstrably exists and is callable today. C is a
sensitivity arm only -- ToolACE/Hermes schemas were synthesised by an LLM, and counting a proposal
as "already exists" because it matches an imagined API is the exact circularity build_data.py
rejected API-Bank for.

PRE-REGISTERED PREDICTIONS (stated in REPORT §7 follow-up #2 before this was run)
  P1  pooled residual falls well below 7.8% under B
  P2  the residual stops concentrating in code_execution / verification_checking
  P3  the corpus effect reverses or flattens: HumanEval (19.0%, highest under A) should fall most

WHAT IS HELD FIXED (so the comparison is causal, not just different)
  * the 3,944 proposals -- byte-identical, reloaded through match.load_proposals()
  * the encoder, both retrieval views, the union rule, TOPK
  * tau -- calibrated by match.calibrate() on ToolEnv product pairs, which live in the base catalog
    and are unaffected by the extension. Verified equal to the stored calibration.json value.
  * the seed
Only the BM25 cutoff must be recalibrated per condition: BM25 scores depend on corpus IDF and
average document length, so the same numeric cutoff means something different once 26K documents
are added. It is recalibrated by the identical Youden-J procedure on the identical labelled pairs.

Run: python src/match_ext.py
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed  # noqa: E402
import match as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
CACHE = os.path.join(ROOT, ".cache")
SEED = 42
TOPK = M.TOPK

# Verifiably real and callable today. `created` (CRAFT/CREATOR tool libraries) is included because
# those are concrete executable Python that the source papers validated by running it -- unlike
# API-Bank's imagined REST endpoints, which have no implementation. `fcdata` (ToolACE/Hermes) is
# LLM-synthesised schema text with no implementation, so it is a sensitivity arm only.
REAL_EXT_SOURCES = {"stdlib", "pydata", "cli", "bfcl", "agentic", "created", "localmodel"}
SYNTH_EXT_SOURCES = {"fcdata"}


def load_ext():
    fp = os.path.join(OUT, "catalog_ext.jsonl")
    return [json.loads(l) for l in open(fp)]


def embed_ext(ext):
    """Encode the extension under both views, cached by (n, source-composition)."""
    sig = f"{len(ext)}_{abs(hash(tuple(sorted(Counter(e['source'] for e in ext).items()))))%10**8}"
    fn = os.path.join(CACHE, f"ext_name_{sig}.npy")
    fd = os.path.join(CACHE, f"ext_desc_{sig}.npy")
    if os.path.exists(fn) and os.path.exists(fd):
        return np.load(fn), np.load(fd)
    print(f"[e7] encoding {len(ext)} extension tools (2 views)...")
    en = embed.encode([embed.name_view(c["name"]) for c in ext])
    ed = embed.encode([f"{embed.name_view(c['name'])}: {c['description']}"[:1000] for c in ext])
    np.save(fn, en)
    np.save(fd, ed)
    return en, ed


def topk_against(pv, cv, k=TOPK):
    best_s, best_i = [], []
    k = min(k, cv.shape[0] - 1)
    for s in range(0, len(pv), 512):
        sim = pv[s:s + 512] @ cv.T
        idx = np.argpartition(-sim, k, axis=1)[:, :k]
        row = np.arange(len(idx))[:, None]
        sc = sim[row, idx]
        order = np.argsort(-sc, axis=1)
        best_i.append(idx[row, order])
        best_s.append(sc[row, order])
    return np.vstack(best_s), np.vstack(best_i)


def run_condition(name, cat, cat_name, cat_desc, props, p_desc, p_name, tau, calib_pairs):
    """Score every proposal against one catalog; return per-proposal records."""
    print(f"\n[e7] === condition {name}: {len(cat)} catalog tools ===")
    ds, di = topk_against(p_desc, cat_desc)
    ns, ni = topk_against(p_name, cat_name)

    print(f"[e7] {name}: building BM25 index...")
    bm = M.SparseBM25([M.tokenize(embed.name_view(c["name"]) + " " + c["description"])
                       for c in cat])

    # Recalibrate the BM25 cutoff on the SAME labelled pairs (see module docstring for why the
    # numeric cutoff cannot be carried over between catalogs of different size).
    def pair_scores(pairs):
        return np.array([float(bm.get_scores(
            M.tokenize(embed.name_view(cat[i]["name"]) + " " + cat[i]["description"]))[j])
            for i, j in pairs])

    bpos, bneg = pair_scores(calib_pairs["pos"]), pair_scores(calib_pairs["neg"])
    bgrid = np.quantile(np.concatenate([bpos, bneg]), np.linspace(0.01, 0.999, 300))
    btpr = np.array([(bpos >= t).mean() for t in bgrid])
    bfpr = np.array([(bneg >= t).mean() for t in bgrid])
    bk = int(np.argmax(btpr - bfpr))
    bcut = float(bgrid[bk])
    print(f"[e7] {name}: bm25 cutoff={bcut:.2f} (TPR={btpr[bk]:.3f} FPR={bfpr[bk]:.3f})")

    recs = []
    for k, p in enumerate(props):
        bs = bm.get_scores(M.tokenize(embed.name_view(p["name"]) + " " + p["description"]))
        bi = int(np.argmax(bs))
        cd, cn, cb = bool(ds[k, 0] >= tau), bool(ns[k, 0] >= tau), bool(bs[bi] >= bcut)
        cov = cd or cn or cb
        # attribute the match: which catalog entry, and from which source, fired first
        firing = []
        if cd:
            firing.append((float(ds[k, 0]), int(di[k, 0])))
        if cn:
            firing.append((float(ns[k, 0]), int(ni[k, 0])))
        if cb:
            firing.append((0.0, bi))
        best_idx = max(firing)[1] if firing else int(di[k, 0])
        recs.append({"uid": p["uid"], "pid": p["pid"], "corpus": p["corpus"],
                     "model": p["model"], "family": p["family"], "condition": p["condition"],
                     "category": p.get("category"), "name": p["name"],
                     "covered": cov, "covered_desc": cd, "covered_name": cn, "covered_bm25": cb,
                     "dense_desc_top": float(ds[k, 0]), "dense_name_top": float(ns[k, 0]),
                     "bm25_top": float(bs[bi]),
                     "match_source": cat[best_idx]["source"] if cov else None,
                     "match_name": cat[best_idx]["name"] if cov else None})
        if (k + 1) % 1000 == 0:
            print(f"[e7] {name}: {k+1}/{len(props)}", flush=True)

    cov = float(np.mean([r["covered"] for r in recs]))
    print(f"[e7] {name}: COVERAGE={cov:.4f}  residual={1-cov:.4f}")
    return recs, {"tau": tau, "bm25_cut": bcut, "bm25_tpr": float(btpr[bk]),
                  "bm25_fpr": float(bfpr[bk]), "n_catalog": len(cat), "coverage": cov}


def wilson(k, n):
    if n == 0:
        return (0.0, 0.0)
    z, p = 1.959964, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    rng = np.random.default_rng(SEED)
    base, base_name, base_desc = embed.build_catalog_index()
    ext = load_ext()
    ext_name, ext_desc = embed_ext(ext)
    for i, e in enumerate(ext):
        e.setdefault("tid", f"ext{i}")

    # tau and the labelled pairs come from the BASE catalog only -- unchanged across conditions
    calib = M.calibrate(base, base_desc, base_name, rng)
    tau = calib["tau"]
    stored = json.load(open(os.path.join(OUT, "calibration.json")))["tau"]
    assert abs(tau - stored) < 1e-9, f"tau drift: {tau} vs stored {stored}"
    print(f"[e7] tau={tau:.4f} (identical to the primary analysis)")
    pairs = {"pos": calib["pos_pairs"], "neg": calib["neg_pairs"]}

    recs, props = M.load_proposals()
    print(f"[e7] {len(props)} proposals (unchanged from the primary analysis)")
    import hashlib
    sig = hashlib.sha256("|".join(p["uid"] for p in props).encode()).hexdigest()[:16]
    p_desc = np.load(os.path.join(CACHE, f"prop_desc_{sig}.npy"))
    p_name = np.load(os.path.join(CACHE, f"prop_name_{sig}.npy"))
    assert len(p_desc) == len(props), "cached proposal embeddings do not match the proposal set"

    real_ext = [e for e in ext if e["source"] in REAL_EXT_SOURCES]
    real_idx = [i for i, e in enumerate(ext) if e["source"] in REAL_EXT_SOURCES]
    conds = {
        "A_base": (base, base_name, base_desc),
        "B_real": (base + real_ext,
                   np.vstack([base_name, ext_name[real_idx]]),
                   np.vstack([base_desc, ext_desc[real_idx]])),
        "C_all": (base + ext, np.vstack([base_name, ext_name]),
                  np.vstack([base_desc, ext_desc])),
    }

    all_recs, meta = {}, {}
    for nm, (c, cn, cd) in conds.items():
        all_recs[nm], meta[nm] = run_condition(nm, c, cn, cd, props, p_desc, p_name, tau, pairs)
        with open(os.path.join(OUT, f"matches_{nm}.jsonl"), "w") as f:
            for r in all_recs[nm]:
                f.write(json.dumps(r) + "\n")

    # ------------------------------------------------------------------ analysis
    A, B, C = all_recs["A_base"], all_recs["B_real"], all_recs["C_all"]
    n = len(A)
    res = {"meta": meta, "n_proposals": n,
           "catalog_composition": {k: dict(Counter(e["source"] for e in v[0]))
                                   for k, v in conds.items()}}

    for nm, rs in all_recs.items():
        k = sum(not r["covered"] for r in rs)
        lo, hi = wilson(k, n)
        res.setdefault("residual", {})[nm] = {"n_novel": k, "rate": k / n, "ci": [lo, hi],
                                              "coverage": 1 - k / n}

    # P1: paired test on the same proposals (McNemar) -- A vs B
    def mcnemar(x, y):
        """x, y: boolean 'covered' vectors over the SAME items."""
        b = sum(1 for i in range(n) if x[i] and not y[i])   # covered in x only
        c = sum(1 for i in range(n) if y[i] and not x[i])   # covered in y only
        from scipy.stats import binomtest
        p = binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) else 1.0
        return {"b_only_x": b, "c_only_y": c, "p": float(p)}

    cA = [r["covered"] for r in A]
    cB = [r["covered"] for r in B]
    cC = [r["covered"] for r in C]
    res["P1_mcnemar_A_vs_B"] = mcnemar(cA, cB)
    res["P1_mcnemar_A_vs_C"] = mcnemar(cA, cC)

    # which extension source absorbed the flipped proposals?
    flipped = [B[i] for i in range(n) if not cA[i] and cB[i]]
    res["P1_flip_attribution_B"] = dict(Counter(r["match_source"] for r in flipped))
    res["P1_n_flipped_B"] = len(flipped)
    flipped_C = [C[i] for i in range(n) if not cA[i] and cC[i]]
    res["P1_flip_attribution_C"] = dict(Counter(r["match_source"] for r in flipped_C))

    # P2: residual by proposer-assigned tool category
    cats = sorted(set(r["category"] for r in A if r["category"]))
    res["P2_residual_by_category"] = {}
    for c in cats:
        idx = [i for i in range(n) if A[i]["category"] == c]
        if len(idx) < 20:
            continue
        res["P2_residual_by_category"][c] = {
            "n": len(idx),
            "A": float(np.mean([not cA[i] for i in idx])),
            "B": float(np.mean([not cB[i] for i in idx])),
            "C": float(np.mean([not cC[i] for i in idx])),
        }

    # P3: residual by corpus
    res["P3_residual_by_corpus"] = {}
    for c in sorted(set(r["corpus"] for r in A)):
        idx = [i for i in range(n) if A[i]["corpus"] == c]
        res["P3_residual_by_corpus"][c] = {
            "n": len(idx),
            "A": float(np.mean([not cA[i] for i in idx])),
            "B": float(np.mean([not cB[i] for i in idx])),
            "C": float(np.mean([not cC[i] for i in idx])),
        }

    # spread across corpora: if the corpus effect is a catalog artifact it should shrink
    for cond, key in ((res["P3_residual_by_corpus"], "A"), (res["P3_residual_by_corpus"], "B"),
                      (res["P3_residual_by_corpus"], "C")):
        vals = [v[key] for v in cond.values()]
        res.setdefault("P3_corpus_spread", {})[key] = {
            "max_minus_min": float(max(vals) - min(vals)), "sd": float(np.std(vals))}

    # per-model and per-view diagnostics
    res["residual_by_model"] = {
        m: {"n": sum(1 for r in A if r["model"] == m),
            "A": float(np.mean([not r["covered"] for r in A if r["model"] == m])),
            "B": float(np.mean([not r["covered"] for r in B if r["model"] == m])),
            "C": float(np.mean([not r["covered"] for r in C if r["model"] == m]))}
        for m in sorted(set(r["model"] for r in A))}
    res["view_firing_rates"] = {
        nm: {v: float(np.mean([r[v] for r in rs]))
             for v in ("covered_desc", "covered_name", "covered_bm25")}
        for nm, rs in all_recs.items()}
    res["match_source_distribution"] = {
        nm: dict(Counter(r["match_source"] for r in rs if r["covered"]))
        for nm, rs in all_recs.items()}

    json.dump(res, open(os.path.join(OUT, "e7_catalog_composition.json"), "w"), indent=1)

    print("\n" + "=" * 78)
    print("E7 RESULTS")
    print("=" * 78)
    for nm in ("A_base", "B_real", "C_all"):
        r = res["residual"][nm]
        print(f"  {nm:8s} catalog={meta[nm]['n_catalog']:6d}  residual={r['rate']:.4f} "
              f"[{r['ci'][0]:.4f},{r['ci'][1]:.4f}]  (n_novel={r['n_novel']})")
    print(f"\n  P1 A->B: {res['P1_n_flipped_B']} proposals flipped novel->covered, "
          f"p={res['P1_mcnemar_A_vs_B']['p']:.3g}")
    print(f"     absorbed by: {res['P1_flip_attribution_B']}")
    print("\n  P3 corpus residuals (A -> B):")
    for c, v in res["P3_residual_by_corpus"].items():
        print(f"     {c:10s} n={v['n']:4d}  {v['A']:.3f} -> {v['B']:.3f}")
    print(f"\n  P3 spread (max-min): A={res['P3_corpus_spread']['A']['max_minus_min']:.3f} "
          f"B={res['P3_corpus_spread']['B']['max_minus_min']:.3f}")
    print("\n  P2 residual by proposal category (A -> B):")
    for c, v in sorted(res["P2_residual_by_category"].items(), key=lambda x: -x[1]["A"]):
        print(f"     {c:26s} n={v['n']:4d}  {v['A']:.3f} -> {v['B']:.3f}")
    print("\n[e7] wrote results/e7_catalog_composition.json")


if __name__ == "__main__":
    main()
