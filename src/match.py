"""
E2 -- Match elicited tool proposals against the catalog of 49,047 REAL tools.

This is the methodological core of the study, and it departs from prior work in one specific way.

ToolDreamer (2510.19791) matches hypothetical tools to gold tools with a **square Hungarian
assignment**, forcing #hypothetical == #gold. That guarantees every proposal is assigned to some
real tool, which structurally destroys the quantity this study is about: the proposals that match
nothing. We instead use a **rectangular, thresholded** match -- every proposal is scored
independently against the whole catalog, and proposals below threshold stay unmatched.

Three retrieval views, combined by a UNION rule (covered if ANY view fires). The union is
deliberately biased *against* novelty: it makes it harder for a proposal to be called novel, so the
headline novelty estimate is conservative.
  1. dense description view   (semantic)
  2. dense name view          (CRAFT 2309.17428: ablating the function-name view costs the most)
  3. BM25 lexical            (the standard sanity floor; catches exact jargon embeddings miss)

The similarity threshold is CALIBRATED, not guessed -- see calibrate().

Run: python src/match.py
"""
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
SEED = 42
TOPK = 10
BM25_MATCH_QUANTILE = 0.999   # BM25 scores are unnormalised; use a catalog-wide quantile instead


def tokenize(s):
    return re.findall(r"[a-z0-9]+", str(s).lower())


class SparseBM25:
    """Vectorised BM25-Okapi over a scipy CSR term-document matrix.

    `rank_bm25` scores one query in ~1.5 s here because its inner loop does a Python-level
    `[doc.get(term, 0) for doc in doc_freqs]` over all 49,047 documents *per query term* — roughly
    two hours for our 4,244 queries. The maths below is identical BM25-Okapi (same k1, b, same IDF
    with the +0.5 smoothing); only the execution is vectorised, turning the whole stage into
    seconds. Scores agree with rank_bm25 to floating-point tolerance (asserted in self_test()).
    """

    def __init__(self, docs, k1=1.5, b=0.75, epsilon=0.25):
        from scipy import sparse
        self.k1, self.b = k1, b
        self.vocab = {}
        indptr, indices, data = [0], [], []
        lens = []
        for d in docs:
            tf = {}
            for t in d:
                tf[t] = tf.get(t, 0) + 1
            lens.append(len(d))
            for t, c in tf.items():
                j = self.vocab.setdefault(t, len(self.vocab))
                indices.append(j)
                data.append(c)
            indptr.append(len(indices))
        self.N = len(docs)
        self.dl = np.asarray(lens, dtype=np.float32)
        self.avgdl = float(self.dl.mean()) if self.N else 0.0
        tfm = sparse.csr_matrix((np.asarray(data, dtype=np.float32),
                                 np.asarray(indices), np.asarray(indptr)),
                                shape=(self.N, len(self.vocab)))
        # Precompute the per-(doc, term) BM25 numerator/denominator so a query is just a column sum.
        norm = self.k1 * (1 - self.b + self.b * self.dl / (self.avgdl + 1e-9))
        w = tfm.copy().tocsr()
        rows = np.repeat(np.arange(self.N), np.diff(w.indptr))
        w.data = w.data * (self.k1 + 1) / (w.data + norm[rows])
        # Exactly rank_bm25's BM25Okapi IDF, including its floor: terms so common that the raw IDF
        # goes negative are clamped to epsilon * mean(idf) rather than being allowed to subtract
        # score. Reproducing this (not just "an" IDF) is what makes the self_test pass.
        df = np.asarray((tfm > 0).sum(axis=0)).ravel().astype(np.float64)
        idf = np.log(self.N - df + 0.5) - np.log(df + 0.5)
        eps = epsilon * (idf.sum() / len(idf))
        idf[idf < 0] = eps
        self.idf = idf.astype(np.float32)
        self.W = w.T.tocsr()          # (vocab x docs): row t = contribution of term t to each doc

    def get_scores(self, query):
        cols = [self.vocab[t] for t in query if t in self.vocab]
        if not cols:
            return np.zeros(self.N, dtype=np.float32)
        sub = self.W[cols]                       # (q x N)
        return np.asarray(sub.T.dot(self.idf[cols])).ravel()

    @staticmethod
    def self_test():
        """Verify against rank_bm25 on a small corpus so the vectorisation is not taken on faith."""
        from rank_bm25 import BM25Okapi
        docs = [tokenize(x) for x in
                ["get weather forecast for a city", "convert currency usd eur",
                 "weather radar imagery city", "translate text between languages",
                 "city population statistics lookup"]]
        a, b = SparseBM25(docs), BM25Okapi(docs)
        for q in ("weather city", "currency convert", "translate text"):
            s1, s2 = a.get_scores(tokenize(q)), np.asarray(b.get_scores(tokenize(q)))
            assert np.allclose(s1, s2, atol=1e-4), (q, s1, s2)
        return True


# --------------------------------------------------------------------------------------
# Threshold calibration
# --------------------------------------------------------------------------------------
def calibrate(cat, cat_desc, cat_name, rng):
    """Pick the cosine threshold tau from labelled pairs built out of the catalog itself.

    We need to know what similarity value means "these are the same tool". Guessing (e.g. 0.8)
    would make the headline novelty number an artifact of an arbitrary constant. Instead we build
    two labelled populations from structure we already trust:

      POSITIVES  -- two different endpoints of the SAME RapidAPI product (e.g. `weatherapi.forecast`
                    and `weatherapi.current`). These are genuinely near-duplicate capabilities and
                    represent the loosest thing we would still call "already exists".
      NEGATIVES  -- two tools from DIFFERENT top-level categories (e.g. Finance vs Music). These
                    should not match under any reasonable threshold.

    tau is set to maximise Youden's J (TPR - FPR), and we report the operating point so the
    sensitivity of every downstream number to tau can be checked (see sweep in analyze.py).
    """
    by_product = defaultdict(list)
    for i, c in enumerate(cat):
        if c["source"] == "toolenv":
            by_product[(c["category"], c["name"].split(".")[0])].append(i)
    prods = [v for v in by_product.values() if len(v) >= 2]
    rng.shuffle(prods)

    pos = []
    for v in prods[:4000]:
        a, b = rng.choice(len(v), 2, replace=False)
        pos.append((v[a], v[b]))

    cats = defaultdict(list)
    for i, c in enumerate(cat):
        cats[c["category"]].append(i)
    cat_keys = [k for k, v in cats.items() if len(v) > 5]
    neg = []
    while len(neg) < 4000:
        k1, k2 = rng.choice(len(cat_keys), 2, replace=False)
        neg.append((rng.choice(cats[cat_keys[k1]]), rng.choice(cats[cat_keys[k2]])))

    def sims(pairs):
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        # score a pair the same way we score a proposal: best of the two dense views
        return np.maximum((cat_desc[a] * cat_desc[b]).sum(1), (cat_name[a] * cat_name[b]).sum(1))

    sp, sn = sims(pos), sims(neg)
    grid = np.linspace(0.3, 0.99, 200)
    tpr = np.array([(sp >= t).mean() for t in grid])
    fpr = np.array([(sn >= t).mean() for t in grid])
    j = tpr - fpr
    k = int(np.argmax(j))
    return {
        "tau": float(grid[k]), "tpr": float(tpr[k]), "fpr": float(fpr[k]),
        "youden_j": float(j[k]), "n_pos": len(pos), "n_neg": len(neg),
        "pos_mean": float(sp.mean()), "pos_sd": float(sp.std()),
        "neg_mean": float(sn.mean()), "neg_sd": float(sn.std()),
        "grid": grid.tolist(), "tpr_curve": tpr.tolist(), "fpr_curve": fpr.tolist(),
        # kept in-memory so the BM25 view can be calibrated on the identical pairs; stripped
        # before calibration.json is written
        "pos_pairs": [(int(a), int(b)) for a, b in pos],
        "neg_pairs": [(int(a), int(b)) for a, b in neg],
    }


# --------------------------------------------------------------------------------------
# Proposals
# --------------------------------------------------------------------------------------
# The OpenRouter budget was exhausted mid-run, which truncated collection at a stratum boundary:
# SWE-bench was never reached and MMLU-Pro got 19/50 problems. To keep the design BALANCED (equal
# problems per corpus, all 7 models present) the primary analysis is restricted to the five strata
# that completed. Including a 38%-sampled MMLU stratum and a missing SWE-bench stratum would
# silently unbalance every per-corpus comparison. MMLU is reported separately as partial.
COMPLETE_STRATA = ["wildchat", "wildbench", "agentic", "math", "code"]


def load_proposals(strata=None):
    """Flatten proposals.jsonl into one record per proposed tool, with a stable uid.

    Only problems for which ALL 7 models answered in BOTH conditions are kept, so that
    cross-model convergence is computed on a complete design rather than on whichever models
    happened to succeed for a given problem.
    """
    strata = strata or COMPLETE_STRATA
    fp = os.path.join(OUT, "proposals.jsonl")
    seen, all_recs = set(), []
    for l in open(fp):
        try:
            r = json.loads(l)
        except Exception:
            continue
        key = (r["pid"], r["model"], r["condition"])
        if key in seen:      # resume-appends can duplicate; keep the first
            continue
        seen.add(key)
        all_recs.append(r)

    from collections import defaultdict
    have = defaultdict(set)
    for r in all_recs:
        have[(r["pid"], r["condition"])].add(r["model"])
    conds = sorted(set(r["condition"] for r in all_recs))
    complete_pids = {p for p in set(k[0] for k in have)
                     if all(len(have.get((p, c), ())) == 7 for c in conds)}

    props, recs = [], []
    for r in all_recs:
        if r["corpus"] not in strata or r["pid"] not in complete_pids:
            continue
        recs.append(r)
        for j, t in enumerate(r["tools"]):
            props.append({
                "uid": f"{r['pid']}|{r['model']}|{r['condition']}|{j}",
                "pid": r["pid"], "corpus": r["corpus"], "model": r["model"],
                "family": r["family"], "condition": r["condition"], **t,
            })
    return recs, props


def main():
    rng = np.random.default_rng(SEED)
    cat, cat_name, cat_desc = embed.build_catalog_index()
    print(f"[match] catalog {len(cat)}")

    print("[match] calibrating threshold on catalog-internal labelled pairs...")
    calib = calibrate(cat, cat_desc, cat_name, rng)
    print(f"[match] tau={calib['tau']:.3f}  TPR={calib['tpr']:.3f} FPR={calib['fpr']:.3f} "
          f"J={calib['youden_j']:.3f}")
    tau = calib["tau"]

    recs, props = load_proposals()
    print(f"[match] {len(recs)} responses -> {len(props)} proposed tools")

    # --- dense views (cached: keyed on the exact proposal set, so reruns are instant) ----
    import hashlib
    sig = hashlib.sha256("|".join(p["uid"] for p in props).encode()).hexdigest()[:16]
    fpd = os.path.join(ROOT, ".cache", f"prop_desc_{sig}.npy")
    fpn = os.path.join(ROOT, ".cache", f"prop_name_{sig}.npy")
    if os.path.exists(fpd) and os.path.exists(fpn):
        p_desc, p_name = np.load(fpd), np.load(fpn)
        print("[match] loaded cached proposal embeddings")
    else:
        p_desc = embed.encode([f"{embed.name_view(p['name'])}: {p['description']}"[:1000]
                               for p in props])
        p_name = embed.encode([embed.name_view(p["name"]) for p in props])
        np.save(fpd, p_desc)
        np.save(fpn, p_name)

    # chunked matmul: 49k x 1024 catalog vs ~N proposals
    def topk_against(pv, cv):
        best_s, best_i = [], []
        for s in range(0, len(pv), 512):
            sim = pv[s:s + 512] @ cv.T
            idx = np.argpartition(-sim, TOPK, axis=1)[:, :TOPK]
            row = np.arange(len(idx))[:, None]
            sc = sim[row, idx]
            order = np.argsort(-sc, axis=1)
            best_i.append(idx[row, order])
            best_s.append(sc[row, order])
        return np.vstack(best_s), np.vstack(best_i)

    ds, di = topk_against(p_desc, cat_desc)
    ns, ni = topk_against(p_name, cat_name)

    # --- BM25 lexical view --------------------------------------------------------------
    print("[match] building BM25 index over catalog...")
    assert SparseBM25.self_test(), "vectorised BM25 disagrees with rank_bm25"
    bm = SparseBM25([tokenize(embed.name_view(c["name"]) + " " + c["description"]) for c in cat])
    # Calibrate the BM25 cutoff on the SAME labelled pair populations as the dense threshold, again
    # by Youden's J.
    #
    # An earlier version set the cutoff to the median score a catalog tool gets when queried against
    # the index with its own text. That is a near-self-match and scores enormously higher than any
    # cross-tool match, so the cutoff came out at ~153 and the BM25 view fired on 0.0% of
    # proposals -- silently contributing nothing to the union. Calibrating on pos/neg pairs puts
    # BM25 on the same footing as the dense views and restores it as a genuine lexical safety net.
    def _bm_pair_scores(pairs):
        out = []
        for i, j in pairs:
            q = tokenize(embed.name_view(cat[i]["name"]) + " " + cat[i]["description"])
            out.append(float(bm.get_scores(q)[j]))
        return np.array(out)

    bm_pos = _bm_pair_scores(calib["pos_pairs"])
    bm_neg = _bm_pair_scores(calib["neg_pairs"])
    bgrid = np.quantile(np.concatenate([bm_pos, bm_neg]), np.linspace(0.01, 0.999, 300))
    btpr = np.array([(bm_pos >= t).mean() for t in bgrid])
    bfpr = np.array([(bm_neg >= t).mean() for t in bgrid])
    bk = int(np.argmax(btpr - bfpr))
    bm25_cut = float(bgrid[bk])
    calib["bm25_cut"] = bm25_cut
    calib["bm25_tpr"] = float(btpr[bk])
    calib["bm25_fpr"] = float(bfpr[bk])
    calib.pop("pos_pairs", None)
    calib.pop("neg_pairs", None)
    json.dump(calib, open(os.path.join(OUT, "calibration.json"), "w"), indent=1)
    print(f"[match] bm25 cutoff={bm25_cut:.2f} (TPR={btpr[bk]:.3f} FPR={bfpr[bk]:.3f})")

    out = []
    for k, p in enumerate(props):
        q = tokenize(embed.name_view(p["name"]) + " " + p["description"])
        bs = bm.get_scores(q)
        bi = np.argpartition(-bs, TOPK)[:TOPK]
        bi = bi[np.argsort(-bs[bi])]
        rec = dict(p)
        rec["dense_desc_top"] = float(ds[k, 0])
        rec["dense_name_top"] = float(ns[k, 0])
        rec["bm25_top"] = float(bs[bi[0]])
        rec["covered_desc"] = bool(ds[k, 0] >= tau)
        rec["covered_name"] = bool(ns[k, 0] >= tau)
        rec["covered_bm25"] = bool(bs[bi[0]] >= bm25_cut)
        rec["covered"] = bool(rec["covered_desc"] or rec["covered_name"] or rec["covered_bm25"])
        # keep the union of top-10 neighbours from all views: this is what the audit judge sees
        nb = list(dict.fromkeys(list(di[k]) + list(ni[k]) + list(bi)))[:14]
        rec["neighbors"] = [{"tid": cat[i]["tid"], "name": cat[i]["name"],
                             "description": cat[i]["description"][:300],
                             "category": cat[i]["category"], "source": cat[i]["source"]}
                            for i in nb]
        rec["best_match"] = rec["neighbors"][0]["name"] if rec["neighbors"] else None
        out.append(rec)
        if (k + 1) % 2000 == 0:
            print(f"[match] {k+1}/{len(props)}")

    with open(os.path.join(OUT, "matches.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")

    cov = np.mean([r["covered"] for r in out])
    print(f"[match] COVERAGE = {cov:.3f}   novel residual = {1-cov:.3f}   (n={len(out)})")
    for v in ("covered_desc", "covered_name", "covered_bm25"):
        print(f"   {v}: {np.mean([r[v] for r in out]):.3f}")
    # save proposal embeddings for the convergence stage
    np.save(os.path.join(ROOT, ".cache", "prop_desc.npy"), p_desc)
    json.dump([p["uid"] for p in props], open(os.path.join(OUT, "proposal_uids.json"), "w"))


if __name__ == "__main__":
    main()
