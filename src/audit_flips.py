"""
E7b -- Adversarial audit of the proposals that FLIPPED novel -> covered when the catalog was
extended. This is the falsification test for E7, and it is necessary rather than optional.

The threat
----------
E7 shows 179 of the 307 "novel" proposals find a match once non-web-API tools are in the catalog.
But adding 10,535 entries also adds 10,535 chances for a SPURIOUS top-1 match, and inspection of
the flips shows both kinds:

  genuine   compute_xor_subarray_set_bit_counts -> numpy.bitwise_count
            clustering_evaluator               -> sklearn.metrics.silhouette_samples
            initiate_return                    -> tau_bench modify_pending_order_payment
  spurious  vocal_technique_normalizer         -> `normalizer` (a CLI binary)
            canon_consistency_checker          -> `timeport` (a ChatGPT time-travel game plugin)
            quantum_uncertainty_calculator     -> scienceFacts.getDiameter

CLI names are the obvious hazard: they are short English words (`sort`, `chrt`, `normalizer`), so
the name view can fire on a coincidence. If most flips are spurious, E7's headline is an artifact
and the session-1 conclusion stands.

The test
--------
Re-run the *same* adversarial audit prompt from `audit.py` on a sample of flipped proposals, but
showing the judge the 14 nearest neighbours **from the extended catalog B** -- i.e. the evidence
that actually caused the flip. The judge's prior is still "it already exists", which is now the
conservative direction *against* this module's own hypothesis: a judge biased toward "exists" makes
flips look more genuine than they are. So the confirmed-flip rate reported here is an UPPER bound,
and it is corrected by the same control-arm false-positive rate measured in `judge_local.py`.

Run: python src/audit_flips.py
"""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed          # noqa: E402
import match as M     # noqa: E402
import match_ext as E # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
CACHE = os.path.join(ROOT, ".cache")
SEED = 42
N_SAMPLE = 179     # the whole flip set is small enough to audit exhaustively
TOPK = 14


def main():
    import judge_local as J
    import audit as A

    rng = random.Random(SEED)
    A_rows = {json.loads(l)["uid"]: json.loads(l) for l in
              open(os.path.join(OUT, "matches_A_base.jsonl"))}
    B_rows = {json.loads(l)["uid"]: json.loads(l) for l in
              open(os.path.join(OUT, "matches_B_real.jsonl"))}
    flip_uids = [u for u in A_rows if not A_rows[u]["covered"] and B_rows[u]["covered"]]
    print(f"[flips] {len(flip_uids)} proposals flipped novel -> covered under catalog B")

    # full proposal records (need description/arguments/returns for the prompt)
    _, props = M.load_proposals()
    by_uid = {p["uid"]: p for p in props}
    order = {p["uid"]: i for i, p in enumerate(props)}

    # rebuild catalog B and its embeddings exactly as match_ext did
    base, base_name, base_desc = embed.build_catalog_index()
    ext = E.load_ext()
    ext_name, ext_desc = E.embed_ext(ext)
    keep = [i for i, e in enumerate(ext) if e["source"] in E.REAL_EXT_SOURCES]
    catB = base + [ext[i] for i in keep]
    catB_name = np.vstack([base_name, ext_name[keep]])
    catB_desc = np.vstack([base_desc, ext_desc[keep]])
    for i, c in enumerate(catB):
        c.setdefault("tid", f"b{i}")
    print(f"[flips] catalog B rebuilt: {len(catB)}")

    import hashlib
    sig = hashlib.sha256("|".join(p["uid"] for p in props).encode()).hexdigest()[:16]
    p_desc = np.load(os.path.join(CACHE, f"prop_desc_{sig}.npy"))
    p_name = np.load(os.path.join(CACHE, f"prop_name_{sig}.npy"))

    samp = flip_uids if len(flip_uids) <= N_SAMPLE else rng.sample(flip_uids, N_SAMPLE)
    idx = [order[u] for u in samp]

    # neighbours under B: union of the two dense views, exactly as match.py builds them
    sd = p_desc[idx] @ catB_desc.T
    sn = p_name[idx] @ catB_name.T
    rows = []
    for k, u in enumerate(samp):
        di = np.argsort(-sd[k])[:TOPK]
        ni = np.argsort(-sn[k])[:TOPK]
        nb = list(dict.fromkeys(list(di) + list(ni)))[:TOPK]
        p = dict(by_uid[u])
        p["neighbors"] = [{"name": catB[i]["name"], "description": catB[i]["description"][:300],
                           "category": catB[i]["category"], "source": catB[i]["source"]}
                          for i in nb]
        rows.append(p)

    msgs = [[{"role": "system", "content": A.SYS},
             {"role": "user", "content": A.TMPL.format(
                 name=r["name"], description=r["description"],
                 arguments="; ".join(r.get("arguments") or []) or "(none given)",
                 returns=r.get("returns", ""), neighbors=A.fmt_neighbors(r["neighbors"]))}]
            for r in rows]
    outs = J.chat_batch(msgs, max_new_tokens=320, tag="-flips")

    res = []
    for r, o in zip(rows, outs):
        d = J.parse_json(o) or {}
        v = str(d.get("verdict", "")).lower()
        res.append({"uid": r["uid"], "ok": v in ("exists", "novel"), "verdict": v,
                    "corpus": r["corpus"], "model": r["model"], "category": r.get("category"),
                    "name": r["name"], "flip_source": B_rows[r["uid"]]["match_source"],
                    "flip_match": B_rows[r["uid"]]["match_name"],
                    "matching_tool": d.get("matching_tool")})
    json.dump(res, open(os.path.join(OUT, "audit_flips.json"), "w"), indent=1)

    ok = [r for r in res if r["ok"]]
    conf = sum(r["verdict"] == "exists" for r in ok) / max(len(ok), 1)
    lo, hi = J.wilson(sum(r["verdict"] == "exists" for r in ok), len(ok))
    print(f"[flips] judge CONFIRMS the flip (says 'exists') for {conf:.3f} "
          f"[{lo:.3f},{hi:.3f}] of {len(ok)} audited flips")

    by_src = {}
    for s in sorted(set(r["flip_source"] for r in ok)):
        a = [r for r in ok if r["flip_source"] == s]
        by_src[s] = {"n": len(a), "confirmed": sum(x["verdict"] == "exists" for x in a) / len(a)}
        print(f"   {s:12s} n={len(a):3d} confirmed={by_src[s]['confirmed']:.3f}")

    # Corrected residual for catalog B: start from A's residual, and only credit the flips the
    # judge confirms. This is the number REPORT should quote, not the raw B residual.
    e7 = json.load(open(os.path.join(OUT, "e7_catalog_composition.json")))
    n = e7["n_proposals"]
    nA = e7["residual"]["A_base"]["n_novel"]
    credited = conf * len(flip_uids)
    corrected = (nA - credited) / n
    summary = {"n_flips": len(flip_uids), "n_audited": len(ok), "parse_rate": len(ok) / len(res),
               "confirmed_rate": conf, "confirmed_ci": [lo, hi], "by_source": by_src,
               "residual_A": nA / n, "residual_B_raw": e7["residual"]["B_real"]["rate"],
               "residual_B_audit_corrected": corrected}
    json.dump(summary, open(os.path.join(OUT, "audit_flips_summary.json"), "w"), indent=1)
    print(f"[flips] residual: A={nA/n:.4f}  B_raw={e7['residual']['B_real']['rate']:.4f}  "
          f"B_audit_corrected={corrected:.4f}")


if __name__ == "__main__":
    main()
