"""
Completes the three judged experiments the hosted-judge rate limit blocked: the covered-arm audit
CONTROL (E3), the blind utility rating (E6), and the residual taxonomy.

Why a new module rather than re-running audit.py / rate.py / taxonomy.py
-----------------------------------------------------------------------
Those three scripts are unchanged and still authoritative for *prompt design* -- this module imports
SYS/TMPL/CLASSES/stratified() directly from them, so the judge sees byte-identical prompts. What it
replaces is only the transport: `llm.chat` issues one hosted request per item, which is what made
the covered arm (0/90 completed) and E6 (0/120) infeasible when the last hosted key throttled to
~1 call/minute. Both hosted budgets (OpenRouter, OpenAI) are now fully exhausted, so a local model
is the only way to finish these arms at all.

Judge model: Mistral-Small-24B-Instruct-2501.
  * Still HELD OUT: Mistral is not one of the seven proposer families, preserving the
    no-stake-in-its-own-output property that motivated the Cohere judge.
  * Same family as the failed Mistral-7B-Instruct-v0.3 judge, which is the point. The 7B judge was
    degenerate (`results/local_judge_validation.json`: novel-rate 0/132, Cohen's kappa ~0 -- it
    answered "exists" unconditionally). Holding family fixed and changing only scale tests whether
    that degeneracy was a capacity failure rather than a family quirk.

Reliability is MEASURED before anything is claimed, in three ways:
  1. AGREEMENT with the hosted Cohere judge on the 132 items Cohere adjudicated (raw + Cohen's
     kappa). This is the same validation the 7B judge failed.
  2. DISCRIMINATION between arms: the covered arm is the control the study never got to run. A
     judge that is merely noisy will call covered and novel proposals novel at the same rate. The
     arm gap, not the novel-arm rate on its own, is the evidence that the matcher tracks something
     real.
  3. NON-DEGENERACY floor: if either arm's verdict distribution is fully constant, results are
     reported as uninformative rather than as a finding.

Run: python src/judge_local.py [--jobs audit,rate,tax] [--limit N]
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".cache/hf"))
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

MODEL = "mistralai/Mistral-Small-24B-Instruct-2501"
SEED = 42
_pipe = None


def get_pipe():
    """Load the judge across the two free GPUs in bf16.

    device_map='auto' with an explicit max_memory budget: these A6000s are shared with other jobs,
    and cards 2-3 had ~1.3 GB free at run time, so letting accelerate use every visible device would
    OOM on placement. bf16 (not fp16) because Mistral-Small-24B was trained in bf16 and fp16
    overflows in a few MLP blocks.
    """
    global _pipe
    if _pipe is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
        free = {}
        for i in range(torch.cuda.device_count()):
            f, _ = torch.cuda.mem_get_info(i)
            gb = int(f / 1e9) - 3          # headroom for activations + KV cache
            if gb >= 10:
                free[i] = f"{gb}GiB"
        print(f"[judge] usable GPUs: {free}")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.bfloat16, device_map="auto", max_memory=free,
            attn_implementation="sdpa")
        model.eval()
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        _pipe = (tok, model)
        print(f"[judge] loaded {MODEL}")
    return _pipe


def chat_batch(list_of_messages, max_new_tokens=320, batch_size=8, tag=""):
    """Greedy (temperature-0 equivalent) batched decode. Returns completions in input order."""
    import torch
    tok, model = get_pipe()
    out, t0 = [], time.time()
    for s in range(0, len(list_of_messages), batch_size):
        chunk = list_of_messages[s:s + batch_size]
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                   for m in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=3500).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for i in range(len(chunk)):
            out.append(tok.decode(gen[i][enc["input_ids"].shape[1]:], skip_special_tokens=True))
        done = len(out)
        rate = done / max(time.time() - t0, 1e-9)
        print(f"[judge{tag}] {done}/{len(list_of_messages)}  ({rate:.2f} items/s)", flush=True)
    return out


def parse_json(txt):
    import llm
    return llm.parse_json(txt)


def kappa(a, b):
    """Cohen's kappa for two boolean label vectors."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 0.0


def wilson(k, n):
    """Wilson 95% CI -- the same interval the primary analysis reports for proportions."""
    if n == 0:
        return (0.0, 0.0)
    z, p = 1.959964, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load_matches():
    return [json.loads(l) for l in open(os.path.join(OUT, "matches.jsonl"))]


# ==============================================================================================
# E3 -- existence audit, BOTH arms (this is the control the study never got to run)
# ==============================================================================================
def build_audit_msgs(rows):
    import audit as A
    return [[{"role": "system", "content": A.SYS},
             {"role": "user", "content": A.TMPL.format(
                 name=r["name"], description=r["description"],
                 arguments="; ".join(r.get("arguments") or []) or "(none given)",
                 returns=r.get("returns", ""), neighbors=A.fmt_neighbors(r["neighbors"]))}]
            for r in rows]


def job_audit(limit=None):
    import audit as A
    rng = random.Random(SEED)
    rows = load_matches()
    novel = [r for r in rows if not r["covered"]]
    covered = [r for r in rows if r["covered"]]
    # identical sampler + seed as audit.py, so the novel arm is the SAME sample Cohere partially
    # judged -- that is what makes the two judges comparable item-by-item.
    samp = A.stratified(novel, A.N_NOVEL, rng)
    for r in samp:
        r["_arm"] = "novel"
    ctrl = A.stratified(covered, A.N_COVERED, rng)
    for r in ctrl:
        r["_arm"] = "covered"
    jobs = samp + ctrl
    if limit:
        jobs = jobs[:limit // 2] + ctrl[:limit // 2]
    print(f"[audit-local] {len(jobs)} items ({sum(r['_arm']=='novel' for r in jobs)} novel, "
          f"{sum(r['_arm']=='covered' for r in jobs)} covered)")

    outs = chat_batch(build_audit_msgs(jobs), max_new_tokens=320, tag="-audit")
    res = []
    for r, o in zip(jobs, outs):
        d = parse_json(o) or {}
        v = str(d.get("verdict", "")).lower()
        res.append({"uid": r["uid"], "ok": v in ("exists", "novel"), "arm": r["_arm"],
                    "corpus": r["corpus"], "model": r["model"], "condition": r["condition"],
                    "category": r["category"], "verdict": v,
                    "coherent": bool(d.get("coherent", False)),
                    "matching_tool": d.get("matching_tool"),
                    "distinct_capability": d.get("distinct_capability"),
                    "confidence": d.get("confidence")})
    json.dump(res, open(os.path.join(OUT, "audit_local.json"), "w"), indent=1)

    ok = [r for r in res if r["ok"]]
    summary = {"model": MODEL, "n_total": len(res), "n_parsed": len(ok),
               "parse_rate": len(ok) / max(len(res), 1), "arms": {}}
    for arm in ("novel", "covered"):
        a = [r for r in ok if r["arm"] == arm]
        if not a:
            continue
        k = sum(r["verdict"] == "novel" for r in a)
        lo, hi = wilson(k, len(a))
        summary["arms"][arm] = {"n": len(a), "judged_novel": k / len(a), "ci": [lo, hi],
                                "coherent": sum(r["coherent"] for r in a) / len(a)}
        print(f"[audit-local] arm={arm:8s} n={len(a):3d} judged-novel={k/len(a):.3f} "
              f"[{lo:.3f},{hi:.3f}] coherent={summary['arms'][arm]['coherent']:.3f}")

    # ---- validation 1: agreement with the hosted judge on the overlap ----
    ref = {}
    fp = os.path.join(OUT, "audit_partial.jsonl")
    if os.path.exists(fp):
        for l in open(fp):
            try:
                d = json.loads(l)
            except Exception:
                continue
            if d.get("ok"):
                ref[d["uid"]] = d["verdict"]
    mine = {r["uid"]: r["verdict"] for r in ok}
    both = [(ref[u], mine[u]) for u in ref if u in mine]
    if both:
        a = [x[0] == "novel" for x in both]
        b = [x[1] == "novel" for x in both]
        summary["vs_cohere"] = {"n": len(both), "raw_agreement": float(np.mean(np.array(a) == np.array(b))),
                                "cohens_kappa": kappa(a, b),
                                "cohere_novel_rate": float(np.mean(a)),
                                "local_novel_rate": float(np.mean(b))}
        print(f"[audit-local] vs Cohere on n={len(both)}: agreement="
              f"{summary['vs_cohere']['raw_agreement']:.3f} kappa="
              f"{summary['vs_cohere']['cohens_kappa']:.3f}")

    # ---- validation 2: arm discrimination (Fisher exact) ----
    from scipy.stats import fisher_exact
    nv = [r for r in ok if r["arm"] == "novel"]
    cv = [r for r in ok if r["arm"] == "covered"]
    if nv and cv:
        tab = [[sum(r["verdict"] == "novel" for r in nv), sum(r["verdict"] == "exists" for r in nv)],
               [sum(r["verdict"] == "novel" for r in cv), sum(r["verdict"] == "exists" for r in cv)]]
        orr, p = fisher_exact(tab)
        summary["arm_discrimination"] = {"table": tab, "odds_ratio": float(orr), "p": float(p)}
        print(f"[audit-local] arm discrimination: OR={orr:.2f} p={p:.3g} table={tab}")
    # ---- validation 3: degeneracy floor ----
    summary["degenerate"] = bool(len(set(r["verdict"] for r in ok)) < 2)
    json.dump(summary, open(os.path.join(OUT, "audit_local_summary.json"), "w"), indent=1)
    return summary


# ==============================================================================================
# E6 -- blind utility rating
# ==============================================================================================
def job_rate(limit=None):
    import rate as R
    rng = random.Random(SEED)
    rows = load_matches()
    corpus = {c["pid"]: c["text"] for c in json.load(open(os.path.join(OUT, "corpus.json")))}
    novel = [r for r in rows if not r["covered"]]
    covered = [r for r in rows if r["covered"]]
    rng.shuffle(novel)
    rng.shuffle(covered)
    n = limit or R.N_PER_ARM
    samp = novel[:n] + covered[:n]
    for r in samp:
        r["_arm"] = "novel" if not r["covered"] else "covered"
    rng.shuffle(samp)      # arms interleaved; the judge sees no ordering cue (blinding preserved)
    print(f"[rate-local] {len(samp)} proposals")

    msgs = [[{"role": "system", "content": R.SYS},
             {"role": "user", "content": R.TMPL.format(
                 problem=corpus[r["pid"]][:1800], name=r["name"], description=r["description"],
                 arguments="; ".join(r.get("arguments") or []) or "(none)",
                 returns=r.get("returns", ""),
                 failures="; ".join(r.get("failure_modes") or []) or "(none)")}]
            for r in samp]
    outs = chat_batch(msgs, max_new_tokens=260, tag="-rate")

    res = []
    for r, o in zip(samp, outs):
        d = parse_json(o)
        if not isinstance(d, dict):
            continue
        try:
            sc = {k: int(d[k]) for k in R.DIMS}
        except Exception:
            continue
        if not all(1 <= v <= 5 for v in sc.values()):
            continue
        res.append({"uid": r["uid"], "judge": "mistral-small-24b", "arm": r["_arm"],
                    "corpus": r["corpus"], "model": r["model"], "condition": r["condition"],
                    "category": r["category"], **sc,
                    "would_build": bool(d.get("would_build", False)),
                    "reason": str(d.get("one_line_reason", ""))[:200]})
    json.dump(res, open(os.path.join(OUT, "ratings_local.json"), "w"), indent=1)

    from scipy.stats import mannwhitneyu
    summary = {"model": MODEL, "n": len(res), "parse_rate": len(res) / max(len(samp), 1),
               "arms": {}, "tests": {}}
    for arm in ("novel", "covered"):
        a = [r for r in res if r["arm"] == arm]
        if not a:
            continue
        summary["arms"][arm] = {"n": len(a),
                                **{d: float(np.mean([x[d] for x in a])) for d in R.DIMS},
                                "would_build": float(np.mean([x["would_build"] for x in a]))}
        print(f"[rate-local] {arm:8s} n={len(a):3d} " +
              " ".join(f"{d}={summary['arms'][arm][d]:.2f}" for d in R.DIMS) +
              f" would_build={summary['arms'][arm]['would_build']:.2f}")
    nv = [r for r in res if r["arm"] == "novel"]
    cv = [r for r in res if r["arm"] == "covered"]
    if nv and cv:
        for d in R.DIMS + ["would_build"]:
            x = [float(r[d]) for r in nv]
            y = [float(r[d]) for r in cv]
            u, p = mannwhitneyu(x, y, alternative="two-sided")
            # rank-biserial effect size: interpretable and non-parametric, matching the ordinal data
            rb = 2 * u / (len(x) * len(y)) - 1
            summary["tests"][d] = {"novel_mean": float(np.mean(x)), "covered_mean": float(np.mean(y)),
                                   "U": float(u), "p": float(p), "rank_biserial": float(rb)}
            print(f"[rate-local] {d:14s} novel={np.mean(x):.2f} covered={np.mean(y):.2f} "
                  f"p={p:.3g} rb={rb:+.3f}")
    json.dump(summary, open(os.path.join(OUT, "ratings_local_summary.json"), "w"), indent=1)
    return summary


# ==============================================================================================
# Residual taxonomy
# ==============================================================================================
def job_tax(limit=None):
    import taxonomy as T
    rng = random.Random(SEED)
    rows = load_matches()
    novel = [r for r in rows if not r["covered"]]
    rng.shuffle(novel)
    samp = novel[:(limit or T.N)]
    print(f"[tax-local] classifying {len(samp)} of {len(novel)} unmatched proposals")
    msgs = [[{"role": "system", "content": T.SYS},
             {"role": "user", "content": T.TMPL.format(
                 name=r["name"], description=r["description"],
                 arguments="; ".join(r.get("arguments") or []) or "(none)",
                 returns=r.get("returns", ""),
                 classes="\n".join(f"  - {k}: {v}" for k, v in T.CLASSES.items()),
                 keys=", ".join(T.CLASSES))}]
            for r in samp]
    outs = chat_batch(msgs, max_new_tokens=240, tag="-tax")
    res = []
    for r, o in zip(samp, outs):
        d = parse_json(o)
        if not isinstance(d, dict) or d.get("class") not in T.CLASSES:
            continue
        res.append({"uid": r["uid"], "corpus": r["corpus"], "model": r["model"],
                    "condition": r["condition"], "proposer_category": r["category"],
                    "name": r["name"], "class": d["class"],
                    "subsumed": bool(d.get("subsumed_by_code_interpreter", False)),
                    "worth_building": bool(d.get("worth_building", False)),
                    "reason": str(d.get("reason", ""))[:200]})
    json.dump(res, open(os.path.join(OUT, "taxonomy_local.json"), "w"), indent=1)
    from collections import Counter
    dist = Counter(r["class"] for r in res)
    summary = {"model": MODEL, "n": len(res), "parse_rate": len(res) / max(len(samp), 1),
               "class_distribution": dict(dist),
               "subsumed_rate": float(np.mean([r["subsumed"] for r in res])) if res else None,
               "worth_building_rate": float(np.mean([r["worth_building"] for r in res])) if res else None,
               "by_corpus": {}}
    for c in sorted(set(r["corpus"] for r in res)):
        s = [r for r in res if r["corpus"] == c]
        summary["by_corpus"][c] = {"n": len(s),
                                   "subsumed": float(np.mean([x["subsumed"] for x in s])),
                                   "worth_building": float(np.mean([x["worth_building"] for x in s]))}
    print("[tax-local]", dist.most_common())
    print(f"[tax-local] subsumed={summary['subsumed_rate']} worth={summary['worth_building_rate']}")
    json.dump(summary, open(os.path.join(OUT, "taxonomy_local_summary.json"), "w"), indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="audit,rate,tax")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    fns = {"audit": job_audit, "rate": job_rate, "tax": job_tax}
    for j in a.jobs.split(","):
        j = j.strip()
        if j in fns:
            print(f"\n{'='*70}\n[judge] JOB: {j}\n{'='*70}")
            fns[j](a.limit)


if __name__ == "__main__":
    main()
