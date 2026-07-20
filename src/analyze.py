"""
PHASE 3 -- Statistical analysis and figures.

Pre-registered tests (planning.md), alpha = 0.05, Holm-Bonferroni across the family of 6:
  H1 spec validity            -- descriptive + Wilson CI
  H2 coverage                 -- Wilson CI; is it in the "most cases obvious" band?
  H3 novel residual           -- Wilson CI, then AUDIT-ADJUSTED (the honest number)
  H4 convergence > null       -- permutation test (in converge.py) + dissociation from coverage
  H5 corpus effect on novelty -- chi-square + per-corpus bootstrap CIs + logistic regression
                                 controlling for proposing model
  H6 novel vs covered utility -- Mann-Whitney U + Cliff's delta, per judge and pooled

Run: python src/analyze.py
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
SEED = 42
DIMS = ["grounded", "specific", "implementable", "useful"]
# Only the five strata that completed before the API budget ran out (see match.COMPLETE_STRATA).
CORPUS_ORDER = ["wildchat", "wildbench", "agentic", "math", "code"]
CORPUS_LABEL = {"wildchat": "WildChat\n(real users)", "wildbench": "WildBench\n(real hard)",
                "agentic": "ToolQA/$\\tau$-bench\n(tool-native)",
                "math": "GSM8K/MATH\n(control)", "code": "HumanEval\n(control)"}


def wilson(k, n, z=1.96):
    """Wilson score interval -- correct for proportions near 0/1, unlike the normal approximation."""
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def cliffs_delta(a, b):
    """Non-parametric effect size for ordinal data; |d|<.147 negligible, <.33 small, <.474 medium."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    # rank-based O(n log n) formulation
    n1, n2 = len(a), len(b)
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2 * u / (n1 * n2) - 1)


def boot_ci(x, fn=np.mean, n=10000, rng=None):
    rng = rng or np.random.default_rng(SEED)
    x = np.asarray(x)
    if len(x) == 0:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    s = fn(x[idx], axis=1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (monotone, step-down)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        out[k] = adj
        prev = adj
    return out


def main():
    rng = np.random.default_rng(SEED)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    os.makedirs(FIG, exist_ok=True)

    R = {}
    # Use match.load_proposals() so H1 is computed on EXACTLY the analysis set (five complete
    # strata, problems with all 7 models in both conditions). Reading proposals.jsonl directly
    # would fold in the responses lost when the API budget was exhausted mid-run -- those records
    # carry ok=False, and counting them would report an API outage as a model parse failure.
    import match as _match
    recs, _ = _match.load_proposals()
    rows = [json.loads(l) for l in open(os.path.join(OUT, "matches.jsonl"))]
    calib = json.load(open(os.path.join(OUT, "calibration.json")))
    conv = json.load(open(os.path.join(OUT, "convergence.json")))
    concepts = json.load(open(os.path.join(OUT, "concepts.json")))
    pvals = {}

    # ============================ H1: elicitation validity ============================
    ok = sum(r["ok"] for r in recs)
    p, lo, hi = wilson(ok, len(recs))
    empties = sum(1 for r in recs if r["ok"] and not r["tools"])
    names = Counter(r["name"].lower() for r in rows)
    R["H1"] = {
        "n_responses": len(recs), "parse_rate": p, "parse_ci": [lo, hi],
        "n_proposals": len(rows),
        "mean_tools_per_response": float(np.mean([len(r["tools"]) for r in recs if r["ok"]])),
        "empty_rate": empties / max(1, ok),
        "distinct_name_ratio": len(names) / max(1, len(rows)),
        "reject_reasons": dict(Counter(x for r in recs for x in r["reject"])),
        "by_model": {m: float(np.mean([r["ok"] for r in recs if r["model"] == m]))
                     for m in sorted(set(r["model"] for r in recs))},
        "empty_rate_by_condition": {
            c: float(np.mean([not r["tools"] for r in recs if r["condition"] == c and r["ok"]]))
            for c in sorted(set(r["condition"] for r in recs))},
    }

    # ABSTENTION. MetaTool (2310.03128) reports models correctly answer "no tool fits" only
    # 0.9-6.6% of the time (humans: 96%). We give an explicit `{"tools": []}` affordance and
    # measure how often each model uses it. This turns out to be the single largest source of
    # between-model variance in the whole study, so it is reported per model rather than pooled.
    R["H1"]["abstention_by_model"] = {}
    for m in sorted(set(r["model"] for r in recs)):
        ok_m = [r for r in recs if r["model"] == m and r["ok"]]
        if ok_m:
            k = sum(1 for r in ok_m if not r["tools"])
            p_, lo_, hi_ = wilson(k, len(ok_m))
            R["H1"]["abstention_by_model"][m] = {
                "n": len(ok_m), "abstain": p_, "ci": [lo_, hi_],
                "tools_per_response": float(np.mean([len(r["tools"]) for r in ok_m]))}
    ab = [v["abstain"] for v in R["H1"]["abstention_by_model"].values()]
    R["H1"]["abstention_range"] = [float(min(ab)), float(max(ab))]
    R["H1"]["abstention_by_corpus_gapforced"] = {
        c: float(np.mean([not r["tools"] for r in recs
                          if r["ok"] and r["condition"] == "gap_forced" and r["corpus"] == c]))
        for c in sorted(set(r["corpus"] for r in recs))}

    # ============================ H2/H3: coverage & residual ============================
    def cov_stats(sub):
        k = sum(r["covered"] for r in sub)
        p, lo, hi = wilson(k, len(sub))
        return {"n": len(sub), "coverage": p, "ci": [lo, hi], "novel": 1 - p}

    R["H2"] = {
        "overall": cov_stats(rows),
        "by_view": {v: float(np.mean([r[v] for r in rows]))
                    for v in ("covered_desc", "covered_name", "covered_bm25")},
        "by_condition": {c: cov_stats([r for r in rows if r["condition"] == c])
                         for c in sorted(set(r["condition"] for r in rows))},
        "by_model": {m: cov_stats([r for r in rows if r["model"] == m])
                     for m in sorted(set(r["model"] for r in rows))},
        "by_category": {c: cov_stats([r for r in rows if r["category"] == c])
                        for c in sorted(set(r["category"] for r in rows))},
        "calibration": {k: calib[k] for k in
                        ("tau", "tpr", "fpr", "youden_j", "pos_mean", "neg_mean", "n_pos", "n_neg")},
    }

    # Threshold sensitivity: the novelty headline must not hinge on one calibrated constant.
    sweep = []
    for t in np.linspace(0.5, 0.95, 19):
        c = np.mean([(r["dense_desc_top"] >= t) or (r["dense_name_top"] >= t) or r["covered_bm25"]
                     for r in rows])
        sweep.append({"tau": float(t), "coverage": float(c)})
    R["H2"]["tau_sweep"] = sweep

    # ---- audit-adjusted novelty (H3) ----
    audit_fp = os.path.join(OUT, "audit.json")
    if os.path.exists(audit_fp):
        aud = [a for a in json.load(open(audit_fp)) if a.get("ok")]
        an = [a for a in aud if a["arm"] == "novel"]
        ac = [a for a in aud if a["arm"] == "covered"]
        surv = wilson(sum(a["verdict"] == "novel" for a in an), len(an))
        # The covered-arm control did not complete before the judge API rate-limited to a standstill
        # (see REPORT.md limitations). Guard rather than emit NaNs that look like real numbers.
        ctrl = wilson(sum(a["verdict"] == "novel" for a in ac), len(ac)) if ac else (None, None, None)
        base = R["H2"]["overall"]["novel"]
        R["H3"] = {
            "n_audited_novel": len(an), "n_audited_covered": len(ac),
            "audit_survival": surv[0], "audit_survival_ci": [surv[1], surv[2]],
            "control_false_novel_rate": ctrl[0],
            "control_ci": [ctrl[1], ctrl[2]] if ac else None,
            "raw_novel_rate": base,
            "audit_adjusted_novel_rate": base * surv[0],
            "audit_adjusted_ci": [base * surv[1], base * surv[2]],
            "coherent_novel": float(np.mean([a["coherent"] for a in an])) if an else None,
            "coherent_covered": float(np.mean([a["coherent"] for a in ac])) if ac else None,
            "survival_by_proposer": {m: float(np.mean([a["verdict"] == "novel" for a in an
                                                       if a["model"] == m]))
                                     for m in sorted(set(a["model"] for a in an))},
            "survival_by_corpus": {c: float(np.mean([a["verdict"] == "novel" for a in an
                                                     if a["corpus"] == c]))
                                   for c in sorted(set(a["corpus"] for a in an))},
        }
        # Does the judge discriminate the matcher's two arms at all? Only computable if the
        # covered-arm control ran.
        if ac:
            tab = [[sum(a["verdict"] == "novel" for a in an),
                    sum(a["verdict"] == "exists" for a in an)],
                   [sum(a["verdict"] == "novel" for a in ac),
                    sum(a["verdict"] == "exists" for a in ac)]]
            chi2a, pv, _, _ = stats.chi2_contingency(np.array(tab) + 0.5)
            R["H3"]["judge_discriminates_chi2"] = float(chi2a)
            pvals["H3_judge_discriminates"] = float(pv)
        else:
            R["H3"]["control_arm_status"] = (
                "NOT COLLECTED - judge API rate-limited to a standstill mid-run; the audit "
                "therefore bounds novelty precision but cannot rule out a judge biased toward "
                "'novel'. Stated as the primary limitation.")

    # ============================ H4: convergence ============================
    # copy the convergence results, dropping the bulky per-problem maps (kept in convergence.json)
    R["H4"] = {k: ({kk: vv for kk, vv in v.items() if kk != "per_problem"}
                   if isinstance(v, dict) else v)
               for k, v in conv.items()}
    for cond in ("unconstrained", "gap_forced"):
        key = f"convergence_{cond}"
        if key in conv:
            pvals[f"H4_{cond}"] = conv[key]["p_value"]

    # Dissociation: if convergence just tracked coverage, elicitation would add nothing over
    # reading the catalog. Correlate per-concept breadth against per-concept coverage.
    cc = [(c["n_families"], c["coverage"]) for c in concepts if c["size"] >= 3]
    if len(cc) > 10:
        a = np.array([x[0] for x in cc], float)
        b = np.array([x[1] for x in cc], float)
        rho, prho = stats.spearmanr(a, b)
        R["H4"]["breadth_vs_coverage_spearman"] = float(rho)
        R["H4"]["breadth_vs_coverage_p"] = float(prho)
        R["H4"]["n_concepts_ge3"] = len(cc)
    R["H4"]["n_build_these"] = len(json.load(open(os.path.join(OUT, "build_these.json"))))

    # ============================ H5: corpus effect on novelty ============================
    percorpus = {}
    for c in sorted(set(r["corpus"] for r in rows)):
        sub = [r for r in rows if r["corpus"] == c]
        k = sum(not r["covered"] for r in sub)
        p_, lo, hi = wilson(k, len(sub))
        percorpus[c] = {"n": len(sub), "novel_rate": p_, "ci": [lo, hi]}
    tab = np.array([[percorpus[c]["n"] * percorpus[c]["novel_rate"],
                     percorpus[c]["n"] * (1 - percorpus[c]["novel_rate"])]
                    for c in percorpus])
    chi2, pv, dof, _ = stats.chi2_contingency(np.round(tab) + 0.5)
    pvals["H5_corpus_effect"] = float(pv)
    cramers_v = float(np.sqrt(chi2 / (tab.sum() * (min(tab.shape) - 1))))
    R["H5"] = {"per_corpus": percorpus, "chi2": float(chi2), "dof": int(dof),
               "cramers_v": cramers_v}

    # Logistic regression: novelty ~ corpus, controlling for proposing model and condition.
    # Needed because models differ in verbosity/ambition; a raw corpus effect could be confounded
    # if some model over-contributes to some corpus.
    try:
        from sklearn.linear_model import LogisticRegression
        corp = sorted(set(r["corpus"] for r in rows))
        mods = sorted(set(r["model"] for r in rows))
        conds = sorted(set(r["condition"] for r in rows))
        X, y = [], []
        for r in rows:
            X.append([1.0 * (r["corpus"] == c) for c in corp[1:]] +
                     [1.0 * (r["model"] == m) for m in mods[1:]] +
                     [1.0 * (r["condition"] == c) for c in conds[1:]])
            y.append(int(not r["covered"]))
        lr = LogisticRegression(max_iter=2000, C=1e6).fit(np.array(X), np.array(y))
        co = lr.coef_[0]
        R["H5"]["logit_corpus_coefs"] = {c: float(co[i]) for i, c in enumerate(corp[1:])}
        R["H5"]["logit_reference_corpus"] = corp[0]
        R["H5"]["logit_model_coefs"] = {m: float(co[len(corp) - 1 + i])
                                        for i, m in enumerate(mods[1:])}
    except Exception as e:
        R["H5"]["logit_error"] = str(e)[:200]

    # ============================ H6: blind utility ratings ============================
    rate_fp = os.path.join(OUT, "ratings.json")
    if os.path.exists(rate_fp):
        rt = json.load(open(rate_fp))
        R["H6"] = {"n_ratings": len(rt), "by_arm": {}, "tests": {}}
        for arm in ("novel", "covered"):
            a = [r for r in rt if r["arm"] == arm]
            R["H6"]["by_arm"][arm] = {"n": len(a), **{
                d: {"mean": float(np.mean([x[d] for x in a])),
                    "ci": boot_ci([x[d] for x in a], rng=rng)} for d in DIMS},
                "would_build": float(np.mean([x["would_build"] for x in a]))}
        for d in DIMS + ["would_build"]:
            a = [x[d] for x in rt if x["arm"] == "novel"]
            b = [x[d] for x in rt if x["arm"] == "covered"]
            if a and b:
                u = stats.mannwhitneyu(a, b, alternative="two-sided")
                R["H6"]["tests"][d] = {"U": float(u.statistic), "p": float(u.pvalue),
                                       "cliffs_delta": cliffs_delta(a, b),
                                       "novel_mean": float(np.mean(a)),
                                       "covered_mean": float(np.mean(b))}
        pvals["H6_useful"] = R["H6"]["tests"]["useful"]["p"]

        # inter-judge reliability
        byuid = defaultdict(dict)
        for x in rt:
            byuid[x["uid"]][x["judge"]] = x
        js = sorted(set(x["judge"] for x in rt))
        if len(js) == 2:
            pairs = [(v[js[0]], v[js[1]]) for v in byuid.values() if len(v) == 2]
            R["H6"]["n_double_rated"] = len(pairs)
            R["H6"]["inter_judge"] = {}
            for d in DIMS:
                a = [p[0][d] for p in pairs]
                b = [p[1][d] for p in pairs]
                if len(set(a)) > 1 and len(set(b)) > 1:
                    rho, _ = stats.spearmanr(a, b)
                    R["H6"]["inter_judge"][d] = {
                        "spearman": float(rho),
                        "exact_agree": float(np.mean(np.array(a) == np.array(b))),
                        "within_1": float(np.mean(np.abs(np.array(a) - np.array(b)) <= 1))}
            R["H6"]["per_judge_effect"] = {}
            for j in js:
                a = [x["useful"] for x in rt if x["arm"] == "novel" and x["judge"] == j]
                b = [x["useful"] for x in rt if x["arm"] == "covered" and x["judge"] == j]
                if a and b:
                    R["H6"]["per_judge_effect"][j] = {
                        "novel_mean": float(np.mean(a)), "covered_mean": float(np.mean(b)),
                        "p": float(stats.mannwhitneyu(a, b).pvalue),
                        "cliffs_delta": cliffs_delta(a, b)}

    # ============================ taxonomy of the unmatched residual ============================
    tax_fp = os.path.join(OUT, "taxonomy.json")
    if os.path.exists(tax_fp):
        tx = json.load(open(tax_fp))
        if tx:
            sub = wilson(sum(t["subsumed"] for t in tx), len(tx))
            wb = wilson(sum(t["worth_building"] for t in tx), len(tx))
            base = R["H2"]["overall"]["novel"]
            R["taxonomy"] = {
                "n": len(tx),
                "classes": dict(Counter(t["class"] for t in tx).most_common()),
                "subsumed_by_code_interpreter": sub[0], "subsumed_ci": [sub[1], sub[2]],
                "worth_building": wb[0], "worth_building_ci": [wb[1], wb[2]],
                # The number that actually answers the research question: of ALL proposals, what
                # fraction is both absent from the catalog AND judged worth building?
                "net_actionable_rate": base * wb[0],
                "net_actionable_ci": [base * wb[1], base * wb[2]],
                "by_corpus": {c: {
                    "n": sum(1 for t in tx if t["corpus"] == c),
                    "subsumed": float(np.mean([t["subsumed"] for t in tx if t["corpus"] == c])),
                    "worth_building": float(np.mean([t["worth_building"] for t in tx
                                                     if t["corpus"] == c]))}
                    for c in sorted(set(t["corpus"] for t in tx))},
                "by_class_worth": {k: float(np.mean([t["worth_building"] for t in tx
                                                     if t["class"] == k]))
                                   for k in sorted(set(t["class"] for t in tx))},
            }

    # ============================ multiple-comparison correction ============================
    R["pvalues_raw"] = pvals
    R["pvalues_holm"] = holm(pvals) if pvals else {}

    # ============================ demand vs supply ============================
    cat = [json.loads(l) for l in open(os.path.join(OUT, "catalog.jsonl"))]
    # Both sides must live in the SAME category universe. Supply is only defined over ToolEnv's 49
    # RapidAPI categories, so demand is counted only from proposals whose nearest real tool is also
    # a ToolEnv tool. Counting MCP/APIBench neighbours (categories with supply=0 by construction)
    # produced spurious log-ratios of +2 to +3.6 for categories like `file_system` and `pay`.
    supply = Counter(c["category"] for c in cat if c["source"] == "toolenv")
    demand = Counter()
    for r in rows:
        nb = next((n for n in r["neighbors"] if n["source"] == "toolenv"), None)
        if nb:
            demand[nb["category"]] += 1
    tot_s, tot_d = sum(supply.values()), sum(demand.values())
    ds = []
    for k in set(supply) | set(demand):
        s = supply.get(k, 0) / tot_s
        d = demand.get(k, 0) / tot_d if tot_d else 0
        ds.append({"category": k, "supply_share": s, "demand_share": d,
                   "log_ratio": float(np.log((d + 1e-4) / (s + 1e-4))),
                   "supply_n": supply.get(k, 0), "demand_n": demand.get(k, 0)})
    ds.sort(key=lambda x: -x["log_ratio"])
    R["demand_vs_supply"] = ds

    R["proposal_category_dist"] = dict(Counter(r["category"] for r in rows).most_common())
    json.dump(R, open(os.path.join(OUT, "analysis.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items()
                      if k in ("H1", "pvalues_holm")}, indent=1)[:1500])

    # ==================================================================================
    #                                    FIGURES
    # ==================================================================================
    corp_present = [c for c in CORPUS_ORDER if c in percorpus]

    # --- Fig 1: coverage / novelty by corpus + threshold calibration + sensitivity ---
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    x = np.arange(len(corp_present))
    nv = [percorpus[c]["novel_rate"] for c in corp_present]
    er = [[percorpus[c]["novel_rate"] - percorpus[c]["ci"][0] for c in corp_present],
          [percorpus[c]["ci"][1] - percorpus[c]["novel_rate"] for c in corp_present]]
    cols = ["#2C6E9B" if c in ("wildchat", "wildbench", "agentic", "swebench") else "#B85C38"
            for c in corp_present]
    ax[0].bar(x, nv, yerr=er, color=cols, capsize=3)
    ax[0].axhline(R["H2"]["overall"]["novel"], ls="--", c="k", lw=1,
                  label=f"pooled {R['H2']['overall']['novel']:.2f}")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([CORPUS_LABEL[c] for c in corp_present], rotation=40, ha="right", fontsize=7)
    ax[0].set_ylabel("novel-residual rate")
    ax[0].set_title(f"(a) Unmatched proposals by corpus\n$\\chi^2$={chi2:.0f}, V={cramers_v:.2f}")
    ax[0].legend(fontsize=7)

    g = np.array(calib["grid"])
    ax[1].plot(g, calib["tpr_curve"], label="TPR (same product)", c="#2C6E9B")
    ax[1].plot(g, calib["fpr_curve"], label="FPR (diff. category)", c="#B85C38")
    ax[1].axvline(calib["tau"], ls="--", c="k", lw=1, label=f"$\\tau$={calib['tau']:.2f}")
    ax[1].set_xlabel("cosine threshold")
    ax[1].set_title(f"(b) Threshold calibration\nYouden J={calib['youden_j']:.2f}")
    ax[1].legend(fontsize=7)

    ax[2].plot([s["tau"] for s in sweep], [1 - s["coverage"] for s in sweep], "o-", c="#2C6E9B", ms=3)
    ax[2].axvline(calib["tau"], ls="--", c="k", lw=1)
    if "H3" in R:
        ax[2].axhline(R["H3"]["audit_adjusted_novel_rate"], ls=":", c="#B85C38",
                      label=f"audit-adjusted {R['H3']['audit_adjusted_novel_rate']:.2f}")
        ax[2].legend(fontsize=7)
    ax[2].set_xlabel("cosine threshold")
    ax[2].set_ylabel("novel-residual rate")
    ax[2].set_title("(c) Sensitivity to $\\tau$")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_coverage.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Fig 2: convergence vs null, and the demand map ---
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    conds = [c for c in ("unconstrained", "gap_forced") if f"convergence_{c}" in conv]
    xs = np.arange(len(conds))
    obs = [conv[f"convergence_{c}"]["mean"] for c in conds]
    nul = [conv[f"convergence_{c}"]["null_mean"] for c in conds]
    nsd = [conv[f"convergence_{c}"]["null_sd"] for c in conds]
    ax[0].bar(xs - .2, obs, .4, label="observed", color="#2C6E9B")
    ax[0].bar(xs + .2, nul, .4, yerr=nsd, label="permutation null", color="#BBBBBB", capsize=3)
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels(conds, fontsize=8)
    ax[0].set_ylabel("cross-family convergence")
    ax[0].set_title("(a) Convergence vs. null")
    ax[0].legend(fontsize=7)
    for i, c in enumerate(conds):
        ax[0].text(i - .2, obs[i] + .01, f"z={conv[f'convergence_{c}']['effect_size_z']:.0f}",
                   ha="center", fontsize=7)

    big = [c for c in concepts if c["size"] >= 3]
    jit = rng.normal(0, .12, len(big))
    sc = ax[1].scatter([c["n_families"] + j for c, j in zip(big, jit)],
                       [c["coverage"] for c in big],
                       s=[6 + 2.5 * c["n_problems"] for c in big],
                       c=[c["n_problems"] for c in big], cmap="viridis", alpha=.65,
                       edgecolors="none", norm=matplotlib.colors.LogNorm())
    ax[1].axhline(0.34, ls="--", c="#B85C38", lw=1)
    ax[1].axvline(3.5, ls="--", c="#B85C38", lw=1)
    ax[1].set_xlabel("# independent model families requesting")
    ax[1].set_ylabel("fraction already in catalog")
    ax[1].set_title("(b) Demand map\n(lower-right = broadly wanted, unbuilt)")
    plt.colorbar(sc, ax=ax[1], label="# problems")

    top = ds[:10][::-1]
    ax[2].barh(range(len(top)), [t["log_ratio"] for t in top], color="#2C6E9B")
    ax[2].set_yticks(range(len(top)))
    ax[2].set_yticklabels([t["category"].replace("_", " ")[:26] for t in top], fontsize=7)
    ax[2].set_xlabel("log(demand share / supply share)")
    ax[2].set_title("(c) Most under-supplied categories")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_convergence_demand.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Fig 3: what kinds of tools, and are the novel ones any good ---
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    catd = Counter(r["category"] for r in rows)
    novd = Counter(r["category"] for r in rows if not r["covered"])
    ks = [k for k, _ in catd.most_common()]
    y = np.arange(len(ks))
    ax[0].barh(y, [catd[k] for k in ks], color="#CCCCCC", label="all proposals")
    ax[0].barh(y, [novd[k] for k in ks], color="#B85C38", label="unmatched")
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([k.replace("_", " ") for k in ks], fontsize=7)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("# proposals")
    ax[0].set_title("(a) What kind of tool is asked for")
    ax[0].legend(fontsize=7)

    if "H6" in R:
        w = .35
        xs = np.arange(len(DIMS))
        for i, arm in enumerate(("covered", "novel")):
            m = [R["H6"]["by_arm"][arm][d]["mean"] for d in DIMS]
            lo = [m[j] - R["H6"]["by_arm"][arm][d]["ci"][0] for j, d in enumerate(DIMS)]
            hi = [R["H6"]["by_arm"][arm][d]["ci"][1] - m[j] for j, d in enumerate(DIMS)]
            ax[1].bar(xs + (i - .5) * w, m, w, yerr=[lo, hi], capsize=3,
                      label=arm, color=["#BBBBBB", "#B85C38"][i])
        ax[1].set_xticks(xs)
        ax[1].set_xticklabels(DIMS, rotation=20, fontsize=7)
        ax[1].set_ylim(1, 5)
        ax[1].set_ylabel("blind judge rating (1-5)")
        ax[1].set_title("(b) Are unmatched proposals worse?")
        ax[1].legend(fontsize=7)
    else:
        # H6 (blind utility rating) could not be run -- see REPORT.md limitations. Show instead the
        # per-category novelty rate, which is the sharpest structural result we do have: catalog
        # coverage is near-total for data/web tools and weakest for execution and verification.
        cats = [k for k in catd if catd[k] >= 30]
        cats.sort(key=lambda k: novd[k] / catd[k])
        vals = [novd[k] / catd[k] for k in cats]
        errs = [[vals[i] - wilson(novd[k], catd[k])[1] for i, k in enumerate(cats)],
                [wilson(novd[k], catd[k])[2] - vals[i] for i, k in enumerate(cats)]]
        ax[1].barh(np.arange(len(cats)), vals, xerr=errs, capsize=2, color="#B85C38")
        ax[1].set_yticks(np.arange(len(cats)))
        ax[1].set_yticklabels([k.replace("_", " ") for k in cats], fontsize=7)
        ax[1].set_xlabel("fraction unmatched")
        ax[1].set_title("(b) Which kinds of tool are missing\nfrom a 49K real-tool catalog")

    if "H3" in R:
        s = R["H3"]["audit_survival"]
        labels = ["judge agrees\n'novel'", "judge overrides\n'already exists'"]
        vals = [s, 1 - s]
        cols = ["#B85C38", "#DDBBAA"]
        c = R["H3"]["control_false_novel_rate"]
        if c is not None:
            labels += ["control: covered\n(judge: exists)", "control: covered\n(judge: novel)"]
            vals += [1 - c, c]
            cols += ["#2C6E9B", "#AACCDD"]
        ax[2].bar(range(len(vals)), vals, color=cols)
        ax[2].set_xticks(range(len(vals)))
        ax[2].set_xticklabels(labels, fontsize=6.5)
        ax[2].set_ylabel("fraction of arm")
        ax[2].set_ylim(0, 1.05)
        ax[2].set_title(f"(c) Adversarial existence audit\n(n={R['H3']['n_audited_novel']} "
                        f"unmatched proposals)")
        for i, v in enumerate(vals):
            ax[2].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_categories_quality.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Fig 4: the funnel, abstention, and what the residual actually contains ---
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))

    # (a) funnel from all proposals down to actionable
    n_all = R["H2"]["overall"]["n"]
    stages = [("all\nproposals", n_all),
              ("not in\ncatalog", n_all * R["H2"]["overall"]["novel"])]
    if "H3" in R:
        stages.append(("survives\naudit", n_all * R["H3"]["audit_adjusted_novel_rate"]))
    if "taxonomy" in R:
        stages.append(("judged worth\nbuilding", n_all * R["taxonomy"]["net_actionable_rate"]))
    ax[0].bar(range(len(stages)), [s[1] for s in stages],
              color=["#CCCCCC", "#8FB8D0", "#5590B5", "#B85C38"][:len(stages)])
    for i, (_, v) in enumerate(stages):
        ax[0].text(i, v + n_all * 0.015, f"{v:.0f}\n({v/n_all:.1%})", ha="center", fontsize=7)
    ax[0].set_xticks(range(len(stages)))
    ax[0].set_xticklabels([s[0] for s in stages], fontsize=7)
    ax[0].set_ylabel("# proposals")
    ax[0].set_ylim(0, n_all * 1.18)
    ax[0].set_title("(a) From proposal to actionable gap")

    # (b) abstention by model -- the largest between-model difference in the study
    ab = R["H1"].get("abstention_by_model", {})
    ms = sorted(ab, key=lambda m: ab[m]["abstain"])
    yy = np.arange(len(ms))
    ax[1].barh(yy, [ab[m]["abstain"] for m in ms],
               xerr=[[ab[m]["abstain"] - ab[m]["ci"][0] for m in ms],
                     [ab[m]["ci"][1] - ab[m]["abstain"] for m in ms]],
               color="#2C6E9B", capsize=2)
    ax[1].set_yticks(yy)
    ax[1].set_yticklabels(ms, fontsize=7)
    ax[1].set_xlabel('P(answer "no tool needed")')
    ax[1].set_title("(b) Willingness to abstain\nvaries ~70pp across models")

    # (c) what kind of thing is in the unmatched residual
    if "taxonomy" in R:
        cl = R["taxonomy"]["classes"]
        ks = sorted(cl, key=lambda k: -cl[k])
        yy = np.arange(len(ks))
        wb_by = R["taxonomy"]["by_class_worth"]
        ax[2].barh(yy, [cl[k] for k in ks], color="#CCCCCC", label="all unmatched")
        ax[2].barh(yy, [cl[k] * wb_by.get(k, 0) for k in ks], color="#B85C38",
                   label="judged worth building")
        ax[2].set_yticks(yy)
        ax[2].set_yticklabels([k.replace("_", " ") for k in ks], fontsize=7)
        ax[2].invert_yaxis()
        ax[2].set_xlabel("# unmatched proposals")
        ax[2].set_title("(c) What the residual contains")
        ax[2].legend(fontsize=7)
    else:
        # Taxonomy stage could not be run. Show the ranked buy-list instead: the concepts several
        # independent families asked for that the catalog covers least.
        bt = json.load(open(os.path.join(OUT, "build_these.json")))[:12][::-1]
        yy = np.arange(len(bt))
        ax[2].barh(yy, [c["priority"] for c in bt], color="#B85C38")
        ax[2].set_yticks(yy)
        ax[2].set_yticklabels([f"{c['label'][:26]} ({c['n_families']}f)" for c in bt], fontsize=6.5)
        ax[2].set_xlabel("priority = families x log(1+problems) x (1-coverage)")
        ax[2].set_title("(c) Ranked 'worth building' concepts")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_funnel_taxonomy.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"[analyze] wrote figures to {FIG}/ and results/analysis.json")


if __name__ == "__main__":
    main()
