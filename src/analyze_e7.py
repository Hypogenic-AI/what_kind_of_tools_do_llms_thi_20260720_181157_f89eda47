"""
Analysis + figures for the second-session experiments:
  E7  catalog-composition test        (results/e7_catalog_composition.json)
  E3c existence audit WITH its control arm  (results/audit_local*.json)
  E6  blind utility rating            (results/ratings_local*.json)
  Tax residual taxonomy               (results/taxonomy_local*.json)

Produces figures/fig5_catalog_composition.png, figures/fig6_judged_arms.png and a consolidated
results/analysis_session2.json. Every panel is written to degrade gracefully if a job is missing,
so the figure can be regenerated from whatever completed.

Run: python src/analyze_e7.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

C_A, C_B, C_C = "#c44e52", "#4c72b0", "#55a868"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.axisbelow": True})


def load(fn):
    fp = os.path.join(OUT, fn)
    return json.load(open(fp)) if os.path.exists(fp) else None


def wilson(k, n):
    if n == 0:
        return (0.0, 0.0)
    z, p = 1.959964, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ==================================================================================== figure 5
def fig_catalog(e7):
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))

    # (a) pooled residual per catalog condition
    a = ax[0, 0]
    keys = ["A_base", "B_real", "C_all"]
    labs = [f"A: base\n{e7['meta']['A_base']['n_catalog']:,} tools\n(web APIs only)",
            f"B: +real non-API\n{e7['meta']['B_real']['n_catalog']:,} tools",
            f"C: +synthetic FC\n{e7['meta']['C_all']['n_catalog']:,} tools"]
    vals = [e7["residual"][k]["rate"] for k in keys]
    los = [v - e7["residual"][k]["ci"][0] for v, k in zip(vals, keys)]
    his = [e7["residual"][k]["ci"][1] - v for v, k in zip(vals, keys)]
    bars = a.bar(labs, vals, color=[C_A, C_B, C_C], yerr=[los, his], capsize=5)
    for b, v, k in zip(bars, vals, keys):
        a.text(b.get_x() + b.get_width() / 2, v + his[keys.index(k)] + 0.003,
               f"{v*100:.1f}%\n(n={e7['residual'][k]['n_novel']})", ha="center", fontsize=8)
    a.set_ylabel("unmatched ('novel') residual")
    a.set_title("(a) The residual is mostly an artifact of catalog composition\n"
                "same proposals, same matcher, same $\\tau$ — only the catalog changes",
                fontsize=9)
    a.set_ylim(0, max(vals) * 1.45)

    # (b) residual by corpus
    a = ax[0, 1]
    cor = e7["P3_residual_by_corpus"]
    names = sorted(cor, key=lambda c: -cor[c]["A"])
    x = np.arange(len(names))
    a.bar(x - 0.2, [cor[c]["A"] for c in names], 0.38, label="A: base", color=C_A)
    a.bar(x + 0.2, [cor[c]["B"] for c in names], 0.38, label="B: +real non-API", color=C_B)
    a.set_xticks(x)
    a.set_xticklabels([f"{c}\n(n={cor[c]['n']})" for c in names], fontsize=7.5)
    a.set_ylabel("residual")
    a.legend(fontsize=8)
    a.set_title(f"(b) The corpus effect collapses\nspread max−min: "
                f"{e7['P3_corpus_spread']['A']['max_minus_min']:.3f} → "
                f"{e7['P3_corpus_spread']['B']['max_minus_min']:.3f}", fontsize=9)

    # (c) residual by proposed-tool category
    a = ax[1, 0]
    cat = e7["P2_residual_by_category"]
    names = sorted(cat, key=lambda c: -cat[c]["A"])
    y = np.arange(len(names))
    a.barh(y + 0.2, [cat[c]["A"] for c in names], 0.38, label="A: base", color=C_A)
    a.barh(y - 0.2, [cat[c]["B"] for c in names], 0.38, label="B: +real non-API", color=C_B)
    a.set_yticks(y)
    a.set_yticklabels([f"{c} ({cat[c]['n']})" for c in names], fontsize=7.5)
    a.invert_yaxis()
    a.set_xlabel("residual")
    a.legend(fontsize=8)
    a.set_title("(c) The types that looked novel were the non-web-API types", fontsize=9)

    # (d) what absorbed the flipped proposals
    a = ax[1, 1]
    att = e7["P1_flip_attribution_B"]
    ks = sorted(att, key=lambda k: -att[k])
    a.bar(ks, [att[k] for k in ks], color=C_B)
    for i, k in enumerate(ks):
        a.text(i, att[k] + 0.6, str(att[k]), ha="center", fontsize=8)
    a.set_ylabel("proposals flipped novel → covered")
    a.set_xlabel("extension source that absorbed them")
    a.tick_params(axis="x", rotation=25)
    a.set_title(f"(d) {e7['P1_n_flipped_B']} of 307 'novel' proposals already existed\n"
                f"McNemar p = {e7['P1_mcnemar_A_vs_B']['p']:.1e}", fontsize=9)

    fig.suptitle("E7 — Does the 'novel' residual measure unmet need, or the shape of the catalog?",
                 fontsize=11, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fp = os.path.join(FIG, "fig5_catalog_composition.png")
    fig.savefig(fp, bbox_inches="tight")
    plt.close(fig)
    print(f"[e7-fig] {fp}")


# ==================================================================================== figure 6
def fig_judged(aud, rat, tax, prim):
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))

    # (a) audit arms: the control the primary study never ran
    a = ax[0]
    labs, vals, los, his, cols = [], [], [], [], []
    if prim and prim.get("audit_survival") is not None:
        k = round(prim["audit_survival"] * prim["n_audited_novel"])
        lo, hi = prim["audit_survival_ci"]
        labs.append(f"Cohere\nnovel arm\n(n={prim['n_audited_novel']})")
        vals.append(prim["audit_survival"])
        los.append(prim["audit_survival"] - lo)
        his.append(hi - prim["audit_survival"])
        cols.append("#8172b2")
        labs.append("Cohere\ncovered arm\n(NOT RUN)")
        vals.append(0.0)
        los.append(0.0)
        his.append(0.0)
        cols.append("#cccccc")
    if aud:
        for arm, col in (("novel", C_A), ("covered", C_B)):
            if arm in aud.get("arms", {}):
                d = aud["arms"][arm]
                labs.append(f"Mistral-24B\n{arm} arm\n(n={d['n']})")
                vals.append(d["judged_novel"])
                los.append(d["judged_novel"] - d["ci"][0])
                his.append(d["ci"][1] - d["judged_novel"])
                cols.append(col)
    a.bar(labs, vals, color=cols, yerr=[los, his], capsize=4)
    for i, v in enumerate(vals):
        a.text(i, v + his[i] + 0.02, "n/a" if (v == 0 and "NOT RUN" in labs[i]) else f"{v:.2f}",
               ha="center", fontsize=8)
    a.set_ylabel("judged 'novel' by the adversarial judge")
    a.set_ylim(0, 1.12)
    a.tick_params(axis="x", labelsize=7)
    ttl = "(a) Existence audit, both arms"
    if aud and "arm_discrimination" in aud:
        ttl += f"\nOR={aud['arm_discrimination']['odds_ratio']:.1f}, " \
               f"p={aud['arm_discrimination']['p']:.2g}"
    a.set_title(ttl, fontsize=9)

    # (b) blind utility ratings, novel vs covered
    a = ax[1]
    if rat and rat.get("tests"):
        dims = [d for d in ("grounded", "specific", "implementable", "useful") if d in rat["tests"]]
        x = np.arange(len(dims))
        nv = [rat["tests"][d]["novel_mean"] for d in dims]
        cv = [rat["tests"][d]["covered_mean"] for d in dims]
        a.bar(x - 0.2, nv, 0.38, label=f"novel (n={rat['arms'].get('novel',{}).get('n','?')})",
              color=C_A)
        a.bar(x + 0.2, cv, 0.38, label=f"covered (n={rat['arms'].get('covered',{}).get('n','?')})",
              color=C_B)
        for i, d in enumerate(dims):
            p = rat["tests"][d]["p"]
            a.text(i, max(nv[i], cv[i]) + 0.08,
                   "*" if p < 0.05 else "n.s.", ha="center", fontsize=8)
        a.set_xticks(x)
        a.set_xticklabels(dims, fontsize=8, rotation=15)
        a.set_ylim(1, 5.4)
        a.set_ylabel("blind rating (1–5)")
        a.legend(fontsize=7.5, loc="lower right")
        a.set_title("(b) Is the residual *better*? Blind utility rating\n"
                    "judge never told which arm an item came from", fontsize=9)
    else:
        a.text(0.5, 0.5, "ratings not available", ha="center", va="center")
        a.set_axis_off()

    # (c) taxonomy of the residual
    a = ax[2]
    if tax and tax.get("class_distribution"):
        d = tax["class_distribution"]
        ks = sorted(d, key=lambda k: -d[k])
        tot = sum(d.values())
        a.barh(range(len(ks)), [d[k] / tot for k in ks], color="#937860")
        a.set_yticks(range(len(ks)))
        a.set_yticklabels([k.replace("_", "\n") for k in ks], fontsize=7.5)
        a.invert_yaxis()
        a.set_xlabel("share of unmatched residual")
        sub = tax.get("subsumed_rate")
        wb = tax.get("worth_building_rate")
        a.set_title(f"(c) What the residual actually is (n={tot})\n"
                    f"subsumed by a code interpreter: {sub:.0%} · "
                    f"judged worth building: {wb:.0%}", fontsize=9)
    else:
        a.text(0.5, 0.5, "taxonomy not available", ha="center", va="center")
        a.set_axis_off()

    fig.tight_layout()
    fp = os.path.join(FIG, "fig6_judged_arms.png")
    fig.savefig(fp, bbox_inches="tight")
    plt.close(fig)
    print(f"[e7-fig] {fp}")


def main():
    e7 = load("e7_catalog_composition.json")
    aud = load("audit_local_summary.json")
    rat = load("ratings_local_summary.json")
    tax = load("taxonomy_local_summary.json")
    prim = (load("analysis.json") or {}).get("H3")

    summary = {"E7_catalog_composition": None, "E3_audit_with_control": aud,
               "E6_blind_rating": rat, "residual_taxonomy": tax}

    if e7:
        fig_catalog(e7)
        # audit-adjusted residual under condition B, using whichever judge has a control arm
        s = {"residual": e7["residual"], "n_flipped_A_to_B": e7["P1_n_flipped_B"],
             "flip_attribution": e7["P1_flip_attribution_B"],
             "mcnemar_p_A_vs_B": e7["P1_mcnemar_A_vs_B"]["p"],
             "corpus_spread": e7["P3_corpus_spread"],
             "residual_by_corpus": e7["P3_residual_by_corpus"],
             "residual_by_category": e7["P2_residual_by_category"],
             "view_firing_rates": e7["view_firing_rates"],
             "predictions": {
                 "P1_residual_falls": bool(e7["residual"]["B_real"]["ci"][1]
                                           < e7["residual"]["A_base"]["ci"][0]),
                 "P2_code_categories_fall": bool(
                     e7["P2_residual_by_category"].get("code_execution", {}).get("B", 1)
                     < e7["P2_residual_by_category"].get("code_execution", {}).get("A", 0)),
                 "P3_corpus_spread_shrinks": bool(
                     e7["P3_corpus_spread"]["B"]["max_minus_min"]
                     < e7["P3_corpus_spread"]["A"]["max_minus_min"])}}
        summary["E7_catalog_composition"] = s
        print("[e7] predictions:", s["predictions"])

    fig_judged(aud, rat, tax, prim)

    # Audit-adjusted novelty using the NEW control arm: a judge that calls covered proposals novel
    # at rate f is producing false positives, so the corrected novel rate is
    #   raw_residual * (survival - f) / (1 - f)      (bounded at 0)
    # This is exactly the correction the primary analysis could not compute for lack of a control.
    if aud and {"novel", "covered"} <= set(aud.get("arms", {})) and e7:
        sv = aud["arms"]["novel"]["judged_novel"]
        f = aud["arms"]["covered"]["judged_novel"]
        for cond in ("A_base", "B_real"):
            raw = e7["residual"][cond]["rate"]
            adj = raw * max(0.0, (sv - f)) / max(1e-9, (1 - f))
            summary.setdefault("audit_adjusted_residual", {})[cond] = {
                "raw": raw, "judge_survival": sv, "control_false_novel_rate": f,
                "adjusted": adj}
            print(f"[e7] audit-adjusted residual {cond}: {raw:.4f} -> {adj:.4f} "
                  f"(survival={sv:.3f}, control FP={f:.3f})")

    json.dump(summary, open(os.path.join(OUT, "analysis_session2.json"), "w"), indent=1)
    print("[e7] wrote results/analysis_session2.json")


if __name__ == "__main__":
    main()
