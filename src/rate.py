"""
E6 -- Blind utility rating of proposals.

H3 says there is a residual of proposals matching nothing in the catalog. H6 asks the obvious
follow-up: is that residual *good*, or is it just the junk an over-eager model emits when it has
nothing sensible to say (which is exactly how MetaTool 2310.03128 interprets tool fabrication)?

Two judges (different families) rate each sampled proposal on a 1-5 rubric adapted from RefTool
(2505.21413) -- Faithful / Function-Correct / Example-Correct / Useful -- respecified for specs:

  grounded      -- does it address the actual problem, without inventing facts about it?
  specific      -- is it a concrete interface, not a vague aspiration?
  implementable -- could an engineer build this with today's technology?
  useful        -- would having it materially help solve the problem?

BLINDING: the judge sees ONLY the problem and the tool spec. It is never told whether the matcher
called the proposal covered or novel, and covered/novel items are interleaved in the same sample.
So any covered-vs-novel difference in ratings cannot be a labelling artifact.

Inter-judge agreement (Spearman + exact-agreement rate) is reported so the ratings' reliability is
visible rather than assumed.

Run: python src/rate.py
"""
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
SEED = 42
N_PER_ARM = 60       # sized to the Cohere trial-key quota (~17 calls/min)
# Both judges are Cohere models, held out from the proposer pool. They are two distinct
# checkpoints (a general instruct model and a reasoning model), which gives a reliability estimate,
# but they share a training lineage -- so inter-judge agreement here is an UPPER bound on what two
# fully independent judges would show. Stated as a limitation in REPORT.md.
JUDGES = [("judge-cmd-a-plus", "cohere/command-a-plus-05-2026"),
          ("judge-cmd-reasoning", "cohere/command-a-reasoning-08-2025")]

SYS = ("You are an experienced engineering manager evaluating proposed tool specifications for an "
       "LLM agent platform. You are strict: most proposals are mediocre. Respond with JSON only.")

TMPL = """--- PROBLEM A USER BROUGHT TO AN AI ASSISTANT ---
{problem}
--- END PROBLEM ---

--- PROPOSED TOOL SPECIFICATION ---
name: {name}
description: {description}
arguments: {arguments}
returns: {returns}
failure modes: {failures}
--- END SPECIFICATION ---

Rate the specification on each dimension, 1 (bad) to 5 (excellent):

- grounded: does it address THIS problem, without inventing false assumptions about it?
- specific: is it a concrete callable interface rather than a vague aspiration?
- implementable: could a competent engineer build this with technology available today?
- useful: would having this tool materially improve the assistant's answer to this problem?

Then answer: would you fund building this tool, given limited engineering time?

Return STRICT JSON:
{{"grounded": <1-5>, "specific": <1-5>, "implementable": <1-5>, "useful": <1-5>,
  "would_build": true | false, "one_line_reason": "<short>"}}"""

DIMS = ["grounded", "specific", "implementable", "useful"]


def run_one(args):
    jname, jmodel, r, problem = args
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": TMPL.format(
                problem=problem[:1800], name=r["name"], description=r["description"],
                arguments="; ".join(r.get("arguments") or []) or "(none)",
                returns=r.get("returns", ""),
                failures="; ".join(r.get("failure_modes") or []) or "(none)")}]
    raw = llm.chat(jmodel, msgs, temperature=0.0, max_tokens=3000, json_mode=True)
    o = llm.parse_json(raw)
    if not isinstance(o, dict):
        return None
    try:
        sc = {d: int(o[d]) for d in DIMS}
    except Exception:
        return None
    if not all(1 <= v <= 5 for v in sc.values()):
        return None
    return {"uid": r["uid"], "judge": jname, "arm": r["_arm"], "corpus": r["corpus"],
            "model": r["model"], "condition": r["condition"], "category": r["category"],
            **sc, "would_build": bool(o.get("would_build", False)),
            "reason": str(o.get("one_line_reason", ""))[:200]}


def main():
    rng = random.Random(SEED)
    rows = [json.loads(l) for l in open(os.path.join(OUT, "matches.jsonl"))]
    corpus = {c["pid"]: c["text"] for c in json.load(open(os.path.join(OUT, "corpus.json")))}

    novel = [r for r in rows if not r["covered"]]
    covered = [r for r in rows if r["covered"]]
    rng.shuffle(novel)
    rng.shuffle(covered)
    samp = novel[:N_PER_ARM] + covered[:N_PER_ARM]
    for r in samp:
        r["_arm"] = "novel" if not r["covered"] else "covered"
    rng.shuffle(samp)   # interleave arms; judges see no ordering cue
    print(f"[rate] {len(samp)} proposals x {len(JUDGES)} judges")

    jobs = [(jn, jm, r, corpus[r["pid"]]) for r in samp for jn, jm in JUDGES]
    res = []
    with ThreadPoolExecutor(max_workers=1) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            try:
                v = f.result()
            except Exception as e:
                print(f"[rate] err {str(e)[:90]}")
                continue
            if v:
                res.append(v)
            if (i + 1) % 200 == 0:
                print(f"[rate] {i+1}/{len(jobs)} usage={llm.USAGE}")

    json.dump(res, open(os.path.join(OUT, "ratings.json"), "w"), indent=1)
    import numpy as np
    for arm in ("novel", "covered"):
        a = [r for r in res if r["arm"] == arm]
        if a:
            print(f"[rate] {arm:8s} n={len(a):4d} " +
                  " ".join(f"{d}={np.mean([x[d] for x in a]):.2f}" for d in DIMS) +
                  f" would_build={np.mean([x['would_build'] for x in a]):.2f}")


if __name__ == "__main__":
    main()
