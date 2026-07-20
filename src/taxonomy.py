"""
Error analysis / qualitative taxonomy of the UNMATCHED residual.

Inspecting the 307 unmatched proposals by hand shows they are not one population but at least two,
with opposite implications for the research question:

  * `substring_search`, `is_palindromic_list`, `sign_product`, `filter_integers_in_range` --
    one-line Python primitives. They are "unmatched" only because a catalog of RapidAPI web
    services contains no such primitive. Nobody should build these as tools; a code interpreter
    already subsumes them. Counting them as unmet demand would badly overstate the result.

  * `ski_motion_kinematics_analyzer`, `fpga_design_synthesizer`, `python_tkinter_runner`
    (sandboxed execution with a virtual display), `recurrence_dependency_analyzer`,
    `pandemic_policy_evaluator` -- composite, domain-specific capabilities that genuinely do not
    exist as callable tools.

So we classify the residual rather than reporting a single number. A held-out judge assigns each
unmatched proposal to one of five classes; the split between "trivially subsumed" and "genuine
capability" is what actually answers "would LLMs suggest something we hadn't thought of?"

Run: python src/taxonomy.py
"""
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
SEED = 42
JUDGE = "cohere/command-a-plus-05-2026"
N = 120              # sized to the Cohere trial-key rate; see llm._cohere_wait

CLASSES = {
    "trivial_primitive": "a few lines of ordinary code; a general code interpreter already covers it",
    "code_environment": "needs a real execution/sandbox environment (runtime, GUI, profiler, toolchain)",
    "domain_specialist": "encodes real domain expertise or a specialist pipeline that does not exist as a callable service",
    "verification_critique": "checks, validates, critiques or audits some artifact against evidence or rules",
    "data_source": "needs access to a specific dataset, corpus or feed that is not publicly available as an API",
}

SYS = ("You classify proposed tool specifications for an engineering roadmap. You are precise and "
       "conservative. Respond with JSON only.")

TMPL = """A language model proposed this tool. Our 49,047-tool catalog of real, existing APIs
contains nothing equivalent. Classify what KIND of thing it is.

--- PROPOSED TOOL ---
name: {name}
description: {description}
arguments: {arguments}
returns: {returns}
--- END ---

Classes:
{classes}

Also answer: `subsumed_by_code_interpreter` -- could a general-purpose Python sandbox with internet
access already do essentially all of this, with no new tool needed? Be honest; say true when true.

Return STRICT JSON:
{{"class": "<one of: {keys}>",
  "subsumed_by_code_interpreter": true | false,
  "worth_building": true | false,
  "reason": "<one short sentence>"}}"""


def run_one(r):
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": TMPL.format(
                name=r["name"], description=r["description"],
                arguments="; ".join(r.get("arguments") or []) or "(none)",
                returns=r.get("returns", ""),
                classes="\n".join(f"  - {k}: {v}" for k, v in CLASSES.items()),
                keys=", ".join(CLASSES))}]
    raw = llm.chat(JUDGE, msgs, temperature=0.0, max_tokens=2000, json_mode=True)
    o = llm.parse_json(raw)
    if not isinstance(o, dict) or o.get("class") not in CLASSES:
        return None
    return {"uid": r["uid"], "corpus": r["corpus"], "model": r["model"],
            "condition": r["condition"], "proposer_category": r["category"],
            "name": r["name"], "class": o["class"],
            "subsumed": bool(o.get("subsumed_by_code_interpreter", False)),
            "worth_building": bool(o.get("worth_building", False)),
            "reason": str(o.get("reason", ""))[:200]}


def main():
    rng = random.Random(SEED)
    rows = [json.loads(l) for l in open(os.path.join(OUT, "matches.jsonl"))]
    novel = [r for r in rows if not r["covered"]]
    rng.shuffle(novel)
    samp = novel[:N]
    print(f"[tax] classifying {len(samp)} of {len(novel)} unmatched proposals")

    # Incremental write, for the same reason as in audit.py: the judge API is rate-limited enough
    # that a run may be interrupted, and partial classifications are still usable.
    res = []
    with open(os.path.join(OUT, "taxonomy_partial.jsonl"), "w") as pf, \
            ThreadPoolExecutor(max_workers=1) as ex:
        futs = [ex.submit(run_one, r) for r in samp]
        for i, f in enumerate(as_completed(futs)):
            try:
                v = f.result()
            except Exception as e:
                print(f"[tax] err {str(e)[:90]}")
                continue
            if v:
                res.append(v)
                pf.write(json.dumps(v) + "\n")
                pf.flush()
            if (i + 1) % 25 == 0:
                print(f"[tax] {i+1}/{len(samp)} usage={llm.USAGE}", flush=True)

    json.dump(res, open(os.path.join(OUT, "taxonomy.json"), "w"), indent=1)
    print(f"[tax] n={len(res)}")
    print("[tax] class distribution:", Counter(r["class"] for r in res).most_common())
    if res:
        print(f"[tax] subsumed by code interpreter: "
              f"{sum(r['subsumed'] for r in res)/len(res):.3f}")
        print(f"[tax] judged worth building:        "
              f"{sum(r['worth_building'] for r in res)/len(res):.3f}")
        for c in ("code", "wildchat", "wildbench", "math", "agentic"):
            s = [r for r in res if r["corpus"] == c]
            if s:
                print(f"   {c:10s} n={len(s):3d} subsumed={sum(x['subsumed'] for x in s)/len(s):.2f} "
                      f"worth={sum(x['worth_building'] for x in s)/len(s):.2f}")


if __name__ == "__main__":
    main()
