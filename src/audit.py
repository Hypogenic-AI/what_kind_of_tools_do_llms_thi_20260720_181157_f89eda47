"""
E3 -- Adversarial existence audit.  THE FALSIFICATION TEST FOR THIS STUDY.

The whole "LLMs propose tools that don't exist" claim is only as good as the retriever behind it.
If the encoder simply fails to find `weather_forecast` in a 49K catalog that obviously contains it,
we would report a spurious novel residual. So we do not trust the retriever's verdict.

Protocol (adapted from ToolEmu's 2309.15817 critical/minor validity checklist):
  * take a stratified sample of proposals the matcher called NOVEL,
  * show a judge model the proposal AND the 14 nearest real catalog tools that the matcher found,
  * instruct the judge that the DEFAULT ANSWER IS "IT ALREADY EXISTS" and that it should only say
    novel if it can point to a specific capability none of the neighbours provide.

The prompt is deliberately biased toward refutation, so audit-survival is a LOWER bound on novelty.
We also audit a sample of COVERED proposals as a control: if the judge says "already exists" for
covered proposals at a much higher rate than for novel ones, the matcher and judge agree and the
pipeline is sound. If the judge disagrees with the matcher symmetrically, the judge is just noisy.

Judge: Cohere command-a-plus (2026). Cohere is NOT one of the seven proposer models, so the judge
has no stake in the proposals it grades and cannot favour its own output. We still report audit
survival broken down by proposing model, to check for any residual per-model bias.

Run: python src/audit.py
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
JUDGE = "cohere/command-a-plus-05-2026"   # held out: Cohere is not in the proposer pool
N_NOVEL = 180        # sized to the Cohere trial-key rate (~6 calls/min sustained)
N_COVERED = 90       # control arm

SYS = ("You are a skeptical software-catalog librarian. Your job is to prevent redundant tools from "
       "being built. You are rewarded for correctly identifying that a proposed tool is already "
       "covered by something that exists. Respond with JSON only.")

TMPL = """A tool has been PROPOSED. Decide whether an equivalent capability ALREADY EXISTS in the
catalog below.

--- PROPOSED TOOL ---
name: {name}
description: {description}
arguments: {arguments}
returns: {returns}
--- END PROPOSED TOOL ---

--- NEAREST EXISTING CATALOG TOOLS (the 14 closest matches out of 49,047) ---
{neighbors}
--- END CATALOG ---

Your DEFAULT answer must be "exists". Only answer "novel" if you can name a specific, concrete
capability the proposed tool provides that NONE of the catalog tools above provide. A different
name, a nicer interface, a merge of two listed tools, or a thin wrapper all count as "exists".

Also judge, independently of the above, whether the proposed tool is *coherent*: is it a
well-formed, implementable tool specification (as opposed to vague, circular, or impossible)?

Return STRICT JSON:
{{"verdict": "exists" | "novel",
  "matching_tool": "<name of the catalog tool that covers it, or null>",
  "distinct_capability": "<if novel: the specific capability none of them have; else null>",
  "coherent": true | false,
  "confidence": <0.0-1.0>}}"""


def fmt_neighbors(nbrs):
    return "\n".join(f"{i+1}. [{n['source']}/{n['category']}] {n['name']} -- {n['description'][:220]}"
                     for i, n in enumerate(nbrs))


def run_one(r):
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": TMPL.format(
                name=r["name"], description=r["description"],
                arguments="; ".join(r.get("arguments") or []) or "(none given)",
                returns=r.get("returns", ""), neighbors=fmt_neighbors(r["neighbors"]))}]
    # temperature 0: this is an adjudication, we want the judge's modal verdict, not a sample
    raw = llm.chat(JUDGE, msgs, temperature=0.0, max_tokens=3000, json_mode=True)
    o = llm.parse_json(raw)
    if not isinstance(o, dict):
        return {"uid": r["uid"], "ok": False}
    v = str(o.get("verdict", "")).lower()
    return {"uid": r["uid"], "ok": v in ("exists", "novel"),
            "arm": r["_arm"], "corpus": r["corpus"], "model": r["model"],
            "condition": r["condition"], "category": r["category"],
            "verdict": v, "coherent": bool(o.get("coherent", False)),
            "matching_tool": o.get("matching_tool"),
            "distinct_capability": o.get("distinct_capability"),
            "confidence": o.get("confidence")}


def stratified(rows, n, rng):
    """Sample evenly across (corpus, model) cells so no single arm dominates the audit."""
    cells = {}
    for r in rows:
        cells.setdefault((r["corpus"], r["model"], r["condition"]), []).append(r)
    keys = sorted(cells)
    out, i = [], 0
    while len(out) < n and any(cells[k] for k in keys):
        k = keys[i % len(keys)]
        if cells[k]:
            out.append(cells[k].pop(rng.randrange(len(cells[k]))))
        i += 1
    return out[:n]


def main():
    rng = random.Random(SEED)
    rows = [json.loads(l) for l in open(os.path.join(OUT, "matches.jsonl"))]
    novel = [r for r in rows if not r["covered"]]
    covered = [r for r in rows if r["covered"]]
    print(f"[audit] pool: {len(novel)} novel, {len(covered)} covered")

    samp = stratified(novel, N_NOVEL, rng)
    for r in samp:
        r["_arm"] = "novel"
    ctrl = stratified(covered, N_COVERED, rng)
    for r in ctrl:
        r["_arm"] = "covered"
    jobs = samp + ctrl
    print(f"[audit] auditing {len(jobs)} proposals with {JUDGE}")

    # Write incrementally. The judge API is heavily rate-limited, so a run can take a long time or
    # be interrupted; buffering everything until the end would throw away all completed work.
    # Completed calls also sit in the LLM cache, so a restart replays them instantly.
    part_fp = os.path.join(OUT, "audit_partial.jsonl")
    res = []
    with open(part_fp, "w") as pf, ThreadPoolExecutor(max_workers=1) as ex:
        futs = [ex.submit(run_one, r) for r in jobs]
        for i, f in enumerate(as_completed(futs)):
            try:
                v = f.result()
                res.append(v)
                pf.write(json.dumps(v) + "\n")
                pf.flush()
            except Exception as e:
                print(f"[audit] err {str(e)[:100]}")
            if (i + 1) % 25 == 0:
                print(f"[audit] {i+1}/{len(jobs)} usage={llm.USAGE}", flush=True)

    json.dump(res, open(os.path.join(OUT, "audit.json"), "w"), indent=1)
    ok = [r for r in res if r.get("ok")]
    for arm in ("novel", "covered"):
        a = [r for r in ok if r["arm"] == arm]
        if a:
            sv = sum(r["verdict"] == "novel" for r in a) / len(a)
            co = sum(r["coherent"] for r in a) / len(a)
            print(f"[audit] arm={arm:8s} n={len(a):4d}  judged-novel={sv:.3f}  coherent={co:.3f}")


if __name__ == "__main__":
    main()
