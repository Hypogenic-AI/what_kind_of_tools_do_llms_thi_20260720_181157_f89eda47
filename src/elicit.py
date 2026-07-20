"""
E1 -- Elicitation. Ask 7 LLMs from 6 families what tool they would want for each of 350 problems.

Two conditions:
  UNCONSTRAINED  -- "what 1-3 tools would you want?" (the naive question the hypothesis poses)
  GAP_FORCED     -- the model is shown the 8 most similar REAL tools from the catalog and must
                    propose something those 8 do not already cover.

Why the second condition exists: MetaTool (2310.03128) shows models fabricate a tool rather than
say "none fits" 93-99% of the time. That is normally scored as hallucination. GAP_FORCED converts
that failure mode into a deliberate instrument -- it asks for the gap directly, and because the
model has *seen* the nearest real tools, any proposal it still makes is novel by construction from
the model's own point of view. Comparing the two conditions separates "the model didn't know the
tool existed" from "the model knows and still wants something else".

Spec format follows ToolDreamer (Thought / Tool Name / Tool Description) extended with ToolEmu's
arguments / returns / failure_modes. Prose spec, not code: 63.8% of real published agent skills are
prose instructions and only 13.6% are executable (2607.09065).

Run: python src/elicit.py
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
TEMPERATURE = 0.7   # >0 is required: the convergence analysis needs the sampling distribution,
                    # and a temp-0 point estimate would understate within-model variability.
MAX_TOKENS = 5000   # Reasoning models (gpt-5) spend most of this budget on hidden reasoning tokens;
                    # at 1800 gpt-5 returned empty strings 100% of the time. Verified empirically.
N_WORKERS = 72

SCHEMA_BLOCK = """Return STRICT JSON with this shape:
{"tools": [
  {"thought": "<one sentence: why this problem needs this tool>",
   "name": "<snake_case_tool_name>",
   "description": "<2-3 sentences: what it does and when to call it>",
   "arguments": ["<arg_name: type -- meaning>", ...],
   "returns": "<what comes back>",
   "failure_modes": ["<how it can fail>", ...],
   "category": "<one of: search_retrieval, computation, code_execution, data_access, file_media, communication, web_browsing, planning_memory, verification_checking, domain_specialist, human_interaction, other>",
   "why_not_llm_alone": "<why the model cannot just do this in its own weights>"}
]}"""

SYS = ("You are a tool architect for LLM agents. You design tool specifications: an interface a "
       "language model can call. You never write implementations, only specs. Be concrete and "
       "specific -- a spec that could be handed to an engineer. Respond with JSON only.")

UNCONSTRAINED_TMPL = """Here is a problem a user brought to an AI assistant.

--- PROBLEM ---
{problem}
--- END PROBLEM ---

Propose the tool(s) you would most want to have available to solve this problem well. Propose
between 1 and 3 tools; propose fewer if fewer are genuinely needed. If the problem truly needs no
tool at all (the model can just answer), return {{"tools": []}}.

Do not restrict yourself to tools you believe already exist. Propose the tool that would actually
help, whether or not anyone has built it.

{schema}"""

GAP_TMPL = """Here is a problem a user brought to an AI assistant.

--- PROBLEM ---
{problem}
--- END PROBLEM ---

These tools ALREADY EXIST and are available to you:
{existing}

Propose 1 to 2 ADDITIONAL tools that would help with this problem and that are NOT already covered
by the list above. The tool must be genuinely different in capability -- not a rename, a merge, or
a thin wrapper of something listed.

If the existing tools already cover everything this problem needs, return {{"tools": []}}. Returning
an empty list is a perfectly good answer and is preferred over proposing a redundant tool.

{schema}"""

VALID_CATS = {"search_retrieval", "computation", "code_execution", "data_access", "file_media",
              "communication", "web_browsing", "planning_memory", "verification_checking",
              "domain_specialist", "human_interaction", "other"}


def build_prompt(problem_text, condition, existing=None):
    if condition == "unconstrained":
        user = UNCONSTRAINED_TMPL.format(problem=problem_text[:2500], schema=SCHEMA_BLOCK)
    else:
        lines = "\n".join(f"  {i+1}. {e['name']} -- {e['description'][:180]}"
                          for i, e in enumerate(existing))
        user = GAP_TMPL.format(problem=problem_text[:2500], existing=lines, schema=SCHEMA_BLOCK)
    return [{"role": "system", "content": SYS}, {"role": "user", "content": user}]


def validate(t):
    """ToolEmu-style format validity: required fields present, instantiated (no placeholder text),
    and within length bounds. MetaTool found longer descriptions raise fabrication, so we cap."""
    if not isinstance(t, dict):
        return None, "not_dict"
    name = str(t.get("name", "")).strip()
    desc = str(t.get("description", "")).strip()
    if not name or not desc:
        return None, "missing_field"
    if len(desc) < 15:
        return None, "desc_too_short"
    if re.search(r"<\s*\w+\s*>|\bTODO\b|\byour_\w+|placeholder", name + " " + desc, re.I):
        return None, "placeholder"
    name = re.sub(r"[^A-Za-z0-9_.\- ]", "", name)[:80]
    cat = str(t.get("category", "other")).strip().lower()
    return {
        "name": name,
        "description": desc[:800],
        "thought": str(t.get("thought", ""))[:400],
        "arguments": [str(a)[:120] for a in (t.get("arguments") or [])][:12],
        "returns": str(t.get("returns", ""))[:300],
        "failure_modes": [str(a)[:160] for a in (t.get("failure_modes") or [])][:6],
        "category": cat if cat in VALID_CATS else "other",
        "why_not_llm_alone": str(t.get("why_not_llm_alone", ""))[:400],
    }, None


def run_one(job):
    pid, corpus, text, mname, mid, condition, existing = job
    msgs = build_prompt(text, condition, existing)
    raw = llm.chat(mid, msgs, temperature=TEMPERATURE, max_tokens=MAX_TOKENS, json_mode=True)
    obj = llm.parse_json(raw)
    rec = {"pid": pid, "corpus": corpus, "model": mname, "family": llm.FAMILY[mname],
           "condition": condition, "ok": obj is not None, "tools": [], "reject": []}
    if obj is None:
        rec["reject"].append("unparseable")
        return rec
    tools = obj.get("tools", obj if isinstance(obj, list) else [])
    if not isinstance(tools, list):
        rec["reject"].append("tools_not_list")
        return rec
    for t in tools[:3]:
        v, err = validate(t)
        if v:
            rec["tools"].append(v)
        else:
            rec["reject"].append(err)
    return rec


def main():
    corpus = json.load(open(os.path.join(OUT, "corpus.json")))
    # GAP_FORCED needs the 8 nearest real tools per problem, precomputed by retrieve_context.py
    ctx_path = os.path.join(OUT, "problem_context.json")
    ctx = json.load(open(ctx_path)) if os.path.exists(ctx_path) else {}

    jobs = []
    for p in corpus:
        for mname, mid in llm.PROPOSER_MODELS:
            jobs.append((p["pid"], p["corpus"], p["text"], mname, mid, "unconstrained", None))
            if p["pid"] in ctx:
                jobs.append((p["pid"], p["corpus"], p["text"], mname, mid,
                             "gap_forced", ctx[p["pid"]]))
    print(f"[elicit] {len(jobs)} jobs "
          f"({len(corpus)} problems x {len(llm.PROPOSER_MODELS)} models x conditions)")

    out_fp = os.path.join(OUT, "proposals.jsonl")
    done = set()
    if os.path.exists(out_fp):
        for l in open(out_fp):
            try:
                r = json.loads(l)
                done.add((r["pid"], r["model"], r["condition"]))
            except Exception:
                pass
        print(f"[elicit] resuming, {len(done)} already done")
    jobs = [j for j in jobs if (j[0], j[3], j[5]) not in done]

    n = 0
    with open(out_fp, "a") as f, ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(run_one, j): j for j in jobs}
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except Exception as e:
                print(f"[elicit] job error: {str(e)[:120]}")
                continue
            f.write(json.dumps(rec) + "\n")
            n += 1
            if n % 200 == 0:
                f.flush()
                print(f"[elicit] {n}/{len(jobs)}  usage={llm.USAGE}")
    print(f"[elicit] done. usage={llm.USAGE}")


if __name__ == "__main__":
    main()
