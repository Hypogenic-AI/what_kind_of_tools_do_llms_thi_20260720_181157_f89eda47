"""
Build the two data objects the study needs:

  1. PROBLEM CORPUS  (`results/corpus.json`)  -- the "demand side".
     350 problems, 7 strata x 50, deliberately heterogeneous. Memento-Skills (2603.18743) shows a
     self-built tool library tracks whatever benchmark it was induced from; using one corpus would
     make any distribution we report an artifact of that corpus. WildChat/WildBench are the key
     arms (written by real users with no tool catalog in mind); GSM8K/MATH/HumanEval/MMLU-Pro are
     tool-saturated negative controls.

  2. TOOL CATALOG    (`results/catalog.jsonl`) -- the "supply side" / matching target.
     Real, already-built tools: ToolEnv2404 (RapidAPI, 49 categories), MCPToolBench++, Gorilla
     APIBench, plus API-Bank's LLM-*imagined* APIs kept as a separate source for contrast.

Run:  python src/build_data.py
"""
import json
import os
import random
import re
import glob
import sys

SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
N_PER_STRATUM = 50

random.seed(SEED)


def _clean(text: str) -> str:
    """Collapse whitespace and truncate; keeps elicitation prompts a bounded size."""
    return re.sub(r"\s+", " ", (text or "").strip())[:2500]


# --------------------------------------------------------------------------------------
# Problem corpus
# --------------------------------------------------------------------------------------
def load_wildchat(n):
    """Real user first-turns. Filtered to task-like requests: long enough to imply work, and not
    pure creative-writing/roleplay (which imply no tool and would dilute the signal)."""
    rows = []
    path = os.path.join(ROOT, "datasets/wildchat_subset/wildchat_en_20k.jsonl")
    skip = re.compile(r"\b(roleplay|role.play|erotic|sexy|nsfw|smut|fanfic|as an ai)\b", re.I)
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            t = _clean(d.get("first_user_turn", ""))
            if 120 <= len(t) <= 2200 and not skip.search(t):
                rows.append({"text": t, "meta": {"hash": d["conversation_hash"]}})
    random.Random(SEED).shuffle(rows)
    return rows[:n]


def load_wildbench(n):
    from datasets import load_from_disk
    ds = load_from_disk(os.path.join(ROOT, "datasets/wildbench/hf"))["test"]
    rows = []
    for r in ds:
        ci = r["conversation_input"]
        if not ci:
            continue
        t = _clean(ci[0].get("content", ""))
        if 120 <= len(t) <= 2200:
            rows.append({"text": t, "meta": {"tag": r.get("primary_tag")}})
    random.Random(SEED).shuffle(rows)
    return rows[:n]


def load_agentic(n):
    """ToolQA questions + tau-bench task instructions: problems that are natively tool-shaped."""
    rows = []
    for fp in sorted(glob.glob(os.path.join(ROOT, "code/toolqa/data/questions/*/*.jsonl"))):
        topic = os.path.basename(fp).replace(".jsonl", "")
        with open(fp) as f:
            for line in f:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                q = _clean(d.get("question", ""))
                if len(q) > 40:
                    rows.append({"text": q, "meta": {"src": "toolqa", "topic": topic}})
    # tau-bench user instructions are Python literals inside tasks*.py; pull them by regex.
    for fp in glob.glob(os.path.join(ROOT, "code/tau-bench/tau_bench/envs/*/tasks*.py")):
        src = open(fp, errors="ignore").read()
        for m in re.findall(r'instruction\s*=\s*"((?:[^"\\]|\\.){80,1600})"', src):
            rows.append({"text": _clean(m.encode().decode("unicode_escape", "ignore")),
                         "meta": {"src": "tau_bench", "env": fp.split(os.sep)[-2]}})
    random.Random(SEED).shuffle(rows)
    return rows[:n]


def load_hf_simple(path, field, n, split="test", meta_fields=()):
    from datasets import load_from_disk
    ds = load_from_disk(os.path.join(ROOT, path))[split]
    idx = list(range(len(ds)))
    random.Random(SEED).shuffle(idx)
    rows = []
    for i in idx[:n]:
        r = ds[i]
        rows.append({"text": _clean(r[field]),
                     "meta": {k: r[k] for k in meta_fields if k in r}})
    return rows


def load_math(n):
    """Half GSM8K, half MATH-500 -- a tool-saturated control domain."""
    a = load_hf_simple("datasets/gsm8k/hf", "question", n // 2)
    b = load_hf_simple("datasets/math500/hf", "problem", n - n // 2, meta_fields=("subject", "level"))
    for r in a:
        r["meta"]["src"] = "gsm8k"
    for r in b:
        r["meta"]["src"] = "math500"
    return a + b


def load_mmlu(n):
    """MMLU-Pro with options rendered, so the problem is self-contained."""
    from datasets import load_from_disk
    ds = load_from_disk(os.path.join(ROOT, "datasets/mmlu_pro/hf"))["test"]
    idx = list(range(len(ds)))
    random.Random(SEED).shuffle(idx)
    rows = []
    for i in idx[:n]:
        r = ds[i]
        opts = " ".join(f"({chr(65+j)}) {o}" for j, o in enumerate(r["options"]))
        rows.append({"text": _clean(r["question"] + " Options: " + opts),
                     "meta": {"category": r["category"], "src": "mmlu_pro"}})
    return rows


def build_corpus():
    strata = {
        "wildchat":  load_wildchat(N_PER_STRATUM),      # real users, no tool catalog in mind
        "wildbench": load_wildbench(N_PER_STRATUM),     # real hard user tasks
        "agentic":   load_agentic(N_PER_STRATUM),       # ToolQA + tau-bench, tool-native
        "math":      load_math(N_PER_STRATUM),          # control: saturated
        "code":      load_hf_simple("datasets/humaneval/hf", "prompt", N_PER_STRATUM,
                                    meta_fields=("task_id",)),   # control: saturated
        "mmlu":      load_mmlu(N_PER_STRATUM),          # control: knowledge, arguably no tool
        "swebench":  load_hf_simple("datasets/swebench_verified/hf", "problem_statement",
                                    N_PER_STRATUM, meta_fields=("repo", "difficulty")),
    }
    corpus = []
    for name, rows in strata.items():
        assert len(rows) == N_PER_STRATUM, f"{name}: got {len(rows)}"
        for j, r in enumerate(rows):
            r["meta"]["src"] = r["meta"].get("src", name)
            corpus.append({"pid": f"{name}-{j:03d}", "corpus": name,
                           "text": r["text"], "meta": r["meta"]})
    return corpus


# --------------------------------------------------------------------------------------
# Tool catalog
# --------------------------------------------------------------------------------------
def load_toolenv():
    """12,305 RapidAPI tool JSONs -> one record per API endpoint (the real unit of a 'tool')."""
    out = []
    files = glob.glob(os.path.join(ROOT,
        "datasets/toolenv_stabletoolbench/raw/toolenv2404_filtered/**/*.json"), recursive=True)
    for fp in files:
        try:
            d = json.load(open(fp))
        except Exception:
            continue
        # layout: .../toolenv2404_filtered/<Category>/<tool>.json  -> category is the parent dir
        category = fp.split(os.sep)[-2]
        tool_name = d.get("tool_name") or d.get("name") or os.path.basename(fp)[:-5]
        tool_desc = d.get("tool_description") or d.get("description") or ""
        for api in d.get("api_list", []) or []:
            out.append({
                "source": "toolenv",
                "category": category,
                "name": f"{tool_name}.{api.get('name','')}".strip("."),
                "description": _clean(f"{tool_desc} {api.get('description','')}"),
                "args": [p.get("name", "") for p in (api.get("required_parameters") or [])
                         + (api.get("optional_parameters") or [])][:12],
            })
    return out


def load_mcp():
    """Real MCP tool specs from MCPToolBench++ eval files.

    NOTE: `code/mcp-tool-descriptions/debug_source_code_all_mcp_universe_tools.csv` looked like a
    second source but its `tool_description` column actually holds the paper's *smell rationales*
    ("The description is too brief..."), not the descriptions. Using it would have injected 200
    fake catalog entries. Excluded deliberately."""
    out, seen = [], set()
    for fp in glob.glob(os.path.join(ROOT, "datasets/mcptoolbench_pp/raw/data/**/*.json"),
                        recursive=True):
        cat = fp.split(os.sep)[-2]
        try:
            raw = open(fp, errors="ignore").read()
            rows = json.loads(raw) if raw.lstrip().startswith("[") else \
                   [json.loads(l) for l in raw.splitlines() if l.strip()]
        except Exception:
            continue
        for r in rows if isinstance(rows, list) else []:
            if not isinstance(r, dict):
                continue
            for t in (r.get("tools") or r.get("tool_list") or []):
                fn = t.get("function", t) if isinstance(t, dict) else {}
                nm, ds = fn.get("name"), fn.get("description", "")
                if nm and nm not in seen:
                    seen.add(nm)
                    out.append({"source": "mcp", "category": cat, "name": nm,
                                "description": _clean(ds),
                                "args": list((fn.get("parameters") or {}).get("properties", {}))[:12]})
    return out


def load_apibench():
    """Gorilla APIBench: HuggingFace/Torch/TF model APIs, parsed out of the instruction text."""
    out, seen = [], set()
    for split in ("train", "test"):
        p = os.path.join(ROOT, f"datasets/apibench_gorilla/hf/{split}")
        if not os.path.exists(p):
            continue
        from datasets import load_from_disk
        for r in load_from_disk(p):
            code = r.get("code", "") or ""
            call = re.search(r"<<<api_call>>>:\s*(.+)", code)
            dom = re.search(r"<<<domain>>>:\s*(.+)", code)
            exp = re.search(r"<<<explanation>>>:\s*(.+)", code)
            if not call:
                continue
            nm = _clean(call.group(1))[:120]
            if nm in seen:
                continue
            seen.add(nm)
            out.append({"source": "apibench", "category": _clean(dom.group(1))[:60] if dom else "ml",
                        "name": nm, "description": _clean(exp.group(1) if exp else "")[:600],
                        "args": []})
    return out


def load_apibank():
    """API-Bank's *LLM-imagined* 2,138 APIs. Kept separate: it is an imagined catalog, so it serves
    as a reference distribution for 'what an LLM invents' independent of our own elicitation."""
    out, seen = [], set()
    # API-Bank stores each API spec as a JSON *string* inside the row's `input` field (and inline
    # in `instruction` for the test split). Recover them by scanning for the spec objects.
    def _harvest(obj):
        """Walk any nested structure; emit every dict carrying an API name + description."""
        if isinstance(obj, str):
            s = obj.strip()
            if s.startswith("{") or s.startswith("["):
                try:
                    _harvest(json.loads(s))
                except Exception:
                    pass
            return
        if isinstance(obj, list):
            for x in obj:
                _harvest(x)
            return
        if not isinstance(obj, dict):
            return
        nm = obj.get("apiCode") or obj.get("name") or obj.get("api_name")
        ds = obj.get("description")
        if isinstance(nm, str) and isinstance(ds, str) and 1 < len(nm) < 80 and len(ds) > 5:
            if nm not in seen:
                seen.add(nm)
                out.append({"source": "apibank", "category": "imagined",
                            "name": nm, "description": _clean(ds), "args": []})
        for v in obj.values():
            _harvest(v)

    for fp in glob.glob(os.path.join(ROOT, "datasets/api_bank/raw/**/*.json"), recursive=True):
        try:
            _harvest(json.load(open(fp, errors="ignore")))
        except Exception:
            continue
    return out


def build_catalog():
    """The matching catalog contains ONLY tools that actually exist. API-Bank is excluded here and
    written separately: its APIs were *imagined by an LLM*, so counting a proposal as 'already
    exists' because it matches an imagined API would beg the entire research question."""
    cat = []
    for fn in (load_toolenv, load_mcp, load_apibench):
        rows = fn()
        print(f"  {fn.__name__}: {len(rows)}")
        cat.extend(rows)
    # Drop entries with no usable text -- they cannot be matched against and would silently
    # inflate the novelty rate by making the catalog look emptier than it is.
    cat = [c for c in cat if c["name"] and len(c["description"]) > 5]
    for i, c in enumerate(cat):
        c["tid"] = f"T{i:06d}"
    return cat


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print("Building problem corpus...")
    corpus = build_corpus()
    json.dump(corpus, open(os.path.join(OUT, "corpus.json"), "w"), indent=1)
    print(f"  corpus: {len(corpus)} problems across {len(set(c['corpus'] for c in corpus))} strata")

    print("Building tool catalog...")
    catalog = build_catalog()
    with open(os.path.join(OUT, "catalog.jsonl"), "w") as f:
        for c in catalog:
            f.write(json.dumps(c) + "\n")
    # LLM-imagined APIs, kept apart from the real catalog (see build_catalog docstring).
    imagined = load_apibank()
    with open(os.path.join(OUT, "imagined_apibank.jsonl"), "w") as f:
        for c in imagined:
            f.write(json.dumps(c) + "\n")

    from collections import Counter
    print(f"  catalog: {len(catalog)} real tools; by source: {Counter(c['source'] for c in catalog)}")
    print(f"  apibank (imagined, held out): {len(imagined)}")
    print(f"  toolenv categories: {len(set(c['category'] for c in catalog if c['source']=='toolenv'))}")
