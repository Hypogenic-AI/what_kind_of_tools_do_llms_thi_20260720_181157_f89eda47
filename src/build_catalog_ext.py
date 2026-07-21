"""
E7 (part 1) -- Build the EXTENDED tool catalog: real tools that are NOT web APIs.

Why this exists
---------------
The primary study's headline negative result is that the novel residual tracks the *shape of the
reference catalog* rather than unmet need. Evidence: the 49,047-tool catalog is 96.6% RapidAPI
endpoints (47,364 toolenv + 1,589 Gorilla APIBench model cards + 94 MCP tools), i.e. a catalog of
web APIs -- and the proposal types that scored most "novel" were exactly the ones that are not web
APIs (`code_execution` 25.4% unmatched, `verification_checking` 15.6%) while `web_browsing` scored
0.0%.

That is an *explanation*, not a demonstration. This module makes it falsifiable. It assembles a
second catalog of tools that unambiguously already exist but are not web APIs, and REPORT §7
follow-up #2 states the sharp prediction in advance:

    P1  pooled novel residual falls well below 7.8%
    P2  the residual concentrates far less in `code_execution` / `verification_checking`
    P3  the corpus effect (HumanEval highest novelty at 19.0%) largely disappears

If instead the residual barely moves, the catalog-composition explanation is wrong and the residual
is a real capability gap.

Sources (all REAL, all locally verifiable, none invented by an LLM)
------------------------------------------------------------------
  stdlib   -- public callables of the Python standard library. An LLM with a code interpreter has
              every one of these available; a proposal for `parse_iso8601_timestamp` is not a new
              capability, it is `datetime.fromisoformat`.
  pydata   -- public API of the scientific stack actually installed in this venv (numpy, pandas,
              scipy, sklearn, sympy, networkx, PIL, matplotlib, requests). Same argument.
  cli      -- executables on PATH with their man-page one-line description (`man -f`). The shell is
              the oldest tool-use interface there is.
  bfcl     -- Berkeley Function Calling Leaderboard function schemas: hand-written, executable,
              non-web-API function tools.
  agentic  -- tau-bench / ToolQA / MetaTool / HuggingGPT tool definitions shipped in code/.
  fcdata   -- tool schemas embedded in function-calling corpora (ToolACE, Hermes). SYNTHETIC in
              origin, so kept as a separately-labelled arm and reported both in and out of the
              pooled number (see build_data.py's treatment of API-Bank for the same reasoning).

Deliberate exclusions: anything an LLM imagined (API-Bank), and the smell-rationale CSV that
build_data.py already rejected.

Run: python src/build_catalog_ext.py
"""
import glob
import inspect
import json
import os
import pkgutil
import re
import subprocess
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------------------------
# Introspection sources
# ----------------------------------------------------------------------------------------------

# Curated rather than "every module in sys.stdlib_module_names": importing the whole stdlib pulls in
# tkinter/curses/asyncio side effects and internal/deprecated modules, which would pad the catalog
# with entries no one would call a tool. These are the modules a code interpreter actually reaches
# for on data/text/math/file/network problems.
STDLIB_MODULES = [
    "os", "os.path", "sys", "re", "json", "csv", "math", "cmath", "statistics", "random",
    "datetime", "time", "calendar", "collections", "itertools", "functools", "operator",
    "hashlib", "hmac", "secrets", "base64", "binascii", "struct", "codecs", "unicodedata",
    "textwrap", "string", "difflib", "shlex", "glob", "fnmatch", "pathlib", "shutil", "tempfile",
    "zipfile", "tarfile", "gzip", "bz2", "lzma", "sqlite3", "pickle", "copy", "pprint",
    "urllib.parse", "urllib.request", "http.client", "socket", "ssl", "ipaddress", "email.utils",
    "html", "html.parser", "xml.etree.ElementTree", "uuid", "subprocess", "threading",
    "multiprocessing", "concurrent.futures", "queue", "logging", "argparse", "configparser",
    "decimal", "fractions", "numbers", "array", "bisect", "heapq", "enum", "dataclasses",
    "typing", "abc", "contextlib", "traceback", "warnings", "inspect", "ast", "dis", "tokenize",
    "unittest", "doctest", "timeit", "cProfile", "pstats", "tracemalloc", "gc", "platform",
    "getpass", "locale", "gettext", "mimetypes", "filecmp", "stat", "zlib", "io", "wave",
    "colorsys", "graphlib", "statistics",
]
# `turtle` was in an earlier version and contributed 121 entries (`turtle.forward`, `turtle.circle`,
# ...). Turtle graphics is not a capability any of these problems calls for, and 121 short
# motion-verb names are exactly the kind of filler that inflates name-view matches. Removed.

PYDATA_MODULES = [
    "numpy", "numpy.linalg", "numpy.fft", "numpy.random", "numpy.polynomial",
    "pandas", "pandas.api.types",
    "scipy.stats", "scipy.optimize", "scipy.integrate", "scipy.interpolate", "scipy.linalg",
    "scipy.signal", "scipy.spatial", "scipy.spatial.distance", "scipy.sparse", "scipy.cluster",
    "scipy.ndimage", "scipy.special", "scipy.io",
    "sklearn.metrics", "sklearn.linear_model", "sklearn.ensemble", "sklearn.cluster",
    "sklearn.decomposition", "sklearn.preprocessing", "sklearn.model_selection",
    "sklearn.feature_extraction.text", "sklearn.manifold", "sklearn.svm", "sklearn.tree",
    "sklearn.neighbors", "sklearn.naive_bayes", "sklearn.impute", "sklearn.pipeline",
    "sympy", "sympy.solvers", "sympy.stats", "sympy.geometry", "sympy.ntheory",
    "networkx", "networkx.algorithms.shortest_paths", "networkx.algorithms.centrality",
    "networkx.algorithms.community",
    "matplotlib.pyplot", "PIL.Image", "PIL.ImageFilter", "PIL.ImageOps",
    "requests", "hashlib",
]

# Docstrings whose first line is boilerplate carry no capability signal; indexing them would create
# thousands of near-identical catalog entries that any proposal could spuriously match.
_BAD_DOC = re.compile(
    r"^(initialize self|method generated by|return repr|see help|create a new|"
    r"help\(type|abstract|deprecated|alias for|internal)", re.I)


def _first_doc_line(obj):
    """First meaningful sentence of a docstring, normalised to one line."""
    try:
        d = inspect.getdoc(obj)
    except Exception:
        return None
    if not d:
        return None
    d = d.strip()
    # numpy/scipy docstrings start with the signature line; skip it
    lines = [l.strip() for l in d.split("\n") if l.strip()]
    if not lines:
        return None
    first = lines[0]
    if re.match(r"^[A-Za-z_][A-Za-z_0-9\.]*\(", first) and len(lines) > 1:
        first = lines[1]
    # extend to a couple of sentences so the description view has something to embed
    body = " ".join(lines[:4])
    body = re.sub(r"\s+", " ", body)
    if _BAD_DOC.match(first) or len(first) < 12:
        return None
    return body[:400]


def _harvest_module(modname, source, category):
    """Public top-level callables of one module -> catalog records.

    Importing for introspection has side effects: this sweep drops empty `_autidx_.bib`,
    `fonts.dir` and `fonts.scale` files in the working directory (sympy's LaTeX printer and
    matplotlib's font manager). They are inert and safe to delete.
    """
    try:
        mod = __import__(modname, fromlist=["*"])
    except Exception:
        return []
    out = []
    names = getattr(mod, "__all__", None) or [n for n in dir(mod) if not n.startswith("_")]
    for n in sorted(set(names)):
        if n.startswith("_"):
            continue
        try:
            obj = getattr(mod, n)
        except Exception:
            continue
        if not (inspect.isfunction(obj) or inspect.isbuiltin(obj) or inspect.isclass(obj)
                or inspect.ismethoddescriptor(obj) or callable(obj)):
            continue
        if inspect.ismodule(obj):
            continue
        doc = _first_doc_line(obj)
        if not doc:
            continue
        try:
            sig = str(inspect.signature(obj))[:200]
        except Exception:
            sig = ""
        out.append({
            "source": source, "category": category,
            "name": f"{modname}.{n}",
            "description": (doc + (f" Signature: {n}{sig}" if sig else ""))[:600],
        })
    return out


def load_stdlib():
    out = []
    for m in sorted(set(STDLIB_MODULES)):
        out += _harvest_module(m, "stdlib", "python_stdlib/" + m.split(".")[0])
    return out


def load_pydata():
    out = []
    for m in sorted(set(PYDATA_MODULES)):
        out += _harvest_module(m, "pydata", "python_library/" + m.split(".")[0])
    return out


def load_cli():
    """Executables on PATH with their man-page whatis line.

    `man -f NAME` gives the one-line NAME(section) -- description summary. Binaries with no man page
    are skipped rather than given a fabricated description: an entry with no description would be
    embedded as a bare name and could match almost anything in the name view.

    NOTE: this container is a minimised Ubuntu image with man-db and all man pages removed
    (`find /usr/share/man -type f` -> 0 files), so this path yields 0 here. `_load_cli_help()` is
    the fallback actually used: `<cmd> --help` still works for ~93% of /usr/bin.
    """
    seen, out = set(), []
    dirs = [d for d in os.environ.get("PATH", "").split(":") if d and os.path.isdir(d)]
    names = set()
    for d in dirs:
        try:
            for f in os.listdir(d):
                p = os.path.join(d, f)
                if os.access(p, os.X_OK) and not os.path.isdir(p):
                    names.add(f)
        except Exception:
            continue
    names = sorted(names)
    # one batched `man -f` call: per-binary subprocess over ~700 names is needlessly slow
    try:
        r = subprocess.run(["man", "-f"] + names, capture_output=True, text=True, timeout=300)
        lines = r.stdout.splitlines()
    except Exception:
        lines = []
    for l in lines:
        m = re.match(r"^([A-Za-z0-9_.+\-]+)\s*\(([^)]+)\)\s*-\s*(.+)$", l.strip())
        if not m:
            continue
        nm, sec, desc = m.group(1), m.group(2), m.group(3).strip()
        if nm not in names or nm in seen or len(desc) < 8:
            continue
        seen.add(nm)
        out.append({"source": "cli", "category": f"unix_command/section{sec}",
                    "name": nm, "description": f"Command-line tool. {desc}"[:600]})
    if out:
        return out
    return _load_cli_help(names)


def _load_cli_help(names):
    """Fallback CLI harvest: `<cmd> --help`, used when the image has no man pages.

    Keyed on OUTPUT LENGTH, not exit status: many tools (grep, ls with bad args) print usage and
    then exit non-zero. Each call is sandboxed with a timeout and </dev/null so an interactive tool
    cannot hang the build. Only the first few lines are kept -- a full --help dump is mostly flag
    listings, which would swamp the description embedding with option noise.
    """
    out = []
    skip = re.compile(r"^(python|pip|uv|sudo|su|login|passwd|reboot|shutdown|halt|poweroff|"
                      r"init|systemctl|apt|dpkg|deb-|start-stop|nologin)", re.I)
    for nm in names:
        if skip.match(nm):
            continue
        try:
            r = subprocess.run([nm, "--help"], capture_output=True, text=True, timeout=2,
                               stdin=subprocess.DEVNULL)
        except Exception:
            continue
        txt = (r.stdout or "") + "\n" + (r.stderr or "")
        if len(txt.strip()) < 60:
            continue
        lines = [l.strip() for l in txt.splitlines() if l.strip()]
        # drop the leading "Usage: ..." lines; the sentence after them is the actual description
        body = [l for l in lines[:12] if not re.match(r"^(usage|Usage|USAGE|или|или:)", l)]
        desc = " ".join(body[:5])
        desc = re.sub(r"\s+", " ", desc)
        if len(desc) < 30:
            continue
        out.append({"source": "cli", "category": "unix_command/installed",
                    "name": nm, "description": f"Command-line tool `{nm}`. {desc}"[:600]})
    return out


def _py_funcs_from_source(src):
    """(name, docstring) for every top-level function in a Python source string."""
    import ast
    try:
        tree = ast.parse(src)
    except Exception:
        return []
    out = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node) or ""
            out.append((node.name, re.sub(r"\s+", " ", doc).strip()))
    return out


def load_created_libs():
    """Tool libraries produced by published tool-CREATION systems: CRAFT and CREATOR.

    These are LLM-*authored* but, unlike API-Bank's imagined APIs, they are concrete executable
    Python that the source papers validated by running it. They exist as artifacts. They are
    labelled `created` so E7 can report coverage with and without them.
    """
    out = []
    for fp in glob.glob(os.path.join(ROOT, "code/craft/**/5_deduplicated_tool*.csv"),
                        recursive=True):
        try:
            import pandas as pd
            df = pd.read_csv(fp)
        except Exception:
            continue
        if "tool" not in df.columns:
            continue
        dom = "vqa" if "vqa" in fp else ("math" if "MATH" in fp else "table")
        for src in df["tool"].dropna().astype(str):
            for nm, doc in _py_funcs_from_source(src):
                if len(doc) < 12:
                    continue
                out.append({"source": "created", "category": f"code_tool/craft_{dom}",
                            "name": nm, "description": doc[:600]})
    fp = os.path.join(ROOT, "code/creator/ToolTransfer/dataset/transfer_300.jsonl")
    if os.path.exists(fp):
        for l in open(fp, encoding="utf-8", errors="ignore"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            src = re.sub(r"^```python|```$", "", str(r.get("tool", "")).strip(),
                         flags=re.M).strip()
            intro = re.sub(r"\s+", " ", str(r.get("intro", ""))).strip()
            for nm, doc in _py_funcs_from_source(src):
                d = intro or doc
                if len(d) < 12:
                    continue
                out.append({"source": "created", "category": "code_tool/creator",
                            "name": nm, "description": d[:600]})
    return out


def load_local_models():
    """HuggingGPT's model pool + TaskBench + EasyTool: local ML models and multimedia tools.

    A pretrained model invoked locally is a tool that exists and is not a web API -- and it is
    exactly the kind of capability LLM proposals reach for (`image_caption_generator`,
    `speech_transcriber`, `sentiment_classifier`).
    """
    out = []
    fp = os.path.join(ROOT, "code/jarvis-hugginggpt/hugginggpt/server/data/p0_models.jsonl")
    if os.path.exists(fp):
        for l in open(fp, encoding="utf-8", errors="ignore"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            nm, task = r.get("id"), r.get("task") or r.get("pipeline_tag") or "model"
            desc = re.sub(r"\s+", " ", str(r.get("description") or ""))
            if not nm or len(desc) < 20:
                continue
            out.append({"source": "localmodel", "category": f"ml_model/{task}",
                        "name": str(nm), "description": f"{task} model. {desc}"[:600]})
    for fp in glob.glob(os.path.join(ROOT, "code/jarvis-hugginggpt/taskbench/data_*/tool_desc.json")):
        try:
            d = json.load(open(fp, encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        dom = os.path.basename(os.path.dirname(fp)).replace("data_", "")
        for nd in d.get("nodes", []):
            nm, ds = nd.get("id"), re.sub(r"\s+", " ", str(nd.get("desc") or ""))
            if nm and len(ds) > 12:
                out.append({"source": "localmodel", "category": f"taskbench/{dom}",
                            "name": str(nm), "description": ds[:600]})
    fp = os.path.join(ROOT,
                      "code/jarvis-hugginggpt/easytool/data_funcqa/tool_instruction/functions_data.json")
    if os.path.exists(fp):
        try:
            d = json.load(open(fp, encoding="utf-8", errors="ignore"))
        except Exception:
            d = None
        recs = d if isinstance(d, list) else (list(d.values()) if isinstance(d, dict) else [])
        for r in recs:
            rr = _norm_schema(r, "localmodel", "funcqa/math")
            if rr:
                out.append(rr)
    return out


def load_toolqa():
    """ToolQA's 13 modules, defined as prose in the chameleon policy prompt."""
    fp = os.path.join(ROOT,
                      "code/toolqa/benchmark/chameleon/run_toolqa/demos/prompt_policy.py")
    if not os.path.exists(fp):
        return []
    txt = open(fp, encoding="utf-8", errors="ignore").read()
    out = []
    for m in re.finditer(r"^- ([A-Za-z]+)\[[^\]]*\]:\s*(.+?)(?=\n- |\n\n|\Z)", txt, re.S | re.M):
        nm, ds = m.group(1), re.sub(r"\s+", " ", m.group(2)).strip()
        if len(ds) > 20:
            out.append({"source": "agentic", "category": "agent_tool/toolqa",
                        "name": nm, "description": ds[:600]})
    return out


# ----------------------------------------------------------------------------------------------
# Corpus / repo sources  (populated from reconnaissance; each loader degrades to [] if absent)
# ----------------------------------------------------------------------------------------------
def _norm_schema(fn, source, category):
    """Normalise an OpenAI-style function schema dict into a catalog record."""
    if not isinstance(fn, dict):
        return None
    if "function" in fn and isinstance(fn["function"], dict):
        fn = fn["function"]
    nm = fn.get("name") or fn.get("api_name")
    desc = fn.get("description") or fn.get("api_description") or ""
    if not nm or not isinstance(nm, str):
        return None
    params = fn.get("parameters") or fn.get("arguments") or {}
    props = []
    if isinstance(params, dict):
        pr = params.get("properties") if isinstance(params.get("properties"), dict) else params
        if isinstance(pr, dict):
            props = [str(k) for k in list(pr)[:12]]
    desc = re.sub(r"\s+", " ", str(desc)).strip()
    if len(desc) < 8:
        return None
    if props:
        desc += " Parameters: " + ", ".join(props) + "."
    return {"source": source, "category": category, "name": nm.strip()[:120],
            "description": desc[:600]}


def _iter_json_files(pattern):
    for fp in glob.glob(pattern, recursive=True):
        try:
            txt = open(fp, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        yield fp, txt


def _iter_records(txt):
    """Yield dicts from either a JSON array/object file or a JSONL file."""
    t = txt.lstrip()
    if t.startswith("["):
        try:
            for r in json.loads(txt):
                yield r
            return
        except Exception:
            pass
    if t.startswith("{"):
        try:
            o = json.loads(txt)
            yield o
            return
        except Exception:
            pass
    for line in txt.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            yield json.loads(line)
        except Exception:
            continue


def _deep_find_schemas(obj, out, depth=0):
    """Recursively pull anything that looks like a function schema out of nested records."""
    if depth > 6 or len(out) > 200000:
        return
    if isinstance(obj, dict):
        if isinstance(obj.get("name"), str) and isinstance(
                obj.get("description") or obj.get("api_description"), str):
            out.append(obj)
        for k, v in obj.items():
            if k in ("function", "tools", "functions", "tool", "api_list", "apis",
                     "available_tools", "involved_classes", "parameters_desc"):
                _deep_find_schemas(v, out, depth + 1)
            elif isinstance(v, (dict, list)):
                _deep_find_schemas(v, out, depth + 1)
            elif isinstance(v, str) and k in ("tools", "functions") and v.strip().startswith(("[", "{")):
                try:
                    _deep_find_schemas(json.loads(v), out, depth + 1)
                except Exception:
                    pass
    elif isinstance(obj, list):
        for v in obj[:500]:
            _deep_find_schemas(v, out, depth + 1)


def load_bfcl():
    """BFCL function schemas: hand-written, mostly non-web-API function tools."""
    out = []
    for fp, txt in _iter_json_files(os.path.join(ROOT, "datasets/bfcl/raw/**/*.json*")):
        base = os.path.basename(fp)
        if "possible_answer" in fp or "score" in base:
            continue
        for rec in _iter_records(txt):
            found = []
            _deep_find_schemas(rec, found)
            for fn in found:
                r = _norm_schema(fn, "bfcl", "function_tool/bfcl")
                if r:
                    out.append(r)
    return out


def load_repo_tools():
    """tau-bench and MetaTool tool definitions shipped in code/.

    Targeted parsers, not a recursive schema sweep. A first version recursively harvested any
    {name, description} pair under code/jarvis-hugginggpt and code/toolqa; that pulled 8,673
    entries which inspection showed were RapidAPI *parameter* fields, not tools ("tcin -- The value
    of tcin field returned in .../products/v2/list"). Indexing those would have padded the catalog
    with 8.6K junk entries that arbitrary proposals could match on, silently manufacturing exactly
    the coverage increase this experiment is supposed to test for. Both sources are therefore
    dropped: HuggingGPT's taskbench data is RapidAPI-derived (already in the base catalog via
    toolenv) and ToolQA ships questions, not tool schemas.
    """
    out = []
    # tau-bench: one python file per tool, each with a get_info() OpenAI schema
    for fp in glob.glob(os.path.join(ROOT, "code/tau-bench/**/tools/*.py"), recursive=True):
        try:
            src = open(fp, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        nm = re.search(r'"name"\s*:\s*"([^"]+)"', src)
        ds = re.search(r'"description"\s*:\s*"((?:[^"\\]|\\.)*)"', src)
        if nm and ds:
            d = re.sub(r"\s+", " ", ds.group(1).encode().decode("unicode_escape", "ignore"))
            if len(d) > 8:
                out.append({"source": "agentic", "category": "agent_tool/tau_bench",
                            "name": nm.group(1), "description": d[:600]})
    # MetaTool: 199 real ChatGPT plugins, name -> one-line description
    for fn, cat in [("code/metatool/dataset/plugin_des.json", "agent_tool/metatool_plugin"),
                    ("code/metatool/dataset/big_tool_des.json", "agent_tool/metatool_plugin")]:
        fp = os.path.join(ROOT, fn)
        if not os.path.exists(fp):
            continue
        try:
            d = json.load(open(fp, encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, str) and len(v) > 8:
                    out.append({"source": "agentic", "category": cat,
                                "name": str(k)[:120],
                                "description": re.sub(r"\s+", " ", v)[:600]})
    return out


_TOOLS_IN_TEXT = re.compile(r"\[\s*\{.*?\}\s*\]", re.S)


def load_fcdata():
    """Tool schemas embedded in function-calling corpora (ToolACE, Hermes).

    Labelled separately because these schemas are LLM-*synthesised* API descriptions, not verified
    deployed endpoints. Counting them as "already exists" has the same problem build_data.py
    identified for API-Bank, so E7 reports coverage both with and without this arm.

    Both corpora store the tool list as JSON *inside a string* (ToolACE in the `system` prompt after
    "Here is a list of functions in JSON format", Hermes in a `tools` column), so the schemas are
    parsed out of text rather than read from a column of dicts.
    """
    out = []
    try:
        from datasets import load_from_disk
    except Exception:
        return out

    def _emit(blob, cat):
        try:
            arr = json.loads(blob)
        except Exception:
            return
        if isinstance(arr, dict):
            arr = [arr]
        if not isinstance(arr, list):
            return
        for fn in arr:
            r = _norm_schema(fn, "fcdata", cat)
            if r:
                out.append(r)

    p = os.path.join(ROOT, "datasets/toolace/hf")
    if os.path.isdir(p):
        ds = load_from_disk(p)
        split = ds[list(ds.keys())[0]]
        for sysmsg in split["system"]:
            m = _TOOLS_IN_TEXT.search(sysmsg or "")
            if m:
                _emit(m.group(0), "synthetic_fc/toolace")

    p = os.path.join(ROOT, "datasets/hermes_function_calling/hf")
    if os.path.isdir(p):
        ds = load_from_disk(p)
        split = ds[list(ds.keys())[0]]
        for t in split["tools"]:
            if t:
                _emit(t, "synthetic_fc/hermes")
    return out


# ----------------------------------------------------------------------------------------------
def dedupe(recs, existing_names=()):
    """Drop exact-name and exact-description duplicates, and anything already in the base catalog.

    Overlap with the base catalog matters: if a source re-lists RapidAPI endpoints, adding it would
    inflate the catalog size without adding capability, and the size change alone shifts BM25 IDF.
    """
    seen_n, seen_d, out = set(existing_names), set(), []
    for r in recs:
        kn = r["name"].strip().lower()
        kd = re.sub(r"\W+", "", r["description"].lower())[:160]
        if not kn or kn in seen_n or kd in seen_d:
            continue
        seen_n.add(kn)
        seen_d.add(kd)
        out.append(r)
    return out


def main():
    from collections import Counter
    base_names = set()
    base_n = 0
    with open(os.path.join(OUT, "catalog.jsonl")) as f:
        for l in f:
            c = json.loads(l)
            base_names.add(c["name"].strip().lower())
            base_n += 1
    print(f"[ext] base catalog: {base_n} tools")

    loaders = [("stdlib", load_stdlib), ("pydata", load_pydata), ("cli", load_cli),
               ("bfcl", load_bfcl), ("agentic", load_repo_tools), ("toolqa", load_toolqa),
               ("created", load_created_libs), ("localmodel", load_local_models),
               ("fcdata", load_fcdata)]
    raw = []
    for nm, fn in loaders:
        try:
            got = fn()
        except Exception as e:
            print(f"[ext] {nm}: FAILED {type(e).__name__}: {str(e)[:120]}")
            got = []
        print(f"[ext] {nm}: {len(got)} raw")
        raw += got

    ext = dedupe(raw, base_names)
    for i, r in enumerate(ext):
        r["tid"] = f"ext{i}"
    print(f"[ext] after dedupe vs base + self: {len(ext)}")
    print("[ext] by source:", Counter(r["source"] for r in ext))

    with open(os.path.join(OUT, "catalog_ext.jsonl"), "w") as f:
        for r in ext:
            f.write(json.dumps(r) + "\n")
    print(f"[ext] wrote results/catalog_ext.jsonl  (base {base_n} + ext {len(ext)} "
          f"= {base_n + len(ext)})")


if __name__ == "__main__":
    main()
