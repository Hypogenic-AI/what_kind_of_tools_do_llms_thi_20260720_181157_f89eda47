# Code

Two things live here: **our own acquisition scripts** (committed) and **13 cloned third-party
repositories** (git-ignored, re-clone with the commands below).

## Our scripts

| Script | Purpose |
|---|---|
| `search_arxiv.py` | 14 keyword queries against the arXiv API → `arxiv_candidates.json` (278 unique hits) |
| `fetch_by_id.py` | Resolves canonical tool-use papers by arXiv ID → `arxiv_canonical.json` |
| `download_papers.py` | Downloads the 75-paper curated set to `papers/`, verifies `%PDF` magic + size → `downloaded_papers.json` |
| `probe_hf.py` | Checks HF dataset existence/gating before downloading |
| `download_datasets.py` | HF datasets → `datasets/<name>/hf` + `samples.json` |
| `download_raw.py` | BFCL + API-Bank raw snapshots; streams the WildChat English 20k subset |
| `download_toolcatalogs.py` | ToolEnv2404 + MCPToolBench++ |
| `fetch_mcp_registry.py` | Paginated crawl of the live MCP registry → `datasets/mcp_registry/mcp_servers.jsonl` |

PDF reading: `.claude/skills/paper-finder/scripts/pdf_chunker.py`. Note that `poppler-utils` is
absent in this container, so PDFs were read via `pypdf` text extraction rather than page rendering.

## Cloned repositories

Re-clone all:
```bash
while read url dir; do git clone --depth 1 "$url" "code/$dir"; done <<'EOF'
https://github.com/night-chen/ToolQA toolqa
https://github.com/sierra-research/tau-bench tau-bench
https://github.com/THUNLP-MT/StableToolBench stabletoolbench
https://github.com/SAILResearch/mcp-tool-description-augmentation mcp-tool-descriptions
https://github.com/HowieHwong/MetaTool metatool
https://github.com/microsoft/JARVIS jarvis-hugginggpt
https://github.com/zorazrw/trove trove
https://github.com/lifan-yuan/CRAFT craft
https://github.com/qiancheng0/CREATOR creator
https://github.com/microsoft/simulated-trial-and-error ste
https://github.com/ctlllll/LLM-ToolMaker latm-toolmaker
https://github.com/SalesforceAIResearch/ToolLibGen toollibgen
https://github.com/ShishirPatil/gorilla gorilla
EOF
```

### Most useful for this project

**`mcp-tool-descriptions/`** (21.9 MB) — SAIL Research. Ships the **856 real MCP tool descriptions
across 103 servers** plus the six-smell rubric annotations (Purpose, Guidelines, Limitations,
Parameter Explanation, Length&Completeness, Examples). Directly usable as the "how real tool specs
are actually written" reference when normalizing elicited proposals against real ones.

**`toolqa/`** (1.4 MB) — question sets at `data/questions/{easy,hard}/*.jsonl`, 1,530 questions
over 13 tools, 117 templates. Small, tool-agnostic question text; ideal elicitation input.

**`tau-bench/`** (67.9 MB) — 28 fully-specified APIs and 165 tasks with in-repo JSON databases.
Entry point `python -m tau_bench.run`; needs API keys for the agent, but **the tool specs and task
text are readable offline with no keys**, which is all we need.

**`stabletoolbench/`** (12.0 MB) — the 765 solvable test queries and the SoPR/SoWR evaluators.
Pairs with `datasets/toolenv_stabletoolbench/`. Real execution needs the 235 MB cache + a RapidAPI
key; spec-level use needs neither.

**`metatool/`** (46.1 MB) — ToolE (21,127 queries / 390 plugins). The *reliability* split, where
the gold tool is removed and the correct answer is "none", is the single best existing probe of
whether a model knows a tool does not exist.

**`trove/`** (364.3 MB) — training-free tool induction with IMPORT/CREATE/SKIP modes and
execution-agreement selection. The label-free tool-quality signal most transferable to our setting.

**`craft/`** (72.3 MB) — the Generation → Abstraction → Validation → Dedup pipeline, and the
multi-view retrieval where the LLM writes the *function name + docstring it wants*. That step is
essentially our elicitation, used there only as a retrieval query.

**`toollibgen/`** (3.4 MB) — LLM tree-clustering consolidation (depth ≤4, 1k seed, 200-batch) that
compresses per-question tools 15–25×. The consolidation stage our design needs.

**`latm-toolmaker/`** (5.3 MB) — LATM's tool-maker / tool-user / dispatcher split, the cleanest
reference implementation of "one model proposes, another consumes".

**`gorilla/`** (232 MB) — APIBench construction + AST sub-tree matching and hallucination-rate
scoring. Reusable grounding metric.

**`ste/`** (235.5 MB), **`creator/`** (9.7 MB), **`jarvis-hugginggpt/`** (102.3 MB) — reference
implementations for simulated trial-and-error, tool creation with hints, and API-catalog planning.

### Not obtained
`github.com/boschresearch/ToolDreamer` — cited by arXiv:2510.19791 but **404 at retrieval time**.
This is the closest prior work, so its pipeline (hypothetical-tool prompt → Qwen3-8B embeddings →
Hungarian match → InfoNCE/LoRA → RRF) must be reimplemented from the paper. The full prompt
structure and hyperparameters are transcribed in `notes/notes_imagined_tools.md`.

## Environment
`uv` venv at `.venv/` (Python 3.12.8), dependencies in `pyproject.toml` / `uv.lock`:
`pypdf, requests, datasets, huggingface_hub, pandas, pytz`. Activate with
`source .venv/bin/activate`. Third-party repos have **not** had their own requirements installed —
install them into separate venvs if you need to execute them, to avoid clobbering this one.
