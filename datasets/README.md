# Datasets

Data files are **not** committed to git (see `.gitignore`). Everything below is downloaded
locally and reproducible with the scripts in `code/`. Verified counts as of 2026-07-20.

Reproduce everything:
```bash
source .venv/bin/activate
python code/download_datasets.py       # HF datasets -> datasets/*/hf
python code/download_raw.py            # BFCL + API-Bank raw files + WildChat subset
python code/download_toolcatalogs.py   # ToolEnv + MCPToolBench++
python code/fetch_mcp_registry.py      # live MCP registry crawl (slow, ~30s/page)
```

Total on disk: ~310 MB.

---

## A. Tool / API catalogs — the "what exists" side

### A1. ToolEnv 2404 (StableToolBench filtered ToolBench / RapidAPI) — **primary catalog**
- **Source**: HF `stabletoolbench/ToolEnv2404` · **License**: Apache-2.0
- **Size**: 11.7 MB tar.gz → **12,303 tool JSON files across 49 categories**
- **Location**: `datasets/toolenv_stabletoolbench/raw/toolenv2404_filtered/<Category>/<tool>.json`
- **Format**: per-tool JSON with `tool_name`, `tool_description`, and an `api_list` of
  `{name, description, required_parameters, optional_parameters, method}`.
- **Why**: the largest real, richly-documented tool catalog available; the matching target for
  elicited tool proposals.
```bash
python - <<'EOF'
import glob, json
f = glob.glob("datasets/toolenv_stabletoolbench/raw/toolenv2404_filtered/*/*.json")
d = json.load(open(f[0])); print(d["tool_name"], "-", d["tool_description"][:120])
EOF
```

### A2. Gorilla APIBench
- **Source**: HF `gorilla-llm/APIBench` · **License**: Apache-2.0 · 37.5 MB
- **Counts**: train 15,218 / test 1,785 (TorchHub 94, TF Hub v2 626, HuggingFace 925 APIs =
  1,645 APIs; 16,450 GPT-4 self-instruct instruction–API pairs).
- **Location**: `datasets/apibench_gorilla/hf` · load with `load_from_disk`
- **Why**: instruction text deliberately never names the API — a clean "describe the need, not the
  tool" corpus. Metric: AST sub-tree match + hallucination rate.

### A3. API-Bank — **LLM-invented API catalog**
- **Source**: HF `liminghao1630/API-Bank` (raw files) · **License**: MIT · 112.8 MB
- **Location**: `datasets/api_bank/raw/`
- **Counts**: training catalog of **2,138 LLM-invented APIs over 1,000 domains**, 1,888 dialogues
  / 4,149 calls; eval `level-1/2/3`. The 73 hand-built runnable APIs live in
  `github.com/AlibabaResearch/DAMO-ConvAI/tree/main/api-bank`.
- **Why**: uniquely valuable — the catalog is *itself* imagined by an LLM, giving a ready-made
  imagined-vs-real contrast without running any new elicitation.

### A4. MCPToolBench++
- **Source**: HF `MCPToolBench/MCPToolBenchPP` · 37.0 MB · GitHub side is MIT; **the HF repo
  carries no license tag — check before redistribution**
- **Counts**: 1,509 queries / 87 tools over 6 domains, drawn from a >4,000-MCP-server marketplace crawl.
- **Location**: `datasets/mcptoolbench_pp/raw/`

### A5. Live MCP registry crawl
- **Source**: `https://registry.modelcontextprotocol.io/v0/servers` (paginated, ~30 s/page)
- **Location**: `datasets/mcp_registry/mcp_servers.jsonl` — one JSON per unique server with
  `name, title, description, version, repository, packages, remotes, status, publishedAt`.
- **Status**: long-running crawl; the file is written only at completion. Re-run
  `python code/fetch_mcp_registry.py` if absent. A2/A4 already cover the MCP population, so this
  is a bonus resource, not a dependency.

### A6. Function-calling corpora (tool-call supervision)
| Name | Source | License | Rows | Location |
|---|---|---|---|---|
| ToolACE | HF `Team-ACE/ToolACE` | Apache-2.0 | 11,300 | `datasets/toolace/hf` |
| Hermes function-calling v1 | HF `NousResearch/hermes-function-calling-v1` (`func_calling`) | Apache-2.0 | 1,893 | `datasets/hermes_function_calling/hf` |
| BFCL | HF `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (raw) | Apache-2.0 | 159 files | `datasets/bfcl/raw` |

---

## B. Problem corpora — the "what needs solving" side

### B1. WildChat English subset — **the key demand-side corpus**
- **Source**: streamed from HF `allenai/WildChat-1M` · **License**: AI2 ImpACT / ODC-BY
  (see the dataset card — attribution required, and it contains unfiltered user text)
- **Location**: `datasets/wildchat_subset/wildchat_en_20k.jsonl` — **20,000 rows**, 16.3 MB
- **Fields**: `conversation_hash, model, turn, first_user_turn`
- **Filter applied**: `language == "English"`, `turn >= 1`, first user turn 40–4,000 chars.
- **Why**: real user problems written with **no tool catalog in mind**. This is the arm that can
  surface tools nobody has built; every benchmark-derived corpus has its tool needs baked in.
- Regenerate: `python code/download_raw.py` (streaming, no full 1M download).

### B2. Reasoning / coding benchmarks (controlled contrasts)
| Name | HF id | License | Rows | Location |
|---|---|---|---|---|
| GSM8K | `openai/gsm8k` (main) | MIT | 7,473 train / 1,319 test | `datasets/gsm8k/hf` |
| MATH-500 | `HuggingFaceH4/MATH-500` | MIT | 500 test | `datasets/math500/hf` |
| HumanEval | `openai/openai_humaneval` | MIT | 164 test | `datasets/humaneval/hf` |
| MMLU-Pro | `TIGER-Lab/MMLU-Pro` | MIT | 12,032 test / 70 val | `datasets/mmlu_pro/hf` |
| SWE-bench Verified | `princeton-nlp/SWE-bench_Verified` | CC-BY-4.0 | 500 test | `datasets/swebench_verified/hf` |
| WildBench v2 | `allenai/WildBench` | AI2 ImpACT | 1,024 test | `datasets/wildbench/hf` |

Math and code are where the literature says tool support is already saturated — good **negative
controls** for a novelty claim.

### B3. Tool-grounded task sets (in `code/`, not `datasets/`)
- **ToolQA** — `code/toolqa/data/questions/{easy,hard}/*.jsonl`, **1,530 questions**
  (800 easy + 730 hard, 117 templates, 8 corpora) against 13 tools. Apache-2.0.
  External corpora need GDrive `1zRbHzPW2x4dDcfmphBWlan8cxUCRNmqk` (not downloaded).
- **τ-bench** — `code/tau-bench/`, **28 APIs** (retail 7 write + 8 read; airline 6 write + 7 read)
  and **165 tasks** (115 retail + 50 airline); DBs are in-repo JSON. MIT. Metric `pass^k`.
- **StableToolBench** — `code/stabletoolbench/`, the **765 solvable** test queries of 1,100
  (I1-I 163, I1-C 153, I1-T 158, I2-I 106, I2-C 124, I3-I 61). Metrics SoPR/SoWR. Apache-2.0.
- **MetaTool ToolE** — `code/metatool/`, 21,127 queries over 390 OpenAI plugins, incl. the
  *reliability* split where the gold tool is deleted and the correct answer is "none".
- **MCP tool descriptions** — `code/mcp-tool-descriptions/`, **856 tools / 103 MCP servers**
  with the six-smell annotations.

---

## Not downloaded (gated or too large)

| Resource | Why not | How to get it |
|---|---|---|
| `Salesforce/xlam-function-calling-60k` | HF **gated** — needs an authenticated account | accept terms, then `huggingface-cli login` |
| `gaia-benchmark/GAIA` | HF **gated** | accept terms, then re-run `code/download_datasets.py` |
| ToolBench full (126,486 instruction/solution pairs, 469,585 real calls) | GB-scale; ToolEnv (A1) already gives the catalog | GDrive folder `1TysbSWYpP8EioFu9xPJtpbJZMLLmwAmL`, `data.zip` id `1XFjDxVZdUY7TXYF2yvzx3pJlS2fy78jk` |
| `stabletoolbench/Cache` (164,980 cached API responses) | 235.7 MB, only needed for real execution | HF `stabletoolbench/Cache` → `server_cache.zip` |
| ToolQA external corpora | ~GB, only needed to *answer* ToolQA | GDrive `1zRbHzPW2x4dDcfmphBWlan8cxUCRNmqk` |

## Validation performed
All HF datasets loaded with `load_from_disk` and row counts verified (table above). ToolEnv
archive unpacked and tool JSONs counted (12,303 across 49 categories). WildChat subset line-counted
at 20,000. `samples.json` (first 10 records) written next to each dataset.
