# Resources Catalog

**Research question.** *What kind of tools do LLMs think will solve problems?* Because a tool's
interface is just text, we can elicit what tool an LLM would reach for without building it — and
ask whether that distribution tells us which tools are worth making.

## Summary

| Category | Count | Size | Location |
|---|---|---|---|
| Papers (PDF) | **75** | 249 MB | `papers/` |
| Datasets | **16** | ~310 MB | `datasets/` |
| Code repositories | **13** | ~1.2 GB | `code/` |
| Deep-read notes | 4 files, 1,992 lines | — | `notes/` |

Synthesis: `literature_review.md`. Per-paper page-level notes: `notes/`.

---

## Papers

75 PDFs, all verified (`%PDF` magic + size > 20 KB, zero corrupt). Full annotated index in
`papers/README.md`. Distribution by role:

| Group | N |
|---|---|
| Foundations — tool use | 15 |
| Tool creation / tool making | 15 |
| **Imagined / hypothesized tools (closest prior work)** | 6 |
| Tool retrieval & selection | 8 |
| Benchmarks & evaluation | 12 |
| Agent skills (LLM-authored tools) | 8 |
| MCP & tool-interface design | 6 |
| Other relevant | 5 |

The six papers that matter most, all deep-read cover to cover:

| Title | arXiv | Why it is central |
|---|---|---|
| ToolDreamer | 2510.19791 | Only work that generates tool descriptions never meant to be built; supplies the exact prompt and matching pipeline |
| ToolEmu | 2309.15817 | Proves an LM can emulate 311 tools from spec alone (7 with no real API); supplies the validity checklist |
| MetaTool | 2310.03128 | Reliability split: models fabricate tools at 93–99% where humans say "none" 96% of the time |
| Inside the Skill Market | 2607.09065 | 11,497 real agent skills with lifecycle/activity counts — the ground-truth "what got built" distribution |
| TroVE | 2401.12869 | Evidence that induced tools characterize a task distribution; 79–98% smaller libraries |
| ToolLibGen | 2510.07768 | 15–25× consolidation of per-question tools; error split showing 44% of failures are the model ignoring an existing tool |

---

## Datasets

Detailed cards, download commands, licenses and validation in `datasets/README.md`.

| Name | Source | Size | Content | Location |
|---|---|---|---|---|
| **ToolEnv 2404** | HF `stabletoolbench/ToolEnv2404` | 11.7 MB | **12,303 tool JSONs, 49 categories** (RapidAPI) | `datasets/toolenv_stabletoolbench/` |
| **WildChat EN subset** | streamed `allenai/WildChat-1M` | 16.3 MB | **20,000 real user first-turns** | `datasets/wildchat_subset/` |
| **API-Bank** | HF `liminghao1630/API-Bank` | 112.8 MB | **2,138 LLM-invented APIs / 1,000 domains** | `datasets/api_bank/raw/` |
| Gorilla APIBench | HF `gorilla-llm/APIBench` | 37.5 MB | 1,645 APIs; 15,218 train / 1,785 test | `datasets/apibench_gorilla/hf` |
| MCPToolBench++ | HF `MCPToolBench/MCPToolBenchPP` | 37.0 MB | 1,509 queries / 87 tools from a >4,000-server crawl | `datasets/mcptoolbench_pp/raw/` |
| MCP registry | live registry API | — | unique MCP servers + descriptions | `datasets/mcp_registry/` |
| ToolACE | HF `Team-ACE/ToolACE` | 33.2 MB | 11,300 function-calling rows | `datasets/toolace/hf` |
| Hermes func-calling v1 | HF `NousResearch/...` | 19.6 MB | 1,893 rows | `datasets/hermes_function_calling/hf` |
| BFCL | HF `gorilla-llm/BFCL` | 11.7 MB | 159 raw eval files | `datasets/bfcl/raw` |
| GSM8K | `openai/gsm8k` | 4.7 MB | 7,473 / 1,319 | `datasets/gsm8k/hf` |
| MATH-500 | `HuggingFaceH4/MATH-500` | 0.4 MB | 500 | `datasets/math500/hf` |
| HumanEval | `openai/openai_humaneval` | 0.2 MB | 164 | `datasets/humaneval/hf` |
| MMLU-Pro | `TIGER-Lab/MMLU-Pro` | 8.8 MB | 12,032 / 70 | `datasets/mmlu_pro/hf` |
| SWE-bench Verified | `princeton-nlp/SWE-bench_Verified` | 7.8 MB | 500 | `datasets/swebench_verified/hf` |
| WildBench v2 | `allenai/WildBench` | 6.9 MB | 1,024 | `datasets/wildbench/hf` |

Task sets that ship inside repos rather than `datasets/`: ToolQA (1,530 questions / 13 tools),
τ-bench (28 APIs / 165 tasks), StableToolBench (765 solvable queries), MetaTool ToolE (21,127
queries / 390 plugins), MCP tool descriptions (856 tools / 103 servers).

---

## Code repositories

Details and per-repo guidance in `code/README.md`.

| Name | URL | Purpose | Location |
|---|---|---|---|
| mcp-tool-descriptions | `SAILResearch/mcp-tool-description-augmentation` | 856 real MCP tool specs + smell rubric | `code/mcp-tool-descriptions/` |
| toolqa | `night-chen/ToolQA` | 1,530 tool-agnostic questions | `code/toolqa/` |
| tau-bench | `sierra-research/tau-bench` | 28 API specs, 165 tasks, pass^k | `code/tau-bench/` |
| stabletoolbench | `THUNLP-MT/StableToolBench` | 765 solvable queries, SoPR/SoWR | `code/stabletoolbench/` |
| metatool | `HowieHwong/MetaTool` | ToolE + reliability ("none") split | `code/metatool/` |
| trove | `zorazrw/trove` | Training-free tool induction, execution agreement | `code/trove/` |
| craft | `lifan-yuan/CRAFT` | Generate→Abstract→Validate→Dedup; multi-view retrieval | `code/craft/` |
| toollibgen | `SalesforceAIResearch/ToolLibGen` | 15–25× tool consolidation | `code/toollibgen/` |
| latm-toolmaker | `ctlllll/LLM-ToolMaker` | Tool-maker / user / dispatcher split | `code/latm-toolmaker/` |
| gorilla | `ShishirPatil/gorilla` | AST-match + hallucination-rate metric | `code/gorilla/` |
| creator | `qiancheng0/CREATOR` | Tool creation with hints; Creation Challenge | `code/creator/` |
| ste | `microsoft/simulated-trial-and-error` | Imagined-scenario tool learning | `code/ste/` |
| jarvis-hugginggpt | `microsoft/JARVIS` | API-catalog planning | `code/jarvis-hugginggpt/` |

---

## Resource-gathering notes

### Search strategy
The **paper-finder service was unavailable** (HTTP 500 from `localhost:8000/api/2/rounds` on both
`--mode diligent` and `--mode fast`; logged in `paper_search_results/`). I fell back to the arXiv
API: 14 keyword queries spanning tool use, tool creation, tool retrieval, tool hallucination,
agent skills, MCP, and program-synthesis library learning → 278 unique candidates. I screened all
278 titles, then added 27 canonical papers by arXiv ID (verifying each title via the API rather
than trusting recall) because keyword search missed Toolformer, ToolLLM, Gorilla, MetaTool,
ToolEmu, τ-bench, DreamCoder and others. Final curated set: 75.

### Selection criteria
Papers were kept if they bore on one of: (a) whether a tool *spec* alone is enough for an LLM to
reason about a tool; (b) what LLMs produce when asked to create tools; (c) measured distributions
of tools that actually got built; (d) evaluation machinery reusable for scoring proposed tools.
Recency was weighted for (c) and (d) — the skills/MCP literature is 2025–26 — and citation weight
for (a) and (b).

### Challenges encountered
- Paper-finder down → manual arXiv workflow (above).
- `poppler-utils` is missing and the container has no root, so PDFs could not be page-rendered;
  deep reading used `pypdf` text extraction, every page of every deep-read paper.
- **`github.com/boschresearch/ToolDreamer` returns 404** despite being cited by the paper. This is
  the closest prior work, so its pipeline must be reimplemented; the prompt structure, embedding
  model, matching algorithm and hyperparameters are transcribed in `notes/notes_imagined_tools.md`.
- `Salesforce/xlam-function-calling-60k` and `gaia-benchmark/GAIA` are HF-**gated** and could not
  be fetched without an authenticated account. Workarounds documented in `datasets/README.md`;
  neither is load-bearing (ToolACE and Hermes cover function-calling supervision; WildChat and
  τ-bench cover multi-step realistic tasks).
- The live MCP registry crawl is slow (~30 s/page) and was still running at hand-off. It is a
  bonus resource — MCPToolBench++ (>4,000-server crawl) and the 856 annotated MCP tool
  descriptions already cover that population. Re-run `python code/fetch_mcp_registry.py`.
- ToolBench's full 126k-pair corpus and StableToolBench's 235 MB response cache were deliberately
  skipped: the experiment is spec-level, so the catalog (ToolEnv, 11.7 MB) suffices.

### Gaps in the literature (the opening for this project)
1. Elicited tools appear in prior work only as retrieval queries, emulation targets, or *errors* —
   never as a **demand signal** for what to build.
2. The novel tail is systematically discarded: ToolDreamer's square Hungarian match forces a 1:1
   mapping onto gold tools; MetaTool scores fabrication as failure. Both delete exactly the
   unmatched proposals that would answer "would an LLM suggest something we hadn't thought of?"
3. Novelty and usefulness of a *proposed* tool are never measured intrinsically — only downstream
   accuracy of an implemented one.
4. Three measured "what got built" distributions now exist (skill-market lifecycle/activity counts,
   Memento's clusters, the MCP smell profile) and have **never** been compared against an elicited
   counterpart.

---

## Recommendations for experiment design

**1. Primary datasets.**
- *Demand side*: `datasets/wildchat_subset/` (20,000 real user turns) — the only corpus whose
  problems were written with no tool catalog in mind, and therefore the only one that can surface
  genuinely unbuilt tools. Supplement with ToolQA (1,530) and τ-bench (165) task text.
- *Supply side / matching target*: `datasets/toolenv_stabletoolbench/` (12,303 tools, 49
  categories), `datasets/apibench_gorilla/` (1,645 APIs), `datasets/mcptoolbench_pp/`.
- *Free contrast*: `datasets/api_bank/` — 2,138 APIs already imagined by an LLM, comparable to the
  73 hand-built ones, giving an imagined-vs-real comparison with no new elicitation.
- *Negative controls*: GSM8K, MATH-500, HumanEval, SWE-bench Verified — domains where the
  literature says tool support is saturated, so novelty there would be suspicious.

**2. Baselines.** BM25 and dense query→tool retrieval without elicitation (ToolDreamer's 39.87
NDCG@10 reference); per-instance proposals with no consolidation (the known-bad condition — TroVE
INSTANCE scores *below* no-tools); the measured supply distributions as the "what humans built"
reference; and human-written tool wishes on a sample, motivated by MetaTool's 96%-vs-6% gap.

**3. Metrics.** Retrieval NDCG/R@10 against real catalogs; **novel-residual rate** (proposals
matching nothing, with a *rectangular* rather than square assignment so the tail survives);
consolidation compression ratio, benchmarked against ToolLibGen's 15–25×; cross-model agreement on
proposals — convergence across independent LLMs is the cheapest available proxy for "worth
building"; and RefTool's Faithful/Function-Correct/Example-Correct/Useful rubric adapted to specs
for a human-rated sample.

**4. Code to adapt.** ToolDreamer's pipeline must be reimplemented from `notes/`. Reuse
CRAFT's multi-view retrieval (the function-name view carries the most signal), ToolLibGen's
tree-clustering consolidation, TroVE's execution-agreement selection, Gorilla's AST-match +
hallucination-rate scoring, and ToolEmu's critical/minor validity checklist.

**5. Cautions.** Longer tool descriptions increase fabrication (MetaTool) — control spec length.
Tool descriptions are noisy embedding features (2605.00737) — do not rely on a single view.
97.1% of real MCP descriptions carry at least one documentation smell, so the matching target is
itself noisy — normalize both sides. Elicited proposals will track benchmark domain structure
(the confound Memento-Skills exhibits); the WildChat arm is the control for that.
