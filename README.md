# What kind of tools do LLMs think will solve problems?

An LLM's interface to a tool is just text — a name, a description, arguments, returns. So you can
ask a model what tool it wants **before building anything**. This project treats those answers as a
*demand signal*: we elicit tool specifications from 7 LLMs across 6 independent model families,
match them against a catalog of 49,047 real tools, and ask what is left over — and whether the
leftovers are worth building.

**Full write-up: [REPORT.md](REPORT.md). Pre-registered design and deviations: [planning.md](planning.md).**

## What's different here

Prior work generates hypothetical tools only as retrieval queries (ToolDreamer), emulation targets
(ToolEmu), or *errors* (MetaTool scores tool fabrication as hallucination). All of them discard the
proposals that match nothing — ToolDreamer's **square Hungarian assignment** forces every proposal
onto some real tool by construction.

We keep the leftovers:
1. **Rectangular, threshold-calibrated matching** (dense description view + dense name view + BM25,
   union rule) so unmatched proposals survive. τ is calibrated on labelled duplicate/distinct pairs
   drawn from the catalog itself, not guessed.
2. **Cross-family convergence** as a label-free "worth building" proxy, tested against a
   permutation null that preserves each model's marginal repertoire.
3. **An adversarial existence audit** — a held-out judge sees each "novel" proposal *next to its 14
   nearest real tools* and is instructed to default to "it already exists".

## Scale

**7 LLMs / 6 model families × 247 problems × 2 conditions → 3,944 proposed tools**, matched against
**49,047 real existing tools** (RapidAPI/ToolEnv 49 categories, MCPToolBench++, Gorilla APIBench).

## Key findings

- **92.2% of what LLMs ask for already exists** (95% CI 91.3–93.0). The "most cases will be obvious"
  intuition is confirmed decisively. Threshold calibrated on labelled catalog pairs (τ = 0.775,
  TPR 0.98 / FPR 0.04, Youden J = 0.95) — not guessed.
- **Models are bad at spotting gaps.** Shown the 8 nearest real tools and explicitly asked for
  something they don't cover, **93.6%** of proposals *still* already existed — worse than asking
  freely (90.8%).
- **The 7.8% residual is real but small.** A held-out adversarial judge, told to default to "it
  already exists" and shown each proposal beside its 14 nearest real tools, confirmed **93.9%** as
  novel and **100%** as coherent specs. Audit-adjusted novelty: **7.3%**.
- **Independent models converge massively — on obvious tools.** Cross-family agreement 0.903 vs a
  permutation null of 0.460 (z = 58, p < 0.005). But breadth and catalog coverage are uncorrelated
  (ρ = 0.15, p = 0.09), so convergence flags *consensus*, not *gaps*. 3,944 proposals → 267 concepts
  (14.8× compression).
- **Main negative result: novelty measures your catalog, not unmet need.** Novelty is *highest* on
  HumanEval (19.0%) — supposedly tool-saturated — and *lowest* on tool-native ToolQA/τ-bench (1.2%).
  By type: `code_execution` 25.4% unmatched vs `data_access` 0.9%, `web_browsing` 0.0%. The reference
  catalog is web APIs, so anything that isn't a web API scores "novel". **We pre-registered the
  opposite prediction.**
- **What does work: demand-vs-supply ratios.** LLMs ask for Search / Science / Education / Text-Analysis
  capabilities ~6× more than the real catalog supplies them; Sports (15.3% of catalog, 1.1% of demand)
  and Cryptography are over-supplied ~14–18×. No novelty judgement required.
- **Abstention varies ~70 points across models** — Llama-4-Maverick says "no tool needed" 1.1% of the
  time, Qwen3-235B 80.4%. This dwarfs every other between-model difference.

**Bottom line:** spec-level elicitation is cheap and produces well-formed, high-consensus specs, but
it is a weak *discovery* instrument for what to build. Its useful output is the demand/supply
comparison, not the novel tail.

Caveats that matter: the audit's covered-arm control and the blind utility rating did **not**
complete (judge API throttled) — see REPORT.md §6.

## Reproducing

```bash
uv venv && source .venv/bin/activate
uv add numpy pandas matplotlib scipy scikit-learn openai datasets rank_bm25 tenacity sentence-transformers

export OPENROUTER_KEY=...   # 7 proposer models
export COHERE_API_KEY=...   # held-out judge models

python src/run_all.py       # every stage is cached and resumable
```

Single stages: `python src/run_all.py match analyze`.

Environment notes: needs a CUDA GPU for the sentence encoder (~10 GB). This container had no C
compiler, so `TORCH_DISABLE_NATIVE_JIT=1` + eager attention are set in `run_all.py`; it is a
kernel-selection switch and does not change numerics.

## Files

```
src/
  build_data.py        problem corpus (7 strata) + 49,047-tool catalog
  embed.py             GPU sentence-encoder index, two views (name / description)
  retrieve_context.py  8 nearest real tools per problem -> GAP_FORCED context
  llm.py               cached, retrying OpenRouter + Cohere client
  elicit.py            E1: 7 models x problems x 2 conditions
  match.py             E2: threshold calibration + rectangular matching
  audit.py             E3: adversarial existence audit (falsification test)
  rate.py              E6: blind two-judge utility rating  [implemented, NOT RUN - judge throttled]
  taxonomy.py          classify the unmatched residual     [implemented, NOT RUN - judge throttled]
  local_judge.py       local GPU second-opinion judge + agreement validation
  converge.py          E4/E5: convergence vs permutation null + demand map
  analyze.py           statistics, Holm correction, figures
  run_all.py           pipeline driver

results/
  corpus.json          the problems
  catalog.jsonl        the 49,047 real tools
  proposals.jsonl      raw elicited specs
  matches.jsonl        per-proposal matching verdicts + nearest real tools
  calibration.json     threshold calibration curve
  concepts.json        clustered tool concepts (the demand map)
  build_these.json     high-convergence / low-coverage concepts
  audit.json           existence-audit verdicts (novel arm; control arm not collected)
  local_judge_validation.json   second-opinion judge attempt (degenerate — see REPORT.md 4.3)
  analysis.json        all statistics

figures/               fig1 coverage, fig2 convergence+demand, fig3 categories+quality
```

## Data sources

Problems: WildChat-1M, WildBench v2, ToolQA, τ-bench, GSM8K, MATH-500, HumanEval (MMLU-Pro and
SWE-bench Verified were cut when the API budget ran out — see planning.md, D1).
Catalog: ToolEnv2404/StableToolBench (RapidAPI, 49 categories), MCPToolBench++, Gorilla APIBench.
