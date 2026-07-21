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
   nearest real tools* and is instructed to default to "it already exists" — **with a covered-arm
   control**, so the judge's false-positive rate is measured rather than assumed.
4. **A causal test of what the residual actually measures.** We rebuild the catalog with 10,535 real
   *non-web-API* tools (Python stdlib, the scientific stack, CLI binaries, BFCL/τ-bench/MetaTool,
   CRAFT/CREATOR libraries, local models) holding proposals, encoder, retrieval views and threshold
   fixed — and then adversarially audit every proposal that flips.

## Scale

**7 LLMs / 6 model families × 247 problems × 2 conditions → 3,944 proposed tools**, matched against
**49,047 real existing tools** (RapidAPI/ToolEnv 49 categories, MCPToolBench++, Gorilla APIBench) —
and, in session 2, against an extended catalog of **59,582** (+10,535 real non-web-API tools) and a
sensitivity catalog of **78,041**. Plus 689 local-GPU judge adjudications across four arms.

## Key findings

- **92.2% of what LLMs ask for already exists** (95% CI 91.3–93.0). The "most cases will be obvious"
  intuition is confirmed decisively. Threshold calibrated on labelled catalog pairs (τ = 0.775,
  TPR 0.98 / FPR 0.04, Youden J = 0.95) — not guessed.
- **Models are bad at spotting gaps.** Shown the 8 nearest real tools and explicitly asked for
  something they don't cover, **93.6%** of proposals *still* already existed — worse than asking
  freely (90.8%).
- **The residual is real but ~5× smaller than it first looks: 7.8% → 3.5% → ~1.5–3.4%.** Adding
  real non-web-API tools to the catalog absorbs **179 of the 307** "novel" proposals (McNemar
  p = 2.9 × 10⁻⁴⁰; 79.3% of those flips survive a second adversarial audit). Running the covered-arm
  **control** shows the judge calls already-matched proposals novel 22.2% of the time; correcting for
  that puts novelty at **3.4%** (original catalog) / **1.5%** (extended). A blind classification finds
  **42% of the remainder is subsumable by a plain code interpreter**.
- **The residual is neither junk nor better — it's indistinguishable.** A blind judge rated matched
  and unmatched proposals equally on all four dimensions (all p ≥ 0.25) and would fund 63% vs 64%.
  So there is no quality signal telling you which leftovers are the good ones.
- **Novelty numbers are strongly judge-dependent.** Two held-out judges, identical evidence, same 132
  items: 93.9% vs 56.1% novel — **Cohen's κ = 0.16**. Treat any single-judge novelty figure in this
  literature (including our session-1 one) as an interval spanning tens of points.
- **Independent models converge massively — on obvious tools.** Cross-family agreement 0.903 vs a
  permutation null of 0.460 (z = 58, p < 0.005). But breadth and catalog coverage are uncorrelated
  (ρ = 0.15, p = 0.09), so convergence flags *consensus*, not *gaps*. 3,944 proposals → 267 concepts
  (14.8× compression).
- **Main negative result, now demonstrated causally: novelty measures your catalog, not unmet need.**
  Novelty was *highest* on HumanEval (19.0%) — supposedly tool-saturated — and *lowest* on tool-native
  ToolQA/τ-bench (1.2%); by type, `code_execution` 25.4% unmatched vs `web_browsing` 0.0%. **We
  pre-registered the opposite prediction.** Changing only the catalog reproduces the predicted
  collapse exactly: HumanEval 19.0% → 5.2%, `code_execution` 25.4% → 11.7%, and the spread across
  corpora falls from 0.178 to 0.047. All three pre-registered predictions (P1–P3) hold.
- **What does work: demand-vs-supply ratios.** LLMs ask for Search / Science / Education / Text-Analysis
  capabilities ~6× more than the real catalog supplies them; Sports (15.3% of catalog, 1.1% of demand)
  and Cryptography are over-supplied ~14–18×. No novelty judgement required.
- **Abstention varies ~70 points across models** — Llama-4-Maverick says "no tool needed" 1.1% of the
  time, Qwen3-235B 80.4%. This dwarfs every other between-model difference.

**Bottom line:** spec-level elicitation is cheap and produces well-formed, high-consensus specs, but
it is a weak *discovery* instrument for what to build. Its useful output is the demand/supply
comparison, not the novel tail.

Caveats that matter: session 1's three biggest gaps (audit control arm, blind utility rating,
residual taxonomy) are now **closed** — but they were replaced by a larger one, judge
irreproducibility (κ = 0.16). Both hosted API budgets were exhausted before session 2, so the
proposal set is frozen and all session-2 work is re-analysis plus local-GPU judging. See REPORT.md §6.

## Reproducing

```bash
uv venv && source .venv/bin/activate
uv add numpy pandas matplotlib scipy scikit-learn openai datasets rank_bm25 tenacity sentence-transformers

export OPENROUTER_KEY=...   # 7 proposer models
export COHERE_API_KEY=...   # held-out judge models

python src/run_all.py       # session 1: every stage is cached and resumable

# session 2 -- no API keys needed, GPU only (~1 h on 2x A6000)
python src/build_catalog_ext.py   # build the non-web-API catalog extension
python src/match_ext.py           # E7: catalogs A / B / C
python src/judge_local.py         # audit (both arms), blind rating, taxonomy
python src/audit_flips.py         # E7b: audit the flips
python src/analyze_e7.py          # statistics + fig5/fig6
```

Single stages: `python src/run_all.py match analyze`.

Session 2 needs **no API keys** — it re-analyses the frozen proposal set and runs a local judge, so
it reproduces exactly (greedy decoding, seed 42). `src/match_ext.py` asserts that τ matches the
stored session-1 calibration, and condition A reproduces session 1's coverage to 4 decimal places
(0.9222, 307 novel) as an end-to-end check.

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
  audit.py             E3: adversarial existence audit (falsification test) -- prompts
  rate.py              E6: blind utility rating -- prompts + rubric
  taxonomy.py          classify the unmatched residual -- prompts + class definitions
  local_judge.py       session-1 local judge attempt (Mistral-7B; degenerate, reported as such)
  converge.py          E4/E5: convergence vs permutation null + demand map
  analyze.py           statistics, Holm correction, figures
  run_all.py           pipeline driver

  -- session 2 --
  build_catalog_ext.py builds the 28,994-tool extension (stdlib, pydata, CLI, BFCL, tau-bench,
                       ToolQA, MetaTool, CRAFT/CREATOR, local models, +synthetic FC arm)
  match_ext.py         E7: re-match all proposals under catalogs A / B / C, everything else fixed
  judge_local.py       Mistral-Small-24B on 2xA6000: audit BOTH arms, blind rating, taxonomy;
                       validates itself against the hosted judge before any result is claimed
  audit_flips.py       E7b: adversarially audits every novel->covered flip (the check on E7)
  analyze_e7.py        session-2 statistics + fig5/fig6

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

figures/               fig1 coverage, fig2 convergence+demand, fig3 categories+quality,
                       fig4 funnel+taxonomy, fig5 catalog composition (E7), fig6 judged arms
```

## Data sources

Problems: WildChat-1M, WildBench v2, ToolQA, τ-bench, GSM8K, MATH-500, HumanEval (MMLU-Pro and
SWE-bench Verified were cut when the API budget ran out — see planning.md, D1).
Base catalog: ToolEnv2404/StableToolBench (RapidAPI, 49 categories), MCPToolBench++, Gorilla APIBench.
Extended catalog (session 2): Python 3 stdlib, NumPy/pandas/SciPy/scikit-learn/SymPy/NetworkX/Pillow/
Matplotlib, installed PATH binaries, BFCL v3, τ-bench, ToolQA, MetaTool plugins, CRAFT, CREATOR,
HuggingGPT/TaskBench/EasyTool — plus ToolACE and Hermes Function-Calling as a labelled
*synthetic-schema* sensitivity arm, kept out of the primary comparison.
