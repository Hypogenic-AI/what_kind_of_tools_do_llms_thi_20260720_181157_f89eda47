# What kind of tools do LLMs think will solve problems?

**Sessions:** 2026-07-20 (elicitation + primary analysis) · 2026-07-21 (catalog-composition test,
audit control arm, blind rating, taxonomy)
**Code:** `src/` · **Data & statistics:** `results/` · **Figures:** `figures/`
**Pre-registered design and all deviations:** [planning.md](planning.md)

---

## 1. Executive Summary

**Question.** An LLM's interface to a tool is just text — a name, a description, arguments, returns.
So we can ask a model what tool it would reach for *without building anything*, and read the answers
as a demand signal. Do models ask for things that already exist? Do they come up with ideas we
haven't had? Can this tell us what is worth building?

**What we did.** We elicited tool *specifications* (not code) from **7 LLMs spanning 6 independent
model families** for **247 problems** drawn from five deliberately heterogeneous corpora, under two
conditions (free-form, and "propose something the 8 real tools we just showed you don't cover").
That produced **3,944 proposed tools**, which we matched against a catalog of **49,047 real,
existing tools** (RapidAPI/ToolEnv, MCPToolBench++, Gorilla APIBench) using a three-view,
threshold-calibrated, **rectangular** matcher that deliberately preserves proposals matching
nothing — the quantity prior work discards.

**Headline findings.**

1. **The user's intuition is right, and stronger than expected: 92.2% of proposals already exist**
   (95% CI 91.3–93.0). The "most cases will be obvious" hypothesis is confirmed decisively.
2. **The unmatched residual is small, and smaller than it first looked: 7.8% → 3.5% → ~1.5%.**
   Against the original web-API catalog, 307 proposals (7.8%) matched nothing. Session 2 tested the
   explanation directly (§4.7): adding **10,535 real non-web-API tools** — Python stdlib, the
   scientific-Python API, installed CLI binaries, BFCL/τ-bench/ToolQA/MetaTool schemas, CRAFT and
   CREATOR tool libraries, HuggingGPT's local model pool — with the proposals, encoder, views and
   threshold all held fixed, cuts the residual to **3.5%** (McNemar p = 2.9 × 10⁻⁴⁰), or **4.2%**
   after adversarially auditing every flip. Running the **covered-arm control** the first session
   never got to (§4.8) shows the judge calls *already-matched* proposals novel 22.2% of the time, and
   correcting for that false-positive rate puts true novelty at **3.4% (original catalog) / 1.5%
   (extended)**. The residual is real but roughly **5× smaller** than the headline number, and most
   of what looked novel was a gap in the *catalog*, not in the world.
3. **Independent models converge on the same tools far above chance** — cross-family agreement 0.903
   vs a permutation null of 0.460 (z = 58, p < 0.005 after Holm correction); 0.933 vs 0.423 under
   the gap-forced condition. 3,944 proposals compress to **267 concepts (14.8×)**, squarely inside
   ToolLibGen's 15–25× band.
4. **But convergence is almost useless as a build signal**, because it is not dissociable from
   what already exists in the way we hoped: models converge overwhelmingly on *obvious, already-built*
   tools. Concept breadth and catalog coverage are essentially uncorrelated (Spearman ρ = 0.15,
   p = 0.09), so convergence does not point at gaps — it points at consensus.
5. **The most important negative result: novelty tracks the shape of your catalog, not unmet need —
   and session 2 confirmed this causally rather than by inference.** Under the original catalog,
   novelty was *highest* on HumanEval (19.0%) — a domain the literature calls tool-saturated — and
   *lowest* on tool-native ToolQA/τ-bench (1.2%); by tool type, `code_execution` 25.4% and
   `verification_checking` 15.6% versus `data_access` 0.9% and `web_browsing` 0.0%. Manipulating only
   the catalog reproduces exactly the predicted collapse: HumanEval 19.0% → 5.2%, `code_execution`
   25.4% → 11.7%, `computation` 10.0% → 2.2%, and the spread across corpora falls from 0.178 to
   0.047. All three pre-registered predictions (P1–P3, planning.md §Session 2) hold.
6. **The residual is neither junk nor better — it is indistinguishable.** A blind judge, never told
   which arm an item came from, rated matched and unmatched proposals equally on all four dimensions
   (grounded 4.40 vs 4.41, specific 4.47 vs 4.48, implementable 4.40 vs 4.34, useful 3.88 vs 4.12;
   all p ≥ 0.25) and would fund 63% vs 64% of them. **H6 is answered, and answered null.** A blind
   classification of the residual puts **42% as subsumable by a plain code interpreter** and 26% as
   outright trivial primitives.
7. **Models are terrible at knowing what's missing.** Shown the 8 nearest real tools and explicitly
   asked for something not covered, **93.6% of what they proposed still already existed** — barely
   better than the free-form condition (90.8%).
8. **Abstention varies ~70 points across models** (Llama-4-Maverick 1.1% → Qwen3-235B 80.4% answer
   "no tool needed"). This single behavioural axis dwarfs every other between-model difference.
9. **Novelty estimates are strongly judge-dependent, which is itself a warning about this literature.**
   Two held-out judges shown identical evidence disagreed sharply on the same 132 items: Cohere
   command-a-plus called 93.9% novel, Mistral-Small-24B 56.1% (raw agreement 0.64, **Cohen's κ = 0.16**).
   Any single-judge novelty number in this area should be read as an interval spanning tens of points.

**Practical answer.** Spec-level elicitation is cheap and produces well-formed, high-consensus tool
specs — but as a *discovery* instrument for what to build it is weak, and session 2 makes the case
stronger than session 1 could. Roughly 92% of what comes back exists outright; of the remainder, more
than half is absorbed the moment you count non-web-API tooling, ~22% of what a judge calls novel is a
judge false positive, and 42% of what survives is subsumable by a code interpreter. What is left —
on the order of **1–4% of proposals** — is real but small, and no better rated than the obvious
majority. The genuinely useful output is not the novel tail but the **demand-vs-supply comparison**:
LLMs ask for Search, Science, Education and Text-Analysis capabilities at ~6× the rate the real
catalog supplies them, while Sports and Cryptography APIs are over-supplied by a factor of ~14–18.
That comparison needs no novelty judgement at all, and is therefore immune to every failure mode
above.

---

## 2. Research Question & Motivation

**Hypothesis (as submitted).** *"LLMs are mostly used in conjunction with tools… without actually
creating a given tool, we can see what tools LLMs would reach for to solve problems… Most cases will
be obvious, but will LMs come up with neat ideas we wouldn't have thought of? Can we use this to
figure out what tools are worth making?"*

The premise is empirically established: Hsieh et al. (2308.00675) showed **tool documentation alone
suffices for zero-shot tool use**, and ToolEmu (2309.15817) had GPT-4 emulate 311 tools from spec
alone, 7 of which have no public API at all. If the model reasons over the *spec*, we can elicit the
spec without the implementation.

**The gap.** In the literature (see `literature_review.md`), elicited tools appear in exactly three
roles, none of them as a demand signal:

| Prior work | What it does with imagined tools | Why the novel tail is lost |
|---|---|---|
| **ToolDreamer** (2510.19791) | Generates hypothetical tool descriptions as *retrieval queries* | Matches hypothetical→gold with a **square Hungarian assignment**, forcing every proposal onto some real tool by construction |
| **ToolEmu** (2309.15817) | Emulates tools from spec | Never asks where specs come from |
| **MetaTool** (2310.03128) | Measures tool fabrication | Scores fabrication as *hallucination* (models say "none fits" only 0.9–6.6% of the time vs 96% for humans) |

Nobody has compared an elicited distribution against a measured "what got built" distribution, and
nobody keeps the proposals that match nothing. That residual is exactly what "would LLMs suggest
something we hadn't thought of?" is asking about.

**Our contribution.** (i) A rectangular, threshold-**calibrated** matcher that preserves the
residual; (ii) cross-family convergence, tested against a permutation null that holds each model's
marginal repertoire fixed; (iii) an **adversarial existence audit** as an explicit falsification
test; (iv) the first demand-vs-supply comparison against a real 49K-tool catalog. We report a
substantially **negative** result on the headline idea, which we think is the useful finding.

---

## 3. Experimental Setup

### 3.1 Problem corpus (the demand side)

247 problems, all with complete data from all 7 models in both conditions.

| Stratum | Source | n problems | Role |
|---|---|---|---|
| `wildchat` | WildChat-1M, real user first-turns | 50 | **Key arm** — written with no tool catalog in mind |
| `wildbench` | WildBench v2, real hard user tasks | 49 | Realistic, harder |
| `agentic` | ToolQA + τ-bench task text | 50 | Natively tool-shaped |
| `math` | GSM8K + MATH-500 | 50 | Control: literature says tool-saturated |
| `code` | HumanEval | 48 | Control: tool-saturated |

MMLU-Pro (19/50) and SWE-bench Verified (0/50) were cut when the API budget was exhausted mid-run;
the analysis is restricted to the five complete strata to keep the design balanced
(planning.md, D1).

### 3.2 Tool catalog (the supply side)

**49,047 real, existing tools**: ToolEnv2404/StableToolBench (47,364 RapidAPI endpoints across **49
categories**), Gorilla APIBench (1,589), MCPToolBench++ (94). API-Bank was deliberately **excluded**
— its APIs were themselves invented by an LLM, so counting a proposal as "already exists" because it
matches an *imagined* API would beg the research question (planning.md, D4).

### 3.3 Elicitation

| Setting | Value |
|---|---|
| Models (6 families) | `gpt-5`, `claude-sonnet-4.5`, `gemini-2.5-pro`, `qwen3-235b-a22b`, `kimi-k2-0905`, `deepseek-chat-v3.1`, `llama-4-maverick` |
| Temperature | 0.7 (>0 required: the convergence analysis needs the sampling distribution) |
| max_tokens | 5,000 (at 1,800, gpt-5 returned empty strings 100% of the time — its reasoning tokens consume the budget) |
| Output | Forced JSON: `thought / name / description / arguments / returns / failure_modes / category / why_not_llm_alone` |
| Conditions | **UNCONSTRAINED** (propose 1–3 tools) and **GAP_FORCED** (shown the 8 nearest real tools; propose something they don't cover) |
| Abstention | Both prompts explicitly permit `{"tools": []}` and state it is a good answer |

The spec-not-code choice matches the ecosystem: **63.8% of published agent skills are prose
instructions and only 13.6% executable** (2607.09065). GAP_FORCED converts MetaTool's fabrication
failure mode into a deliberate instrument.

### 3.4 Matching: the methodological core

Three views, combined by a **union** rule (covered if *any* fires) — deliberately biased *against*
novelty, so the headline novelty estimate is conservative:

1. dense **description** view, 2. dense **name** view (CRAFT: ablating the function-name view costs
most), 3. **BM25** lexical.

Encoder: `Qwen3-Embedding-0.6B` on GPU (ToolDreamer used Qwen3-8B for the same job).

**The threshold is calibrated, not guessed.** Guessing (e.g. 0.8) would make the headline number an
artifact of an arbitrary constant. We build labelled pairs from catalog structure we already trust —
**positives** = two endpoints of the same RapidAPI product, **negatives** = two tools from different
top-level categories (4,000 each) — and pick τ by Youden's J:

| | τ | TPR | FPR | Youden J | pos mean sim | neg mean sim |
|---|---|---|---|---|---|---|
| Dense | **0.775** | 0.984 | 0.036 | **0.948** | 0.949 | 0.520 |
| BM25 | 48.2 | 0.956 | 0.072 | — | — | — |

The two populations separate cleanly (Fig 1b), which is the main evidence that the matcher is
measuring what we intend.

### 3.5 Adversarial existence audit (the falsification test)

A held-out judge (**Cohere `command-a-plus-05-2026`** — *not* one of the seven proposers, so it has
no stake in what it grades) sees each unmatched proposal **together with its 14 nearest real catalog
tools** and is told its **default answer must be "exists"**, that it may only say "novel" if it can
name a specific capability none of the neighbours provide, and that a rename/merge/thin wrapper
counts as "exists". Survival is therefore a **lower bound** on novelty.

### 3.6 Session 2 setup — extended catalog and local judge

By session 2 **both hosted API budgets were exhausted** (OpenRouter: *"Key limit exceeded (total
limit)"*; OpenAI: `insufficient_quota`). No new elicitation was therefore possible and the proposal
set is frozen at the 3,944 specs from session 1. Everything in §4.7–§4.9 is either a re-analysis of
those frozen proposals against a different catalog, or a judged arm re-run locally on GPU.

**Extended catalog** (`src/build_catalog_ext.py`, `results/catalog_ext.jsonl`). 28,994 entries after
deduplication against the base catalog and against itself:

| Source | n | What it is |
|---|---|---|
| `pydata` | 4,248 | public API of numpy, pandas, scipy, scikit-learn, sympy, networkx, PIL, matplotlib |
| `bfcl` | 1,997 | Berkeley Function Calling Leaderboard function schemas |
| `stdlib` | 1,653 | public callables of ~100 Python standard-library modules |
| `created` | 1,027 | CRAFT and CREATOR generated tool libraries (executable, paper-validated) |
| `cli` | 735 | installed PATH binaries, described from `--help` |
| `localmodel` | 647 | HuggingGPT's model pool, TaskBench, EasyTool — models invoked locally |
| `agentic` | 228 | τ-bench, ToolQA, MetaTool plugins |
| *`fcdata`* | *18,459* | *ToolACE + Hermes schemas — **LLM-synthesised**, sensitivity arm C only* |

The split matters. `fcdata` is excluded from the primary comparison for the same reason session 1
excluded API-Bank (deviation D4): counting a proposal as "already exists" because it matches an
*imagined* API begs the research question. The other 10,535 are tools that can be called today.

**Local judge.** Mistral-Small-24B-Instruct-2501, bf16 across 2×A6000, greedy decoding, batched.
Still held out (Mistral is not a proposer family), and deliberately the same family as session 1's
degenerate Mistral-7B judge so that family is held fixed and only scale varies. Prompts are imported
verbatim from `audit.py` / `rate.py` / `taxonomy.py` — only the transport changed. Reliability is
measured before anything is claimed: agreement with the hosted judge on the 132-item overlap, arm
discrimination by Fisher exact, and a non-degeneracy floor (§4.8).

### 3.7 Cost and compute

Session 1: 7 models × 247 problems × 2 conditions ≈ 3.5K elicitation calls (~$100 OpenRouter, which
is what exhausted the key) plus 132 audit calls. Session 2: **$0** — 689 local judge generations
(270 audit + 120 rating + 120 taxonomy + 179 flip audit) at ~0.5 items/s, ≈ 45 min on 2×A6000, plus
29K catalog encodes. Embeddings: ~78K catalog + 8K proposal encodes on one RTX A6000, ~15 min. All
LLM calls and embeddings are cached; `python src/run_all.py` is resumable. Seeds fixed at 42
throughout.

---

## 4. Results

### 4.1 H1 — LLMs produce well-formed tool specs (confirmed)

| Metric | Value |
|---|---|
| Responses analysed | 3,458 |
| JSON parse + field validity | **96.6%** |
| Proposals produced | **3,944** |
| Tools per response | 1.18 |
| Distinct-name ratio | 0.831 (no collapse onto a few generic names) |
| Rejection reasons | unparseable 118, placeholder 16, missing field 15 |

**Abstention is the largest between-model difference in the entire study** (Fig 4b):

| Model | P("no tool needed") | 95% CI |
|---|---|---|
| llama4-maverick | 0.011 | 0.005–0.026 |
| deepseek-3.1 | 0.027 | 0.016–0.045 |
| claude-4.5 | 0.064 | 0.045–0.088 |
| gemini-2.5 | 0.072 | 0.052–0.099 |
| kimi-k2 | 0.122 | 0.095–0.156 |
| gpt-5 | 0.266 | 0.229–0.307 |
| **qwen3-235b** | **0.804** | 0.766–0.838 |

Pooled abstention is 18.7% (unconstrained) / 20.8% (gap-forced) — far above MetaTool's 0.9–6.6%,
but that comparison is not apples-to-apples: we *explicitly offer* the empty-list option and endorse
it, whereas MetaTool tests whether models volunteer it. The 70-point spread means any single-model
study of "do LLMs know when no tool fits" would reach a conclusion determined by model choice.

### 4.2 H2 — "Most cases will be obvious" (strongly confirmed)

**Coverage = 92.2%** (95% CI 91.3–93.0), n = 3,944. Novel residual **7.8%** (307 proposals).

All three views contribute: description 84.3%, name 47.6%, BM25 52.3%.

| Condition | n | Coverage | Novel |
|---|---|---|---|
| UNCONSTRAINED | 1,955 | 0.908 | 0.092 |
| **GAP_FORCED** | 1,989 | **0.936** | 0.064 |

**The gap-forced result is the sharpest single finding.** Models were shown 8 real tools and asked
for something those did not cover. They still proposed already-existing tools **93.6%** of the
time — *more* often than when asked freely. Being told what exists does not help a model find what
is missing. Examples of gap-forced proposals and what they actually matched:

| Proposed (as "not covered") | Nearest real tool | sim |
|---|---|---|
| `arithmetic_calculator` | Maths Made Easy.Arithmatic | 0.96 |
| `polygon_area_calculator` | CipherCircuit Math Assistant.Area of a Trapezoid | 0.88 |
| `angle_relationship_calculator` | PointCalculation.Angle | 0.88 |
| `narrative_voice_analyzer` | Quick NLP.Readability Score | 0.85 |

**Threshold sensitivity** (Fig 1c). The novelty rate is monotone in τ, rising from ~0 at τ = 0.5 to
0.45 at τ = 0.95. At the calibrated τ = 0.775 it is 0.078. Matches are not uniformly comfortable:
mean best-dense similarity among covered proposals is 0.856, but 22.5% sit within 0.05 of τ and only
23.4% exceed 0.90 — so a minority of "covered" verdicts rest on semantically-related-but-possibly-
functionally-inadequate matches (see Limitations).

### 4.3 H3 — The residual survives adversarial audit (confirmed, with a caveat)

| Metric | Value |
|---|---|
| Unmatched proposals audited | 132 |
| **Confirmed novel by the adversarial judge** | **93.9%** (CI 88.5–96.9) |
| Judged coherent, implementable specs | **100%** |
| **Audit-adjusted novel rate** | **7.3%** (CI 6.9–7.5) |

Survival by proposing model: 0.75–1.00 (no evidence the judge favours any proposer). By corpus:
`wildchat`/`wildbench`/`agentic` 1.00, `math` 0.94, `code` 0.81 — the code stratum's "novelty" is
the least real, consistent with §4.5.

**Caveat (session 1's main weakness — now resolved, and the resolution changes the number).** The
pre-registered **covered-arm control did not complete** here: the judge API rate-limited to ~1
call/minute mid-run. Session 2 completed both arms with a local judge (§4.8). The control turns out
to matter a great deal: the judge calls *already-matched* proposals novel 22.2% of the time, so
93.9% is not a precision estimate, and a second held-out judge put novel-arm survival at 56.1% on
these same items rather than 93.9%. **Read the 93.9% in this section as one judge's verdict, and
§4.8's audit-adjusted 3.4% as the study's actual novelty estimate.**

**A second-opinion judge was attempted and failed — informatively.** To escape the rate limit we ran
a local GPU judge (Mistral-7B-Instruct-v0.3, also held out from the proposer pool) on the same 132
proposals (`src/local_judge.py`, `results/local_judge_validation.json`). It parsed 100% of the time
and answered **"exists" for 132/132** — raw agreement 0.061, **Cohen's κ ≈ 0**. The 7B model does not
adjudicate; it simply complies with the prompt's instructed default. Two consequences:

* We have **no independent corroboration** of the Cohere verdicts, so the caveat above stands.
* But it does demonstrate that the audit prompt's pull toward "exists" is **strong** — strong enough
  to saturate a weaker model completely. The stronger judge returning "novel" 93.9% of the time is
  therefore answering *against* the prompt's bias, which supports rather than undermines the finding.

Judge capability is evidently a prerequisite here, not an interchangeable component.

### 4.4 H4 — Convergence is real but does not point at gaps

| Condition | Observed | Permutation null | z | p (Holm) |
|---|---|---|---|---|
| UNCONSTRAINED | **0.903** ± 0.161 | 0.460 ± 0.008 | 58.4 | 0.0099 |
| GAP_FORCED | **0.933** ± 0.124 | 0.423 ± 0.008 | 65.7 | 0.0099 |

The null permutes proposals across problems *within corpus and within model*, preserving each
model's marginal repertoire and destroying only problem-specific fit — so the excess is attributable
to models genuinely reading the problem, not to everyone always proposing `web_search`. (p is floored
at 1/201 by the number of permuted datasets.) Consolidation: **3,944 → 267 concepts, 14.8×**.

**But convergence is not a build signal.** Breadth (how many independent families want a concept)
and catalog coverage are essentially uncorrelated: **Spearman ρ = 0.145, p = 0.093** (n = 136
concepts with ≥3 members). Rather than the hoped-for dissociation revealing broadly-wanted-but-
unbuilt tools, Fig 2b shows the top-right of the demand map is *crowded*: the concepts all 7 families
converge on are the ones the catalog already covers ~100%.

| Concept | families | problems | coverage |
|---|---|---|---|
| `arithmetic_calculator` | 7 | 43 | 1.00 |
| `text_summarizer` | 7 | 36 | 1.00 |
| `academic_literature_search` | 7 | 23 | 1.00 |
| `translate_text` | 7 | 20 | 1.00 |
| `numerical_root_finder` | 7 | 23 | 0.98 |

Only **1** concept passes a strict "≥4 families AND ≤34% coverage AND ≥2 problems" filter. We
therefore report a *ranked* buy-list (priority = families × log(1+problems) × (1−coverage)) rather
than a hard threshold:

| Concept | category | families | problems | coverage | priority |
|---|---|---|---|---|---|
| `python_doctest_runner` | verification | 4 | 11 | 0.44 | 5.52 |
| `execute_python_code` | code execution | 7 | 49 | 0.80 | 5.44 |
| `bracket_validator` | verification | 6 | 2 | 0.31 | 4.53 |
| `monitor_command_execution` | verification | 5 | 2 | 0.57 | 2.35 |
| `dataframe_manipulator` | computation | 6 | 2 | 0.62 | 2.54 |
| `ntstatus_decoder` | domain specialist | 3 | 1 | 0.00 | 2.08 |

Note what this list is: mostly **sandboxed execution and verification**, plus small computational
primitives. It is not a list of exotic new products.

### 4.5 H5 — Novelty tracks the catalog, not unmet need (prediction inverted)

χ² = 164.6, Cramér's V = 0.204, Holm-adjusted p < 0.001.

| Corpus | n | Novel rate | 95% CI |
|---|---|---|---|
| **code** (HumanEval, "saturated" control) | 553 | **0.190** | 0.159–0.225 |
| wildbench | 1,063 | 0.098 | 0.081–0.117 |
| wildchat | 928 | 0.071 | 0.056–0.089 |
| math (control) | 563 | 0.039 | 0.026–0.058 |
| **agentic** (ToolQA/τ-bench) | 837 | **0.012** | 0.007–0.022 |

**We predicted the opposite.** Our pre-registered H5 said novelty would be *higher* on open-ended
real-user corpora and *lower* on tool-saturated benchmarks. It is highest on HumanEval and lowest on
the tool-native corpus. The per-category breakdown (Fig 3b) explains why:

| Proposed tool category | n | Coverage | Novel |
|---|---|---|---|
| code_execution | 213 | 0.746 | **0.254** |
| verification_checking | 327 | 0.844 | 0.156 |
| computation | 1,217 | 0.900 | 0.100 |
| domain_specialist | 750 | 0.944 | 0.056 |
| search_retrieval | 369 | 0.962 | 0.038 |
| data_access | 791 | 0.991 | 0.009 |
| web_browsing | 43 | 1.000 | 0.000 |

The catalog is a catalog of **web APIs**. Anything shaped like a web API is covered ~99–100%.
Anything shaped like *code execution* or *verification* has nowhere to match, so it scores as novel.
HumanEval elicits code-shaped tools; ToolQA/τ-bench elicit API-shaped tools. **The "novelty" metric
is measuring the boundary of the reference catalog at least as much as it measures unmet need.**

Manual inspection of the residual confirms it contains two very different populations:

* **Trivial primitives**, mostly from HumanEval — `substring_search`, `is_palindromic_list`,
  `sign_product`, `filter_integers_in_range`, `list_accumulate`. One-line Python. "Unmatched" only
  because no RapidAPI service wraps them; a code interpreter already subsumes them entirely.
* **Genuine composite capabilities** — `ski_motion_kinematics_analyzer` (CV analysis of skiing video
  extracting turn-phase kinematics), `fpga_design_synthesizer`, `python_tkinter_runner` (sandboxed
  execution with a virtual display), `recurrence_dependency_analyzer`, `pandemic_policy_evaluator`,
  `feminist_theory_tracer`, `support_alignment_checker` (validates a reflection draft against
  collected interview evidence).

The second group *is* the "neat ideas we wouldn't have thought of" the hypothesis asked about. They
exist, they are coherent, and they are a small minority. A systematic LLM-judged taxonomy of this
split was designed (`src/taxonomy.py`) but could not be run (§6).

### 4.6 Demand vs supply — the most actionable output

Comparing the elicited distribution against the 49-category RapidAPI supply distribution (both
restricted to the same category universe):

| Category | Demand share | Supply share | log(D/S) |
|---|---|---|---|
| **Search** | 0.047 | 0.006 | **+1.97** |
| **Science** | 0.037 | 0.005 | **+1.90** |
| **Education** | 0.141 | 0.021 | **+1.89** |
| **Text_Analysis** | 0.052 | 0.009 | **+1.79** |
| AI / Machine Learning | 0.043 | 0.013 | +1.20 |
| … | | | |
| News_Media | 0.007 | 0.040 | −1.71 |
| Energy | 0.000 | 0.004 | −2.44 |
| **Sports** | 0.011 | **0.153** | **−2.65** |
| **Cryptography** | 0.000 | 0.006 | **−2.91** |

15.3% of the real catalog is Sports APIs; they attract 1.1% of demand. Education attracts 14.1% of
demand against 2.1% of supply. This comparison needs no novelty judgement at all — it only needs the
elicited distribution and a catalog — and is, in our view, the part of the method that actually works.

### 4.7 H7 — The residual is mostly catalog composition (E7, session 2)

§4.5 *inferred* that the novel residual measures the catalog's shape. E7 tests it by manipulating
exactly that variable. The 3,944 proposals, the encoder, both retrieval views, the union rule and
τ = 0.775 are all held fixed; only the catalog changes. Condition A reproduces session 1 exactly
(0.9222 coverage, 307 novel), which doubles as an end-to-end reproducibility check.

| Condition | Catalog | Residual | 95% CI |
|---|---|---|---|
| **A** base (web APIs) | 49,047 | **7.78%** | 6.99–8.66 |
| **B** + real non-web-API tools | 59,582 | **3.52%** | 2.99–4.15 |
| **C** + synthetic FC schemas *(sensitivity only)* | 78,041 | **1.62%** | 1.27–2.07 |

**179 of the 307 "novel" proposals already existed**, McNemar p = 2.9 × 10⁻⁴⁰. What absorbed them:
BFCL function schemas 50, scientific-Python 47, Python stdlib 29, agent tool sets 27, CRAFT/CREATOR
libraries 18, CLI binaries 7, local models 1.

All three pre-registered predictions hold:

| Prediction | Result |
|---|---|
| **P1** residual falls well below 7.8% | ✓ 7.78% → 3.52%, non-overlapping CIs |
| **P2** the code-shaped categories stop dominating | ✓ `code_execution` 25.4% → 11.7%; `computation` 10.0% → 2.2%; `verification_checking` 15.6% → 9.2% |
| **P3** the corpus effect flattens | ✓ HumanEval 19.0% → 5.2%; corpus spread 0.178 → 0.047 |

**E7b — auditing the flips (the falsification test for E7).** Adding 10,535 entries also adds 10,535
chances of a *spurious* match, and CLI names are short English words. So every one of the 179 flips
was re-audited with the same adversarial prompt, showing the judge the neighbours from catalog B
that caused the flip. **79.3% of flips are confirmed** (CI 72.8–84.6). Confirmation is highest where
the match is substantive (stdlib 93%, agent tools 93%, BFCL 78%, scientific-Python 72%) and lowest
exactly where predicted — **CLI 43%** (`vocal_technique_normalizer` → the `normalizer` binary;
`canon_consistency_checker` → the `timeport` plugin). Crediting only confirmed flips gives an
**audit-corrected residual of 4.18%** under catalog B, versus 7.78% under A. E7 survives its own
adversarial check.

Examples of genuine absorptions, which convey the character of the effect better than the rates do:

| Proposal (called "novel" in session 1) | Already exists as |
|---|---|
| `compute_xor_subarray_set_bit_counts` | `numpy.bitwise_count` |
| `clustering_evaluator` | `sklearn.metrics.silhouette_samples` |
| `cluster_entities` | `sklearn.cluster.DBSCAN` |
| `python_code_tracer` | `dis.distb` |
| `check_and_reassemble_split_archive` | `shutil.make_archive` |
| `initiate_return` | τ-bench `modify_pending_order_payment` |

### 4.8 The audit control arm, at last (E3 completed, session 2)

Session 1's single biggest weakness was that the covered-arm control never ran. A local
Mistral-Small-24B judge (held out from the proposer pool; batched on 2×A6000, so no rate limit)
completed both arms on the identical stratified samples.

| Arm | n | Judged "novel" | 95% CI | Coherent |
|---|---|---|---|---|
| novel (matcher says unmatched) | 180 | **56.1%** | 48.8–63.2 | 100% |
| **covered (control)** | 90 | **22.2%** | 14.9–31.8 | 100% |

**The matcher tracks something real:** the arms separate at OR = 4.47, Fisher p = 1.4 × 10⁻⁷. But
the control also shows the judge produces a **22.2% false-novel rate**, so the raw survival figure
over-counts. Correcting by `raw × (s − f)/(1 − f)`:

| Catalog | Raw residual | Audit-adjusted |
|---|---|---|
| A (base) | 7.78% | **3.39%** |
| B (+real non-API) | 3.52% | **1.54%** |

**Judges disagree far more than either judge's CI suggests.** On the 132-item overlap, Cohere called
93.9% novel and Mistral-24B 56.1% — raw agreement 0.636, **Cohen's κ = 0.161**, i.e. barely above
chance. Both are held-out, both saw identical prompts and identical neighbours. Session 1 reported
93.9% ± 4; the honest interval is much wider than that, and we now report the adjusted 3.4% as the
central estimate with the caveat that judge choice moves it by a factor of ~2.

This also resolves the session-1 puzzle about the degenerate Mistral-**7B** judge (0/132 novel,
κ ≈ 0). Holding family fixed and changing only scale removes the degeneracy completely: the 24B model
parses 100%, uses both labels, and discriminates arms at p = 10⁻⁷. **Judge capacity, not judge
family, was the failure.**

### 4.9 H6 — Is the residual any good? (answered: null)

The blind rating (judge sees only the problem and the spec; arms interleaved; never told which is
which) finally ran, n = 118 of 120 parsed.

| Dimension | Novel | Covered | p (Mann–Whitney) | rank-biserial |
|---|---|---|---|---|
| grounded | 4.40 | 4.41 | 0.84 | −0.02 |
| specific | 4.47 | 4.48 | 0.86 | +0.02 |
| implementable | 4.40 | 4.34 | 0.50 | +0.07 |
| useful | 3.88 | 4.12 | 0.25 | −0.12 |
| would_build | 63% | 64% | 0.96 | −0.01 |

**H6's falsification condition was "novel proposals rated substantially less useful ⇒ residual is
junk". That does not happen** — but neither is the residual better. Unmatched proposals are
statistically indistinguishable from matched ones on every dimension. Combined with §4.7, the
picture is coherent: the residual is not low-quality output, it is *ordinary* output that happened
to fall outside a particular catalog. The largest (still non-significant) gap is on `useful`, in the
direction of the covered arm.

**Blind taxonomy of the residual** (n = 120, replacing session 1's by-hand reading):

| Class | Share |
|---|---|
| `domain_specialist` — real domain expertise, no callable service | 38.3% |
| `trivial_primitive` — a few lines of ordinary code | 25.8% |
| `verification_critique` — checks/audits an artifact | 22.5% |
| `code_environment` — needs a real sandbox/runtime/toolchain | 10.8% |
| `data_source` — needs a non-public dataset or feed | 2.5% |

**42% of the residual is judged subsumable by a plain code interpreter**; 58% is judged worth
building. Session 1's informal two-population reading is confirmed by blind classification, with the
"nobody should build this" fraction being roughly a quarter to two-fifths depending on where the line
is drawn.

### 4.10 Figures

| File | Contents |
|---|---|
| `figures/fig1_coverage.png` | (a) novelty by corpus with Wilson CIs; (b) threshold calibration ROC; (c) sensitivity to τ |
| `figures/fig2_convergence_demand.png` | (a) convergence vs permutation null; (b) demand map (breadth × coverage); (c) most under-supplied categories |
| `figures/fig3_categories_quality.png` | (a) what kind of tool is asked for; (b) which categories are missing from the catalog; (c) adversarial audit |
| `figures/fig4_funnel_taxonomy.png` | (a) funnel from 3,944 proposals to actionable gaps; (b) abstention by model; (c) ranked buy-list |
| **`figures/fig5_catalog_composition.png`** | **E7:** (a) residual by catalog condition; (b) corpus effect collapsing; (c) residual by tool type, A vs B; (d) what absorbed the 179 flips |
| **`figures/fig6_judged_arms.png`** | (a) audit with its control arm, both judges; (b) blind utility ratings, novel vs covered; (c) blind taxonomy of the residual |

---

## 5. Analysis & Discussion

**Answering the three questions as posed.**

> *"Most cases will be obvious"* — **Yes, 92.2%.** Confirmed with a calibrated matcher and a
> conservative union rule. Under the gap-forced condition, where models were explicitly told what
> already exists and asked for something else, it was *worse* (93.6%).

> *"Will LMs come up with neat ideas we wouldn't have thought of?"* — **Occasionally, and the
> genuinely neat ones are a minority of a minority of a minority.** Session 1 put the residual at
> 7.8% with 93.9% surviving audit. Session 2 shrank that estimate three times over, each time with a
> control session 1 lacked: counting non-web-API tools removes 179 of the 307 (→ 3.5%, or 4.2% after
> auditing every flip); the covered-arm control shows 22.2% of "novel" verdicts are judge false
> positives (→ ~1.5–3.4%); and blind classification finds 42% of what remains is subsumable by a
> code interpreter. The real neat ideas — sandboxed GUI execution, video-kinematics analysis,
> evidence-alignment checkers — are still there, and they are still coherent, well-formed and rated
> exactly as highly as the obvious majority. But you are sifting a 1–4% tail, and **nothing in the
> elicitation output tells you which items in it are the good ones** — the blind rating found no
> quality signal separating novel from covered at all.

> *"Can we use this to figure out what tools are worth making?"* — **Not the way the hypothesis
> imagines, but yes in a weaker, more useful form.** Two mechanisms fail and one works.
> - **Fails: the novel tail.** Its size is set by your catalog's shape — demonstrated causally in
>   §4.7, not merely inferred: holding everything else fixed and adding non-web-API tools cuts the
>   residual by 58% and collapses the corpus effect from a 0.178 spread to 0.047. And what survives
>   carries no quality signal (§4.9).
> - **Fails: cross-model convergence.** Real and enormous (z = 58), but it concentrates on
>   already-built tools; breadth and coverage are uncorrelated (ρ = 0.15, p = 0.09), so high
>   convergence does not flag gaps.
> - **Works: demand-vs-supply ratios.** Comparing where proposals *land* in an existing catalog
>   against how that catalog is stocked is robust, needs no novelty judgement, and yields
>   actionable, interpretable answers (Search/Science/Education under-served ~6×; Sports
>   over-served ~14×).

**Relation to prior work.** ToolDreamer's square Hungarian assignment forces every proposal onto a
gold tool; our rectangular matcher shows what that discards is only ~8%, and mostly not what you'd
want. That is a mild vindication of ToolDreamer's design choice *for retrieval*, and a reason the
demand-signal framing had gone unclaimed. Against MetaTool: with an explicit, endorsed abstention
option, modern models abstain 18.7–20.8% — but the 70-point between-model spread means the framing
"LLMs fabricate tools" is really a statement about particular models. Our compression ratio (14.8×)
sits at the edge of ToolLibGen's 15–25× band despite a completely different pipeline, which is
reassuring convergent evidence that ~250–300 concepts is the natural granularity of this space.

**Surprises.** (1) The inverted corpus effect (§4.5) — we pre-registered the opposite prediction.
(2) Gap-forcing made models *less* novel, not more. (3) Qwen3-235B's 80% abstention rate; it is not
malfunctioning (98% parse validity) — it simply judges that existing tools suffice. (4) **The
judge-disagreement result (§4.8).** We expected the control arm to either validate or invalidate the
93.9% figure. Instead it did something worse: two competent held-out judges, shown identical
evidence, agreed at κ = 0.16. Novelty adjudication turns out to be far less reproducible than the
tight CIs in this literature (ours included, in session 1) imply.

**A second methodological finding.** Extending a catalog is not a free improvement — it buys coverage
and it buys false positives, and the two must be separated. Adding 10,535 tools flipped 179
proposals, but auditing showed the flips are only 79% genuine, and the failure concentrates exactly
where the name view is weakest: CLI binaries, whose names are short English words, confirmed at 43%
against 93% for stdlib. Any future work that grows a reference catalog to shrink a novelty residual
should audit the flips rather than report the raw delta; we would have overstated E7 by 0.7
percentage points had we not.

**A methodological finding worth recording.** Our first BM25 calibration set the cutoff to the median
score a catalog tool gets when queried with its own text. That is a near-self-match, so the cutoff
came out at ~153 and the BM25 view fired on **0.0%** of proposals — silently contributing nothing to
the union while appearing in the method description. Recalibrating BM25 on the same labelled pairs
as the dense views moved coverage from 86.0% to 92.2%. A retrieval view that never fires is invisible
in aggregate metrics; per-view firing rates should always be reported.

---

## 6. Limitations

*Limitations 1–3 were session 1's three largest, and are now **resolved**; they are kept here with
their resolutions so the record of what was and was not controlled stays visible.*

1. ~~**The audit's control arm is missing.**~~ **Resolved (§4.8).** Both arms completed with a local
   judge. The control shows a 22.2% false-novel rate, and correcting for it drops novelty from 7.8%
   to 3.4% on the original catalog. What replaces this limitation is a **larger** one: the two judges
   agree at only κ = 0.16, so the *judge*, not the control, is now the dominant source of uncertainty
   in every novelty figure in this report.
2. ~~**H6 (blind utility rating) was not run at all.**~~ **Resolved (§4.9), and answered null:** novel
   and covered proposals are statistically indistinguishable on all four dimensions. **This is a null,
   not a demonstration of equivalence.** At n = 118 the minimum difference detectable with 80% power
   ranges from 0.32 rating points (`specific`, pooled SD 0.61) to 0.57 (`useful`, pooled SD 1.10);
   the observed differences are 0.01–0.24, all below their respective floors. A real difference of a
   quarter-point on `useful` — the one dimension that matters most for "worth building" — would not
   have been detected here.
3. ~~**The systematic taxonomy was not run.**~~ **Resolved (§4.9).** Blind classification of 120
   unmatched proposals confirms the informal two-population reading (26% trivial primitives, 42%
   subsumable by a code interpreter). Single judge, single pass — the class boundaries are not
   validated against a second annotator.
4. **Catalog composition dominates the novelty metric.** This was the deepest limitation and is now
   the study's central *finding* (§4.7). But it does not go away with the extended catalog — it only
   moves. "Novel" now means "absent from 59,582 web APIs plus Python plus the CLI plus a handful of
   agent benchmarks", still not "absent from the world". The extended catalog remains
   **conservative** in three known ways: this container's man pages were stripped so only 735 of ~848
   PATH binaries could be described (D9); `toollibgen`'s ~470 MB of generated tool libraries were
   git-LFS stubs and could not be fetched (D12); and the ~11,497 mined agent skills cited in the
   literature review have no public data dump. Each omission means the true residual is *smaller*
   than 3.5%, not larger.
5. **Extending a catalog manufactures false positives as well as coverage.** 20.7% of the 179 flips
   failed adversarial audit, concentrated in CLI matches (57% failed). We correct for this (4.18%
   audit-corrected vs 3.52% raw), but the correction rests on the same single judge whose
   reproducibility limitation 1 flags.
6. **Conditions B and C are not independent of the proposal set in one respect.** BFCL and τ-bench
   appear in both the extended catalog and (for τ-bench/ToolQA) the `agentic` problem corpus. A
   proposal elicited on a τ-bench problem can match a τ-bench tool. This is legitimate — those tools
   genuinely exist — but it means the `agentic` stratum's already-low residual (1.2% → 0.6%) is the
   least informative cell in the design.
7. **Near-threshold matches.** 22.5% of covered proposals sit within 0.05 of τ; some (e.g.
   `quantum_mechanics_calculator` → "Volume of a Sphere", sim 0.78) are semantically related but
   functionally inadequate. Coverage is therefore probably a slight *over*-estimate — which cuts
   against our headline, so the direction is conservative for the "most cases are obvious" claim but
   optimistic for it against the residual.
8. **Two strata lost to budget.** MMLU-Pro (38% collected) and SWE-bench Verified (0%) were dropped
   for balance. We cannot speak to software-repair tooling.
9. **Single elicitation sample per (model, problem, condition)** at temperature 0.7. Within-model
   variance is not separated from between-model variance; the convergence figure mixes both.
10. **The permutation null uses 200 permuted datasets**, flooring p at ~0.005. Effect sizes (z ≈ 58)
   make the conclusion robust regardless.
11. **LLM-as-judge throughout.** Session 2 obtained the second opinion session 1 lacked, and it
   *disagreed* (κ = 0.16). Both judges are held out from the proposer pool, which removes
   self-favouring bias but not shared-pretraining bias, and neither has been validated against
   ground truth — there is none. We now report novelty as a range across judges rather than a point.
12. **No human baseline.** MetaTool's headline contrast is 96% (human) vs 0.9–6.6% (model) on
   knowing a tool is absent. We have no human-annotated sample, so we cannot say how a human
   would score the same 307 unmatched proposals — which is precisely the comparison that would
   settle whether the residual contains ideas *we* wouldn't have had.

---

## 7. Conclusions & Next Steps

**Direct answer.** LLMs asked what tool would solve a problem overwhelmingly ask for tools that
already exist (92.2%), and they do so with striking cross-model consensus (0.90 vs 0.46 null). They
do occasionally propose genuinely novel, coherent capabilities, but the residual is **much smaller
than it first appears and shrinks under every control we added**: 7.8% against a web-API catalog,
3.5% once real non-web-API tools are counted (4.2% after auditing every flip), and ~1.5–3.4% after
correcting for a 22.2% judge false-positive rate — of which a further 42% is subsumable by a plain
code interpreter. What survives is coherent and well-formed, but a blind judge cannot tell it apart
from the obvious majority on any quality dimension. **Elicitation is not, on this evidence, a good
discovery instrument for what to build**, and the two sessions together show why in a way one
session could not: the "novel" signal was measuring the reference catalog, and manipulating the
catalog while holding everything else fixed makes most of it disappear (McNemar p = 2.9 × 10⁻⁴⁰).
Its useful product is the demand-vs-supply ratio: it reliably shows which *categories* of capability
are over- and under-served, at a cost of a few dollars and no engineering.

**Recommended follow-ups, in priority order.**
1. **Establish how reproducible novelty adjudication is at all.** This is now the binding constraint,
   and it displaced the controls that motivated session 2. Two competent held-out judges agreed at
   κ = 0.16 on identical evidence. Before any further work on residual size, run ≥5 judges across
   families plus a human-annotated subsample on the same items and report the *spread*. If judges
   cannot be brought into agreement, "novel tool" is not a measurable construct at this granularity
   and the field's point estimates (ours included) are over-precise.
2. **Push the catalog further and see where the residual asymptotes.** Session 2 stopped at 59,582
   tools and was conservative in three documented ways (no man pages, `toollibgen` behind git-LFS, no
   public agent-skill dump). Fetching those would sharpen the estimate; more importantly, plotting
   residual against catalog size and composition would show whether it converges to a stable floor —
   the number that would actually deserve to be called "unmet need" — or keeps falling.
3. **Validate the demand-vs-supply signal prospectively**: does elevated elicited demand in a
   category predict subsequent real-world tool creation in MCP registries or skill marketplaces?
   That would turn §4.6 from a description into a forecast.
4. **Study abstention directly.** A 70-point spread across frontier models on "does this need a tool
   at all" is a large, under-examined behavioural difference with direct consequences for agent cost
   and reliability.

**Open question raised.** Every mechanism that failed here failed the same way: it measured the
*reference catalog* rather than the *world*. Session 2 turned that from a suspicion into a
measurement — and in doing so replaced it with a harder question. We can now say how much of the
"novel" signal a bigger catalog removes (58%) and how much a control arm removes (a further ~56% of
what is left). What we cannot say is what the *right* catalog is, because no ground-truth inventory
of existing tools exists; and the two judges we asked to substitute for one disagreed at κ = 0.16.
So "what tools are worth building" remains estimable only relative to an inventory nobody has, by an
adjudication procedure that does not yet reproduce. It is a data problem and a measurement problem
before it is a modelling problem.

---

## References

**Prior work.** ToolDreamer (arXiv 2510.19791) · ToolEmu (2309.15817) · MetaTool (2310.03128) ·
Tool Documentation Enables Zero-Shot Tool Usage (2308.00675) · ToolLLM/ToolBench (2307.16789) ·
Gorilla (2305.15334) · CRAFT (2309.17428) · TroVE (2401.12869) · ToolLibGen (2510.07768) ·
RefTool (2505.21413) · Inside the Skill Market (2607.09065) · SoK: Agentic Skills (2602.20867) ·
MCP Tool Descriptions Are Smelly! (2602.14878) · MCPToolBench++ (2508.07575) ·
To Call or Not to Call (2605.00737). Full synthesis: `literature_review.md`.

**Data.** *Problems:* WildChat-1M · WildBench v2 · ToolQA · τ-bench · GSM8K · MATH-500 · HumanEval.
*Base catalog:* ToolEnv2404/StableToolBench · Gorilla APIBench · MCPToolBench++.
*Extended catalog (session 2):* Python 3 standard library · NumPy/pandas/SciPy/scikit-learn/SymPy/
NetworkX/Pillow/Matplotlib · installed PATH binaries · BFCL v3 · τ-bench · ToolQA · MetaTool plugin
set · CRAFT · CREATOR · HuggingGPT/TaskBench/EasyTool · (sensitivity arm) ToolACE · Hermes
Function-Calling.

**Models.** GPT-5, Claude Sonnet 4.5, Gemini 2.5 Pro, Qwen3-235B-A22B, Kimi-K2-0905,
DeepSeek-V3.1, Llama-4-Maverick (proposers, via OpenRouter); Cohere command-a-plus-05-2026 and
Mistral-Small-24B-Instruct-2501 (held-out judges, session 1 and 2 respectively);
Mistral-7B-Instruct-v0.3 (judge that failed, reported in §4.3); Qwen3-Embedding-0.6B (retrieval).

**Tools.** PyTorch 2.13, transformers 5.14, sentence-transformers 5.6, scikit-learn, SciPy 1.18,
NumPy, matplotlib, rank_bm25 (as a correctness reference for our vectorised BM25).
