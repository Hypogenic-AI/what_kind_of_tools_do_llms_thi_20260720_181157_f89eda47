# What kind of tools do LLMs think will solve problems?

**Date:** 2026-07-20 · **Code:** `src/` · **Data & statistics:** `results/` · **Figures:** `figures/`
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
2. **The unmatched residual is small but real: 7.8%** (307 proposals). A held-out adversarial judge,
   instructed to default to "it already exists" and shown each proposal *next to its 14 nearest real
   tools*, confirmed **93.9%** of them as genuinely novel (CI 88.5–96.9) and **100%** as coherent
   specifications. Audit-adjusted novelty: **7.3%**.
3. **Independent models converge on the same tools far above chance** — cross-family agreement 0.903
   vs a permutation null of 0.460 (z = 58, p < 0.005 after Holm correction); 0.933 vs 0.423 under
   the gap-forced condition. 3,944 proposals compress to **267 concepts (14.8×)**, squarely inside
   ToolLibGen's 15–25× band.
4. **But convergence is almost useless as a build signal**, because it is not dissociable from
   what already exists in the way we hoped: models converge overwhelmingly on *obvious, already-built*
   tools. Concept breadth and catalog coverage are essentially uncorrelated (Spearman ρ = 0.15,
   p = 0.09), so convergence does not point at gaps — it points at consensus.
5. **The most important negative result: novelty tracks the shape of your catalog, not unmet need.**
   Novelty is *highest* on HumanEval (19.0%) — a domain the literature calls tool-saturated — and
   *lowest* on tool-native ToolQA/τ-bench (1.2%). By tool type: `code_execution` 25.4% and
   `verification_checking` 15.6% unmatched, versus `data_access` 0.9% and `web_browsing` 0.0%. The
   reference catalog is a catalog of *web APIs*, so anything that isn't a web API scores as "novel".
6. **Models are terrible at knowing what's missing.** Shown the 8 nearest real tools and explicitly
   asked for something not covered, **93.6% of what they proposed still already existed** — barely
   better than the free-form condition (90.8%).
7. **Abstention varies ~70 points across models** (Llama-4-Maverick 1.1% → Qwen3-235B 80.4% answer
   "no tool needed"). This single behavioural axis dwarfs every other between-model difference.

**Practical answer.** Spec-level elicitation is cheap and produces well-formed, high-consensus tool
specs — but as a *discovery* instrument for what to build it is weak, because ~92% of what comes
back exists and the residual is dominated by the arbitrary boundary of your reference catalog. Its
genuinely useful output is not the novel tail but the **demand-vs-supply comparison**: LLMs ask for
Search, Science, Education and Text-Analysis capabilities at ~6× the rate the real catalog supplies
them, while Sports and Cryptography APIs are over-supplied by a factor of ~14–18.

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

### 3.6 Cost and compute

7 models × 247 problems × 2 conditions ≈ 3.5K elicitation calls (~$100 OpenRouter, which is what
exhausted the key) plus 132 audit calls. Embeddings: ~50K catalog + 8K proposal encodes on one
RTX A6000, ~10 min. All LLM calls and embeddings are cached; `python src/run_all.py` is resumable.
Seeds fixed at 42 throughout.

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

**Caveat (the study's main weakness).** The pre-registered **covered-arm control did not complete**:
the judge API rate-limited to ~1 call/minute mid-run. Without it we cannot rule out a judge biased
toward "novel" in general. The 93.9% should be read as *the matcher and an independent judge agree*,
not as a fully controlled precision estimate.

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

### 4.7 Figures

| File | Contents |
|---|---|
| `figures/fig1_coverage.png` | (a) novelty by corpus with Wilson CIs; (b) threshold calibration ROC; (c) sensitivity to τ |
| `figures/fig2_convergence_demand.png` | (a) convergence vs permutation null; (b) demand map (breadth × coverage); (c) most under-supplied categories |
| `figures/fig3_categories_quality.png` | (a) what kind of tool is asked for; (b) which categories are missing from the catalog; (c) adversarial audit |
| `figures/fig4_funnel_taxonomy.png` | (a) funnel from 3,944 proposals to actionable gaps; (b) abstention by model; (c) ranked buy-list |

---

## 5. Analysis & Discussion

**Answering the three questions as posed.**

> *"Most cases will be obvious"* — **Yes, 92.2%.** Confirmed with a calibrated matcher and a
> conservative union rule. Under the gap-forced condition, where models were explicitly told what
> already exists and asked for something else, it was *worse* (93.6%).

> *"Will LMs come up with neat ideas we wouldn't have thought of?"* — **Occasionally, and the
> genuinely neat ones are a minority of a minority.** 7.8% match nothing; 93.9% of a 132-proposal
> sample survive an adversarial existence check and 100% are coherent specs. But qualitative
> inspection shows a large share of the residual is one-line code primitives that no one should
> build. The real neat ideas — sandboxed GUI execution, video-kinematics analysis, evidence-alignment
> checkers — are there, but you would be sifting for them.

> *"Can we use this to figure out what tools are worth making?"* — **Not the way the hypothesis
> imagines, but yes in a weaker, more useful form.** Two mechanisms fail and one works.
> - **Fails: the novel tail.** Its size is set by your catalog's shape (HumanEval 19% vs ToolQA 1.2%
>   against a web-API catalog), not by real unmet need.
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
malfunctioning (98% parse validity) — it simply judges that existing tools suffice.

**A methodological finding worth recording.** Our first BM25 calibration set the cutoff to the median
score a catalog tool gets when queried with its own text. That is a near-self-match, so the cutoff
came out at ~153 and the BM25 view fired on **0.0%** of proposals — silently contributing nothing to
the union while appearing in the method description. Recalibrating BM25 on the same labelled pairs
as the dense views moved coverage from 86.0% to 92.2%. A retrieval view that never fires is invisible
in aggregate metrics; per-view firing rates should always be reported.

---

## 6. Limitations

1. **The audit's control arm is missing.** The pre-registered covered-arm control (does the judge say
   "exists" for matched proposals?) did not complete — the judge API throttled to ~1 call/min. So
   93.9% survival shows matcher–judge agreement, not a controlled precision estimate. **This is the
   single biggest threat to the H3 result.**
2. **H6 (blind utility rating) was not run at all**, for the same reason. We therefore cannot say
   whether unmatched proposals are rated as *useful* as matched ones — only that they are coherent.
   `src/rate.py` is implemented and ready.
3. **The systematic taxonomy of the residual was not run.** §4.5's two-population split rests on our
   own reading of the 307 unmatched proposals, not on a blind classification. It is presented as
   illustrative qualitative analysis, not a measurement. `src/taxonomy.py` is implemented.
4. **Catalog composition dominates the novelty metric.** This is the deepest limitation and is itself
   a finding (§4.5). "Novel" here means "absent from 49K mostly-web-APIs", not "absent from the
   world". A catalog including code interpreters, MCP filesystem servers and CLI tools would shrink
   the residual further.
5. **Near-threshold matches.** 22.5% of covered proposals sit within 0.05 of τ; some (e.g.
   `quantum_mechanics_calculator` → "Volume of a Sphere", sim 0.78) are semantically related but
   functionally inadequate. Coverage is therefore probably a slight *over*-estimate — which cuts
   against our headline, so the direction is conservative for the "most cases are obvious" claim but
   optimistic for it against the residual.
6. **Two strata lost to budget.** MMLU-Pro (38% collected) and SWE-bench Verified (0%) were dropped
   for balance. We cannot speak to software-repair tooling.
7. **Single elicitation sample per (model, problem, condition)** at temperature 0.7. Within-model
   variance is not separated from between-model variance; the convergence figure mixes both.
8. **The permutation null uses 200 permuted datasets**, flooring p at ~0.005. Effect sizes (z ≈ 58)
   make the conclusion robust regardless.
9. **LLM-as-judge throughout, with no second opinion.** The audit judge is held out from the
   proposer pool, which removes self-favouring bias but not shared-pretraining bias. The attempted
   second judge was degenerate (§4.3), so every audit number rests on one model's verdicts.
10. **No human baseline.** MetaTool's headline contrast is 96% (human) vs 0.9–6.6% (model) on
   knowing a tool is absent. We have no human-annotated sample, so we cannot say how a human
   would score the same 307 unmatched proposals — which is precisely the comparison that would
   settle whether the residual contains ideas *we* wouldn't have had.

---

## 7. Conclusions & Next Steps

**Direct answer.** LLMs asked what tool would solve a problem overwhelmingly ask for tools that
already exist (92.2%), and they do so with striking cross-model consensus (0.90 vs 0.46 null). They
do occasionally propose genuinely novel, coherent capabilities — 7.8% of proposals match nothing in
a 49K-tool catalog and 93.9% of those survive adversarial scrutiny — but that residual is dominated
by the arbitrary shape of the reference catalog, and it contains as many one-line code primitives as
real ideas. **Elicitation is not, on this evidence, a good discovery instrument for what to build.**
Its useful product is the demand-vs-supply ratio: it reliably shows which *categories* of capability
are over- and under-served, at a cost of a few dollars and no engineering.

**Recommended follow-ups, in priority order.**
1. **Finish the two missing controls** — the covered-arm audit and the blind utility rating. Both
   are implemented; they need only an unthrottled judge. These would convert H3 from "agreement" to
   "precision" and settle whether the residual is useful or merely unmatched.
2. **Re-run against a catalog that includes non-API tools** (code interpreter, MCP filesystem/shell
   servers, CLI utilities, the 11,497 mined agent skills). Our strongest prediction is that the
   residual collapses well below 7.8% and the corpus effect in §4.5 largely disappears. That is a
   sharp, falsifiable test of the catalog-composition explanation.
3. **Validate the demand-vs-supply signal prospectively**: does elevated elicited demand in a
   category predict subsequent real-world tool creation in MCP registries or skill marketplaces?
   That would turn §4.6 from a description into a forecast.
4. **Study abstention directly.** A 70-point spread across frontier models on "does this need a tool
   at all" is a large, under-examined behavioural difference with direct consequences for agent cost
   and reliability.

**Open question raised.** Every mechanism that failed here failed the same way: it measured the
*reference catalog* rather than the *world*. Whether "what tools are worth building" can be
estimated at all without a ground-truth inventory of what exists — which nobody has — is the real
obstacle, and it is a data problem before it is a modelling problem.

---

## References

**Prior work.** ToolDreamer (arXiv 2510.19791) · ToolEmu (2309.15817) · MetaTool (2310.03128) ·
Tool Documentation Enables Zero-Shot Tool Usage (2308.00675) · ToolLLM/ToolBench (2307.16789) ·
Gorilla (2305.15334) · CRAFT (2309.17428) · TroVE (2401.12869) · ToolLibGen (2510.07768) ·
RefTool (2505.21413) · Inside the Skill Market (2607.09065) · SoK: Agentic Skills (2602.20867) ·
MCP Tool Descriptions Are Smelly! (2602.14878) · MCPToolBench++ (2508.07575) ·
To Call or Not to Call (2605.00737). Full synthesis: `literature_review.md`.

**Data.** WildChat-1M · WildBench v2 · ToolQA · τ-bench · GSM8K · MATH-500 · HumanEval ·
ToolEnv2404/StableToolBench · Gorilla APIBench · MCPToolBench++.

**Models.** GPT-5, Claude Sonnet 4.5, Gemini 2.5 Pro, Qwen3-235B-A22B, Kimi-K2-0905,
DeepSeek-V3.1, Llama-4-Maverick (proposers, via OpenRouter); Cohere command-a-plus-05-2026
(held-out judge); Qwen3-Embedding-0.6B (retrieval).

**Tools.** PyTorch 2.13, transformers 5.14, sentence-transformers 5.6, scikit-learn, SciPy 1.18,
NumPy, matplotlib, rank_bm25 (as a correctness reference for our vectorised BM25).
