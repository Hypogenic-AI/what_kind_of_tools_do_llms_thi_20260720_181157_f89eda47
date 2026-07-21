# Research Plan — What kind of tools do LLMs think will solve problems?

## Motivation & Novelty Assessment

### Why This Research Matters
An LLM's interface to a tool is *text*: a name, a description, arguments, returns. Prior work
(Hsieh et al., 2308.00675) established that **tool documentation alone suffices for zero-shot tool
use** — the model reasons over the *spec*, never the implementation. That fact has an unexploited
consequence: we can ask what tool an LLM would reach for **before building anything**, at a cost of
a few dollars, and read the answers as a *demand signal*. If that signal is informative, it is a
cheap prioritisation instrument for anyone deciding which MCP server, agent skill, or API to build
next — a decision currently made by intuition. The stakes are real: the agent-skill marketplaces
mined by *Inside the Skill Market* (2607.09065) went from 0 to ~11.5K SE skills with only **6.3%
cross-market overlap**, i.e. massive duplicated effort with no map of what is actually missing.

### Gap in Existing Work
From `literature_review.md`, elicited tools appear in prior work in exactly three roles, none of
them as a demand signal:
1. **Retrieval queries** — ToolDreamer (2510.19791) generates hypothetical tool descriptions purely
   to improve retrieval. Critically, it matches #hypothetical = #gold via a **square Hungarian
   assignment**, which *structurally discards every unmatched proposal*. The unmatched tail is
   precisely the "novel tool" signal.
2. **Emulation targets** — ToolEmu (2309.15817) emulates 311 tools from spec alone (7 with no
   public API), proving specs are sufficient, but never asks where the specs come from.
3. **Errors** — MetaTool (2310.03128) scores tool fabrication as *hallucination*: models invent a
   tool 93–99% of the time where humans correctly say "none exists". Under our framing, **those
   fabrications are the data.**

Consequently: (a) nobody has measured the distribution of imagined tools against what exists;
(b) the novel tail is systematically deleted; (c) novelty/usefulness of a *proposed* tool is never
measured intrinsically — only downstream accuracy of an *implemented* one; (d) three measured
supply-side ("what got built") distributions now exist with zero elicited counterpart.

### Our Novel Contribution
We treat the unmatched proposal tail as the **primary dependent variable** rather than as noise.
Specifically we contribute:
1. **A rectangular, threshold-calibrated, two-view matching protocol** (dense + BM25, union rule)
   that preserves unmatched proposals, replacing ToolDreamer's square Hungarian assignment.
2. **Cross-model convergence as a label-free "worth building" proxy.** Seven LLMs from six
   independent families propose tools for the same problem, blind to each other. Agreement between
   independently-trained models is the cheapest available evidence that a tool is genuinely implied
   by the problem rather than by one model's idiosyncrasy.
3. **The demand-vs-supply gap map**: the 2×2 of *convergence* × *catalog coverage*. The
   high-convergence / uncovered quadrant is the operational answer to "what tools are worth making?"
4. **An adversarial existence audit** — an LLM judge is shown each "novel" proposal *together with
   its top-10 nearest real tools* and asked to refute novelty. This guards the central claim against
   embedding failure, which is the obvious way this study could produce a false positive.

### Experiment Justification
- **E1 (Elicitation)**: 7 models × 350 problems. Needed to produce the object of study at all, and
  the multi-model design is what makes E4 possible. Heterogeneous corpora are required because
  Memento-Skills shows self-built libraries track *benchmark domain structure*; without varied
  corpora any distribution we report is an artifact.
- **E2 (Coverage & novel residual)**: matching against 12,305 real RapidAPI tools + MCP + APIBench.
  Needed to answer "most cases will be obvious" quantitatively and to isolate the residual.
- **E3 (Existence audit)**: needed because E2's novelty claim is only as good as its retriever.
  This is the falsification test.
- **E4 (Convergence)**: needed to separate "one model's quirk" from "genuine demand", and to test
  whether convergence is *dissociable* from coverage — if convergence merely tracked coverage, the
  method would add nothing over reading an existing catalog.
- **E5 (Corpus contrast / negative control)**: GSM8K, MATH-500, HumanEval, MMLU-Pro are domains the
  literature says are tool-saturated. Elevated novelty there would indicate our novelty metric is
  measuring retrieval failure, not genuine gaps.
- **E6 (Blind utility rating)**: an independent judge model rates proposals on a RefTool-derived
  rubric without knowing whether a proposal was covered or novel. Needed to test whether the novel
  residual is *useful* or merely *unmatched* (i.e. junk).

---

## Research Question
When an LLM is shown a problem and asked what tool it would want, **what does it ask for?** Three
sub-questions: (Q1) How much of what it asks for already exists? (Q2) Is the remainder anything
more than noise — do independent models converge on it, and do blind raters find it useful?
(Q3) Does the resulting distribution constitute a usable map of what is worth building?

## Hypothesis Decomposition

| ID | Hypothesis | Independent variable | Dependent variable | Falsified if |
|---|---|---|---|---|
| **H1** | LLMs emit well-formed, non-degenerate tool specs from problem text alone | — | spec validity rate, distinct-name ratio | validity < 90% or specs collapse to a handful of generic names |
| **H2** | "Most cases will be obvious": a majority of proposals match an existing real tool | — | coverage rate vs. real catalogs | coverage is near 0 (retriever broken) or near 100% (no residual to study) |
| **H3** | A non-trivial residual matches nothing in any catalog | — | novel-residual rate, surviving adversarial audit | audit refutes most claimed-novel proposals |
| **H4** | Independent model families converge on proposals far above chance, and convergence is **dissociable** from coverage | model identity | cross-model agreement; corr(convergence, coverage) | agreement ≈ permutation baseline, or corr ≈ 1 (convergence adds nothing) |
| **H5** | Novelty is corpus-dependent: higher on open-ended real user requests than on tool-saturated benchmarks | problem corpus | novel-residual rate per corpus | no corpus effect (suggests novelty = retrieval artifact) |
| **H6** | Novel-residual proposals are rated as useful as covered ones by a blind judge | covered vs novel | RefTool-style utility rating | novel proposals rated substantially *less* useful ⇒ residual is junk |

## Proposed Methodology

### Approach
**Spec-level elicitation, not code.** Following ToolDreamer's `Thought / Tool Name / Tool
Description` extended with ToolEmu's `arguments / returns / exceptions`, and matching the empirical
reality that **63.8% of published agent skills are prose instructions and only 13.6% executable**
(2607.09065). Cost is ~$0 relative to CRAFT's $2,500 build. Output is forced JSON so proposals are
machine-comparable.

Two elicitation conditions, to separate "what tool would help" from "what tool is *missing*":
- **UNCONSTRAINED**: propose 1–3 tools you would want for this problem.
- **GAP-FORCED**: you are shown 8 real tools retrieved from the catalog; propose a tool that is
  *not* among them and that you actually need. (Directly targets MetaTool's fabrication behaviour,
  converting it from an error mode into an elicitation instrument.)

### Experimental Steps
1. **Corpus construction** (n=350, 7 strata × 50, seed 42):
   `wildchat` (real user first-turns), `wildbench` (real hard user tasks), `toolqa` + `tau_bench`
   (agentic, tool-native), and negative controls `gsm8k`+`math500`, `humaneval`, `mmlu_pro`,
   `swebench`. WildChat is the key arm: written with no tool catalog in mind.
2. **Catalog construction**: 12,305 ToolEnv/RapidAPI tool JSONs (49 categories) → flattened to
   API-level specs; + MCPToolBench++ tools; + Gorilla APIBench; + API-Bank's 2,138 *LLM-imagined*
   APIs (a ready-made imagined-vs-real contrast, per `resources.md`).
3. **Elicitation (E1)**: 7 models × 350 problems × 2 conditions, temperature 0.7 (needed for the
   variance/convergence analysis to be meaningful), fixed seed where supported, JSON schema forced.
   Models span 6 independent families: GPT-5, Claude Sonnet 4.5, Gemini 2.5 Pro, Qwen3-235B,
   Kimi-K2, DeepSeek-V3.1, Llama-4-Maverick.
4. **Matching (E2)**: embed proposals and catalog with a GPU sentence encoder using **two views**
   (function-name view and description view — CRAFT shows the name view carries the most signal),
   plus BM25 lexical view. Threshold **calibrated** on a labelled duplicate/distinct pair set drawn
   from the catalog itself (same-tool different-endpoint = duplicate; different-category = distinct).
   Rule: covered if **any** view exceeds threshold — deliberately conservative *against* novelty.
5. **Existence audit (E3)**: stratified sample of claimed-novel proposals; judge model sees the
   proposal + its top-10 nearest catalog tools and must answer "does an equivalent already exist?"
   Prompt is biased toward refutation (default = exists). Measures precision of the novelty claim.
6. **Convergence (E4)**: per problem, cluster the 7 models' proposals by embedding agglomeration at
   the calibrated threshold; convergence score = size of largest cross-family cluster / 7. Compare
   against a **permutation baseline** (proposals shuffled across problems within corpus), which is
   the correct null: it preserves marginal proposal frequency while destroying problem-specific fit.
7. **Demand map (E5/E6)**: global clustering of all proposals → concept inventory; cross-tabulate
   convergence × coverage; compare elicited category distribution to ToolEnv's 49-category supply
   distribution to find over/under-served areas.
8. **Blind utility rating (E6)**: held-out judge (not among proposer models where possible) rates a
   balanced sample on Faithful / Specific / Implementable / Useful, blind to covered-vs-novel.

### Baselines
- **BM25 + dense query→tool retrieval without elicitation** — shows elicitation adds signal.
- **Permutation null** for convergence (the key statistical control).
- **Catalog-internal duplicate rate** — calibrates what "match" means on this noisy target
  (97.1% of real MCP descriptions carry ≥1 documentation smell, 2602.14878).
- **API-Bank's LLM-imagined 2,138 APIs vs its 73 hand-built ones** — an existing imagined-vs-real
  reference point requiring no new elicitation.
- **Negative-control corpora** (GSM8K/HumanEval/MMLU-Pro) as the low-novelty floor.

### Evaluation Metrics
| Metric | Definition | Source |
|---|---|---|
| Spec validity rate | fraction parsing + passing field checks | ToolEmu checklist |
| Coverage rate | proposals matching ≥1 real tool at calibrated τ | ToolDreamer (modified: rectangular) |
| **Novel-residual rate** | 1 − coverage, post-audit | **this work** |
| Audit survival | fraction of claimed-novel confirmed by adversarial judge | ToolEmu validity protocol |
| **Convergence** | largest cross-family agreement cluster / n_models | **this work** |
| Compression ratio | proposals / distinct concepts after consolidation | TroVE, ToolLibGen (15–25× band) |
| Utility rating | 1–5 blind judge score, 4 dimensions | RefTool rubric, adapted |

### Statistical Analysis Plan
- α = 0.05, Holm–Bonferroni correction across the 6 pre-registered hypothesis tests.
- H4: permutation test, 10,000 resamples, on mean convergence.
- H5: corpus effect on novelty via χ² / logistic regression with model as a covariate; pairwise
  bootstrap CIs (10,000 resamples) on the novelty-rate difference.
- H6: Mann–Whitney U on utility ratings (ordinal), with Cliff's δ as effect size.
- All proportions reported with Wilson 95% CIs. Model is treated as a clustering unit; per-model
  rates reported alongside pooled rates so a single model cannot drive a conclusion.

## Expected Outcomes
- **Supporting**: coverage in the 50–85% band (confirming "most cases are obvious"), a residual of
  15–50% that survives adversarial audit at >50% precision, convergence well above the permutation
  null but only weakly correlated with coverage, and higher novelty on WildChat than on GSM8K/HumanEval.
- **Refuting**: near-total coverage (nothing new to build), or a residual that the audit destroys
  and blind raters score poorly (the residual is hallucination, exactly as MetaTool frames it).

## Timeline and Milestones
| Phase | Est. | Deliverable |
|---|---|---|
| Setup + corpus/catalog build | 30 min | `results/corpus.json`, `results/catalog.jsonl` |
| Threshold calibration | 20 min | `results/calibration.json` |
| Elicitation (E1) | 60 min | `results/proposals.jsonl` |
| Matching + audit (E2/E3) | 45 min | `results/matches.json`, `results/audit.json` |
| Convergence + demand map (E4/E5) | 40 min | `results/convergence.json`, figures |
| Analysis + report | 45 min | `REPORT.md`, `README.md` |

## Potential Challenges
| Risk | Mitigation |
|---|---|
| Embedding retriever misses real matches → false novelty | 3 views + union rule + calibrated τ + **adversarial audit (E3)**; report audit-adjusted novelty as headline |
| Catalog is RapidAPI-skewed; misses e.g. local file tools | report per-corpus and per-category; state scope limit explicitly; add MCP + APIBench + API-Bank |
| Models produce generic tools ("web_search") | distinct-name ratio + specificity in the rubric; consolidation reports compression |
| API failures / rate limits | tenacity retry, incremental JSONL checkpointing, resumable cache keyed by (model, problem, condition) |
| Judge model bias toward its own proposals | report per-proposer-model audit rates; use a judge outside the proposer set for the main audit |
| Cost overrun | ~5K calls, capped max_tokens, cached; est. well under $50 |

---

## Deviations from Plan (recorded during execution, 2026-07-20)

Documented here rather than silently absorbed, so the final numbers can be read against the
original pre-registration.

**D1 — Corpus reduced from 7 strata to 5.** The OpenRouter key hit its hard $100 limit partway
through elicitation (uniform 403s across all seven models simultaneously). Collection had proceeded
stratum by stratum, so the loss landed at a stratum boundary: `wildchat`, `wildbench`, `agentic`,
`math` and `code` completed fully (50 problems × 7 models × 2 conditions each); `mmlu` reached
19/50 problems; `swebench` was never started. The primary analysis is restricted to the **five
complete strata (247 problems with all 7 models in both conditions, 3,458 responses, 3,944
proposals)**. Including a 38%-sampled MMLU and a missing SWE-bench would unbalance every per-corpus
comparison. The H5 contrast survives intact: three open-ended corpora (WildChat, WildBench,
agentic) against two tool-saturated controls (GSM8K/MATH, HumanEval). Loss of SWE-bench means we
cannot speak to software-repair tooling; stated as a limitation.

**D2 — Judges changed from proposer models to a held-out family.** The plan used GPT-5/Claude/Gemini
as audit and rating judges, noting the self-favouring risk since they are also proposers. With
OpenRouter exhausted, the remaining working key was Cohere. This is a **methodological improvement,
not merely a substitution**: Cohere is not in the proposer pool, so the judge has no stake in the
proposals it grades. Audit judge: `command-a-plus-05-2026`. Rating judges:
`command-a-plus-05-2026` + `command-a-reasoning-08-2025`. Caveat: the two raters share a training
lineage, so inter-judge agreement is an *upper* bound on what two independent judges would show.

**D3 — Embedding encoder run in eager mode.** The container has no C compiler, so torch 2.13's
native-JIT path could not build its Triton kernel for the RoPE op. Set `TORCH_DISABLE_NATIVE_JIT=1`
and `attn_implementation="eager"`. This is a kernel-selection switch; numerics are unchanged.

**D4 — API-Bank excluded from the matching catalog.** Its APIs were themselves invented by an LLM.
Counting a proposal as "already exists" because it matches an *imagined* API would beg the research
question. Written to `results/imagined_apibank.jsonl` and held out. (Only 21 unique specs were
recoverable from the downloaded split anyway, so it is not load-bearing either way.)

**D6 — E6 (blind utility rating) and the residual taxonomy were NOT RUN; the audit's control arm is
incomplete.** The only remaining judge key (Cohere trial) is capped at ~20 requests/rolling-minute,
and throttled to ~1/min in practice. The audit completed 132 of 180 novel-arm items and **0 of 90
covered-arm control items**. A local GPU judge (Mistral-7B) was substituted to escape the limit but
proved degenerate — it answered "exists" for 132/132, Cohen's κ ≈ 0 — so it could neither complete
the control nor corroborate the hosted judge. `src/rate.py` and `src/taxonomy.py` are implemented
and ready to run against an unthrottled judge. Consequences are stated in REPORT.md §6 (limitations
1–3, 9) rather than glossed: H6 is unanswered, and H3 is an agreement estimate rather than a
controlled precision estimate.

**D7 — The "worth building" output became a ranked list, not a filtered set.** The pre-registered
filter (≥4 families AND ≤34% coverage AND ≥2 problems) returned only 1 concept, which reports the
threshold rather than the data. Replaced with a transparent priority score
(families × log(1+problems) × (1−coverage)) over all multi-member concepts, so the gradient is
visible and the reader can choose a cutoff.

**D8 — BM25 recalibrated after it was found to never fire.** The first cutoff was the median score a
catalog tool receives when queried with its own text — a near-self-match, giving a cutoff of ~153 at
which the BM25 view fired on **0.0%** of proposals while still being described as part of the union
rule. Recalibrating it on the same labelled pos/neg pairs as the dense views moved pooled coverage
from 86.0% to **92.2%**. Recorded because a silently-dead retrieval view is invisible in aggregate
metrics; per-view firing rates are now reported.

**D5 — One catalog source dropped after inspection.** `debug_source_code_all_mcp_universe_tools.csv`
appeared to offer 200 extra MCP tool descriptions, but its `tool_description` column actually holds
the source paper's *smell rationales* ("The description is too brief…"), not descriptions. Using it
would have injected 200 fake catalog entries. Excluded.

## Success Criteria
The study succeeds if it (1) delivers calibrated, audited estimates of coverage and novel residual
with CIs; (2) shows convergence is above the permutation null *and* dissociable from coverage; and
(3) outputs a concrete ranked list of high-convergence uncovered tool concepts. A well-powered
**null** (residual is junk, convergence uninformative) is also a success: it would be direct
evidence against using elicitation as a build-prioritisation instrument, which is currently an
untested but intuitively appealing idea.

---

# Session 2 (2026-07-21) — Pre-registration addendum

Session 1 ended with three arms unfinished and one explanation untested. Both hosted API budgets
are now **exhausted** (OpenRouter: "Key limit exceeded (total limit)"; OpenAI: `insufficient_quota`),
so no new elicitation is possible and the proposal set is frozen at the 3,944 specs collected in
session 1. Everything below is therefore either (a) a re-analysis of frozen proposals against a new
catalog, or (b) a judged arm re-run on local GPU. **These predictions were written before the
experiments were run**, and are restatements of REPORT §7 follow-ups #1 and #2.

## H7 (new) — The novel residual measures catalog composition, not unmet need

Session 1's central negative result was an *inference from a pattern*: novelty concentrated in
`code_execution` (25.4%) and was zero for `web_browsing`, and the reference catalog is 96.6%
RapidAPI endpoints. That is an explanation, not a test. E7 manipulates exactly the variable the
explanation names, holding proposals, encoder, retrieval views, union rule and τ fixed.

| Condition | Catalog | Rationale |
|---|---|---|
| **A** | 49,047 — RapidAPI/ToolEnv + Gorilla APIBench + MCPToolBench++ | the session-1 catalog; also a reproducibility check |
| **B** | A + 10,535 real non-web-API tools | Python stdlib, scientific-Python API, installed CLI binaries, BFCL function schemas, τ-bench, ToolQA, MetaTool plugins, CRAFT/CREATOR generated libraries, HuggingGPT local models |
| **C** | B + 18,459 ToolACE/Hermes schemas | sensitivity arm only — these are LLM-*synthesised* schemas with no implementation, the same circularity that got API-Bank excluded in session 1 (D4) |

**Pre-registered predictions.** P1: pooled residual falls well below 7.8% under B.
P2: the residual stops concentrating in `code_execution` / `verification_checking`.
P3: the corpus effect flattens — HumanEval, highest under A at 19.0%, falls most.
**Falsified if** the residual barely moves, which would mean the residual is a real capability gap
and the session-1 explanation is wrong.

Only the BM25 cutoff is recalibrated per condition (BM25 scores depend on corpus IDF and average
document length, so a fixed numeric cutoff is not comparable across catalogs of different size);
it is recalibrated by the identical Youden-J procedure on the identical labelled pairs. τ is
asserted equal to the stored session-1 value.

## E3-control, E6, taxonomy — completed with a local judge

Judge: **Mistral-Small-24B-Instruct-2501**, run locally on 2×A6000. Still held out (Mistral is not
one of the seven proposer families). Deliberately the *same family* as the failed Mistral-7B judge,
holding family fixed and changing only scale, to test whether that judge's degeneracy
(novel-rate 0/132, κ≈0) was a capacity failure. Prompts are imported verbatim from `audit.py`,
`rate.py`, `taxonomy.py`; only the transport changes (batched local generation instead of one
hosted request per item). Reliability is measured three ways before anything is claimed:
item-level agreement with the hosted Cohere judge on the 132-item overlap (raw + Cohen's κ),
arm discrimination (Fisher exact, novel vs covered), and a non-degeneracy floor.

**The covered arm is the control session 1 never ran.** With a control false-novel rate *f* and a
novel-arm survival *s*, the corrected residual is `raw × (s − f) / (1 − f)` — the correction the
primary analysis explicitly could not compute.

## Deviations recorded in session 2

**D9 — CLI tools harvested via `--help`, not `man`.** This container is a minimised Ubuntu image
with man-db and every man page removed (`find /usr/share/man -type f` → 0). `load_cli()` falls back
to `<cmd> --help`, keyed on output length rather than exit status (many tools print usage and exit
non-zero). Yields 735 of ~848 PATH executables. The 113 that print nothing are simply absent, so
the extended catalog *under*-represents CLI tooling — conservative w.r.t. P1.

**D10 — Two recon-identified sources rejected after inspection.** A first version of
`build_catalog_ext.py` recursively harvested any `{name, description}` pair under
`code/jarvis-hugginggpt` and `code/toolqa`, yielding 8,673 entries. Inspection showed these were
RapidAPI *parameter* fields, not tools ("tcin — The value of tcin field returned in
.../products/v2/list"). Indexing them would have padded the catalog with junk that arbitrary
proposals could match on, manufacturing exactly the coverage increase E7 is meant to test for.
Replaced with targeted parsers (HuggingGPT's `p0_models.jsonl` model pool, ToolQA's policy prompt).
Likewise `turtle` was dropped from the stdlib module list — 121 short motion-verb names
(`forward`, `circle`) that no problem in the corpus calls for.

**D11 — ToolACE/Hermes kept out of the primary comparison.** Recon confirmed ToolACE's schemas are
LLM-synthesised *from RapidAPI seeds* and are largely redundant with ToolEnv. They enter only as
condition C.

**D12 — `toollibgen`'s tool libraries were unavailable.** `code/toollibgen/src/sample_hash/*.json`
are git-LFS pointer stubs (~470 MB unfetched). This is the single richest non-web tool library that
could have been added; its absence again makes B conservative.
