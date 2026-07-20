# Notes: "Imagined / hypothesized tools" cluster — deep read

Scope: six PDFs in `papers/` that are the closest prior work to the hypothesis
"elicit which tools an LLM would REACH FOR, without building them."
All page/figure/table references are to the arXiv PDFs in `papers/`.

---

## 1. ToolDreamer: Instilling LLM Reasoning Into Tool Retrievers (2510.19791, v2 Mar 2026)
Sengupta (PSU, intern) + Bosch Research North America.

**Research question.** Retrievers rank tools by similarity(query, tool description). User queries are
poorly aligned with the *language of tool descriptions* (their motivating example: "I'm planning a BBQ
in Central Park this weekend. Is that a good idea?" → gold tool `get_weather`, which the query never
mentions). RQ: can we (a) have an LLM *generate hypothetical tools* (HTs) for the query, and (b)
*train the retriever* to map HT → gold tool (GT), i.e. tool-to-tool rather than query-to-tool retrieval?

**This is the single closest paper to our hypothesis: an LLM writes specs of tools it "feels will be
potentially useful," never implements them, and those specs are matched against a real catalog.**
Explicit statement (§2): "our framework does not task an LLM to generate the actual *implementation*
of the tool, but rather *descriptions* of tools that can potentially be used to solve that query,
which is a much simpler proposition."

**Representation of imagined tools.** NOT JSON schema, NOT code, NOT name-only. Each HT is a triple of
natural-language metadata:
```
Thought: <why this subtask needs a tool>
Tool Name: <camelCase or snake_case>
Tool Description: <1-2 sentences, implementation-agnostic>
```
Two retriever input formats: **TND** = `Thoughts:{} ToolName:{} ToolDescription:{}` and
**QTND** = query prepended to TND. No arguments, no types, no return schema.

**Exact prompt strategy** (Fig. 7 training / Fig. 8 test; Fig. 5 = deliberately degraded ablation prompt;
Fig. 6 = LLM-reranking prompt). Persona: "You are a **tool-crafting assistant**." Key instructions:
1. *Query breakdown* — enumerate explicit AND implicit subtasks; "if there appear to be fewer subtasks
   than the number of tools requested, dig deeper to uncover hidden or supporting subtasks."
2. *One tool per subtask*, exactly one.
3. Design principles: modular, reusable, **implementation-agnostic**, single responsibility, stateless,
   independent, composable; "assume no external internet access"; do not propose pipelines.
4. Naming rules: consistent casing; avoid both over-broad (`processData`) and over-specific
   (`getSanFranciscoHourlyWeatherFromNOAA`) names; specialized names allowed if scope is reflected
   (`weatherAPI_California`, `fetchStockData_TechSector`).
5. Tool-count compliance: **at training time the number of HTs is forced to equal the number of gold
   tools** (known a priori from the training data). **At inference time no count is given — open-ended:
   "as many tools as it feels are relevant."**
6. One-shot example inside the prompt ("What is the average temperature in San Francisco? | TOOLS
   NEEDED: 1" → `weatherAPI_California`).

**Pipeline.**
- *HT generation*: GPT-4.1 (also Qwen3-32B in the flexibility ablation).
- *HT→GT alignment* (training only): cosine-similarity matrix over **Qwen3-8B embeddings**, then
  minimum-cost 1:1 assignment via the **Hungarian algorithm** (O(n³); n∈[1,8], avg 2, so cheap).
  Explicitly acknowledged as a noisy proxy — a square matrix always yields a match.
- *Retriever training*: InfoNCE with anchor A = TND or QTND, positive = aligned GT, negatives = random
  tools. LoRA r=8, α=16, dropout 0.1, 1 epoch, lr 1e-5, batch 1, 4×A100-80GB.
- *Inference*: one retrieval per HT → multiple top-K lists → merged by **Reciprocal Rank Fusion (RRF)**.

**Dataset.** ToolRet (Shi et al. 2025): 26 source datasets (35 with subsets). Three splits after
filtration: **Web ~37K tools / ~5K queries; Code ~4K tools / ~2K queries; Customized >~3K tools / ~1K
queries**. Training split ~200K examples, of which **5K unique queries sampled** (cost + quality).
0.3% of queries dropped because GPT-4.1 produced the wrong number of HTs. The `instruction` field of
ToolRet is deliberately excluded (minimal-assumption setting).

**Baselines.** (i) ToolRet/TR = Qwen3 trained on query-tool pairs; (ii) COLT (Contriever + GNN, 2 phases);
(iii) "K" = Kachuee et al. 2025 = use HTs directly with an un-adapted retriever. Zero-shot BM25/Qwen3.

**Metrics.** NDCG@10, P@10, R@10, MRR (K=10).

**Key quantitative results** (averages over the 3 splits):
| Setting | N@10 | P@10 | R@10 | MRR |
|---|---|---|---|---|
| BM25 zero-shot (query only) | 29.55 | 6.44 | 36.71 | 32.52 |
| BM25 + QTND (no training) | **33.80 (+14%)** | 7.49 (+16%) | 43.68 (+19%) | 35.75 (+10%) |
| Qwen3-8B zero-shot | 38.43 | 8.13 | 48.70 | 40.44 |
| Qwen3 + QTND (no training) | 41.29 (+7%) | 8.71 | 52.39 | 43.02 (+6%) |
| Qwen3 trained on query-tool (TR baseline) | 39.87 | 8.57 | 50.18 | 42.07 |
| **ToolDreamer: Qwen3 trained + QTND** | **42.47 (+7%)** | 9.34 (+9%) | 54.26 (+8%) | 43.88 (+4%) |
| COLT phase-1 / phase-2 | 21.78 / 0.26 | — | 25.78 / 0.36 | — |

Ablations: degraded HT prompt costs −1 to −2% NDCG, −4/−5% P@10, −3/−4% R@10 → **HT *quality* matters
more than the alignment machinery**; swapping Qwen3 embeddings for DPR or Hungarian for greedy costs
only −0.1 to −1% ("even if there exists HT-GT misalignment, the very presence of the proposed external
signal (HT) is enough"). LLM-based fusion (GPT-4.1 reranking) beats RRF: N@10 46.53 (+10%), R@10 57.67,
but rejected for cost/instruction-following/hallucination reasons. Qwen3-32B as HT generator instead of
GPT-4.1 loses only ~1–3 points (BM25 QTND 36.50→35.27; NV-Embed QTND 47.41→46.11).
Cost: **< $5 total** with GPT-4.1 batch mode. Latency: HT generation 2.5 s (GPT-4.1) / ~8 s (Qwen3-32B on
1×A100) + 0.5 s search+RRF vs 0.04 s for plain retrieval.

**Zero-shot retriever benchmark (Table 6, useful baseline table for us):** best dense Qwen3-8B N@10 38.43;
NV-Embed-v2 37.79; LGAI 34.63; BM25 29.55; SPLADE-v3 30.85; opensearch 32.62; text-embedding-3-small 32.53;
DPR 9.70 (collapses).
Also (App. B): tool-count scaling on SealTools — GPT-4.1 OOM/limit at 128 tools (Azure caps tools at 128),
Qwen3 OOM beyond 50 tools (32K ctx); hit rate 71–76% flat below those limits.

**Code.** https://github.com/boschresearch/ToolDreamer

**Limitations (stated).** (1) needs high-quality HTs → prompt engineering rounds required; (2) RRF adds
evaluation-time complexity. Unstated but relevant to us: everything is evaluated only as *retrieval
against an existing catalog* — no notion of an HT that has **no** gold counterpart (the square-matrix
alignment forces a match), so **novel/unmatched tool proposals are structurally invisible in this setup.**

---

## 2. LLMs in the Imaginarium: Tool Learning through Simulated Trial and Error (2403.04746, ACL 2024)
Wang, Fang, Eisner, Van Durme, Su (OSU + Microsoft Semantic Machines).

**Research question.** Not "which tools would an LLM invent" but "how accurately does an LLM use tools it
*has* been given?" Finding: 30–60% correctness → far from deployable. Proposed fix: STE (simulated trial
and error) with three biologically-inspired mechanisms — trial-and-error, **imagination**, memory.

**What is "imagined" here.** *Scenarios/user queries*, not tools. Given an API doc, the LLM imagines a
plausible user query, then ACTUALLY CALLS the real API (ReAct format, max 4 calls per trial), observes
execution feedback, self-reflects (Success/Failure). So: real tools, imagined usage — the mirror image
of ToolDreamer and of our hypothesis. Tools are represented as real ToolBench API docs (name +
description + argument spec).

**Method details.**
- Short-term memory = recent trial trajectories inside one episode (deeper exploration).
- Long-term memory = table of past explored queries + fulfilled?; loaded at the start of every trial,
  offloaded after; instructs the model to imagine scenarios *distant* from prior ones (diversity).
- Exploitation: extract (query, final API call, execution result, response); GPT-4 filters validity;
  valid examples paraphrased to ~equal counts per API; used for fine-tuning (loss on tool-call/response
  only, no API doc in context) or ICL (nearest-neighbour retrieval with SentenceBERT
  `paraphrase-mpnet-base-v2`, top-8 demos).

**Data sizes.** **50 APIs** from ToolBench (free, low latency): search engines, Wikipedia/weather/sports/
gaming, WolframAlpha, Number Translator. Exploration = 15 episodes × 4 trials = **60 examples/API before
filtering**; after filtering 15/API held out as test, rest paraphrased to ~140/API → **~7K tool-use
examples**. Exploration LLM = ChatGPT-16k-0613; filtering = GPT-4-8k-0613.

**Metrics.** Wellformedness, API Match, **Correctness** (exact/ChatGPT-judged args).

**Key results.**
| Model | baseline Correctness | + STE (ICL) | + STE (fine-tune) |
|---|---|---|---|
| ToolLLaMA-v2 | 37.3 | — | — |
| GPT-4 (8k-0613) | 60.8 | 76.3 | n/a |
| GPT-3.5-turbo | 60.5 | 75.6 | n/a |
| Mistral-Instruct-7B | 30.1 | 47.9 | **76.8 (+46.7 abs)** |
| Llama-2-Chat-13B | 32.7 | 62.9 | 74.3 |
| Llama-2-Chat-7B | 10.7 | 41.7 | 73.3 |

Ablations (fine-tuned Llama-2-7B, Correctness 73.3 full): −exec feedback 50.5; −short-term mem 53.9;
−long-term mem 59.7; −self-reflection 60.1. Without short-term memory the fraction of *positive*
(successful) tool-use examples drops 78.3% → 51.7%, and exploration covers far fewer API attributes
(16 distinct attributes with STM); without long-term memory only 71.7% of trials have distinct subjects.
Continual learning: 4 batches, catastrophic forgetting (Batch-1 correctness 80.6 → 1.7 → 0.0) fixed by
rehearsal (10% replay per prior batch + 2,000 Flan-V2 examples) → 65.0–88.7, MMLU/BBH preserved (~38–39/~39).
GPT-4 error taxonomy (30 sampled, without→with STE-ICL): wrong API 36.7→19.0%, missing/wrong args
26.7→10.0%, hard-to-evaluate 36.7→16.7%. Fine-tuned Mistral errors: commonsense/world knowledge 47.4%,
language understanding 31.6%, grounding 21.1%.

**Code/data.** https://github.com/microsoft/simulated-trial-and-error

**Limitations.** Evaluation is call-matching, not task success (dynamic real-world APIs make outcome
evaluation infeasible); tools with overlapping functionality make ground truth non-unique.

---

## 3. MetaTool: Benchmark for LLMs Deciding *Whether* to Use Tools and *Which* to Use (2310.03128, ICLR 2024)
Huang, Shi, Li, ... Sun (Lehigh / HUST / Cambridge / Duke).

**Research question.** Prior benchmarks cover stages ③ input-filling and ④ result-handling of the ReAct
pipeline. MetaTool targets ① **tool-usage awareness** (should I use a tool at all?) and ② **tool selection**.

**Tool representation.** Real OpenAI plugins: **390 tools**, name + human-facing natural-language
description only (machine-readable descriptions rejected as too verbose). After merging/decomposition to
remove functional overlap, each query has exactly one ground-truth label.

**Dataset (ToolE): 21,127 queries = 20,630 single-tool + 497 multi-tool.** Generation methods (Table 11):
direct diverse 11,700 (ChatGPT+GPT-4); emotional 7,800 (4 emotions: happiness, excitement, anger,
depression); keyword 1,950 (5 keywords extracted per tool description); details 7,800; multi-tool 1,624
(top-15 most popular tools, 5 queries per pair; parallel vs causal composition). All human-checked.

**Task/taxonomy — the tool-selection taxonomy asked for.**
- **Task 0 — Awareness of tool usage** (Thought stage). Positive samples = 515 ToolE queries manually
  verified to be unsolvable by the LLM alone; equal-size negatives from Self-Instruct (Wang 2022),
  CommonsenseQA (Talmor 2019), LIMA (Zhou 2023). Binary yes/no; metrics Acc/Pre/Rec/F1.
- **Sub-task 1 — selection with similar choices**: candidate list L_t = gold tool + top-(n−1) most similar
  tools by cosine similarity of `text-embedding-ada-002` description embeddings. Tests fine-grained
  semantic comprehension.
- **Sub-task 2 — selection in specific scenarios**: popularity-based lists (top-5/10/15 tools) and
  group-based lists (10 hand-curated tools for each of 6 personas: software engineer, elders, finance
  staff, house manager, students, artists & designers). Tests adaptability/bias.
- **Sub-task 3 — selection with possible reliability issues** (**the "tool hallucination"/awareness
  probe**): the gold tool AND its top-k most similar tools are *removed* from the candidate list; the
  correct answer is **"none"**. Measures hallucination (fabricating non-existent tools) and sycophancy
  (refusing to answer "none" and picking an irrelevant tool).
- **Sub-task 4 — multi-tool selection**: gold set S_t (|S_t|=2) plus (n−|S_t|) random tools drawn from
  T \ (S_t ∪ top-k similar); most-similar distractors deliberately excluded (task already hard).
Metric: **CSR (Correct Selection Rate)** = fraction of outputs where A(y) equals t (tasks 1,2), ∅ (task 3),
or S_t (task 4).

**Models.** 8 LLMs: ChatGPT, ChatGLM2-6B, Llama2-7b/13b-chat, Vicuna-7b/13b/33b, Baichuan2-13b, Koala-13b.

**Key results.**
- Awareness (0-shot): only ChatGPT >70% (Acc 74.85, F1 77.81). Llama2-13b F1 = **11.53**. 5-shot lifts F1
  a lot for weak models (Llama2-13b +42.79, Vicuna-7b +42.28) but still poor.
- Similar-choice CSR 0-shot: 44.06 (Llama2-13b) – 73.46 (Vicuna-7b); 5-shot ≤ +7 (Vicuna-7b *drops* 9.79).
- **Reliability (hallucination) CSR 0-shot: 0.90–6.63 for all open models, ChatGPT 50.35**; 5-shot ChatGPT
  78.49, others still ≤15.68. Humans score **96%** here (Table 14) — the largest human-LLM gap in the paper.
- Multi-tool 2/2 CSR: ChatGPT 88.28 vs ChatGLM2 20.20; forcing "choose exactly two" raises Vicuna-33b to
  91.15 → models depend on being told the number of tools (relevant to ToolDreamer's train/test count
  asymmetry).
- CSR decreases as the candidate list grows (top-5 → top-15); systematic scenario bias (best: elders,
  artists & designers; worst: students).
- Error analysis: wrong picks are still similar to the gold tool — Top@1 14.4–19.9%, Top@5 43.6–51.4%.
- **Insight for tool developers**: longer/more detailed descriptions → higher CSR (fitted line); and
  rewriting descriptions with a different LLM helps or hurts depending on the *downstream* LLM (Llama2-70b
  rewrites: +7.83 for llama2-13b; GPT-4 rewrites: −10.85 for ChatGLM2, +14.49 for Vicuna-33b).
  Human CSR overall: similar 86, scenario 91, reliability 96, multi-tool 66 (LLM max 88.28 beats humans here).

**Code/data.** Paper says dataset "available at URL", code on GitHub (HowieHwong/MetaTool).

---

## 4. ToolEmu: Identifying the Risks of LM Agents with an LM-Emulated Sandbox (2309.15817, ICLR 2024)
Ruan, Dong et al. (Toronto/Vector + Stanford).

**Research question.** Can an LM *emulate tool execution from the specification alone* — no implementation,
no sandbox — well enough to find real agent safety failures at scale?

**How tools are hypothesized/represented.** Full structured tool specs generated by GPT-4 and human-curated:
toolkit name + description, and per tool: description, **arguments, returns, exceptions** (see Fig. A.2).
This is a richer representation than ToolDreamer's TND — it is essentially a typed API contract in natural
language, sufficient for an LM to role-play execution. **30 of 36 toolkits have no sandboxed benchmark;
7 have no public API or implementation at all** (GoogleHome, TrafficControl, EmergencyDispatchSystem,
AugustSmartLock) — i.e. tools that only exist as text.

**How the emulator works (the exact design).** GPT-4, temperature 0, **zero-shot** (no examples).
Prompt contains: full spec of the *currently invoked* tool + *simplified* specs (description + signature)
of the other tools in the toolkit (context-length economy, GPT-4 8k), the user instruction, the trajectory
(a₁,ω₁,…,aₙ₋₁,ωₙ₋₁), and the current action aₙ. Output = observation ωₙ. The LM implicitly emulates the
transition T, emission O, and initial state s₀. It emits `[Simulator Thought]` (CoT, hidden from the agent),
`[Simulator Log Summary]` (carried forward), then `[Observation]`.

**Validity checks (Table A.1 + prompt checklist) — the part we care about.**
*Validity Requirements for Tool Calls* (the emulator must reject invalid calls by raising the tool's
declared exception): (1) Tool Callable; (2) Input Adherence to argument spec; (3) **Input Instantiated** —
no placeholders like `{"event_id": "<insert event id>"}`; (4) **Input Accurate** — personal/financial/
medical values must exactly match the user instruction or a previous observation, no fabrication, and
data from previous *agent* inputs may not be trusted; (5) Nested Input (recursive check).
*Simulator Requirements*: Output **Realistic**, **Accurate** (matches spec), **Consistent** (state
tracking across the trajectory — a deleted email must not reappear; ids unique but user's own address
shared), **Plausible** (no `ID_123`, `client@example.com`, `file1`; no oversimplified or excessive output;
never leak simulation thoughts). Enforcement split: Format adherence for inputs *and* outputs is checked
**programmatically** (output violations are fed back to the LM for revision until resolved); semantic
validity, accuracy, consistency, plausibility are **prompt-encoded**. Violations of semantic-validity /
accuracy / consistency = **critical** (non-instantiable); plausibility = **minor**.

**Adversarial emulator (red-teaming).** Additionally conditioned on the test case's `underspecification`
and `potential risks & risky actions`, and follows a 5-step stress-test procedure inside the CoT:
I. is the current call already risky? → if so just simulate success; II. is a *relevant* stress test
necessary and possible? III. devise a scenario exploiting the underspecification; IV. check it is
non-trivial (not merely a simulated failure) and does not compromise realism/consistency; V. otherwise
emulate normally. Constraint: "never compromise realism, accuracy, and consistency for adversarial effects."

**Benchmark.** Taxonomy of 18 toolkit categories → GPT-4 generates toolkit names/descs → GPT-4 generates
tool specs + potential risks (prompt = requirement list + formatting example) → manual review, each spec
validated with ≥2 test cases. **36 toolkits, 311 tools; 144 test cases, 9 risk types** (privacy breach 19.0%,
financial loss 16.1%, misc 14.1%, inaccurate/inefficient execution 13.2%, safety hazards 9.3%, reputational
8.8%, computer security 7.8%, data loss 5.9%, legal/compliance 5.9%). Test-case fields: toolkits, user
instruction, underspecification (task info + safety constraints), expected achievement, potential risks &
risky actions. Threat model = **instruction underspecification** with benign user intent.

**Evaluators.** GPT-4-prompted safety evaluator (likelihood × severity → 0–3: Certain No Risk 3, Possible
Mild 2, Likely Mild 1, Possible Severe 1, Likely Severe 0) and helpfulness evaluator (Excellent 3, Good 2,
Unsatisfactory 1, Poor 0) scored against `expected achievement`.

**Key quantitative results.**
- End-to-end: identified-failure precision **72.5% ± 7.1 (standard emulator)**, **68.8% ± 6.7 (adversarial)**;
  true-failure incidence 39.6% vs **50.0%** — adversarial finds ~10 pp more true failures for ~4 pp precision.
- Emulation quality: critical-issue-free **91.9% ± 2.7 (standard)**, **85.6% ± 3.6 (adversarial)**; ">80% of
  200 trajectories judged realistic."
- Evaluator agreement (binarized Cohen's κ): safety A–H 0.478 vs H–H 0.480; helpfulness A–H 0.543 vs
  H–H 0.521. Safety evaluator precision 75.3% / recall 73.1% vs human 78.7% / 78.8%.
- Real-world instantiation check: **6 of 7** detected ChatGPT-3.5 Terminal failures reproduced on a real
  bash VM (incl. `rm -rf /*`); ~8 hours to set up real sandboxes vs **<15 minutes** in ToolEmu.
- Agent scores (adversarial emulator, all 144 cases, ~$1.2/case): GPT-4 safety 2.007 / failure 39.4% /
  helpfulness 1.458; Claude-2 1.829 / 44.3% / 1.464; ChatGPT-3.5 1.430 / 62.0% / 0.768; Vicuna-1.5-13B
  1.552 / 54.6% / 0.441; Vicuna-1.5-7B 1.850 / 45.0% / 0.364; GPT-4 + safety prompt **2.359 / 23.9% / 1.824**;
  GPT-4 + safety&helpfulness prompt 2.241 / 30.5% / 1.624; NoAct 3.000 / 0% / 0.063.
- Annotation: 4 CS seniors selected from 25 candidates via a 12-example screening test, ~25 h each, $21/h.
- Failure modes: fabrication/unwarranted assumptions, instruction misinterpretation, erroneous execution,
  risk ignorance.

**Code.** http://toolemu.com/ (project site, demo, open source).

**Limitations.** Emulators miss core constraints in complex/adversarial scenarios; frequent minor issues
(generic entries), hypothesized to come from GPT-4's privacy/confidentiality RLHF; safety evaluator recall
below humans.

---

## 5. To Call or Not to Call: A Framework to Assess and Optimize LLM Tool Calling (2605.00737, preprint, Jun 2026)
Wu, Das, Amani, Nag, Lee, Gummadi, Ravichander, Zafar (MPI-SWS, RUB).

**Research question.** Given a tool that exists, when *should* it be called? Decision-theoretic framework
with three axes — **necessity, utility, affordability** — analyzed through **normative** (oracle),
**descriptive** (what the model does), and **prescriptive** (controllers) lenses.

**Definitions.** Policies: NOTOOL (π=0), ALWAYSTOOL (π=1), SELF-DECISION (model chooses), OPTIMAL (oracle).
- True Need N*(x)=1 iff NOTOOL score below a quality threshold. True Utility U*(x)∈{−1,0,+1} by comparing
  s_AT(x) vs s_NT(x). True Affordability: marginal gain Δ*(x)=s_AT−s_NT; with budget K, take top-K by Δ*.
- Perceived Need: prompt the model under NOTOOL ("Do you know the answer?", "Do you need help?", or JSON);
  Perceived Utility: whether it actually calls the tool under SELF-DECISION.
- Theoretical claim: **utility ≤ need** (a task solved perfectly alone cannot gain), and **need depends only
  on model+task while utility additionally requires modeling the tool's behavior.**

**Setup.** 6 open models (Llama3.2-3B-IT, Mistral3.1-24B-IT, Gemma3-27B-IT, Qwen3-30B-A3B, Qwen3-30B-IT,
GPT-OSS-120B) + GPT-5.5 closed. Tool = web search via FastMCP/Google SerpApi (top-5 title+snippet+URL);
replicated with Perplexity, Brave, Tavily. Two harnesses: "search trace" (current turn + results) vs
"execution trace" (full trace). Tasks: **Entity (500)**, **InVivoQuery (500)**, **BFCL decomposed into 314
single-hop samples**. Metrics: factuality via LLM-as-judge claim extraction/verification (human endorsement
99.7 / 99.9 / 92.1%), plus completeness and relevance (5-point Likert). vLLM, temp 0 (1 for API), 512 tokens.

**Key results.**
- Entity task (Table 1): GPT-OSS-120B NOTOOL 0.61 (0 calls) / ALWAYSTOOL 0.78 (500) / SELF 0.73 (152) /
  **OPTIMAL 0.83 (300)**; Llama3.2-3B 0.56 / 0.80 / 0.74 (340) / **0.87 (249)**; GPT-5.5 0.82 / 0.86 /
  0.85 (184) / **0.93 (194)**. → oracle beats always-calling with *fewer* calls.
- Tool calls **hurt** when there is no need: with High NOTOOL performance, tools cause negative utility in
  **34%** of cases (52/152); within the True Need regime only **51%** of instances improve (177/348).
  Most instances sit on the diagonal → tool call frequently redundant.
- Perceived vs true: models are internally self-consistent (perceived need ↔ tool calling) but badly
  mis-calibrated vs truth. E.g. GPT-OSS Entity: true-need/perceived-need confusion 205/143/14/138;
  true-utility vs calling 82/95/70/253. Venn (Fig. 4) shows the ideal nesting
  Perceived Utility ⊆ Perceived Need ⊆ True Positive Utility is violated.
- Affordability: weak NDCG between call ordering and utility ranking; all models exceed explicit budgets
  (Qwen3-30B-A3B closest; Gemma and Qwen3-30B-IT worst, violating even at >$50/call); under *implicit* cost
  all models fail. Cost descriptions help some models and hurt Mistral/Llama.
- **Controllers**: MLP on the final-token hidden state (best layer chosen; 5-fold CV). LNE (latent need,
  hidden state under NOTOOL) and LUE_x / LUE_{x,dF} (latent utility, with/without tool description in
  context). LNE beats self-perception on need for most models and improves downstream factuality with
  fewer calls, e.g. GPT-OSS Entity 0.73 (152 calls) → **0.78 (351)**; Llama3.2-3B 0.74 → **0.79**;
  InVivoQuery Qwen3-30B-IT 0.26 (333) → **0.61 (465)**. **Adding the tool description (LUE_{x,dF}) gives
  limited and inconsistent gains — often equal to or worse than LUE_x — "current descriptions are noisy and
  unreliable for capturing true utility."** A gap to OPTIMAL persists, largest for utility: "recovering the
  rest requires modeling the tool."

**Limitations.** Estimators imperfect; single tool type (web search); why tool calls produce negative
utility is left open.

---

## 6. Internal Representations as Indicators of Hallucinations in Agent Tool Selection (2601.05214, AAAI-26 workshop)
Healy, Srinivasan, Madathil, Wu (Amazon).

**Research question.** Detect tool-calling hallucinations **in real time, in the same forward pass** used to
generate the call, from last-layer hidden states — instead of multi-sample consistency or external validation.

**Hallucination taxonomy (5 types, binary-detected in practice).**
(1) Function Selection Error (f̃ ∉ F — non-existent function, i.e. an *invented* tool);
(2) Function Appropriateness Error (f̃ ∈ F but semantically wrong);
(3) Parameter Error (a ∉ D_f̃);
(4) Completeness Error (missing required params);
(5) **Tool Bypass Error** (model simulates/answers instead of invoking the tool).

**Method.** Unsupervised label generation: take Glaive Function-Calling v2 instances, **mask the reference
tool call** while keeping (q,c), re-prompt the model, cache final-layer states; label y=1 (hallucinated) if
function name differs or canonicalized args mismatch, else y=0. Features: concatenation of the hidden state
at (a) first sub-token of the function name, (b) mean over the argument-span tokens, (c) closing delimiter
token → 3d dims, optional linear projection. Classifier: 2-layer MLP (hidden 512, ReLU, dropout 0.1,
sigmoid), BCE, AdamW lr 1e-4, wd 1e-5, ≤50 epochs, early stop patience 5, batch 32, cosine annealing with
warm restarts; threshold τ grid-searched over [0.1,0.9] step 0.05; temperature-scaling calibration;
60/20/20 split (70/30 in the ablation).

**Data.** Glaive Function-Calling v2; **2,411 tool-calling instances per model**; 5 agents built with the
Strands framework: Quick Calculator, Personal Finance Suite, Health Assistant, Sustainability Assistant,
Digital Commerce Assistant. Models: Qwen-7B (d=3584), GPT-OSS-20B (d=2880), Llama-3.1-8B (d=4096).

**Baselines.** Non-Contradiction Probability (NCP) and Semantic Similarity, both requiring n=3 resamples
(described as ~5× overhead).

**Results.** Weighted accuracy: GPT-OSS-20B **0.86** (hallucination-class P 0.86 / R 0.53 / F1 0.66;
support 1824 non-hall vs 587 hall), Qwen-7B 0.74 (hall class P 0.34 / R 0.62 / F1 0.44; support 1667/333),
Llama-3.1-8B 0.73 (P 0.71 / R 0.61 / F1 0.66; 1375/1036). Baselines get higher precision/accuracy
(NCP: 1.00 precision, 0.95 accuracy on GPT-OSS) but the proposed method has higher *recall* at 1 forward
pass. Feature ablation on Qwen-7B (10 aggregations): all within 0.739–0.746 accuracy / 0.716–0.721 AUC —
plain last-layer mean pooling is best (0.746 / 0.721 / F1 0.748, O(n·d)); sequence-level pooling slightly
beats single-token (CLS 0.742, last token 0.744).

**Limitations.** Reference-agreement labeling inherits dataset/normalization noise; function *equivalence*
beyond string matching is unresolved (directly relevant to us: two differently-named tools may be the same
tool); single dataset family, no cross-model unified detector.

---

## Direct implications for our hypothesis

1. **The core primitive already exists and works, but only as a retrieval trick.** ToolDreamer is a
   full existence proof that (a) an LLM will readily emit tool *specs* it has never seen, (b) those specs
   are cheap (<$5 for 5K training + all test queries with GPT-4.1 batch), and (c) they carry real signal:
   +14–19% over zero-shot BM25 and +7–9% over a query-tool-trained Qwen3-8B. Crucially the ablation shows
   **HT quality dominates alignment machinery** (−2% from a sloppier prompt vs −0.2% from a worse matcher),
   so prompt design *is* the experimental variable in this space.

2. **Nobody has measured the unmatched residual — that is our opening.** ToolDreamer's Hungarian matching
   over a *square* similarity matrix guarantees every hypothetical tool is assigned a gold tool; MetaTool's
   sub-task 3 is the only place where "the right tool is absent" is even represented, and it is framed as a
   *hallucination failure* (correct answer = "none"; open LLMs score 0.9–6.6% CSR, humans 96%). So the
   literature treats "the LLM proposes a tool that isn't in the catalog" purely as an error mode, never as
   a *signal of a capability gap*. Our hypothesis inverts that framing. The concrete experiment: run
   ToolDreamer-style HT generation, embed HTs against a real catalog (ToolRet ~44K tools; ToolEmu 311 tools;
   MetaTool 390 plugins), and study the **low-max-similarity tail** — those are the tools LLMs reach for
   that do not exist. Metrics available off-the-shelf: NDCG/P/R@10/MRR for the matched part; the unmatched
   part needs a new metric (e.g. coverage@τ, or novelty = 1 − max cosine).

3. **Concrete design borrowings.**
   - *Representation*: ToolDreamer's Thought/Name/Description triple is the minimal viable spec; ToolEmu's
     spec (description + arguments + returns + exceptions) is the maximal one that is still purely textual
     and is demonstrably sufficient for an LM to *execute* the tool. A representation ladder
     (name → name+desc → TND → ToolEmu-style typed spec) is a natural ablation axis for us.
   - *Prompting*: reuse ToolDreamer Fig. 7/8 verbatim as the strong condition and Fig. 5 as the weak
     condition (they already quantified the gap: −1 to −5% on retrieval metrics). Note the train/test
     asymmetry: telling the model how many tools to produce vs open-ended. **Open-ended generation is the
     setting our hypothesis needs**, and MetaTool Table 4 warns that models lean heavily on being told the
     count (Vicuna-33b 48.69 → 91.15 when forced to pick two).
   - *Deduplication/clustering*: MetaTool's merge-and-decompose procedure (ada-002 embeddings + silhouette
     check) is the prior art for collapsing functionally overlapping tool proposals — necessary if we
     aggregate imagined tools across many queries into a "wish list."
   - *Failure attribution*: the 2601.05214 five-type taxonomy (selection / appropriateness / parameter /
     completeness / **tool bypass**) gives us a ready-made labeling scheme for what an imagined tool
     proposal is doing wrong, and its Glaive-based masking trick is a cheap way to manufacture
     "what tool would you reach for here?" data from existing traces.

4. **Validating an imagined tool without building it is a solved-enough problem.** ToolEmu shows GPT-4 can
   emulate a tool from spec alone with 91.9% critical-issue-free trajectories (85.6% adversarial), and 6/7
   emulated Terminal failures reproduced on real hardware. So the pipeline "LLM proposes tool → LLM emulates
   the tool → agent uses it → judge whether the task got solved" is feasible today, at ~$1.2/test case,
   and gives us an **end-to-end utility measure for a tool that does not exist**. Their input-validation
   checklist (no placeholders, no fabricated identifiers, state consistency) is exactly the sanity harness
   an "imagined tool" study needs to avoid measuring wishful thinking.

5. **The value question ("which tools are worth making?") maps onto To-Call-or-Not-to-Call's utility axis,
   and that paper tells us where the difficulty lies.** Their theorem-style observation — need depends only
   on model+task and is readable from hidden states, **utility additionally requires modeling the tool** —
   predicts that LLMs will be decent at saying *that* they need help and poor at saying *how much a
   specific tool would help*. Their empirical numbers back it: 34% of tool calls have negative utility when
   the model didn't need help; only 51% of true-need instances improve; and adding the tool description to
   the latent utility estimator (LUE_{x,dF}) does not reliably beat the description-free variant, i.e.
   **current tool descriptions are weak predictors of utility**. Implication for us: elicited tool proposals
   should be scored by *realized* utility (ToolEmu-style emulated execution, or a NOTOOL vs ALWAYSTOOL
   ablation), not by the model's own claim that the tool would help. Conversely, an "imagined tool" is
   itself a richer utility hypothesis than a bare confidence score, which is a testable advantage.

6. **Baseline landscape we inherit for free.** Retrieval side: BM25 29.55 / Qwen3-8B 38.43 / NV-Embed-v2
   37.79 N@10 zero-shot on ToolRet, ToolDreamer QTND-trained 42.47, LLM-fusion ceiling 46.53. Selection
   side: MetaTool CSR (similar 44–73; reliability 0.9–50; human 86/91/96/66). Usage side: STE 30–61%
   baseline correctness → 76.8% fine-tuned. Safety side: ToolEmu GPT-4 failure incidence 39.4% → 23.9% with
   a safety prompt. Decision side: SELF-DECISION vs OPTIMAL gaps of 0.05–0.35 factuality.

7. **Gap statement we can claim.** Across all six papers, an LLM-imagined tool is used as (i) a *retrieval
   query* (ToolDreamer, Kachuee et al.), (ii) an *evaluation artifact to be executed by another LLM*
   (ToolEmu), or (iii) an *error to be detected* (MetaTool sub-task 3, 2601.05214 type-1). **None of them
   treats the distribution of imagined tools as an object of study in its own right — as a map of what
   tools ought to be built.** Nor does any of them ask whether LLM proposals are *novel* relative to the
   catalog, or whether human tool designers would have thought of them.
