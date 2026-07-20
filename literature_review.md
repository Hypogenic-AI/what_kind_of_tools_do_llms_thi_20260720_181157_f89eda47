# Literature Review — What kind of tools do LLMs think will solve problems?

**Hypothesis under study.** LLMs act on the world through tools that exchange information as
tokens. Because the *interface* to a tool is just text, we can elicit what tool an LLM would
reach for **without ever building it**. Open questions: (1) Do LLMs propose tools we would not
have thought of? (2) Can the distribution of elicited proposals tell us which tools are worth
building?

Scope: 75 papers downloaded (`papers/`), 4 clusters deep-read page-by-page. Detailed per-paper
notes with exact numbers live in `notes/` — this file is the synthesis. Corpus spans 2020–2026;
the field's centre of gravity moved from *tool use* (2023) → *tool creation* (2023–24) →
*tool retrieval at scale* (2024–25) → *agent skills / MCP ecosystems* (2025–26).

---

## 1. Research area overview

Four literatures bear on the hypothesis, and they are only loosely aware of each other.

**(a) Tool use.** Toolformer (2302.04761) and ReAct (2210.03629) established that an LM can decide
*when* to call an API. The scaling story is ToolLLM/ToolBench (2307.16789, 16,464 RapidAPI APIs),
Gorilla (2305.15334), HuggingGPT (2303.17580), Chameleon (2304.09842), ART (2303.09014). A key
result for us: **tool documentation alone suffices for zero-shot tool use** (2308.00675) — the
tool's *description*, not its implementation, is what the model reasons over. That is the
premise the hypothesis rests on, and it is empirically established.

**(b) Tool creation.** LATM (2305.17126), CREATOR (2305.14318), CRAFT (2309.17428),
TroVE (2401.12869), ToolLibGen (2510.07768), RefTool (2505.21413). Here LLMs *do* invent tools —
but essentially all of them emit **executable Python**, and quality is judged only extrinsically
(does the downstream answer improve). Ancestry: DreamCoder (2006.08381), Stitch (2211.16605),
LAPS (2106.11053) — library learning by compression.

**(c) Imagined tools.** The closest prior work. ToolDreamer (2510.19791) has GPT-4.1 write
*hypothetical tool* descriptions that are never implemented, purely as retrieval queries.
ToolEmu (2309.15817) has an LM *emulate* 311 tools from spec alone — 7 of which have no public
API at all. MetaTool (2310.03128) tests whether models know a needed tool is absent. STE
(2403.04746) imagines usage *scenarios* rather than tools.

**(d) Skills & MCP.** 2025–26 work where LLM-authored tools are a live ecosystem: agent-skill
marketplaces (2607.09065), SoK on agentic skills (2602.20867), MCP tool-description quality
(2602.14878), MCPToolBench++ (2508.07575). This supplies the **ground-truth "what humans and
agents actually built" distribution** that elicited proposals can be compared against.

---

## 2. Key papers

### 2.1 The imagined-tool cluster (closest prior work)

#### ToolDreamer — *Instilling LLM Reasoning Into Tool Retrievers* (2510.19791)
- **Contribution**: the only paper that generates tool descriptions *as an end in themselves*.
- **Method**: GPT-4.1 prompted as a "tool-crafting assistant" decomposes a query into subtasks
  (including *implicit* ones) and emits, per subtask, plain NL:
  `Thought: / Tool Name: / Tool Description:`. **No JSON schema, no args, no returns.**
  Hypothetical tools (HTs) are embedded with Qwen3-8B, matched 1:1 to gold tools by the
  **Hungarian algorithm**, and a retriever is trained with InfoNCE + LoRA (r=8); at inference
  per-HT ranked lists merge via **Reciprocal Rank Fusion**.
- **Data**: ToolRet — Web ~37K tools / ~5K queries; Code ~4K/~2K; Customized ~3K/~1K.
  5K training queries sampled from ~200K. Metrics NDCG/P/R@10, MRR.
- **Results**: BM25 +14–19%; trained Qwen3 42.47 NDCG@10 vs 39.87 query–tool baseline;
  LLM-fusion ceiling 46.53. Total elicitation cost **<$5**.
- **Critical ablation for us**: HT *quality* dominates the matching machinery (−2% for a sloppy
  prompt vs −0.2% for greedy instead of optimal matching).
- **Limitation that is our opening**: training forces #HTs = #gold tools, and the square Hungarian
  match **structurally discards unmatched HTs** — the unmatched tail is exactly the "novel tool"
  signal we care about. Code: `github.com/boschresearch/ToolDreamer` (not public as of retrieval).

#### ToolEmu — *Identifying the Risks of LM Agents with an LM-Emulated Sandbox* (2309.15817)
- **Proof that specs suffice**: GPT-4 (temp 0, zero-shot) emulates tool execution from
  `description + arguments + returns + exceptions` only. **36 toolkits / 311 tools, 7 with no
  public API whatsoever**; 144 test cases, 9 risk types.
- **Validity machinery we can reuse wholesale**: programmatic format checks plus a prompt-encoded
  checklist — input instantiated (no placeholders), input accurate (no fabricated IDs), output
  realistic / accurate / **consistent** (state tracked across calls) / plausible; violations
  graded critical vs minor. Achieved **91.9% / 85.6% critical-issue-free**.
- **External validity**: 6/7 terminal failures reproduced against real systems (15 min vs 8 h).
  Safety-evaluator agreement κ=0.478 vs human–human 0.480.

#### MetaTool (2310.03128)
- **ToolE**: 21,127 queries (20,630 single-tool + 497 multi-tool) over **390 OpenAI plugins**,
  generated by direct/emotional/keyword/details prompting.
- Tasks: tool *awareness* (515 pos + 515 neg), similar choices, scenario-specific selection
  (5/10/15 popularity, 6 personas), **reliability (gold tool deleted → correct answer is "none")**,
  multi-tool selection.
- **Headline number for us**: on the reliability split, correct-"none" rate is **0.9–6.6% for open
  models, 50.4% for ChatGPT, 96% for humans** — models overwhelmingly *fabricate a tool* rather
  than admit none fits. Longer tool descriptions raise fabrication. This is normally framed as
  hallucination; under our hypothesis **the fabrications are the data**.

#### To Call or Not to Call (2605.00737)
- Decomposes the decision into **necessity × utility × affordability**.
- **34% of tool calls hurt** when no need existed; only **51%** of true-need cases improve.
- Theoretically important: necessity is readable from hidden states, but **utility requires
  modelling the tool**, and injecting tool descriptions into the latent utility estimator gives no
  reliable gain ("descriptions are noisy") — a caution for any spec-only evaluation we design.

#### Internal Representations as Indicators of Hallucinations in Tool Selection (2601.05214)
- 5-type tool-hallucination taxonomy, including **inventing a non-existent function** and
  "tool bypass". Single-pass last-layer MLP probe, 2,411 Glaive instances/model, 0.73–0.86 acc.
- Gives us an off-the-shelf label set for classifying elicited proposals.

#### STE — *LLMs in the Imaginarium* (2403.04746)
- Imagines *queries* for 50 real ToolBench APIs, executes them (ReAct ≤4 calls), self-reflects,
  short+long-term memory; ~7K examples. GPT-4 60.8% → fine-tuned Mistral-7B **76.8%** (+46.7 abs).
  Ablations: −exec-feedback 50.5, −STM 53.9, −LTM 59.7.

### 2.2 Tool creation

| Paper | What the LLM emits | Scale | Headline |
|---|---|---|---|
| **LATM** (2305.17126) | Python + wrapper | 3 train / 3 val / 240 test × 6 tasks | GPT-3.5 user 66.4→79.7, 0→100; dispatcher 95% tool-ID. GPT-4 tool-maker 3–4/5 vs GPT-3.5 **0/5** on hard tasks; dominant failure = "not general enough" |
| **CREATOR** (2305.14318) | Python + doc-as-comments | 875 tools (MATH-alg), 4,595 (TabMWP) | Contributes **Creation Challenge** (2K questions unsolvable with existing tools) + 300-point tool-transfer set (63.0→78.3). **3-level taxonomy of what LLMs create**: wrap an API / concatenate APIs / hierarchical caller–callee (most common) |
| **CRAFT** (2309.17428) | Python + post-hoc GPT-4 name+docstring | VQA 525 / Tabular 181 / Math 282 tools; **$2,500 to build** | +43.16% rel. F1 on VQA. Ablating the **function-name** retrieval view costs most (>6.6 SAcc). Its retrieval trick — *ask the LLM to write the function name + docstring it wants* — is literally our elicitation, used only as a query |
| **TroVE** (2401.12869) | Python, training-free | **16 / 38 / 8** tools vs CRAFT's 282/181/525 | 79–98% smaller libraries at equal or better accuracy. Human study: reusable tools make verification **31% faster, +13% more accurate**; per-instance tools *slow* it by 20.4% |
| **ToolLibGen** (2510.07768) | Python + auto JSON schema | 48k/175k/142k per-question tools → **3.1k/8.9k/5.8k** library tools (15–25× compression) | Error split when tools exist: **44% the model ignores the tool**, 28% retrieval, 16% selection, 12% bad params. PoT < CoT nearly everywhere ⇒ *the knowledge inside the tool matters more than executability* |
| **RefTool** (2505.21413) | Textbook-grounded tools | Neal 84 / Univ. Physics 515 / Atkins 158 | +13.0% over creation baselines; **RAG over the same books does not help**. 73% validate first try. Cost ~$3. **Only precedent for non-executable spec-tools**: Zhuang↔Chinese pseudo-code tools judged by an LLM, +10.1 BLEU |

**Two findings recur and constrain any design.** First, **per-question tool creation fails at
scale** — TroVE's INSTANCE baseline is *worse than no tools* (TabMWP .36 vs .43; GQA .16 vs .37),
and SKILL-DISCO's 43-skill per-trace library *drops* ALFWorld success 99.3 → 53.0. Second,
**nobody measures novelty.** Quality is execution success, unit tests, or downstream accuracy.
The only intrinsic instruments that exist: CRAFT's cyclomatic complexity + Louvain class counts
(2.64/2.07/1.34 avg; 195/23/234 classes), TroVE's AST-depth + library size, and RefTool's
4-dimension human rubric (**Faithful / Function-Correct / Example-Correct / Useful**, 50 tools per
domain, all ≥89%).

### 2.3 Skills & MCP — the ground-truth "what got built" distributions

#### Inside the Skill Market (2607.09065) — *highest-value paper for the hypothesis*
First large-scale mining of agent-skill marketplaces (ClawHub, SkillHub, SkillNet, SkillsMP),
June 2026. Funnel: **775,790 crawled → 29,416 → 25,139 → 13,564 → 11,497 final** SE skills.
- **8-stage lifecycle taxonomy with counts**: Implementation 2,875 (25.0%), Testing 2,446,
  Code Review 2,198, Plan&Design 1,511, Maint&Ops 1,240, Deployment 609, Release 363,
  Requirement 255.
- **20-activity taxonomy**: Code Review 2,877 → Test Automation 2,343 → Security Auditing 1,970
  → … → LLM Agent Dev 270, Data Engineering 176.
- **Asset form: 63.8% Instruction, 18.6% Documentation, only 13.6% executable.** Published
  "skills" are mostly *prose specs* — direct evidence that the spec-level unit of analysis our
  hypothesis assumes is the one the ecosystem actually trades in.
- Only 6.3% cross-market overlap ⇒ enormous redundancy/fragmentation.

#### SoK: Agentic Skills (2602.20867)
Skill = `(C, π, T, R)`; 180 candidates → 65 papers → 24 systems. SkillsBench (86 tasks,
11 domains, 7,308 trajectories): **curated skills +16.2 pp, self-generated skills −1.3 pp**;
healthcare +51.9 pp vs SWE +4.5 pp; 2–3 focused skills +18.6 pp vs 4+ skills +5.9 pp;
"comprehensive" docs −2.9 pp; 16/84 tasks regress (worst −39.3 pp). ClawHavoc: ClawHub went
0 → **10,700+ skills in weeks, 1,184 malicious**, 36.8% with ≥1 flaw.

#### MCP Tool Descriptions Are Smelly! (2602.14878)
**856 tools across 103 MCP servers** extracted live via `tools/list`. Six-component rubric
(Purpose, Guidelines, Limitations, Parameter Explanation, Length&Completeness, Examples) → six
smells at **89.8 / 89.3 / 84.3 / 79.1 / 77.9 / 56.0%**; **97.1% have ≥1 smell, 2.9% clean**; no
official-vs-community difference. Augmentation: median +5.85 pp SR, +15.12% AE, but **+67.46%
steps** and 16.67% regressions. Repo cloned to `code/mcp-tool-descriptions/`.

#### Memento-Skills (2603.18743) & SKILL-DISCO (2606.26669)
Memento crawls a **~8k-skill GitHub catalog** (`skills.memento.run/market/`); its self-built
library grows 5 seeds → **41 (GAIA) / 235 (HLE)** skills clustered as Search/Web 48,
Quantum/Physics 47, Math/Chemistry 44, Code/Text 38, Download/Verify 28, Clinical/Excel 27,
Chess/Game 20, Python/Script 19 — **the closest existing "what an LLM chose to build"
distribution, and it tracks benchmark domain structure rather than any external need.**
SKILL-DISCO: per-trace induction yields 110/146 skills; corpus-level consolidation yields **5/20**.

### 2.4 Retrieval — why the elicited distribution matters practically
Retrieval is the binding constraint once catalogs are large. **Retrieval Models Aren't Tool-Savvy**
(2503.01763) shows off-the-shelf retrievers fail on tool descriptions; COLT (2405.16089) targets
completeness; PORTS (2607.05441), MassTool (2507.00487), Graph-of-Skills (2604.05333) and
Dynamic Tool Dependency Retrieval (2512.17052) all attack the same bottleneck. ToolLibGen's error
split (44% ignore / 28% retrieval / 16% selection) says the tool *existing* is far from sufficient.

---

## 3. Common methodologies

1. **Spec-only tool representation** — ToolEmu (full JSON spec), ToolDreamer (NL name+description),
   skill marketplaces (63.8% prose). Established as sufficient for reasoning (2308.00675).
2. **LLM-as-emulator** — ToolEmu's validated protocol for producing tool outputs without an
   implementation, with an explicit critical/minor violation checklist.
3. **Generate → abstract → validate → dedup** — CRAFT's pipeline; ToolLibGen's LLM tree-clustering
   (depth ≤4, 1k seed, 200-batch) + Code/Reviewing agent loop is the scaled version.
4. **Embedding + assignment matching** of proposed tools to a real catalog — ToolDreamer
   (Qwen3-8B + Hungarian + RRF); CRAFT's multi-view (name / docstring / query) retrieval.
5. **Execution-agreement selection** — TroVE picks among K=5 candidate tools by agreement, no
   labels needed. The main label-free quality signal in the literature.
6. **Compression as a value metric** — DreamCoder / Stitch / TroVE / ToolLibGen all treat
   *how much a library compresses a task distribution* as the measure of a good abstraction.

## 4. Standard baselines
- **No tools** (CoT / direct) — non-trivial: PoT < CoT in ToolLibGen, and tools hurt in 34% of
  unnecessary-call cases (2605.00737).
- **Per-instance tool creation** (TroVE INSTANCE, CREATOR) — the weak upper-frequency bound.
- **Retrieve from a curated real catalog** (CRAFT, ToolBench, StableToolBench).
- **Query→tool dense retrieval without elicitation** (ToolDreamer's 39.87 NDCG@10 baseline).
- **BM25** — surprisingly strong on tool text; the standard sanity floor.
- **Human tool authors** — MetaTool's 96% human vs 0.9–6.6% model gap; RefTool's expert rubric.

## 5. Evaluation metrics
| Metric | Where | Use for us |
|---|---|---|
| NDCG/P/R@10, MRR | ToolDreamer, ToolRet | Does an elicited spec retrieve the right real tool? |
| SoPR / SoWR | StableToolBench | Stable end-task success on 765 solvable queries |
| pass^k | τ-bench | Reliability over repeated trials |
| AST sub-tree match + hallucination rate | Gorilla APIBench | Grounding of a proposed call |
| Correct-"none" rate (CSR) | MetaTool reliability split | Whether a model knows a tool is missing |
| Library size / compression ratio | TroVE, ToolLibGen | Redundancy of the proposed set |
| Cyclomatic complexity, Louvain class count | CRAFT | Intrinsic structure of a tool set |
| Faithful / Function-Correct / Example-Correct / Useful | RefTool | Human rubric adaptable to specs |
| Critical vs minor validity violations | ToolEmu | Whether an emulated tool is coherent |

## 6. Datasets in the literature
See `datasets/README.md` for what is downloaded. In the literature:
ToolBench/RapidAPI 16,464 APIs (49 categories); APIBench 1,645 APIs + 16,450 pairs; API-Bank
**2,138 LLM-invented APIs over 1,000 domains** plus 73 hand-built runnable ones; ToolQA 1,530
questions / 13 tools; τ-bench 28 APIs / 165 tasks; MetaTool ToolE 21,127 queries / 390 plugins;
MCPToolBench++ 1,509 queries / 87 tools from a >4,000-server crawl; skill marketplaces 11,497
SE skills; 856 live MCP tool descriptions.

---

## 7. Gaps and opportunities

1. **No one studies the distribution of imagined tools as a map of what to build.** Elicited tools
   appear only as retrieval queries (ToolDreamer, CRAFT), emulation targets (ToolEmu), or *errors*
   (MetaTool, 2601.05214). The hypothesis's framing — proposals as a **demand signal** — is unclaimed.
2. **The novel tail is systematically discarded.** ToolDreamer's square Hungarian match forces
   1:1 onto gold tools; MetaTool scores fabrication as failure. Both throw away precisely the
   unmatched proposals that would answer "would LLMs suggest something we hadn't thought of?"
3. **Novelty and usefulness of a proposed tool are never measured intrinsically.** Every quality
   signal is downstream accuracy of an *implemented* tool. RefTool's Zhuang translation result is
   the single precedent that non-executable spec-tools can be evaluated and still pay off.
4. **Supply-side distributions exist but have never been compared to a demand-side elicitation.**
   We now have three independent measured "what got built" distributions (marketplace lifecycle
   and activity counts; Memento's clusters; the MCP smell profile) and zero elicited counterparts.
5. **Self-generation is redundant or net-negative when unfiltered** — SoK's −1.3 pp,
   SKILL-DISCO's 99.3→53.0, TroVE's INSTANCE below no-tools. So the interesting quantity is not
   raw proposals but **what survives consolidation** (ToolLibGen's 15–25× compression;
   SKILL-DISCO's 110→5).
6. **Elicitation is cheap.** ToolDreamer's entire hypothetical-tool generation cost <$5; RefTool
   ~$3/domain vs CRAFT's $2,500 build. The economics strongly favour spec-level study.

---

## 8. Recommendations for our experiment

**Design.** Elicit tool proposals as **structured specs, not code** — ToolDreamer's
`Thought / Tool Name / Tool Description` extended with ToolEmu's `arguments / returns / exceptions`
fields. This keeps cost near zero and matches the 63.8%-prose reality of the skill market.

**Problem corpora (downloaded).** Use a deliberately *heterogeneous* mix so the proposal
distribution is not an artefact of one benchmark's domain structure — which is exactly the
confound Memento-Skills exhibits:
- **`datasets/wildchat_subset/` (20,000 real English user first-turns)** — the demand-side corpus.
  This is the one that can surface tools nobody has built, because the requests were not written
  with any tool catalog in mind.
- ToolQA (1,530 q / 13 tools), τ-bench (165 tasks), GAIA-style multi-step, plus GSM8K / MATH-500 /
  MMLU-Pro / HumanEval / SWE-bench-Verified as controlled contrasts (math and code are where the
  literature says tools are already saturated — good negative controls).

**Comparison catalogs (downloaded).** Match proposals against
`datasets/toolenv_stabletoolbench/` (**12,305 tool JSONs, 49 categories**),
`datasets/apibench_gorilla/` (1,645 APIs), `datasets/mcptoolbench_pp/`, and the MCP registry pull.
**`datasets/api_bank/` is uniquely valuable**: its 2,138-API training catalog is *itself*
LLM-imagined, giving a ready-made imagined-vs-real contrast.

**Matching.** Reuse ToolDreamer's embed-and-align pipeline but **replace the square Hungarian
assignment with a rectangular / thresholded match that preserves unmatched proposals** — the
unmatched set is the primary dependent variable, not noise. Report coverage (proposals matching an
existing tool), redundancy (proposals matching each other), and the novel residual.

**Baselines.** (i) BM25 and dense query→tool retrieval without elicitation, to show elicitation
adds signal; (ii) per-instance proposals without consolidation, the known-bad condition;
(iii) the measured supply distributions (skill-market 8-stage/20-activity counts, Memento clusters)
as the "what humans built" reference; (iv) human-written tool wishes on a sample, given MetaTool's
96%-vs-6% human–model gap.

**Metrics.** Retrieval NDCG/R@10 against real catalogs; novel-residual rate; consolidation
compression ratio (target the 15–25× ToolLibGen band); inter-model agreement on proposals across
several LLMs — **convergence across independent models is the cheapest available proxy for "this
tool is worth making"**; and RefTool's 4-dimension rubric adapted to specs for a human-rated sample.

**Methodological cautions.** (1) Longer descriptions increase fabrication (MetaTool) — control
spec length. (2) Tool descriptions are noisy features (2605.00737) — do not rely on a single
embedding view; CRAFT shows the *function name* view carries the most signal. (3) 97.1% of real
MCP descriptions are "smelly", so the real catalog is a noisy matching target — normalize both
sides. (4) Elicited proposals will track benchmark domain structure; the WildChat arm is the
control for that.
