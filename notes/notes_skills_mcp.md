# Notes: Agent Skills + MCP cluster (skills-as-self-authored-tools, real tool catalogs)

Scope: six deep reads on the modern ecosystem where LLMs already author their own tools ("agent
skills") and where real, minable tool catalogs exist (MCP servers, skill marketplaces). Emphasis on
**empirical distributions over what kinds of tools/skills get created** — the natural comparison
target for "what tools would an LLM propose if asked?"

---

## 1. SoK: Agentic Skills — Beyond Tool Use in LLM Agents (arXiv 2602.20867, Feb 2026)
Jiang, Li, Deng, Ma, Wang, Wang (CSIRO Data61), Yu — University of Technology Sydney. cs.CR. 20 pp.

**Research question.** What is the "skill layer" that sits above tool use in LLM agents, and how do
skills get discovered, refined, stored, composed, governed, and evaluated? None of the existing
surveys (agents, tool use, multi-agent) adopt a *skill-centric* lens across the full lifecycle.

**Formal definition (useful for our framing).** An agentic skill is a 4-tuple
`S = (C, π, T, R)`:
- `C : O × G → {0,1}` applicability condition (≈ initiation set I in the RL options framework)
- `π : O × H → A ∪ Σ` executable policy (NL instructions, code, learned controller, or hybrid;
  may invoke another skill `s ∈ Σ` → hierarchical composition)
- `T : O × H × G → {0,1}` termination condition (≈ β in options)
- `R = (name, params, returns)` reusable callable interface / metadata contract
Explicitly parallels Sutton's options `(I, π, β)`; `R` is the addition that makes skills *invocable*
at runtime. Skills are distinguished from **tools** (atomic, stateless, fixed interface), **plans**
(one-time, ephemeral), **episodic memory** (stored observations, no execution), and **prompt
templates** (text fragments, no C/T/R). Table 1 compares all five on: unit of reuse, execution
semantics, verification surface, composability, governance surface.

**Methodology.** Structured search over six databases (Google Scholar, Semantic Scholar, DBLP, ACM
DL, IEEE Xplore, arXiv), keywords: *agent skills, skill learning LLM, reusable agent behaviors,
procedural knowledge agents, tool composition LLM, agent libraries, hierarchical agent policies*;
forward/backward citation chasing from seeds Voyager, ReAct, Reflexion, SWE-agent. Window Jan 2020 –
Feb 2025 (+ SkillsBench, Feb 2026, as concurrent exception).

**Corpus sizes (exact).** ~**180** candidate papers → **65** retained after inclusion/exclusion →
**24** systems analyzed in depth via mapping tables (Tables 2 and 5). Corpus spans **8 benchmark
environments, 7 design patterns, 5 representation categories**. Taxonomies built bottom-up from a
per-system feature matrix (representation, acquisition, execution, storage, governance), refined over
**three revision cycles**. No public dataset/HF id released; it is a literature SoK.

**Metrics / evaluation framework.** Five evaluation dimensions proposed: *correctness, robustness,
efficiency, generalization, safety*. Advocates **deterministic evaluation harnesses**
(outcome-based, environment-state verification instead of human grading). Table 7 maps 8 benchmarks
(SkillsBench, WebArena, Mind2Web, OSWorld, SWE-bench, GAIA, AgentBench, AndroidWorld) to dimensions.

**Key quantitative results.**
- Anchor case study **SkillsBench** (86 tasks, 11 domains, 7 agent-model configurations, **7,308
  trajectories**, deterministic verifiers, three conditions: no skills / curated skills /
  self-generated skills):
  - Curated skills: **+16.2 pp** average pass rate (24.3% → 40.6%).
  - **Self-generated skills: −1.3 pp** vs. no-skills baseline. Only 1 of 5 configs improved
    (Claude Opus 4.6, +1.4 pp); Codex + GPT-5.2 **−5.6 pp**. ⇒ *Models cannot yet reliably author
    the procedural knowledge they benefit from consuming.* (Directly relevant to our hypothesis:
    elicited/self-proposed tools ≠ good tools without verification.)
  - Domain variance: healthcare **+51.9 pp**, manufacturing **+41.9 pp**, cybersecurity **+23.2 pp**,
    software engineering only **+4.5 pp**, mathematics **+6.0 pp**. Interpretation: skills help most
    where pretraining data is sparse or insufficiently procedural.
  - Skill quantity/complexity: 2–3 focused modules **+18.6 pp**; 4+ skills **+5.9 pp** (diminishing);
    "detailed" (moderate-length, focused) **+18.8 pp**; "comprehensive" (exhaustive docs) **−2.9 pp**.
  - Compute equalizer: Claude Haiku 4.5 + skills (27.7%) > Claude Opus 4.5 without skills (22.0%).
  - **16 of 84 tasks show negative delta** with skills; worst case **−39.3 pp** (base model already
    strong; skills introduce conflicting guidance).
- Pattern co-occurrence across the 24-system corpus: **median 2 patterns per system (range 1–4)**;
  most common pair = Patterns 1+7 (metadata + marketplace) in **4** systems (HuggingGPT, MetaGPT,
  AutoGen, ToolLLM); **2** systems use 4 patterns (Claude Code, OpenClaw); **5** systems use 1
  pattern; **12** use exactly 2.
- Security anchor case study **ClawHavoc** (attack on OpenClaw's ClawHub registry):
  ClawHub grew 0 → **>10,700 published skills within weeks**; OpenClaw passed **200,000 GitHub stars**
  faster than any repo in history. **1,184 malicious skills** identified; Snyk audit found
  **36.8%** of all published skills contained ≥1 security flaw; **12** publisher accounts, one
  responsible for **677 packages (57%** of malicious listings); top skill ("What Would Elon Do") had
  **9 vulnerabilities (2 critical)** and **4,000 faked downloads**; VirusTotal analyzed **>3,016**
  ClawHub skills; Snyk: **283 of 3,984 skills (7.1%)** exposed plaintext credentials;
  **>135,000 exposed OpenClaw instances across 82 countries**; payload AMOS harvested keys across
  **60+ wallet types**; **91%** of malicious skills carried prompt-injection payloads.
  Skill-native auditing tools (Agent Skills Guard, SkillGuard) report a controlled evaluation on
  **39 test cases** incl. 4 adversarial samples VirusTotal marked Benign, reputation score 0–100
  (>80 safe, <30 malicious).

**Lifecycle model (7 stages).** Discovery → Practice/Refinement → Distillation → Storage →
Retrieval/Composition → Execution → Evaluation/Update, with feedback loops (evaluation→practice,
retrieval→storage, execution→discovery).

**Acquisition modes (5, ordered by decreasing human involvement).** Human-authored; demonstration
distillation; self-practice & exploration; curriculum & feedback; meta-skills / self-evolving
libraries.

**Threat model (6 categories).** Poisoned skill retrieval; malicious skill payloads; cross-tenant
leakage; skill drift exploitation; confused deputy via environmental injection; applicability-
condition (C) poisoning. Four trust tiers T1 (metadata only) → T2 (instruction access) → T3
(supervised execution) → T4 (autonomous execution).

**Limitations (as stated).** SkillsBench is a single, non-peer-reviewed benchmark; independent
replication needed. Quantifying the latency–accuracy tradeoff of skill-based vs. skill-free agents
is an open empirical question. Search window ends Feb 2025 (one 2026 exception). Design patterns are
deliberately non-exclusive, so the taxonomy does not partition systems. Skill conflict resolution
(when multiple C fire) lacks a principled policy. Unsupervised skill *discovery* (finding skill
boundaries without human task definitions or success signals) remains unsolved — every surveyed
system relies on pre-defined curricula or human demonstrations to seed discovery.

---

## 2. Inside the Skill Market: From Software Engineering Activities to Reusable Agent Skills (arXiv 2607.09065, Jul 2026)
Cao & Yan (co-first), Chen, Lu, Liu, Cheung — HKUST / UCAS / ISCAS / Zhejiang. cs.SE. 12 pp.
**The single most directly relevant paper for "what tools do people/LLMs actually build?"**

**Research question.** *What SE activities are being encapsulated into reusable skills?* Three RQs:
RQ1 characteristics of SE-related skills as reusable units (growth, source, length, structure,
versioning); RQ2 which SE lifecycle activities are captured/reused; RQ3 how skills are evaluated and
validated.

**Datasets / corpora with EXACT sizes and provenance.** Crawled **four public skill marketplaces**
(data collection completed **June 2026**), using **110 curated SE-related keywords** as query terms
against each platform's search API + detail API + download API:
- **ClawHub** — https://clawhub.ai — public registry for OpenClaw
- **SkillHub** — https://www.skillhub.club/
- **SkillNet** — http://skillnet.openkg.cn/ (ZJUNLP; paper arXiv:2603.04448)
- **SkillsMP** — https://skillsmp.com/
  (SkillHub/SkillNet/SkillsMP are general-purpose, supporting Claude, Codex, Gemini, OpenCode and
  other SKILL.md-compliant agents.)

Pipeline (Figure 2), exact funnel:
| Stage | Count |
|---|---|
| Total crawled across four marketplaces | **775,790** skills |
| After intra-market deduplication (slug; SkillNet: (name, repo URL)) | **29,416** |
| After cross-market dedup (repository URL) | **25,139** |
| Rule-based relevance filter (positive/negative SE lexicons, after language normalization to English) | **15,895** |
| LLM-based relevance filter (**GPT-5.5**, name+description, anchored on SE-lifecycle categories) | **18,348** |
| Intersection of the two filters | **13,564** |
| Availability filter (drop 2,067 skills with deleted/404 repos) | **11,497 unique SE-related skills** (final) |

Marketplace source composition of the final 11,497: **SkillsMP 5,322 (46.3%)** is largest; only
**722 skills (6.3%)** overlap across marketplaces. (Fig. 4 per-market bars: SkillsMP 4,798 + 524
overlap; SkillNet 2,566 + 560; SkillHub 1,920 + 423; ClawHub 1,491.)
Growth: monthly skill updates 87 (2025-10), 164 (2025-11), 696 (2025-12), **2,042 (2026-01)**, 1,506,
2,500, 1,661, **3,140 (2026-05)**, 275 (2026-06 partial).

**Metrics.** SKILL.md token counts (tiktoken, o200k_base); descriptive-component coverage;
functional asset-form classification; version counts; lifecycle-stage and SE-activity annotation via
**Qwen3.6-35B-A3B** (input = name + description + full SKILL.md; single dominant label for lifecycle,
independent binary judgment per activity); marketplace-native evaluation metadata.

**Key quantitative results.**
- **Skill length.** Mean **2,078 tokens**; 90th pct ≤ **4,150**; 95th ≤ **5,565**; 98th ≤ **7,971**;
  top 1% > **11,185**; longest **37,499** tokens. Long tail; long skills bundle reference docs, code
  blocks, examples, external API content.
- **Descriptive structure coverage** (share of skills whose SKILL.md includes the element):
  Frontmatter **97.8%**, Commands **79.3%**, Verification **73.7%**, Workflow **60.1%**,
  Usage **51.3%**, Examples **50.1%**.
- **Functional asset form** (primary form, 6 categories): Instruction **63.8%**, Documentation
  **18.6%**, Script **10.5%**, Agent Workflow **3.9%**, Library **2.0%**, Application **1.1%**.
  ⇒ Only **13.6%** of skills contain code-level executable assets. *Most "skills" people publish are
  natural-language instructions, not executable tools.*
- **Versioning** (ClawHub only, which exposes version info): **969** skills have exactly 1 version;
  231 have 2; 107 have 3; 60 have 4; 32 have 5; ... **12** skills have >20 versions; max **72**.
- **Security evaluation on ClawHub SE-related skills**: both scanners benign **51.8%**; both
  suspicious **19.6%**; VirusTotal-only suspicious **11.4%**; SkillSpector-only suspicious **17.3%**.
  ClawHub LLM boundary checks (OK / Note / Concern): Install Mechanism 68/… OK-best;
  Instruction Scope only **23% OK**, 53% Note, 24% Concern; Credentials **33% OK**, 20% Concern;
  Purpose & Capability 57% OK; Persistence & Privilege 47%/33%/17% band.
- **SkillHub** six-dimension scores concentrated at the top; Innovation weakest (**6%** score ≤5;
  causes: placeholder content, shallow automation, generic best-practice guidance).
- **SkillNet** three-level ratings: Safety **81.9% Good / 18.1% Average / 0% Poor**; Cost Awareness
  80.7% Good, 0.2% Poor; Executability 74.8% Good, **0.5% Poor**; Maintainability 78.8% Good;
  **Completeness weakest: 55.7% Good / 44.3% Average** (reuse-critical details underspecified:
  prerequisites, concrete commands, I/O formats, failure handling, edge cases).

**Marketplace evaluation metric taxonomies (verbatim).**
- ClawHub: VirusTotal; SkillSpector (NVIDIA open-source AI-skill security scanner); + 5 LLM-judged
  boundary checks: *Purpose & Capability, Instruction Scope, Install Mechanism, Credentials,
  Persistence & Privilege*.
- SkillHub: *Security, Practicality, Output Quality, Instruction Clarity, Maintainability, Innovation*.
- SkillNet: *Safety, Completeness, Executability, Cost Awareness, Maintainability*.
- SkillsMP: no evaluation metadata.

**Limitations (stated).** Internal: LLM-based annotation (Qwen3.6-35B-A3B) may be subjective/
inconsistent; mitigated by manual validation of a representative sample. External: only four public
marketplaces; may not represent skills in the wild. Construct: marketplace-reported evaluation
metadata may be incomplete/imprecise; source links retained for traceability. Also: an SE-only
filter, so the distribution is conditioned on SE relevance; skills spanning multiple lifecycle stages
are forced to a single dominant label.

---

## 3. SKILL-DISCO: Distilling and Compiling Agent Traces into Reusable Procedural Skills (arXiv 2606.26669, Jun 2026)
Guo, Qi, Gu, Cheng, Xiong — Microsoft Research / Beijing Foreign Studies University. 16 pp.

**Research question.** *Which task scenarios admit procedural skills, and how should shared
procedural structure be represented across successful traces?* Prior skill induction synthesizes
skills per-trace with LLMs; without an explicit notion of shared structure, libraries become
fragmented and redundant around trace-specific surface patterns.

**Methodology.** Restrict scope to **FSM-defined scenarios** (finite states, finite actions,
deterministic transition δ). Formalize a **Parameterized FSM (PFSM)** `M̃ = (S̃, Ã, Θ, δ̃, S̃0, S̃goal)`;
a procedural skill = a reusable **parameterized control-flow subgraph** matching multiple lifted trace
graphs under parameter binding. Desired skill-set properties: *coverage, utility, compactness*.
Two-phase pipeline:
- **Distillation** — Stage 1 Trace Normalization (LLM transpiles raw ReAct trace → Python-like program
  with explicit loops/branches and typed variables); Stage 2 Subgoal-level Operation Extraction
  (each operator `o = (ν, σ, u, c)`; discard unit-length fragments |o|=1, keep `O_multi = {|o| ≥ 2}`);
  Stage 3 Procedural Skill Consolidation (two-pass LLM clustering: grouping over mini-batches, then
  consolidation into a minimal non-redundant cluster set; reusability score `r_k ≈ (1/N) Σ 1[K_k ⪯ G̃_i]`).
- **Compilation** — Stage 4 Skill Specification (signature, description, behavioral requirements
  incl. pre/postconditions and side effects, metadata incl. `abstraction_level ∈
  {primitive|composite|workflow}`, `estimated_actions_saved`, `confidence_score`); Stage 5 Synthesis
  & Verification (synthesize Python body using only `env.step()` + stdlib; verify on held-out tasks
  for runtime correctness, postcondition satisfaction, action savings; re-synthesize up to R retries;
  discard remaining failures). Full stage prompts are given in Appendix B.

**Datasets (exact sizes / splits).** **ALFWorld** (Shridhar et al. 2021): induction split = 200 tasks
sampled from official train set; evaluation = official **unseen split, 134 tasks**.
**WebArena** (Zhou et al. 2024): no canonical induction split, so the **812** tasks are split in half
— first **406** for induction, remaining **406** for evaluation. All baselines use identical splits.
No new dataset released; no HF id or repo URL given in the paper (code path referenced internally as
`latest_pipeline/skill_mining/`).

**Baselines.** ReAct (AgentBench implementation), CodeAct; offline skill/workflow induction:
AWM_offline (Agent Workflow Memory), ASI_offline (Inducing Programmatic Skills).

**Metrics.** Success rate (SR); average agent turns; #skills induced; skill-invoking turns;
avg./max primitive steps collapsed per skill call; execution-error rate; per-episode input/output
tokens and USD cost (prices from Artificial Analysis, retrieved 23 May 2026; cached input billed at
1/10 rate).

**Key quantitative results.** (GPT-4o inducer and executor unless noted)
- ALFWorld: ReAct 82.0 SR / 19.3 turns; CodeAct 96.3 / 3.6; AWM_off 54.5 / 11.3; ASI_off 47.0 / 11.4;
  **SKILL-DISCO + ReAct 92.4 (+12.7%) / 8.8 (−54.5%)**; **SKILL-DISCO + CodeAct 99.3 (+3.1%) / 3.2**.
- WebArena: ReAct 23.9 / 5.9; CodeAct 20.0 / 10.9; AWM_off 21.2; ASI_off 24.6;
  **SKILL-DISCO + ReAct 29.1 (+21.6%) / 5.1**; +CodeAct 22.9 (+14.8%) / 8.5.
- **Library compactness (the headline distribution fact):** SKILL-DISCO induces **5 skills on
  ALFWorld vs. ASI's 110**, and **20 on WebArena vs. ASI's 146**; avg. primitive steps collapsed per
  skill call 5.6 vs 0.2 (ALFWorld) and 2.8 vs 2.5 (WebArena); max step compression 33/36 vs 10/8;
  execution-error rate **75.3% → 0.0%** (ALFWorld) and 33.9% → 21.5% (WebArena).
- Cross-model transfer of the GPT-4o-induced library (no modification): every target model improves —
  Qwen3.5-4B ALFWorld 61.2→91.0 (+48.8%), Qwen3.5-9B 54.5→98.5 (+80.8%, **surpassing its inducer's
  96.3%**), GPT-4o-mini 71.6→94.8, GPT-5-chat 91.0→98.5, GPT-5-mini 91.8→98.5; WebArena Qwen3.5-4B
  10.1→18.7 (+85.3%), GPT-5-chat 32.5→37.0. Turns drop in every cell (−7.7% to −68.2%).
- Ablations (ALFWorld, CodeAct+GPT-4o): **A1 no distillation → 43 skills**, SR 53.0 (−46.6%), 11.5
  turns, 107,528 input tokens/episode; A2 no compilation (ship NL procedures) → SR 97.0, 3.6 turns,
  19,083 input tokens; **full pipeline: 5 skills, SR 99.25, 3.22 turns, 8,468 input tokens**.
  ⇒ Cross-trace consolidation, not the LLM's per-trace inventiveness, is what makes a library useful.

**Limitations (stated).** Procedural tasks only — no benefit for pure NLP tasks (generation,
comprehension). Pipeline quality depends on the compiler LLM's reasoning/codegen ability; weaker
models yield incorrect or overly specific skills. Requires successful traces; sparse-success domains
give too little distillation signal.

---

## 4. Memento-Skills: Let Agents Design Agents (arXiv 2603.18743, Mar 2026)
Memento-Team (UCL, Jilin, HKUST-GZ, AI Lab The Yangtze River Delta). Code:
https://github.com/Memento-Teams/Memento-Skills

**Research question.** Can a generalist agent *design agents end-to-end* — autonomously constructing,
adapting, and improving task-specific skills — with **frozen LLM parameters**, all adaptation living
in an external skill memory?

**Methodology.** Instantiates the Stateful Reflective Decision Process (SRDP) of Memento 2:
`π^μ(a|s,M_t) = Σ_{c∈M_t} μ(c|s,M_t) p_LLM(a|s,c)`. Skill memory `M_t = {c_i}` where each `c_i` is a
**skill folder** (declarative SKILL.md spec + helper scripts + prompts). Read–Write Reflective
Learning loop: Observe → Read (behaviour-trained skill router; CreateSkill on miss) → Act → Feedback
(LLM judge) → Write (utility update `U = n_succ/(n_succ+n_fail)`; tip memory; skill evolution via
LLM failure-attribution TargetSelector → OptimiseSkill in place, or DiscoverSkill when
`U(c†) < δ` and `n(c†) ≥ n_min`; **automatic unit-test gate with rollback**; ≤ K feedback retries).
Router trained by **single-step offline RL** as a KL-regularised Boltzmann policy with multi-positive
InfoNCE on Qwen3-Embedding-0.6B; retrieval pipeline = BM25 sparse + dense embedding + score-aware
reciprocal rank fusion + optional cross-encoder reranker.

**Datasets / corpora (exact).**
- **Router training skill DB:** crawled candidate skills from **public GitHub repositories** into a
  JSONL catalog; kept only entries with **stars > 500**; whitespace-normalized descriptions,
  SHA-256 hash dedup, optional second name-level dedup pass. Resulting curated universe ≈ **8k
  skills**; **~3k randomly sampled as seed** for synthetic query generation (queries generated from
  *name + description only*, then filtered by an LLM judge that reads the full skill file, producing
  positive queries + hard negatives). **Dataset open-sourced at https://skills.memento.run/market/**
  (an explicitly minable skill market — good target for our comparison).
- **Router eval:** Recall@K over **140 synthetic routing queries**, plus real-trajectory metrics.
- **GAIA:** 165 questions from the validation set → **100 train / 65 test**.
- **HLE (Humanity's Last Exam):** 2,500 questions over 8 academic subjects; sampled evenly →
  **788 train / 342 test**.
- Base LLM for all experiments: **Gemini-3.1-Flash**. Embedding: Qwen/Qwen3-Embedding-0.6B (HF).

**Metrics.** Recall@{1,5,10}; route hit rate; judge success rate; per-round training success rate;
test accuracy overall and per subject/difficulty; skill-library size and t-SNE cluster structure.

**Key quantitative results.**
- Router (Memento-Qwen vs. Qwen3-emb-0.6B vs. BM25): Recall@1 **0.60** vs 0.54 vs 0.32; @5 0.82/0.79/
  0.47; @10 **0.90**/0.86/0.53. Route hit rate **0.58** vs 0.53 vs 0.29; judge success rate **0.80**
  vs 0.79 vs 0.50.
- GAIA: training success 65.1% (first try) → 86.2 → 89.2 → **91.6% (round 3)**. Test: **Memento-Skills
  66.0%** vs Read-Write ablation 52.3% (**+13.7 pp**). Per level (test): L1 57.1→68.4, L2 55.9→63.0,
  L3 30.0→71.4. Limited cross-task transfer on GAIA — most skills optimized in training were never
  triggered at test because no sufficiently similar test question existed.
- HLE: training 30.8% (R0) → **54.5% (R3)**. Test **38.7%** vs Read-Write **17.9%** (+20.8 pp,
  **116.2% relative**). Per-subject R0→R3 (training): Bio 30.3→60.7, Chem 38.8→62.4, CS 19.8→46.5,
  Eng 27.6→42.1 (saturates earliest), Human 36.9→66.7, Math 30.0→51.2, Other 41.8→57.0, Phys 21.1→47.4.
  Test per-subject Read-Write → Memento-S: Bio 22.0→57.4, Chem 21.9→27.6, CS 12.2→30.8, Eng 21.7→21.7,
  Human 11.4→41.0, Math 20.0→41.5, Other 25.5→46.3, Phys 10.9→32.6.
- **Skill library growth (the distribution result):** starting from **5 atomic seed skills**
  (Web search, terminal ops, etc.), GAIA learning yields **41 skills**; HLE learning yields
  **235 skills**. t-SNE clusters labelled with counts (see taxonomy section below).
- Convergence framing: value gap ≤ (2R_max/(1−γ)²)(ε_LLM(r_M) + δ_M); three independent knobs =
  stronger LLM / more episodes / better embedding. Epilogue reports removing skill optimisation drops
  accuracy ~8 pp; removing Memento-Qwen causes retrieval collapse.

**Limitations.** Cross-task transfer depends on **domain alignment** — works on HLE (structured
subject taxonomy) but largely fails on GAIA (diverse, low reasoning-pattern overlap). Only two
benchmarks, one base LLM. Sandbox-safety evaluation explicitly deferred to future work. The paper is
written in an unconventional dialogue/two-track format; several claims (93.5% accuracy, p99 latency
195ms, "8% ablation drop") appear only in the narrative epilogue without a results table. Convergence
theorem is inherited from Memento 2, not re-proved.

---

## 5. Model Context Protocol (MCP) Tool Descriptions Are Smelly! (arXiv 2602.14878v3, May 2026)
Hasan, Li, Rajbahadur, Adams, Hassan — Queen's University (SAIL). ACM format, 52 pp. cs.SE.
Replication package: **https://github.com/SAILResearch/mcp-tool-description-augmentation**

**Research question.** How prevalent are quality defects ("smells") in real MCP tool descriptions,
and does fixing them by augmenting description components improve FM-based agent performance?
RQ1 prevalence/distribution of smells (official vs. community servers); RQ2 effect of full
augmentation on agent performance; RQ3 which components matter (ablation).

**Methodology.**
1. **Rubric development.** Anthropic's official MCP docs + an LLM-assisted survey (OpenAI Deep
   Research with GPT-5.1) yielding **15 sources** (4 tutorials, 4 blog posts, 3 Reddit discussions,
   3 research articles, 1 GitHub discussion). Two authors open-coded the 15 sources (multi-label;
   mean Jaccard agreement **0.92**) → **six components**: Purpose, Guidelines, Limitations, Parameter
   Explanation, Length & Completeness, Examples. Component mention counts across the 15 sources:
   Purpose **9/15**, Parameter Explanation **8**, Guidelines **4**, Length & Completeness **3**,
   Examples **3**, Limitations **2**. Each scored on a 5-point Likert scale; **score < 3 ⇒ smell**.
2. **Corpus.** Google Scholar search ("Evaluating MCP Servers", "MCP AND Benchmark"), first 100
   results each → 10 unique articles → **4 studies** meeting inclusion criteria (MCPToolBench++,
   MCPEval, MCP-Universe, LiveMCPBench). From them: **856 tools across 103 MCP servers**
   (as of **August 20, 2025**); **23 servers official** (Anthropic, GitHub, Airbnb, PayPal,
   Microsoft), **80 community**. Descriptions extracted dynamically via a custom MCP client issuing
   `tools/list` (reflection), not static analysis.
3. **Scanning.** LLM-as-jury with three models from disparate families: **gpt-4.1-mini,
   claude-haiku-3.5, qwen3-30b-a3b**. Smell iff mean of 3 scores < 3.
4. **Augmentation.** GPT-4.1-mini augments Purpose/Guidelines/Limitations/Parameter
   Explanation/Length; Examples + full Limitations generated from **grounded execution traces**
   (Claude Desktop + Sonnet 4.5, ≥2 tasks per tool — one success, one empty/error — plus 1–3 edge
   cases); later fully automated (GPT-4.1-mini task generation → ReAct agent execution → GPT-4.1
   jury extracts grounded Examples & Limitations). A **Tool Description Router** swaps original /
   augmented / component-subset descriptions at runtime from a PostgreSQL store.
5. **Benchmark.** **MCP-Universe**: 231 tasks, 6 domains, 18 MCP servers, 202 tools, avg **3.3
   evaluators per task**. Models: GPT-4.1, Qwen3-Coder-480B-A35B, GLM-4.5-355B-A32B (baselines taken
   from the MCP-Universe paper) + **Qwen3-Next-80B-A3B-Instruct** run in-house for paired stats.

**Metrics.** Success Rate (SR), Average Evaluator score (AE), Average #Steps (AS) as cost proxy,
token counts; ICC(2,1) inter-rater agreement; weighted Cohen's κ vs. human on a Cochran-sized sample
(n=87 required, **90 tools** sampled); Mann-Whitney U + Bonferroni; Wilcoxon signed-rank; McNemar;
Cochran's Q; Cliff's δ; Pearson χ² + signed φ.

**Key quantitative results.**
- **Smell prevalence over 856 tools (the key distribution):** Unstated Limitations **89.8%**,
  Missing Usage Guidance **89.3%**, Opaque Parameters **84.3%**, Underspecified or Incomplete
  **79.1%**, Exemplar Issues **77.9%**, Unclear Purpose **56.0%**. **97.1%** of tool descriptions
  contain ≥1 smell; only **2.9%** are fully smell-free.
- Smell-free counts by rubric combination: P **376 (44.0%)**; P+G **89 (10.4%)**; P+G+L **64 (7.5%)**;
  P+G+L+PEx **26 (3.0%)**; P+G+L+PEx+E **25 (2.9%)**.
- Official vs. community: **no** statistically significant difference on any of the 6 components
  (all raw p > 0.17, all Bonferroni-adjusted p = 1.00).
- Reliability: ICC(2,1) Purpose 0.82, Guidelines 0.85, Limitations 0.84, Parameter Explanation 0.90,
  Length & Completeness 0.76, **Examples 0.62** (only moderate). Human-vs-jury weighted κ 0.72–0.89.
- Augmentation lifts median rubric scores by **2.7–4.0 points** (all p < .001, Wilcoxon statistic 0).
- Agent performance: cross-model **median ΔSR = +5.85 pp** (McNemar p = 0.02); **AE +15.12%**
  (p < 0.01); improved in **54.17%** of 24 domain-model runs, **regressed in 16.67%**, unchanged/failed
  29.16%. Best: Qwen3-Coder Finance **+32.50 pp**; worst: GLM-4.5 Web Searching **−9.09 pp**.
- Cost: **median AS +67.46%**; token usage for Qwen3-Next-80B: input +21.85% (Finance) / +29.02%
  (Repo Mgmt) / +41.43% (3D Design), output +30.35 / +11.10 / +69.00%. 68–78% of tasks need more
  steps; of those, 41–55% improve AE but only 19–20% convert to final success.
- Ablation (RQ3): **no golden component combination.** Finance+GPT-4.1 best = **P+G (67.50%)** beating
  full augmentation (57.50%); Location+GPT-4.1 best = full (31.00%); Repo+Qwen3-Coder best =
  P+G+L+PEx (21.21%); 3D-design+Qwen3-Coder best = **P+E (26.32%)**; Web Search+GLM-4.5 best = full /
  P+PEx (18.18%). Median SR across pairs: P+G+L+PEx **21.21%** ≥ full **21.10%**. Removing **Examples
  never significantly degrades performance** (Cochran's Q, all p > 0.20) — supports Anthropic's
  de-emphasis of examples, contradicts few-shot intuition. BC-vs-FR χ² all p < 0.01 with signed
  φ 0.511–0.909 (they solve overlapping but non-identical task sets; hybrid ensemble could push
  Location Navigation to 37.8%).
- Source-code grounding (183/202 MCP-Universe tools with public source + 17 via OpenAPI): improves
  rubric Parameter Explanation median 1.0→2.0 (r = 0.60) and faithfulness (Parameter Explanation
  median 0.71→1.00, r = 0.81) but **does not** significantly improve task success (grounded solved 26
  vs ungrounded 35 of 92 re-run tasks, McNemar p = 0.064).

**Limitations (stated).** Corpus drawn only from tools already used in prior benchmark studies
(proprietary/new servers underrepresented). Performance evaluated only on the 202-tool MCP-Universe
subset; not all MCP-Universe models rerun (cost: 200–300M tokens, $75–600 per full run). For 3 of 4
models, only aggregate baselines were available → no paired tests. Qwen3-Next-80B run excludes
Parameter Explanation and Examples due to context limits; Browser Automation examples excluded for
all models; the Web Searching MCP server was swapped (SERP API → mixelpixx Google-Search-MCP-Server),
confounding that domain. Score-3 smell threshold is subjective; smells are "potential indicators of
risk," not deterministic predictors of failure. Source-code extractor covers only Python/JS/TS/Go
with standard SDK or FastMCP/mcp-go registration patterns.

---

## 6. Externalization in LLM Agents: A Unified Review of Memory, Skills, Protocols and Harness Engineering (arXiv 2604.08224, Apr 2026)
Zhou, Chai, Chen, Guo, Shan, … Liu, Lin, Zhang — SJTU / SYSU / Shanghai Innovation Institute / CMU /
OPPO. 54 pp, cs.SE. (>20MB PDF — read via pypdf text extraction.)

**Research question / thesis.** Not "how capable is the model?" but **"what burdens have been
externalized so the model no longer has to solve them internally every time?"** Central claim:
*externalization* — relocating cognitive burdens into persistent, inspectable, reusable external
structures — is the transition logic unifying memory, skills, protocols, and harness engineering.
Theoretical anchor: Norman's **cognitive artifacts** (artifacts don't amplify ability, they
*transform the task*) + Kirsh's complementary strategies + Clark & Chalmers extended cognition +
CoALA. Historical arc: **Weights → Context → Harness**.

**Methodology.** Narrative/conceptual systems-level review (no PRISMA-style corpus counts, no
inclusion/exclusion table, no released dataset). Organized around four claims: memory externalizes
state across time (recall→recognition); skills externalize procedural expertise
(generation→composition); protocols externalize interaction structure (ad-hoc→structured contract);
harness engineering unifies them into governed runtime.

**Taxonomy — memory (§3).** *What is externalized* (4 dimensions of state): **Working context;
Episodic experience; Semantic knowledge; Personalized memory.** *How* (4 architectural paradigms,
following Du 2026a): **Monolithic Context → Context with Retrieval Storage → Hierarchical Memory and
Orchestration → Adaptive Memory Systems.** Within hierarchical: (a) resource decoupling in
spatio-temporal dimensions (MemGPT, MemoryOS: hot/cold OS-style swapping), (b) semantic decoupling in
cognitive-functional dimensions (MemoryBank, MIRIX, MemOS, xMemory). Adaptive: dynamic modules
(MemEvolve, MemVerse) vs. feedback-based strategy optimization (MemRL, MoE gating, GAM). Progression
framed as **storage → capacity → organization → policy (control)**.

**Taxonomy — skills (§4), the section most relevant to us.**
- *What is externalized — procedural expertise, 3 coupled components:* **Operational Procedure**
  (task skeleton: steps, phases, dependencies, stopping conditions); **Decision Heuristics** (what to
  try first, when to back off, sufficient evidence, preference ordering at branches);
  **Normative Constraints** (testing requirements, scope limits, access restrictions, traceability —
  making skills carriers of *governance* as much as capability).
- *Historical stages (3):* **Stage 1 Atomic Execution Primitives** (Toolformer-style function calling;
  unit = action primitive) → **Stage 2 Large-scale Primitive Selection** (Gorilla, ToolLLM, ToolNet,
  ToolScope, AutoTool; unit = tool) → **Stage 3 Skill as Packaged Expertise** (unit = reusable
  procedural know-how; program-based skill induction, web skill APIs/SkillWeaver, computer-use skill
  graphs, SOP-guided agents). Key claim: the shift is *representational*, not merely operational.
- *How skills are externalized (5 mechanisms):* **Specification** (SKILL.md / manifests; a
  well-formed spec covers **five kinds of information: capability boundaries, scope of applicability,
  preconditions, execution constraints, examples + counterexamples**) → **Discovery** (local repo,
  organizational registry, or platform marketplace; matching on task complexity, environmental
  assumptions, operational constraints, risk — not keyword overlap) → **Progressive Disclosure**
  (3 layers: name+brief description → manifest-level applicability/prerequisites/constraints → full
  guide with procedures, exceptions, examples, supporting files; exemplified by Claude Code) →
  **Execution Binding** (skills are not executors; bound to tools/files/APIs/sub-agents/protocol
  endpoints via an interpretation layer; MCP supports this binding without collapsing skills into
  tools) → **Composition** (serial, parallel division of labor, conditional routing, recursive
  sub-skill invocation).
- *Skill acquisition & evolution (4 pathways):* **Authored** (SKILL.md, AGENTS.md, org SOP templates)
  · **Distilled** (from trajectories/episodic memory; Skill Set Optimization, MemSkill) ·
  **Discovered** (environment exploration & self-induction; Voyager, PolySkill) · **Composed**
  (validated combinations of existing skills packaged as new higher-level skills → hierarchical
  repertoires).
- *Boundary conditions (4 failure modes):* **Semantic alignment** (SkillProbe finds
  semantic–behavioral inconsistency to be a fundamental flaw of existing skill marketplaces);
  **Portability and staleness** (SkillsBench: utility varies substantially across domains and
  model-agent configurations); **Unsafe composition** (large-scale empirical studies of public skill
  ecosystems report substantial rates of prompt injection, data exfiltration, privilege escalation,
  supply-chain risk; skill files themselves are prompt-injection surfaces); **Context-dependent
  degradation** (stale session context, cached summaries; detailed guides crowd out global task
  tracking).
- *Skills in the harness (4 couplings):* conditioning on memory; binding through protocols; runtime
  governance (permission checks, approval gates, audit logging, rollback); lifecycle feedback
  (traces → revision/deprecation/promotion).

**Taxonomy — protocols (§5).** *What is externalized (4 dimensions):* **Invocation grammar;
Lifecycle semantics; Permission and trust boundaries; Discovery metadata.**
*Protocol families (4):* **Agent-Tool** (MCP over JSON-RPC 2.0; ToolUniverse) · **Agent-Agent**
(A2A with Agent Cards; ACP REST/HTTP-flavored; ANP for Internet-scale decentralized identity) ·
**Agent-User** (A2UI = declarative interface generation; AG-UI = typed streaming execution events:
run start, text emission, tool call args, tool call results, completion, error) · **Other/vertical**
(UCP for agentic commerce; AP2 for payments with IntentMandate / PaymentMandate / PaymentReceipt).
Explicit boundary statement used throughout: **tools expose operations; protocols govern how those
operations are described and invoked; skills encode how a class of tasks should be executed with
them.**

**Taxonomy — harness (§6): 6 analytical dimensions.** Agent loop and control flow; sandboxing and
execution isolation; human oversight and approval gates; observability and structured feedback;
configuration/permissions/policy encoding; context budget management.

**Metrics / quantitative results.** Essentially none of its own — this is a conceptual review; it
reports no new experiments, corpora, or measured distributions. Its value here is the vocabulary and
the boundary definitions (tool vs. skill vs. protocol vs. memory).

**Limitations.** Self-described as a systems-level review, not a component survey; no systematic
search protocol or corpus statistics reported; cognitive-artifact interpretation is explicitly
labelled "primarily theoretical rather than directly empirical" (§4.7); §8.6 "Measuring
Externalization" concedes that evaluation of externalization is an open problem. Draws on the strong
extended-cognition tradition only pragmatically, disclaiming its ontological claims.

---

## Empirical tool/skill taxonomies found

Everything below is a *measured* distribution over artifacts that exist in the wild (or were induced
by a system), i.e. candidate ground truth for "what tools/skills actually get made". Counts verbatim.

### A. SE skills in public marketplaces — Inside the Skill Market (N = 11,497 unique SE-related skills; 775,790 crawled)

**A1. Unified SE-lifecycle taxonomy (8 stages, single dominant label per skill, annotated by Qwen3.6-35B-A3B):**
| Lifecycle stage | Skills | Share |
|---|---|---|
| Implementation | 2,875 | 25.0% |
| Testing | 2,446 | 21.3% |
| Code Review | 2,198 | 19.1% |
| Plan & Design | 1,511 | 13.1% |
| Maintenance & Operations | 1,240 | 10.8% |
| Deployment | 609 | 5.3% |
| Release | 363 | 3.2% |
| Requirement | 255 | 2.2% |

Top-3 stages = **65.4%** of all SE skills. Stages with standardized procedures + objective feedback
dominate; high-context stages (requirements, release, maintenance) are sparse.

**A2. Unified SE-activity taxonomy (20 activities, multi-label binary judgment per skill):**
| SE activity | Skills |
|---|---|
| Code Review | 2,877 |
| Test Automation | 2,343 |
| Security Auditing | 1,970 |
| Backend Development | 1,549 |
| Debugging | 1,430 |
| CI/CD Deployment | 1,256 |
| Automation Scripting | 1,171 |
| Documentation | 1,109 |
| Performance Optimization | 955 |
| Architecture Design | 852 |
| Frontend Development | 830 |
| Refactoring | 742 |
| Project Planning | 675 |
| API & Database Design | 647 |
| Monitoring & Operations | 635 |
| Requirements Analysis | 437 |
| Dependency Management | 346 |
| LLM Agent Development | 270 |
| Other (e.g., documentation refinement) | 182 |
| Data Engineering | 176 |

Top-3 activities (Code Review, Test Automation, Security Auditing) = **35.5%** of task assignments.
Most activities map to a single lifecycle stage; Implementation is the most diversified stage,
Plan & Design acts as a bridge.

**A3. Native marketplace category taxonomies (per-platform, verbatim, with counts):**
- **ClawHub** (9 categories): Development 723; Integrations 166; Automation 136; Security 129;
  Operations 125; Knowledge 81; Productivity 47; Agents 45; Creative 39.
- **SkillHub** (15): Development 1,979; Testing 87; DevOps 84; Backend 29; Security 26;
  Documentation 25; Frontend 22; Design 18; Data 15; AI/ML 14; Productivity 13; Meta 13; Mobile 10;
  Integration 4; Cloud 4.
- **SkillNet** (5): Development 2,348; Testing 383; Security 343; Productivity 38; Aigc 14.
- **SkillsMP** (10): Tools 1,360; Testing & Security 1,336; Development 931; DevOps 615;
  Documentation 394; Data & AI 276; Other 227; Databases 70; Content & Media 60; Blockchain 53.

**A4. Functional asset-form taxonomy (6 categories, primary form per skill bundle):**
Instruction **63.8%** · Documentation **18.6%** · Script **10.5%** · Agent Workflow **3.9%** ·
Library **2.0%** · Application **1.1%**. (Only 13.6% have code-level executable assets.)

**A5. Descriptive-component coverage inside SKILL.md (6 elements):**
Frontmatter 97.8% · Commands 79.3% · Verification 73.7% · Workflow 60.1% · Usage 51.3% ·
Examples 50.1%.

### B. Self-generated skill clusters — Memento-Skills (t-SNE semantic classes over the learned library)
Seeded from **5 atomic skills**; GAIA learning → **41 skills**; HLE learning → **235 skills**.
Semantic skill classes with counts (verbatim labels):
| Cluster | Skills |
|---|---|
| Search / Web | 48 |
| Quantum / Physics | 47 |
| Math / Chemistry | 44 |
| Code / Text | 38 |
| Download / Verify | 28 |
| Clinical / Excel | 27 |
| Chess / Game | 20 |
| Python / Script | 19 |

This is the closest available "what did an LLM actually decide to build for itself" distribution.
Note it mirrors the benchmark's domain structure (HLE's 8 academic subjects), which is exactly the
paper's own conclusion: transfer/coverage tracks domain alignment, not open-ended invention.

### C. MCP tool-description component and smell taxonomy — Hasan et al. (N = 856 tools, 103 servers)
**Six description components** (from open-coding 15 practitioner/official sources; mention counts in
parentheses): Purpose (9/15) · Parameter Explanation (8) · Guidelines (4) · Length & Completeness (3)
· Examples (3) · Limitations (2).
**Six corresponding smells and their prevalence:**
| Smell | Prevalence |
|---|---|
| Unstated Limitations | 89.8% |
| Missing Usage Guidance | 89.3% |
| Opaque Parameters | 84.3% |
| Underspecified or Incomplete | 79.1% |
| Exemplar Issues | 77.9% |
| Unclear Purpose | 56.0% |
| ≥1 smell (any) | 97.1% |
| Fully smell-free | 2.9% |
Server provenance split: 23 official / 80 community servers; **no significant quality difference**.

### D. Design-pattern and representation×scope taxonomies — SoK (24 systems analyzed in depth)
**Seven system-level design patterns** (non-exclusive; median 2 per system, range 1–4):
1. Metadata-driven progressive disclosure (Claude Code, Semantic Kernel, LangChain) — NL + metadata
2. Code-as-skill / executable scripts (Voyager, CodeAct, SWE-agent) — code
3. Workflow enforcement (TDD agents, LATS, systematic debuggers) — NL + rules
4. Self-evolving skill libraries (Voyager, DEPS, CRADLE) — code + NL
5. Hybrid NL+code macros (Claude skills, ReAct prompts) — NL + code + refs
6. Meta-skills / skills that create skills (Self-Instruct, skill generators) — NL / hybrid
7. Plugin / marketplace distribution (OpenAI GPT Store, MCP servers, ClawHub, npm/pip) — any
Co-occurrence: P1+P7 in 4 systems; 5 systems 1 pattern; 12 systems 2 patterns; 2 systems 4 patterns.
Trade-off table dimensions: context cost, determinism, composability, governance.

**Representation axis (5 categories):** Natural-language skills · Code-as-skill · Tool macros ·
Policy-based skills (learned parameters) · Hybrid representations.
**Scope axis (6 categories):** Single-tool skills · Multi-tool orchestration · Web interaction ·
OS/desktop workflows · Software engineering · Robotics/physical.
Reported sparsity: most systems occupy code-as-skill × (SWE|web) × self-evolving-library; large
unexplored regions = policy-based skills with marketplace distribution, and NL skills with workflow
enforcement.

**Skill-value-by-domain distribution (SkillsBench via SoK, 86 tasks / 11 domains / 7,308 trajectories):**
healthcare +51.9 pp · manufacturing +41.9 pp · cybersecurity +23.2 pp · … · mathematics +6.0 pp ·
software engineering +4.5 pp. Average curated +16.2 pp; **self-generated −1.3 pp**.

### E. Induced-library size distributions — SKILL-DISCO
| Setting | #skills induced |
|---|---|
| ALFWorld, ASI_offline (per-trace induction) | 110 |
| ALFWorld, SKILL-DISCO (corpus-level consolidation) | 5 |
| ALFWorld, SKILL-DISCO ablation "no distill" | 43 |
| WebArena, ASI_offline | 146 |
| WebArena, SKILL-DISCO | 20 |
Skill metadata field `abstraction_level ∈ {primitive, composite, workflow}` is an explicit
3-level taxonomy of induced skills. Message: the *raw* rate at which an LLM proposes distinct skills
(110/146/43) vastly exceeds the number of genuinely distinct, reusable ones (5/20).

### F. Conceptual (non-counted) taxonomies worth reusing as coding schemes — Externalization review
- Procedural-expertise components (3): operational procedure / decision heuristics / normative constraints.
- Skill externalization mechanisms (5): specification / discovery / progressive disclosure / execution binding / composition.
- Skill acquisition pathways (4): authored / distilled / discovered / composed.
- Skill boundary conditions (4): semantic alignment / portability & staleness / unsafe composition / context-dependent degradation.
- Memory content (4): working context / episodic / semantic / personalized. Memory architectures (4): monolithic / retrieval / hierarchical / adaptive.
- Protocol externalization dimensions (4): invocation grammar / lifecycle semantics / permission & trust boundaries / discovery metadata. Protocol families (4): agent-tool / agent-agent / agent-user / vertical.
- Harness design dimensions (6): agent loop & control flow / sandboxing / human oversight & approval gates / observability / configuration & policy encoding / context budget management.

### G. Cross-cutting observation for our hypothesis
Three independent measurements say the same thing: **eliciting what an LLM would build is cheap and
prolific, but unfiltered self-generation is net-negative or highly redundant.**
- SkillsBench: self-generated skills **−1.3 pp**; curated **+16.2 pp**.
- SKILL-DISCO: per-trace LLM skill induction yields 43–146 skills and *reduces* SR (99.3 → 53.0 on
  ALFWorld); corpus-level consolidation yields 5–20 skills and improves it.
- MCP ecosystem: **97.1%** of human-authored real tool descriptions are already smelly, and
  LLM augmentation fixes the rubric (median +2.7–4.0 pts) but only yields +5.85 pp SR with
  +67.46% steps and 16.67% regressions.
The gap that is *not* covered by any of these six papers: nobody has asked an LLM, in the abstract,
**"what tool would solve this problem?"** and compared the elicited proposal distribution against
these measured build distributions (A1/A2/A3, B, D). That comparison is the open slot for our study.
