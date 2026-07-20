# Notes: LLM Tool Creation Literature (deep read)

Scope: six tool-*creation* papers read in full from `papers/`. Focus on **how a tool is proposed/specified**
(spec vs. executable code), datasets, baselines, metrics, quantitative results, and how tool proposals are
**evaluated for quality / novelty / reusability**.

**Headline for experiment design:** in *every* one of these six papers, the "tool proposal" is
**executable Python code**, and the *only* accepted quality signal is **downstream task accuracy** (plus
execution success). None of them evaluates a tool proposal as a *specification in isolation*, and none
measures novelty. This is the gap the "what tools would an LLM reach for?" hypothesis sits in.

---

## LATM — Large Language Models as Tool Makers (arXiv 2305.17126, ICLR 2024)

**Authors/venue.** Cai, Wang, Ma, X. Chen, Zhou (Google DeepMind / Princeton / Stanford). ICLR 2024. v2 Mar 2024.
**Code.** https://github.com/ctlllll/LLM-ToolMaker

**Research question.** Can we split problem solving into a one-off, expensive **tool-making** phase and a cheap,
repeated **tool-using** phase, so a lightweight LLM matches a frontier LLM at much lower serving cost?

**Methodology — tool proposal format: EXECUTABLE PYTHON FUNCTION (no separate spec).**
Two stages, tool-making decomposed into three sub-stages:
1. **Tool Proposing** — tool maker (GPT-4) writes a *generic Python function* from **k = 3 training
   demonstrations** ("programming-by-example"). Prompt is literally: *"Please write a generic Python function
   to solve this type of problems using only standard python libraries... wrapped by ```python```"*.
   Non-executable → error appended to history, retry (max 3 retries).
2. **Tool Verification** — tool maker writes **unit tests** over **3 validation samples**; runs them. On failure
   it is only allowed to fix the *function calls in the unit tests*, not the function. Dual purpose:
   (a) verifies reliability, (b) produces NL-question → function-call demonstrations.
3. **Tool Wrapping** — packages function code + the question→call demonstrations into a prompt artifact for
   the tool user. (This wrapper is the closest thing in the paper to a "tool spec"; it is derived from code,
   not written first.)
   **Tool Using** — GPT-3.5-Turbo does one in-context call to emit the function call; executed; optional
   post-processing to option letters.
   **Dispatcher** — a third, lightweight LLM maintains a repository of tool **API signatures + docstrings** and
   routes each streaming request to (a) an existing cached tool, or (b) the tool maker. This creates a
   **"functional cache"** (stores *functionality* rather than NL responses, unlike GPTCache).

**Datasets/sizes.** 6 tasks: Logical Deduction (5), Tracking Shuffled Objects (5), Dyck Language, Word Sorting,
Chinese Remainder Theorem (all BigBench), + a self-constructed **Schedule Meeting** task.
Split per dataset: **3 train / 3 validation / 240 test** instances. Dispatcher tests: 100-sample mixed sets.

**Baselines.** Chain-of-Thought (few-shot, Suzgun et al. demos for 4 tasks; direct few-shot for the other 2);
GPT-4 CoT; "CoT-as-a-tool" (GPT-4-generated CoT transferred to GPT-3.5) ablation.

**Metrics.** Accuracy; cost order O(nc) vs O(nc+C); tool-making success rate (n/5 trials); dispatcher accuracy.

**Key quantitative results.**
| Task | GPT-3.5 CoT | GPT-3.5 + LATM | GPT-4 CoT | GPT-4 + LATM |
|---|---|---|---|---|
| Logical Deduction (5) | 66.4 | **79.7 (+13.3)** | 88.8 | 86.6 |
| Tracking Shuffled Obj (5) | 61.6 | **99.6 (+38.0)** | 100.0 | 100.0 |
| Dyck Language | 20.4 | **92.2 (+71.8)** | 63.6 | 87.5 |
| Word Sorting | 59.2 | **98.3 (+39.1)** | 90.9 | 99.1 |
| Chinese Remainder Thm | 0.0 | **100.0 (+100)** | 0.0 | 100.0 |
| Schedule Meeting | 18.9 | **100.0 (+81.1)** | 55.6 | 100.0 |
- GPT-4 is >15x the per-call cost of GPT-3.5-Turbo at time of writing.
- **Tool-maker capability matters:** success rate (5 trials each) — GPT-3.5-Turbo 0/5 on Logical Deduction,
  0/5 Tracking Shuffled, 0/5 Schedule Meeting, 5/5 on the three easy tasks; GPT-4 3/5, 4/5, 3/5, 5/5, 5/5, 5/5.
  Dominant GPT-3.5 failure: **the tool is not general enough — works only on the training samples.**
- Self-debug barely fires: **only 2 of 60 trials** were fixed by error messages.
- Dispatcher: **95% ± 2%** correct tool identification; **96% ± 3%** correct "needs new tool" decision.
- Tool-user capability: GPT-3.5-Turbo best perf/cost; *pre*-instruction-tuned GPT-3 models beat their
  instruction-tuned counterparts (hypothesis: instruction tuning hurts in-context learning).
- CoT-as-tool fails: Logical Deduction 36.8 (GPT-4 CoT reused) vs 66.4 human CoT vs 79.7 LATM.

**What tools did it reach for (Table 1) —** the *algorithmic idiom* per task: Search (permutations) /
Simulation / Stack / Sort / Search+Extended Euclidean / Interval intersections. This is the paper's only
qualitative "what kind of tool" characterization, and it's a nice precedent for a taxonomy axis.

**Tool-quality evaluation.** Purely: (1) does it execute, (2) does it pass 3 unit tests, (3) does it lift test
accuracy. Explicitly flagged as a limitation: *"the evaluation and validation of the tools created by the tool
maker in a real-world setting is a challenge that needs to be addressed."*

**Limitations (stated).** Early stage; safety/control not addressed; tool quality may be
suboptimal/incorrect/harmful without safeguards; context-length constraints in tool making (needs GPT-4 8k);
**lack of high-quality datasets representing real daily human-computer interaction** (they explicitly call on
the community to build these); future work = letting tool maker *refine/upgrade* existing tools.

---

## CREATOR — Tool Creation for Disentangling Abstract and Concrete Reasoning (arXiv 2305.14318, EMNLP 2023)

**Authors.** Qian, Han, Fung, Qin, Liu, Ji (Tsinghua / UIUC). v3 Jun 2024.
**Code/data.** https://github.com/qiancheng0/CREATOR

**Research question.** Does *disentangling* abstract tool creation from concrete decision-making improve LLM
problem solving, relative to CoT/PoT/tool-use? And is tool creation an intrinsic emergent LLM ability?

**Methodology — tool proposal format: DOCUMENTATION + CODE REALIZATION, per-instance.**
This is the paper closest to a "tool spec": the created tool is *"documentation and code realization"*, where
the **documentation text is written as code comments inside the tool** (utility / inputs / outputs), then the
Python body. Four stages:
1. **Creation** — few-shot prompt `###Instruction [INSTRUCTION]\n[EXAMPLE 1]\n[EXAMPLE 2]...`, each example
   `### Question [QST] \n ### Tool [TOOL]`. Demonstrations are a *fixed* hand-corrected set drawn from the
   training set (not required to be semantically similar to the test query — purpose is to inspire creativity
   and regulate output format). **Abstract reasoning:** model must ignore numerical specifics and target the
   *problem type*.
2. **Decision** — separate prompt `### Question / ### Tool / ### Solution`; model writes the calling code and
   must `print(...)` the answer. **Concrete reasoning.**
3. **Execution** — no LLM; tool + decision concatenated into one code block, run in a subprocess, stdout and
   error tracebacks captured.
4. **Rectification** — on error, prompt is `### Question / ### Original / ### Error / ### Rectification`, i.e.
   NL reasoning about the traceback plus rectified code.

**Datasets/sizes.** MATH (Hendrycks; 7 subdomains; only numeric-answer questions ≈ **80%** of the set, to avoid
format-matching bias); TabMWP (Lu et al.); **Creation Challenge — new, 2,000 questions** designed so that *no
existing tool or code package* directly applies (seed set hand-written, expanded iteratively with
Text-Davinci-003). Each Creation Challenge entry = problem + a *standard created tool* (utility, input, output,
realization) + tool-calling decision + final answer. Also a **tool-transfer dataset: 300 points = 100 sets of 3**
queries sharing a core knowledge concept but differing in scenario.

**Model.** ChatGPT (GPT-3.5-Turbo) for everything; max gen length 512; temperature 0.3.

**Baselines.** Vanilla w/ and w/o CoT; PoT with and without rectification; Tool Use (WolframAlpha API);
**CREATOR-Entangled** (creation and decision merged — the key ablation).

**Key quantitative results.**
- MATH weighted avg: Vanilla w/o CoT 25.3, w/ CoT 37.9; PoT w/o Rec 49.8; PoT w/ Rec 53.9; Tool Use 43.0;
  CREATOR-Entangled 57.2; **CREATOR 59.7** (best, w/o CoT).
- TabMWP: Standard 75.2; PoT w/ Rec 87.3; Tool Use 79.6; CREATOR-Entangled 93.5; **CREATOR 94.7** (w/ CoT).
- Creation Challenge: Standard 32.7; PoT w/ Rec 62.0; **CREATOR no hint 63.8 → utility hint 67.2 → all hint
  75.7** (hints about tool utility, then also inputs/outputs; up to **+18.7%** improvement from hints).
- **Rectification** adds ~+1.6% to +13.8% absolute across settings (≈10% relative).
- **Tool transfer:** reusing the correct tool from a sibling scenario raises accuracy **63.0% → 78.3% (+15.3)**;
  39/100 sets improved, 2/100 degraded.
- **CoT is incompatible with code on hard problems** — CoT *hurts* on MATH under PoT and CREATOR but *helps* on
  TabMWP. Reason: NL reasoning paths conflict with program idioms (brute force is often better in code).

**Tool-quality evaluation / taxonomy.** Section 5.2 is the most directly relevant precedent for a
"what kinds of tools do LLMs propose" study. By *inspecting created tools*, they find **three emergent levels**:
1. **Enhancement of an existing tool** (wrap an API and repurpose, e.g. wrap `ForecastWeather` into
   `average_temperature`).
2. **Concatenation of multiple tools** (organize several APIs into a pipeline, e.g. `CalculateArea`+`CalculateR`).
3. **Hierarchical tool** (explicit caller/callee, e.g. `is_prime` as a sub-tool of `count_targets`) — described as
   the **most common observed** and the most advanced.
This taxonomy is derived by manual case study, **not** by any quantitative rubric.

**Limitations (stated).** Only 2 established benchmarks + own dataset; LLMs can create tools up to whole project
pipelines but *"the execution ability and correctness of its creation still lack proper evaluations and remain
questionable"*; boundaries of tool-creation capability undefined. Ethics section flags privacy, fairness, and
**transparency** (developers should document biases/limitations of created tools).

---

## CRAFT — Customizing LLMs by Creating and Retrieving from Specialized Toolsets (arXiv 2309.17428, ICLR 2024)

**Authors.** Yuan, Y. Chen, X. Wang, Fung, Peng, Ji (UIUC). v2 Mar 2024.
**Code + released toolsets.** https://github.com/lifan-yuan/CRAFT — **cost ≈ $2,500 total** for toolset construction.

**Research question.** Can we build large, *task-specialized, reusable, validated* toolsets offline, and retrieve
from them accurately at inference, to customize an off-the-shelf LLM to new domains/modalities without finetuning?

**Methodology — tool proposal format: EXECUTABLE PYTHON, but ABSTRACTED post-hoc + auto-docstring.**
Offline 4-step construction (GPT-4 throughout):
1. **Generation** — iterative **min-max diversity sampling** from a source dataset:
   `Q ← Q ∪ argTopK_min(max_{qs∈Q} sim(qr,qs))`, sim = **SimCSE** cosine, k = 100 per iteration. GPT-4 writes a
   *specific* code solution per sampled problem; keep only bug-free, correct-output solutions.
2. **Abstraction** — GPT-4 rewrites the specific solution into a general tool: replace specific variable names
   (`cat`→`animal`, `desk`→`object`), **wrap hardcoded textual inputs as function arguments**
   (`df["date"]` → `df[column_name]`), assign a general function name, and **compose a docstring**. This is
   the "spec-like" artifact (name + docstring), but it is *generated from* the code, after the fact.
3. **Validation** — give GPT-4 the abstract tool and ask it to re-solve the *original* problems by supplying
   arguments; discard tools that fail.
4. **Deduplication** — group by (function name, #args); for groups >1, prompt GPT-4 to pick the *most
   comprehensive* tool.

**Retrieval (the paper's other half) — "describe what it needs":** at inference the LLM generates a *desired*
function name `f_t` and docstring `d_t` for the target problem `q_t`. Then **multi-view matching** over the tuple
(original problem `q_i`, function name `f_i`, docstring `d_i`) via SimCSE; three retrieved lists aggregated by
**frequency majority vote**; keep top-3, drop singletons; empty set ⇒ plain code generation.
Hyperparameters: k = 10 for `q_t`, **5** for `f_t`, 10 for `d_t`.

**Datasets/sizes.**
- VQA: GQA, OK-VQA, A-OKVQA. Toolset built from **general instruction data (LLaVA + a COCO-2017-derived
  instruction set)**, not the target training set — **2,000 problems sampled** (1,000 from the primary random
  epoch + 100/epoch × 10 epochs). ViperGPT used to generate the specific code solutions.
- Tabular: TabMWP; Math: **MATH-algebra (881 competition problems)**. Toolsets built from the *training splits*:
  **500 problems each** (200 first epoch + 100/epoch × 3 epochs).
- **Resulting toolset sizes: VQA 525 tools, Tabular 181, Math 282.**

**Baselines.** CoT (no tools); Vanilla tool learning (ViperGPT for VQA, PoT for the rest); External Python
libraries (NumPy/SciPy/Scikit-Image/Mahotas; Pandas/SymPy); **LATM**; **CREATOR** (one-pass, rectification removed
for fairness); retrieval alternatives **SimCSE** and **BM25** over the *same* CRAFT toolset.

**Metrics.** Soft Accuracy (SAcc) + F1 for VQA; exact-match accuracy for TabMWP and MATH.
Toolset-intrinsic: **average cyclomatic complexity** (Lizard lib; software norm is ≤10) and **# classes of tools**
via **Louvain community detection** on a tool graph.

**Key quantitative results (GPT-3.5-Turbo backbone).**
| Method | GQA SAcc/F1 | OK-VQA | A-OKVQA | TabMWP | MATH-alg |
|---|---|---|---|---|---|
| Vanilla (ViperGPT/PoT) | 35.0 / 36.9 | 15.4 / 24.7 | 15.6 / 23.0 | 80.6 | 58.2 |
| External library | 34.2 / 37.8 | 16.8 / 25.3 | 14.5 / 22.9 | 83.1 | 41.1 |
| LATM | 29.4 / 30.3 | 7.8 / 11.8 | 6.5 / 11.4 | **9.3** | 30.3 |
| CREATOR | 34.3 / 38.4 | 16.7 / 27.3 | 17.3 / 25.8 | 81.0 | 65.0 |
| SimCSE retrieval | 36.4 / 38.8 | 18.4 / 28.9 | 16.8 / 24.3 | 83.8 | 36.7 |
| BM25 retrieval | 37.9 / 39.0 | 13.4 / 24.3 | 17.8 / 26.1 | **89.2** | 35.9 |
| **CRAFT** | **45.4 / 48.8** | **33.4 / 43.0** | **30.8 / 40.6** | 88.4 | **68.1** |
- **+43.16% average relative F1 improvement** over the best baseline on vision-language.
- Absolute SAcc gains over ViperGPT: **+10.4 / +18.0 / +15.2** (GQA / OK-VQA / A-OKVQA).
- **Ablations:** w/o Abstraction 37.1/39.7 on GQA (−8.3 SAcc); w/o Problem-view 42.4; w/o **Name**-view 36.4
  (biggest drop, **>6.6 SAcc**); w/o Docstring 37.3.
- **Scaling:** toolset 0 → 261 → 337 → 525 tools ⇒ monotonically increasing SAcc on all 3 VQA sets; largest jump
  is 0→261.
- **GPT-4 backbone:** ViperGPT 51.4/36.7/32.8 → CRAFT 55.6/39.0/35.3 SAcc — gains *shrink* with a stronger
  backbone (GPT-4-created tools give GPT-4 less new information).
- **Toolset intrinsics:** avg cyclomatic complexity **VQA 2.64, Tabular 2.07, Math 1.34** (all well under 10 ⇒
  "well-structured and reliable"); diversity **195 / 23 / 234 classes** out of 525 / 181 / 282 tools
  (MATH most diverse patterns; TabMWP most homogeneous).

**Explicit taxonomy of prior tool-creation designs (their Table 3.1) — useful framing:**
| Method | Dataset for tool creation | Reuse tools? | Tool base size | Retrieval-enhanced? |
|---|---|---|---|---|
| CREATOR | Test set | No | 0 | No |
| LATM | Train set | Yes | 1 | No |
| CRAFT | Instruction dataset or train set | Yes | >100, theoretically unlimited | Yes |

**Limitations (stated).** Only applies to tasks solvable by *writing code* (they propose pseudocode as a future
generalization — RefTool later does exactly this); heavily dependent on backbone tool-using ability — open-source
models (CodeLlama) were **near-random** in their setting.

---

## TroVE — Inducing Verifiable and Efficient Toolboxes for Solving Programmatic Tasks (arXiv 2401.12869, ICML 2024)

**Authors.** Zhiruo Wang, Neubig, Fried (CMU LTI).
**Code/data.** https://github.com/zorazrw/trove

**Research question.** Can a toolbox be induced **training-free, supervision-free, and in a single online pass**
(no train set, no validation set, no iterative refinement), while staying *small* and *human-verifiable*?

**Methodology — tool proposal format: EXECUTABLE PYTHON FUNCTION generated jointly with the solution.**
- Three **modes** per example, each sampled **K = 5** times → **3K = 15 candidates/example**:
  1 **IMPORT** (reuse from current toolbox), 2 **CREATE** (write a new function + add to toolbox),
  3 **SKIP** (primitives only). Preliminary study: letting the model *choose* one mode degraded results badly.
- Function and solution are emitted **in the same response** (tested vs. two sequential responses; comparable,
  so simpler chosen).
- **Agreement-based selection** (the whole "verification" mechanism, zero supervision): execute all 15; drop
  non-executing; keep the majority **execution output** (self-consistency); tie-break by **fewest operations**
  (prefer simple); final tie-break = first in list. The winner's function joins the toolbox.
- **Periodic trimming:** every **200 steps**, remove functions used fewer than **λ = C·log10(n)** times with
  **C = 1/2**, n = examples processed so far. Solutions relying on trimmed functions (<5% of data) are regenerated.
- Streaming/online over the **test set only** — linear time, no training data at all.

**Datasets/sizes (11 datasets, test-set sizes).** MATH: algebra 881, counting&prob 291, geometry 237,
intermediate algebra 503, number theory 497, prealgebra 636, precalculus 156. TableQA: **TabMWP 5,376**,
**WTQ 4,344**, **HiTab 1,574**. VisualQA: **GQA 12,578**.
Primitives per task: MATH = Python builtins; TableQA = + pandas (+ `parse_table` for HiTab);
VisualQA = + PIL.Image, `locate_objects`, `visual_qa`, `crop_region` (3 of VisProg's 9 actions; the other 6
deliberately dropped as too task-tailored).

**Models/settings.** Primary: **CodeLlama-2-7B-Instruct** (*"We are the first to show that open-source LMs can
make tools"*); also GPT-4. c = 2 in-context examples, K = 5, temp 0.6, top-p 0.95, max 512 tokens, 5 runs,
best run reported.

**Baselines.** **PRIMITIVE** (program-aided, no induction); **INSTANCE** (per-example tool creation = a
reimplementation of CREATOR); plus published LATM / CREATOR / CRAFT numbers with GPT-4.

**Metrics — three, and the library-size one is novel.**
- **acc ↑** exact match (numerics rounded to 2dp, tolerance 1e−6).
- **# ops ↓** solution complexity = sum over expressions of the **depth of the expression's AST**.
- **# lib ↓** number of *induced* functions retained.
- Plus a **human verification study**: detection accuracy and seconds/example.

**Key quantitative results (CodeLlama-7B).**
| | MATH-alg | count | geo | inter | num | prealg | precal | TabMWP | WTQ | HiTab | GQA |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PRIMITIVE acc | .15 | .14 | .06 | .05 | .16 | .21 | .10 | .43 | .20 | .09 | .37 |
| INSTANCE acc | .22 | .23 | .07 | .06 | .23 | .26 | .17 | .36 | .17 | .12 | .16 |
| **TroVE acc** | **.25** | **.26** | **.08** | **.11** | **.25** | **.29** | **.17** | **.47** | **.21** | **.18** | **.44** |
| INSTANCE #lib | 39 | 7 | 36 | 82 | 5 | 16 | 36 | **3,175** | 537 | 31 | 395 |
| **TroVE #lib** | **10** | **1** | **7** | **8** | **8** | **4** | **7** | **10** | **11** | **5** | **7** |
- vs PRIMITIVE on MATH: **+30–120% relative accuracy**. vs INSTANCE: **+8.7–83.3% accuracy with 60.0–90.2% fewer tools.**
- **INSTANCE (per-query tool creation) actively HURTS** on TabMWP (.36 vs .43) and catastrophically on GQA
  (.16 vs .37) — too many low-utility tools distract the model. This is the single most important negative result
  in the literature for "propose a tool per question."
- **GPT-4 head-to-head (Table 3):**
  | | MATH-alg acc / #lib | TabMWP | GQA |
  |---|---|---|---|
  | LATM | 0.30 / – | 0.09 / – | 0.29 / – |
  | CRAFT | 0.68 / 282 | 0.88 / 181 | 0.45 / 525 |
  | CREATOR | 0.65 / **875** | 0.81 / **4,595** | 0.34 / – |
  | **TroVE** | **0.72 / 16** | **0.92 / 38** | 0.44 / **8** |
  ⇒ **79–98% smaller toolboxes** at equal-or-better accuracy.
- **CodeLlama-7B ties GPT-4 on GQA** (both 0.44) — because neither has a training-data advantage on the
  hand-crafted visual primitives.
- **Human verification study (100 WTQ examples, 6 evaluators):** accuracy PRIMITIVE 0.77 / INSTANCE 0.88 /
  **TroVE 0.87**; time 25.5s / 30.7s / **17.5s**. ⇒ **31% faster than PRIMITIVE, 43% faster than INSTANCE,
  +13% detection accuracy** over primitives. Note: reusable tools speed verification; *irreusable* tools
  (INSTANCE) *slow it by 20.4%*.
- **Ordering robustness:** 5 random shuffles ⇒ std.dev of acc ≤0.005; #lib std.dev 0.8–1.9. Method is robust.
- **Trimming ablation:** without trimming, library sizes **+74–90%**; acc/complexity slightly worse
  (GQA .39→.44, HiTab .15→.18).

**What tools does it reach for (§7) — best qualitative data in the literature.**
- MATH: imports external libs (`sympy.solve`, `math.gcd`, `sympy.Polygon`, `cmath`) *or* writes narrow helpers
  (`calculate_remainder`, `count_digits`). Cross-subject overlap in `math`/`sympy`/`itertools`;
  `calculate_remainder` specific to number theory, `sympy.Polygon` specific to geometry.
- TableQA: **most complex** composed functions (`get_match_after_condition`, `find_range`,
  `calculate_rate_of_change`, `find_median/mode`, `count_by_condition`, `get_value_by_condition`,
  `get_next_match`, `get_data_cell`, `get_most_common`). Little overlap between TabMWP / WTQ / HiTab beyond pandas.
- VisualQA: **shortest chains** — e.g. `get_object_region` = `locate_objects` + `crop_region`.
- Conclusion drawn: *induced functions "characterize the functional distribution" of a dataset* — i.e. tool
  proposals as a **diagnostic instrument for what a task requires**. Directly supportive of the hypothesis.

**Module-requirement comparison (their Table 9).** training/curriculum: LATM, CRAFT, Voyager ✓;
self-verification: LATM, CREATOR, CRAFT, Voyager ✓; iterative refine: CREATOR, CRAFT, Voyager ✓;
self-consistency: **TroVE only**.

**Limitations.** No explicit limitations section; implicitly: absolute accuracies are low with a 7B model;
best-of-5-runs reporting; GPT-4 comparison on only 3 of 11 datasets due to budget.

---

## ToolLibGen — Scalable Automatic Tool Creation and Aggregation for LLM Reasoning (arXiv 2510.07768, Oct 2025)

**Authors.** Murong Yue (GMU, intern) + Salesforce AI Research (Z. Liu, Yang, J. Zhang, Z. Liu, H. Chen, Yao,
Savarese, Xiong, Heinecke, H. Wang).
**Code.** https://github.com/SalesforceAIResearch/ToolLibGen

**Research question.** The bottleneck has shifted from **"how to create tools"** to **"how to organize them."**
As question-specific tools grow linearly with the dataset, retrieval collapses. Can a *global* refactor of a
fragmented toolset into a structured Python **library** (classes + facade functions) fix this?

**Methodology — tool proposal format: EXECUTABLE PYTHON, then refactored into CLASSES + FACADE FUNCTIONS +
JSON function-calling schemas.** Three phases (Algorithm 1):
1. **Question-Specific Tool Creation.** Input is a QA dataset D = {(Q_i, CoT_i)}. LLM abstracts reusable Python
   functions from each CoT trace. **Validation-and-refinement loop:** an `LLM_solver` must actually solve Q_i with
   the tool; on failure the full failure trajectory is fed back and the tool is regenerated. **Max 3 rounds.**
2. **Tool Clustering.** Sample **1k seed tools**, prompt an LLM to build a **tree-structured taxonomy**
   (**depth capped at 4**; root = broad domain e.g. physics, leaves = e.g. kinematics). Remaining tools processed
   in **batches of 200** (max 500 update rounds), each batch may create new leaves or merge leaves. Only **leaf
   nodes** are used for aggregation. Each tool assigned to ≥1 leaf.
3. **Tool Aggregation — multi-agent.**
   - **Code Agent:** action space = {design blueprint, write code}. Blueprint enumerates all tool names/codes in
     the cluster, states covered scenarios, and maps question-specific tools → a general abstraction (e.g.
     `find_tangent_slope`, `find_root_multiplicity` → `_PolynomialAnalyzer` class + `analyze_polynomial` facade
     function with optional parameters). Python interpreter does a syntax check.
   - **Reviewing Agent (separate agent, deliberately, to avoid Code Agent context bloat):** invokes `LLM_solver`
     on the *source questions* of the cluster, analyzes the trajectories, emits a structured report =
     {pass / needs-refinement, rationale, concrete modification suggestions}. Loop until pass or **3 rounds**.
   ⇒ The reviewing agent's criterion is **functional fidelity**: the aggregate must preserve *all* capabilities of
   the original tools.
   **Inference:** each tool → standardized JSON function-calling schema (name, params, description); name+description
   embedded with **SFR-Embedding**; the solver LLM writes a **natural-language search query**, kNN retrieves
   **top-5**; LLM is explicitly told **not to over-trust** retrieved candidates.

**Datasets/sizes (large — biggest in this set).**
| Library | Source dataset | # Questions | # Question-specific tools | # Library tools (after aggregation) |
|---|---|---|---|---|
| Science | Llama-Nemotron-Post-Training (physics/chem/bio, cleaned via GPT-5 re-answering) | 33k | 48k | **3.1k** |
| Math | DeepMath-103K (all 103k) | 103k | 175k | **8.9k** |
| Medical | ReasonMed (100k sampled) | 100k | 142k | **5.8k** |
⇒ compression ratios ≈ **15.5x / 19.7x / 24.5x**.
Evaluation: **Seen** = 1k held-hard questions per dataset (sampled from CoT-failure cases for Nemotron/ReasonMed;
random 1k for DeepMath). **Unseen** = SuperGPQA (science / math / medicine splits) — OOD in format and difficulty.

**Models.** Library making: **GPT-5** as the general LLM, **GPT-4.1** as `LLM_solver`. Evaluated solvers:
GPT-4.1, GPT-oss-20B, Qwen3-8B. Retriever: SFR-Embedding, top-5.

**Baselines.** CoT; PoT (Python interpreter as sole tool); **FT** (Fragmented Toolset — no clustering/aggregation);
**CT** (Clustered but not aggregated — predict cluster then retrieve within); **KTCE** (Ma et al. 2025, iterative
pairwise merging via mutation/crossover).

**Key quantitative results (accuracy %).**
| Solver | Method | Nemotron | DeepMath | ReasonMed | Avg(seen) | SuperGPQA avg (unseen) |
|---|---|---|---|---|---|---|
| GPT-4.1 | CoT | 55.8 | 49.3 | 66.7 | 55.9 | 57.1 |
| GPT-4.1 | PoT | 52.4 | 48.5 | 59.8 | 52.6 | 52.2 |
| GPT-4.1 | FT | 64.7 | 52.8 | 71.4 | 64.0 | 57.2 |
| GPT-4.1 | CT | 68.8 | 54.3 | 73.4 | 65.5 | 58.7 |
| GPT-4.1 | KTCE | 67.9 | 57.6 | 72.9 | 66.1 | 58.5 |
| GPT-4.1 | **ToolLibGen** | **75.9** | **59.3** | **75.6** | **70.3** | **60.6** |
| GPT-oss-20B | CoT → ToolLibGen | 52.7→**74.3** | 40.7→**52.7** | 46.5→**59.4** | 46.6→**62.1** | 54.0→**60.5** |
| Qwen3-8B | CoT → ToolLibGen | 41.5→**71.9** | 38.1→**50.9** | 52.8→**61.5** | 45.5→**61.4** | 52.8→**56.3** |
- Seen: **+5–10%** over best baseline. Unseen: **+2–3%** consistently.
- **PoT < CoT nearly everywhere** ⇒ *"the key factor is not code execution capability, but the actual utility of
  the knowledge embedded in the tools."* Strong evidence that tool *content* matters, not tool *mechanism*.
- **Retrieval scaling curve (Fig. 3):** as tool-making questions scale 1k → 20k, fragmented-toolset retrieval
  accuracy **declines sharply**; aggregated library retrieval stays high. Case study: query about an unfair die →
  fragmented set returns `binomial_coefficient` (related but unhelpful); library returns a general binomial tool.
- **Ablations:** tool creation single-round 68.7% → **multi-round 83.6%**; clustering K-means 72% →
  **LLM-decision 95%** cluster coherence (manual: 100 tools, 3 same-cluster neighbours must all be same
  functional sub-domain); aggregation single-round 64.8% → **multi-round 71.9%**.
- **Error analysis (50 GPT-4.1 failures on DeepMath):** Analysis Error **44%** (LLM over-relies on its own belief
  and ignores tool output) > Retrieving Error **28%** > Selection Error **16%** > Parameters Error **12%**.
  ⇒ the dominant failure is *not* tool creation or retrieval but **the model ignoring the tool**.
- **SFT on search-query formulation** (5k Nemotron examples, keep only queries that recall the right aggregated
  tool, fine-tune Qwen3-8B): **71.9 → 72.8%** only. Authors: queries all "look reasonable"; need hard negatives.

**Tool-quality evaluation.** (a) `LLM_solver` must solve the source question with the tool (creation);
(b) Reviewing Agent functional-fidelity judgment (aggregation); (c) retrieval success rate against
"ground-truth" = the tool created from that question / its aggregated counterpart; (d) downstream accuracy;
(e) manual cluster-coherence annotation. **No novelty measure.**

**Limitations (implicit/stated).** No dedicated limitations section; future work = **co-evolution of tool
creation, aggregation, and tool learning.** Cost of GPT-5 over 236k questions is not reported.

---

## RefTool — Reference-Guided Tool Creation for Knowledge-Intensive Reasoning (arXiv 2505.21413, ICLR 2026)

**Authors.** Xiao Liu (PKU/UChicago), Da Yin (UCLA), Zirui Wu, Yansong Feng (PKU). v2 Feb 2026.
**Code/data.** https://github.com/xxxiaol/RefTool

**Research question.** All prior tool creation is bounded by the LLM's **internal knowledge**. If the model
doesn't know how to estimate a causal effect, it can't invent the tool. Can we ground tool creation in
**external reference material** (textbooks, knowledge snippets) to exceed that boundary?

**Methodology — tool proposal format: {DESCRIPTION + PYTHON FUNCTION + WORKED EXAMPLE}, organized hierarchically.**
This is the most *spec-like* artifact of the six: each tool = **(1) natural-language description of purpose,
(2) Python function with parameter/return comments, (3) an example (problem, solution code invoking the tool,
expected answer)**.
1. **Knowledge organization.** Use the reference's inherent hierarchy — **chapters → sections** (2 levels). For
   *unstructured* references, the LLM first proposes category names then assigns segments.
2. **Initial tool generation.** Per section s_i, LLM generates at most **m = 2** tools. Examples preferentially
   lifted from the reference text; else model-generated. Prompt includes one human-written tool example from a
   *different* domain to fix the format.
3. **Verification & refinement.** **Execution testing** (must run) + **output verification** (must match the
   expected answer of its own example). Failures trigger one refinement round with the failure info.
4. **Utilization.** **Hierarchical tool selection**: step 1 pick ≤ n_c categories; step 2 within each category the
   model sees *all* tools (description + function + example) and picks ≤ n_t tools, or none. Then solution
   generation under **PoT** (single-turn) or **ReAct** (multi-turn); graceful degradation to plain PoT/ReAct when
   no tool selected. Defaults **n_c = 1, n_t = 1** (chemistry grid-searched to n_c=1, n_t=2).

**Reference materials and resulting toolboxes (Table 1).**
| Domain | Book | #Categories | #Sections | **#Tools** | Avg. lines/tool |
|---|---|---|---|---|---|
| Causality | *Introduction to Causal Inference* (Neal 2020) | 11 | 55 | **84** | 24 |
| Physics | *University Physics* (Ling et al. 2016, 3 vols) | 44 | 284 | **515** | 16 |
| Chemistry | *Atkins' Physical Chemistry* (2023) | 19 | 90 | **158** | 17 |
None of the books contains code; no evaluation question originates from them.

**Benchmarks.** QRData-causal (data-sheet-grounded causal questions, tolerance 3%);
TheoremQA-physics (tolerance 4%); SciBench-chemistry (sub-sets chemmc, quan, matter; tolerance 5%; the `atkins`
sub-set is *excluded* because its source overlaps the reference book). Also SciBench-fund (physics) for reuse,
and **ZhuangRules** (109 grammar rules) for XLR translation.

**Models.** Tool creation: **GPT-4o**. Tool utilization: Llama-3.1-70B-Instruct, Gemini-1.5-Pro-002,
GPT-4-1106-preview, GPT-4o-2024-11-20. Temperature 0. Max output 2048 (generation/refinement/solution),
512 (selection). 8× A800.

**Baselines.** PoT, ReAct; **PoT/ReAct + RAG** over the *same books* (text-embedding-3-large, subsections chunked
to 1,000 tokens); tool-creation: **LATM, CREATOR, TroVE**; domain-specific: **Physics Reasoner, StructChem,
ChemAgent**.

**Key quantitative results (accuracy %, average over 4 LLMs).**
- **Causality:** LATM 28.4 | Creator 31.0 | TroVE 32.0 | PoT 37.1 | PoT+RAG 36.4 | **PoT+RefTool 41.6** ;
  ReAct 43.8 | ReAct+RAG 44.1 | **ReAct+RefTool 46.3**.
- **Physics:** LATM 35.7 | Creator 43.2 | TroVE 43.9 | Physics Reasoner 43.6 | PoT 52.2 | PoT+RAG 51.1 |
  **PoT+RefTool 54.8**.
- **Chemistry:** LATM 34.3 | StructChem 39.6 | Creator 47.6 | TroVE 49.0 | PoT 55.0 | PoT+RAG 55.6 |
  ChemAgent 56.3 | **PoT+RefTool 57.7**.
- **+13.0% average margin over tool-creation baselines; +10.2% over domain-specific methods; +12.3% average
  overall.** Significant at α = 0.05 per domain (aggregated over the 4 LLMs).
- **RAG with the same books does NOT reliably help** ⇒ the *code-tool format* + hierarchy, not the raw knowledge,
  is what pays.
- **Toolbox construction quality:** **73%** of initially generated tools pass validation directly; a further
  **14%** pass after one refinement (⇒ ~87% retained).
- **Ablations:** code-form tools beat raw text segments by **+1.9%** avg (PoT+RefTool vs PoT+Hierarchical RAG,
  and RefTool(sim) vs RAG); **hierarchical selection beats embedding-similarity selection by +2.6%** avg.
- **Cost (Table 5, GPT-4o):** Physics — Physics Reasoner inference 75 min / $3.5 vs **RefTool: toolbox 5 min /
  $2.6 + inference 9 min / $1.5** (−97% inference time, −57% cost). Chemistry — ChemAgent 1,233 min / $79.3
  construction + 536 min / $41.3 inference vs **RefTool 3 min / $3.5 + 6 min / $1.4** (−99% on both).
- **Reasoning models:** o1-mini + RefTool **+4.3%** over PoT.
- **Tool-creator robustness:** creating tools with Gemini-1.5-Pro or Llama-3.1-70B also beats baselines.
- **Reusability:** tools built for TheoremQA-physics transfer to SciBench-fund, beating all zero-shot baselines
  and matching 4-shot Physics Reasoner ⇒ tools are **dataset-agnostic within a domain**.
- **Non-scientific generalization (Zhuang↔Chinese, ZhuangRules, 109 rules, unstructured):** LLM first organizes
  rules into a 2-level hierarchy (e.g. "Numerals and Quantifiers", "Word Order and Sentence Structure"); tools are
  **pseudo-Python code, verified by LLM judgment rather than execution**. BLEU/chrF++ averages:
  Whole book 34.8/50.7 | Retrieval 36.0/49.8 | Rule-by-rule 41.7/56.5 | Rule-by-rule + code 43.9/60.0 |
  **RefTool 54.0/61.6** (**+10.1 BLEU, +1.6 chrF++** over the best baseline). Avg 3.4–3.5 rules selected.

**Tool-quality evaluation — THE MOST DIRECTLY RELEVANT PRECEDENT IN THIS SET.**
Human expert (who studied the corresponding course) annotates **50 randomly sampled tools per domain** on
**four dimensions**:
| Domain | Faithful (reflects source) | Function Correct | Example Correct | **Useful** (not too narrow) |
|---|---|---|---|---|
| Causality | 96 | 94 | 96 | 92 |
| Physics | 90 | 94 | 100 | 94 |
| Chemistry | 96 | 92 | 96 | 90 |
All ≥ 89%. Chemistry slightly lower — when the LLM lacks foundational knowledge it misinterprets nuanced
concepts (e.g. mistaking the meaning of a coefficient). Appendix C additionally analyzes **agreement between
LLM-selected tools and domain-expert-selected tools**. Note: *"Faithfulness"* and *"Usefulness"* are the two
rubric dimensions closest to a spec-quality judgment; **novelty is still not measured.**

**Case study.** Causal question ("does pakts473 cause pmek?"): plain PoT wrongly infers causality from
**R-squared magnitude** → answers A; RefTool selects category *Causal Discovery from Observational Data* → tool
`causal_direction_fit` (fit linear model in causal direction, test residual independence) → correct answer C.

**Limitations.** Requires a domain-matched reference corpus; tool creation quality degrades where the LLM lacks
foundational grounding even *with* the reference; hierarchical selection hyperparameters (n_c, n_t) need a
validation set to tune (they only tuned on chemistry); ablations restricted to causality+physics for compute.

---

## Cross-cutting synthesis (for experiment design)

**1. Tool proposal representation — the whole field is code-first.**
| Paper | Artifact the LLM emits | Any standalone NL spec? |
|---|---|---|
| LATM | Python function (from 3 examples) + unit tests; wrapper adds usage demos | No — wrapper derived from code |
| CREATOR | Python function whose **docstring/comments are the documentation**, per instance | Partially — "documentation and code realization" co-generated |
| CRAFT | Specific code → abstracted code; GPT-4 then **assigns name + writes docstring** | Post-hoc name+docstring only |
| TroVE | Python function + solution in one response | No |
| ToolLibGen | Python function → refactored into class + facade fn → **JSON function-calling schema** | Schema is auto-derived at the end |
| RefTool | **{description, function, worked example}** generated together from a textbook section | Closest to a spec; still bundled with code |
⇒ **Nobody asks an LLM "what tool would you want?" and evaluates the answer without building it.** That is exactly
the untouched niche.

**2. Every quality signal is extrinsic.** Execution success, unit tests over 3 validation samples (LATM),
example round-trip (RefTool, CRAFT), execution self-consistency (TroVE), solver-can-answer (ToolLibGen),
downstream accuracy (all). Intrinsic measures that exist: cyclomatic complexity + Louvain class count (CRAFT),
AST-depth op count + library size (TroVE), human verification time/accuracy (TroVE), 4-dimension human rubric
incl. **Usefulness** (RefTool), cluster coherence (ToolLibGen). **Novelty is measured by nobody.**

**3. The per-question tool-creation paradigm demonstrably fails at scale.**
TroVE's INSTANCE baseline is *worse than no tools* on TabMWP (.36 vs .43) and GQA (.16 vs .37);
CREATOR generates 875 tools for MATH-alg and **4,595** for TabMWP; ToolLibGen shows retrieval accuracy collapsing
from 1k→20k tool-making questions. Reuse, abstraction, dedup/trim, and clustering are all *corrections* for this.

**4. Consistent finding: capability asymmetry.** Tool *making* needs a strong model; tool *using* does not.
LATM: GPT-3.5 fails 0/5 on hard tool-making, GPT-4 3–4/5; the failure mode is *insufficient generality*.
CRAFT: gains shrink when the backbone equals the tool creator (GPT-4). TroVE: 7B CodeLlama ties GPT-4 on GQA where
neither has a primitives-familiarity advantage.

**5. What tools LLMs actually reach for (usable seed taxonomy).**
- LATM's algorithmic idioms: search/enumeration, simulation, stack, sort, number theory (extended Euclid),
  interval arithmetic.
- CREATOR's three creation *levels*: wrap-an-existing-API / concatenate-APIs-into-a-pipeline / hierarchical
  (caller–callee with sub-tools) — the last is the most frequently observed.
- TroVE's task-conditioned forms: MATH = import a library or write a narrow numeric helper; TableQA = the *most
  compositional* functions (condition→lookup→aggregate); VisualQA = short 2-primitive chains.
  Also its explicit claim that induced functions **characterize the functional distribution of a dataset**.
- ToolLibGen's aggregation shape: `_XAnalyzer` class + a `analyze_x(...)` facade with optional parameters.
- RefTool's shape: one tool per textbook section, ~16–24 lines, ≤2 per section.

**6. Numbers worth reusing as design anchors.**
- Validation yield: RefTool **73% pass first try, +14% after refinement**; LATM self-debug fixes only **2/60**.
- Compression achievable: ToolLibGen **15–25x**; TroVE **79–98%** smaller libraries than CRAFT/CREATOR.
- Tool-count regimes actually studied: 1 (LATM) → tens (RefTool causality 84, TroVE 1–16) → hundreds
  (CRAFT 181/282/525, RefTool physics 515) → thousands (CREATOR 875/4,595; ToolLibGen 3.1k/5.8k/8.9k;
  fragmented 48k/142k/175k).
- Human-in-the-loop costs: CRAFT toolset construction **$2,500**; RefTool toolbox **3–5 min, $2.6–3.5**;
  ChemAgent **$79.3 + $41.3**.
- Failure decomposition when tools *are* available (ToolLibGen, GPT-4.1): **44% the model ignores the tool**,
  28% retrieval, 16% selection, 12% wrong parameters.
