# Editing a model's weights, tracing an error to them, and a model correcting itself

> **Status note (2026-12-07):** Historical `2026-11-29` survey. `countFlips`, `traceHead`/`traceSections` + Empirical Fisher (`train #19`), LoRA/DoRA/LISA adapters, and `executeCheckedCorrection` (`train #16`, `0` promotions in R1/R2 without keep-set replay constraints) closed across `0.0.1`–`0.0.7`. Track B retains `infer #20` ablation/patching (with Logit Lens and `AtP*`), `train #9` rank-1 edits, keep-set replay / `DataInf` / `Dwork` holdout-wearout guards, and permanent `LEAVE` rulings on unchecked self-grading, `MEND`/`SERAC`/`WISE`, and SAEs (reopen trigger stated below). (`@orkestrel/interpret` items tracked elsewhere.)

Research for the user's request of 2026-11-29, read on the same date. Nothing was run, built, or measured. Every hour figure is an estimate.

**A decision is yours:** whether to add three small pieces to steps 3 and 4 of the plan before publication (forgetting measures, a decision-head trace, and a head refit), about 3 to 5 hours in all. The rest waits on a trigger, or is left out.

A source whose first citation says "summary" was read as a search result's summary and was not opened. An unmarked source was opened at the cited passage, or read in this repository or train's.

## Terms

- **Weights:** the numbers a model computes with. A **weight matrix** is one table of them inside one layer.
- **Layer** (decoder block): one repeated stage of the model. Each has an attention part (or, in Qwen3.5, often a recurrent part) and an **MLP**, a two-matrix sub-network applied to each token. An attention part is split into **heads**.
- **Activation:** a number the model computes while reading an input. The **residual stream** is the running sum of activations that passes from layer to layer.
- **Direction:** one pattern across a layer's activations. Removing it stops a matrix from writing that pattern.
- **Forward pass:** one run of the model over an input. **Backward pass:** a second computation that gives the **gradient**, the way each number must move to change an output.
- **Fine-tuning:** training an existing model further. A **LoRA adapter** is a small file of weight changes, each the product of two thin matrices, loaded beside the unchanged base. Its **rank** is the thin dimension.
- **Head** (in learn and train): a small linear classifier train fits on the frozen model's features.
- **Model editing:** changing weights so that one stated answer changes, with the rest held still. A **rank-one edit** adds the product of two lists of numbers to one matrix, the smallest kind of matrix change.
- **Forgetting:** losing an ability the model had before a change. A **negative flip** is an input answered right before a change and wrong after it.
- **Sealed set:** a test set fixed by digest before any model answers it. A **sealed read** is the scoring run over it.
- **Quantized:** stored in fewer bits per weight, as in a `q8_0` file (8 bits).
- **Sparse autoencoder** and **transcoder:** trained dictionaries that split activations into parts that fire rarely. An **attribution graph** draws how those parts feed an answer.
- **Benchmarks:** MATH-500 and GSM8K are math question sets, and IFEval tests instruction following.

## Recommendations

The following table prices each ruling. Step numbers are those of `.orkestrel/infer/plan.md` § Sequence.

| Idea | Ruling | Place | Hours |
| --- | --- | --- | --- |
| Improve by training: adapters and continued training | Take, as planned; add forgetting measures | Step 3 (the sets), step 4 (the reads) | 1 to 2 added |
| Trace a decision head's error to its input tokens | Take | Step 3 | 1 to 2 added |
| Fix a decision error by refitting its head | Take | Step 3 or step 4 | about 1 added |
| Trace a generation error to a layer and position | Defer; trigger: a sealed read isolates an error class that an adapter fit does not fix | learn `ROADMAP.md` item 20, with train's backward pass | 4 to 6 |
| Edit weights directly, shipped as an adapter | Defer; trigger: the same unfixed error class, or a repeating output loop on a sealed read | train `ROADMAP.md` item 9 | 4 to 6 |
| A checked self-correction loop: the model answers, `reason` judges, train fits, a sealed read accepts or discards | Take, after publication | `plan.md` § Deferred | 3 to 5 for one round |
| A model grading or rewriting itself with no outside check | Leave | None | None |
| A hosted model writing weights, as in the article | Leave unless you rule otherwise | Your decision | None |
| Sparse autoencoders, transcoders, and attribution graphs | Leave; trigger: a published trained dictionary for a base learn runs, and a question patching cannot answer | None | None |

## 1. The article

Takehi, Teoh, Zhang, and Khattab, [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), blog post, MIT CSAIL, 2026-11-02, with comments added 2026-11-12.

### Method

- A general hosted model, GPT-6 Astra, reads a network's weights and writes replacement values. It has no optimizer, no gradient, and no training loop. The larger experiments give it a Python session over the weights and a limited number of forward passes (the article, Experiments 6 and 8).
- The authors say weight-space programming "is not a method": the experiments are evidence for a capability, not a proposed way to edit or train networks (the article, Common Questions).

### Evidence

The following table holds the experiments that bear on reading or fixing a model.

| Experiment | Model | Result the authors report |
| --- | --- | --- |
| Read a task from weights | Small policy, image, and character models | The game, shape, language, and copying heads named correctly |
| Tell a sycophantic fine-tune from an honest one | Gemma 3 270M pairs | Failed in all 4 attempts from weights alone; succeeded after seeing attention patterns on texts it wrote |
| Fix a failing control program | A network trained by reinforcement learning, 171,664 weights | From 0 successes in 256 episodes to success in all 1,024, changing 3.5% of the weights |
| Write a Go network | 1,480,274 weights from zero | Improved with forward passes; a change was kept only if it won more games |
| Improve math | Qwen3.5-0.8B | See the following table |
| Improve math | Gemma 3 270M | No change past about a point |

The Qwen3.5-0.8B readings, thinking on, at temperature 0.6, top-p 0.95, top-k 20, and presence penalty 1.5, are these.

| Qwen3.5-0.8B | MATH-500 % | GSM8K % | IFEval % | Answers at the 32,768-token limit % |
| --- | --- | --- | --- | --- |
| Base | 7.9 | 13.8 | 21.0 | 93.0 |
| Edited, 10 forward passes | 12.3 | 25.7 | 49.0 | 87.2 |
| Edited, 25 forward passes | 14.1 | 25.1 | 39.9 | 86.4 |
| Edited, 50 forward passes | 48.1 | 67.1 | 62.3 | 33.1 |

- Astra found that the base model loops (85 of its first 96 practice answers ran to the limit), traced the looping to one direction written by the MLPs of layers 15 and 19, and subtracted it from 64 output columns in each, 131,072 weights, 0.016% of the model.
- A forward pass in this experiment is a batch: up to 512 problems answered, or 1,024 texts read. Practice problems were 7,469 from GSM8K and 7,275 from MATH, not their test sets.
- On Gemma 3 270M, which rarely loops (8.5% at its limit), MATH-500 read 6.8 at base and 7.0, 7.6, 7.7, and 7.0 after edits. The authors report "ordinary reasoning errors, such as wrong arithmetic and invalid algebraic steps, with no single component behind them to switch off", and that editing "could not add an ability the model lacked".

### Limits

- It is a blog post, not a reviewed paper. The editor is a hosted frontier model.
- The gain on Qwen3.5-0.8B comes with a fall in answers that run to the limit, which the authors name as the cause: the edit "lets the model finish answers it could already work out".
- The page text reports no negative-flip reading: no count of problems the base solved and the edited model lost. It names further benchmarks (MMLU-Pro among them) whose scores the text read here does not state.
- The authors answer that their baselines test each experiment's narrow claim and rank no methods (Common Questions).
- The authors list many replications and extensions, and release logs and the edited model (Response to Comments; Logs). The logs were not read.

### Replication and audit

- Kundu 2026, [Same Fix, Different Weights](https://arxiv.org/abs/2611.20953), a preprint with one author, re-ran the study with another hosted model, Claude Opus 5.5. MATH-500 rose from 6.7% to 51.4%, 55.2%, and 58.1% at 10, 25, and 50 forward passes, and no edit helped Gemma 3 270M (-0.8 points).
- That model's edits differ from the article's: every one acted at the output. It scaled the last normalization, which raises the effective sampling temperature, lowered the score of the word "Wait", and raised that of the end-of-thinking token. Scaling the normalization alone reached 20.9% to 22.1% on MATH-500, and the author reads about a third of the math gain and nearly all of the IFEval gain as a temperature change. That control tests the replication's edits, not the article's.
- Unlike the article, the replication told the sycophant from the weights alone in 6 of 6 runs, but the heads it named from the weights failed its pre-set check in all 6.
- Ahmed 2026, [an audit of weight reading](https://arxiv.org/abs/2611.08070), a preprint of mostly single runs on small image networks: reading from weights is "better described as local arithmetic plus dataset priors than as weight-flow tracing".
- Qwen's own [model card](https://huggingface.co/Qwen/Qwen3.5-0.8B) says that in thinking mode, with its recommended sampling, Qwen3.5-0.8B is more prone to thinking loops than other Qwen3.5 models.

## 2. Improving a model's existing knowledge by training

### What continued training and adapters do

- Biderman et al. 2024, [LoRA Learns Less and Forgets Less](https://arxiv.org/html/2405.09673v2): at common low ranks, LoRA learns substantially less than training every weight, on code and math, and keeps more of the base model's ability outside the target domain. It limits forgetting more than weight decay or dropout.
- Thinking Machines 2025, [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) (summary): for supervised fine-tuning on small and medium datasets, LoRA matches full fine-tuning when applied to every weight matrix; limiting it to attention underperforms at any rank.
- Gekhman et al. 2024, [Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?](https://aclanthology.org/2024.emnlp-main.444) (summary): examples stating facts the model did not know are learned slowly, and learning them raises hallucination.
- Qi et al. 2024, [Fine-tuning Aligned Language Models Compromises Safety](https://arxiv.org/pdf/2310.03693) (summary), and Betley et al. 2025, [Emergent Misalignment](https://proceedings.mlr.press/v267/betley25a.html) (summary): narrow fine-tuning can change behavior far from its data.

### How forgetting is measured

- Lopez-Paz and Ranzato 2017, [Gradient Episodic Memory](https://arxiv.org/pdf/1706.08840) (summary): **backward transfer**, the change on earlier tasks after learning a later one.
- Yan et al. 2021, [Positive-Congruent Training](https://arxiv.org/pdf/2011.09161) (summary): the **negative flip rate**. A lower error rate neither requires nor ensures fewer negative flips, and two trainings of one architecture already differ.
- Luo et al. 2023, [An Empirical Study of Catastrophic Forgetting](https://arxiv.org/abs/2308.08747) (summary): forgetting appears from 1B to 7B parameters.

### How it is held off

- **Adapters** keep the base file unchanged, so removing the file restores it (`research/subjective.md` § 1, the `prefer` row).
- **Replay** mixes earlier rows into later training; Lopez-Paz and Ranzato's method keeps such a memory to limit forgetting. A related result, Gerstgrasser et al. 2024, [Is Model Collapse Inevitable?](https://arxiv.org/abs/2404.01413) (summary): keeping real data and adding generated data to it avoids the collapse that replacing it causes.
- **Elastic weight consolidation** (Kirkpatrick et al. 2017, [PNAS](https://arxiv.org/abs/1612.00796), summary) penalizes moving weights that mattered to earlier tasks. It needs per-weight importance estimates.

## 3. Tracing an error to its weights

No method in the following table names "the wrong weight". Each names a place whose activations carry or change the answer.

| Method | Pinpoints | Cost per input | Needs |
| --- | --- | --- | --- |
| **Linear probe:** fit a small classifier on each layer's activations (Alain and Bengio 2016, [paper](https://arxiv.org/abs/1610.01644), summary) | The layer where the answer can be read | One forward pass per row, plus one fit per layer | Labelled rows; a control task, because a probe can learn the labels itself (Hewitt and Liang 2019, [paper](https://aclanthology.org/D19-1275/), summary) |
| **Logit lens:** apply the output layer to a middle layer's residual stream (nostalgebraist 2020, [post](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens), summary) | The layer where a token wins | One forward pass | The activations and the embedding matrix; it is unreliable on some models (Belrose et al. 2023, summary) |
| **Tuned lens:** a trained per-layer correction before the logit lens (Belrose et al. 2023, [paper](https://arxiv.org/abs/2303.08112), summary) | The same, more reliably | One forward pass | Training one small map per layer |
| **Activation patching** (causal tracing): run a failing and a succeeding input, copy one activation from one run into the other, and see whether the answer moves (Meng et al. 2022, [ROME](https://arxiv.org/abs/2202.05262)) | A layer and token position, a head, or an MLP | One forward pass per place tested | Paired inputs, a way to replace an activation |
| **Attribution patching:** one gradient estimate covering every patch (Kramár et al. 2024, [AtP*](https://arxiv.org/html/2403.00745v1)) | The same places, ranked | 2 forward passes and 1 backward pass for all places | A backward pass; it misses some places, which AtP* reduces |
| **Training-data influence** (Grosse et al. 2023, [paper](https://arxiv.org/abs/2308.03296), summary; Kwon et al. 2024, [DataInf](https://arxiv.org/abs/2310.00902), summary, for LoRA) | The training rows behind an answer, not weights | Gradients over candidate rows | A backward pass and the training rows |
| **Sparse autoencoder or transcoder:** a trained dictionary that splits activations into **features** that fire rarely (Bricken et al. 2023, [paper](https://transformer-circuits.pub/2023/monosemantic-features/), summary; Dunefsky et al. 2024, [paper](https://arxiv.org/abs/2406.11944), summary) | A feature | One forward pass after the dictionary exists | Training the dictionary on a large body of activations |
| **Attribution graph:** the path of features from input to answer (Ameisen et al. 2025, [methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)) | Features and their links | Forward and backward passes over a replacement model | Cross-layer transcoders |

### What the evidence says about each

- ROME's causal tracing corrupts the subject's token embeddings with Gaussian noise of 3 times their standard deviation, restores one layer-and-position state at a time, and repeats each run 10 times (Meng et al. 2022).
- Zhang and Nanda 2024, [Best Practices of Activation Patching](https://arxiv.org/html/2309.16042v2), recommend a paired input with the key tokens swapped over noise wherever one can be built, and the difference between the two answers' scores as the measure. `reason` builds such pairs by construction: change one value and compute both answers.
- Hase et al. 2023, [Does Localization Inform Editing?](https://arxiv.org/abs/2301.04213) (summary): knowing where causal tracing points explains at most a few percent more of the variation in edit success than knowing the edited layer alone. A traced place is therefore not shown to be the best place to change.
- Attribution graphs: the authors report satisfying insight for "about a quarter of the prompts" they tried, through a replacement model that, in their words, captures the original "incompletely and imperfectly" ([Lindsey et al. 2025](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)). Their transcoders match the model's next token in about 50% of cases; their 10M-feature graphs score 0.80 completeness and 0.61 replacement; training one for Gemma 2 2B is estimated at about 210 hours on one H100 accelerator ([methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)).
- Whether sparse autoencoders beat simple baselines is disputed: Wu et al. 2025, [AxBench](https://proceedings.mlr.press/v267/wu25a.html) (summary), says no for steering; Korznikov et al. 2026, [Sanity Checks](https://arxiv.org/abs/2602.14111) (summary), finds random frozen baselines score close to trained ones; Jørgensen and Hansen 2026, [rebuttal](https://arxiv.org/abs/2605.31183) (summary), finds them near LoRA with a supervised feature choice.
- Arithmetic: Stolfo et al. 2023, [paper](https://arxiv.org/abs/2305.15054) (summary), finds attention moves the operands to the last token and MLPs produce the result. Nikankin et al. 2025, [Arithmetic Without Algorithms](https://arxiv.org/abs/2410.21272) (summary): a small share of neurons carries most arithmetic accuracy, as many separate rules of thumb and not one algorithm.

## 4. Fixing it directly

### The methods

- **Fine-tune on the correction.** The plain baseline.
- **MEND** (Mitchell et al. 2022, [paper](https://arxiv.org/abs/2110.11309), summary): a trained helper network turns one example's gradient into an edit.
- **SERAC** (Mitchell et al. 2022, [paper](https://icml.cc/virtual/2022/poster/17533), summary) and **WISE** (Wang et al. 2024, [paper](https://arxiv.org/abs/2405.14768), summary): corrections sit in a side memory, and a router sends matching inputs to it.
- **ROME** (Meng et al. 2022): a **rank-one edit**, the product of two vectors, added to one MLP matrix so that a subject's pattern yields the chosen object. It needs a few gradient steps to find the target value (at most 20) and a **covariance matrix** (which input patterns of that matrix occur together), estimated from 100,000 samples.
- **MEMIT** (Meng et al. 2023, [paper](https://arxiv.org/abs/2210.07229)): the same across several layers, thousands of facts in one batch.
- **AlphaEdit** (Fang et al. 2025, [paper](https://arxiv.org/html/2410.02355v4)): projects the edit away from the directions preserved knowledge uses.
- **Direction ablation** (Arditi et al. 2024, [Refusal Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717), summary): remove one direction from what weights write. The article's Qwen edit is of this kind.
- **Adapter arithmetic** (Ilharco et al. 2023, [Task Arithmetic](https://arxiv.org/abs/2212.04089), summary): subtracting a task's weight change lowers that task and leaves control tasks nearly unchanged.
- **Head refit** (Kirichenko et al. 2023, [Last Layer Re-Training](https://arxiv.org/abs/2204.02937), summary): refit only the final linear layer on corrected rows.

### Success and side effects

Editors are scored by **efficacy** (the requested answer holds), **generalization** (it holds on rephrasings), and **specificity** or **locality** (nearby facts that must not change keep their answers). The following table holds single edits on GPT-2 XL (1.5B) over CounterFact, a set of false facts to write in (Gangadhar and Stratos 2024, [Model Editing by Standard Fine-Tuning](https://arxiv.org/html/2402.11078v3), Table 3, with ROME's rows).

| Editor | Edit score | Efficacy | Generalization | Locality |
| --- | --- | --- | --- | --- |
| Plain fine-tuning | 65.1 | 100.0 | 87.9 | 40.4 |
| Constrained fine-tuning | 66.9 | 99.1 | 48.7 | 70.3 |
| MEND | 57.9 | 99.1 | 65.4 | 37.9 |
| ROME | 89.2 | 100.0 | 96.4 | 75.4 |
| Fine-tuning on the target alone, with rephrasings and similar unchanged facts | 83.1 | 98.6 | 87.3 | 69.0 |

The unedited GPT-2 XL reads 78.1 locality on this set (Meng et al. 2022, Table 4). Gangadhar and Stratos also find that this careful fine-tuning matches or beats the specialized editors when many facts are edited in one batch.

The following table holds 2,000 edits applied one after another to GPT-2 XL over CounterFact (Fang et al. 2025, Table 1).

| Editor | Efficacy | Generalization | Specificity |
| --- | --- | --- | --- |
| Unedited | 22.2 | 24.3 | 78.5 |
| Fine-tuning | 63.6 | 42.2 | 57.1 |
| ROME | 54.6 | 51.2 | 52.7 |
| MEMIT | 94.7 | 85.8 | 60.5 |
| AlphaEdit | 99.5 | 94.0 | 66.4 |

- Gupta et al. 2024, [Model Editing at Scale](https://arxiv.org/html/2401.07453v4): under one-after-another edits on GPT-2 XL and GPT-J, ROME and MEMIT forget gradually, then abruptly; single **disabling edits** leave the model unable to do its other tasks.
- Gu et al. 2024, [Model Editing Harms General Abilities](https://arxiv.org/abs/2401.04700): editors cost reasoning and question-answering ability; one method on LLaMA-1 7B fell to nearly 0 on every selected task after a single edit.
- Yang et al. 2024, [The Butterfly Effect of Model Editing](https://aclanthology.org/2024.findings-acl.322) (summary): a single edit can collapse a model.
- Hoelscher-Obermaier et al. 2023, [Detecting Edit Failures](https://arxiv.org/abs/2305.17553) (summary): a stricter specificity test, which also compares whole output distributions, finds low specificity.
- Cohen et al. 2024, [Ripple Effects](https://aclanthology.org/2024.tacl-1.16/) (summary): edits that succeed often miss the facts that follow from them; giving the correction in the prompt scored best.
- Timings for 10,000 edits on GPT-J (Meng et al. 2023, Appendix B): ROME 12.29 hours (about 4 seconds an edit), MEMIT 7.44 hours, fine-tuning about 29 minutes, MEND 98 seconds.
- Compression can undo a small change. Zhang et al. 2025, [Catastrophic Failure of Unlearning via Quantization](https://arxiv.org/abs/2410.16454) (summary), finds removed knowledge returns after 4-bit **quantization** (storing weights in fewer bits). The study is of unlearning; no source here reads edits.
- Hybrid models: Sharma et al. 2024, [Mamba](https://arxiv.org/html/2404.03646v2), applies ROME to a recurrent model's output matrix with working efficacy. No source found here edits or traces a Gated DeltaNet layer, Qwen3.5's recurrent kind.

### What editing changes and what it does not

An editor writes a stored association: this subject, that object. The errors the pair counts are a wrong verdict, value, or cause against `reason`'s answer for a record given in the input (`tenets.md`, "Objective, not subjective"). That answer is computed at reading time, so no stored association holds it. The article's Gemma result, and the failures on consequences and multi-step reasoning that Cohen et al. report, point the same way. This is an inference from those sources; the smallest experiment in § 6 would test it here.

## 5. A model that corrects its own weights

The following table separates the attempts by what drives the change.

| Attempt | Driving signal | Guard against drift | Reported result |
| --- | --- | --- | --- |
| Re-reading its own answer, no weight change (Huang et al. 2024, [paper](https://arxiv.org/html/2310.01798v2)) | The model's own judgment | None | GPT-4 on GSM8K: 95.5, then 91.5 and 89.0 after rounds. With the true answer known (GPT-3.5): 75.9 to 84.3 |
| STaR (Zelikman et al. 2022, [paper](https://arxiv.org/abs/2203.14465), summary) | Rationales whose final answer is correct | Known answers | Beats fine-tuning on answers alone |
| ReST-EM (Singh et al. 2023, [paper](https://arxiv.org/html/2312.06585v4)) | Its own samples filtered by a right-or-wrong check | Each round refits the pretrained base, never the last round's model, to limit drift | Gains on math and code; past a couple of rounds the gain shrinks, which the authors read as possible overfitting. Refitting the base carried over to a held-out code test better than continuing from the last round |
| Absolute Zero (Zhao et al. 2025, [paper](https://arxiv.org/abs/2505.03335), summary) | Self-proposed tasks checked by running code | The code executor | Strong coding and math results with no outside data |
| Self-rewarding (Yuan et al. 2024, [paper](https://arxiv.org/abs/2401.10020), summary) and [Can Large Reasoning Models Self-Train?](https://arxiv.org/html/2505.21444) (2025, summary) | The model as judge | Prompting | A self-made reward can drift toward confident answers over correct ones |
| SEAL (Zweiger et al. 2025, [paper](https://arxiv.org/html/2506.10943v2)) | The model writes its own training data and settings, rewarded by the updated model's score on a held task | The task score | SQuAD without the passage: 33.5% to 47.0%. Earlier tasks decline as updates accumulate; each trial takes about 30 to 45 seconds |
| Test-time adaptation (Wang et al. 2021, [Tent](https://arxiv.org/abs/2006.10726), summary) | The model's own uncertainty on unlabelled inputs | Few weights updated | Gains on shifted images |
| Long-run test-time adaptation (Press et al. 2023, [RDumb](https://arxiv.org/abs/2306.05401)) | The same | Periodic reset to the base | All but one method eventually fell under the unadapted model; resetting matched or beat them |
| Test-time training for long inputs (TTT-E2E, 2025, [paper](https://arxiv.org/abs/2512.23675), summary) | Predicting the next token of the input being read | A start trained for it | A 3B model scales with input length like full attention; this is memory, not error correction |
| A model editing weights (the article) | The editor's reading and chosen forward passes | In Go, keep a change only if it wins more | § 1 |

What guards against drift in the works that report gains:

- **An outside check** the learner cannot change (STaR, ReST-EM, Absolute Zero).
- **Keeping real data** and adding to it (Gerstgrasser et al. 2024). Training each round only on the model's own earlier output degrades it (Shumailov et al. 2024, as that paper reports it).
- **Returning to the base** (RDumb, ReST-EM).
- **A test that stays unseen.** Reusing one holdout to accept many candidates wears it out (Dwork et al. 2015, [The reusable holdout](https://research.google/blog/the-reusable-holdout-preserving-validity-in-adaptive-data-analysis/), summary).

## 6. How learn and train could take each

### What exists

The following facts were read in the working tree on 2026-11-29, while step 1's units were editing it.

- Learn gives a feature at any depth: `embed` runs the first `depth` layers, applies the final normalization to each token, and averages the tokens (`src/core/types.ts`, `BackboneInterface`; `src/core/backbones/Backbone.ts`, `#pool`). `predict` gives the last token's next-token scores through the tied embedding. The strict mode repeats results bit for bit.
- Learn has no call that returns one token's activations at a depth, and none that replaces an activation. The following experiments derive the former from runs over shorter prefixes.
- Train fits linear heads over those features. It has no backward pass and no adapter; step 4 adds a TypeScript reference, then WebAssembly kernels, and step 3 the sealed generated sets, the checkpoints, and adapter files in GGUF and in Hugging Face's PEFT layout (train `ROADMAP.md` item 2).
- Model shapes: SmolLM2-135M has 30 layers, width 576, MLP width 1,536 (`tests/service/import.test.ts`); Qwen3.5-0.8B has 24 layers, width 1,024, MLP width 3,584 (`research/qwen.md` § 2).

### What each needs

| Need | Training | Head trace and refit | Layer trace | Weight edit | Checked loop |
| --- | --- | --- | --- | --- | --- |
| Backward pass | Yes | No | For attribution patching | For ROME and MEMIT; not for a direction ablation | For adapters; not for heads |
| Stored or replaced activations | No | No | Yes | Inputs of the edited matrix, and the runs that find a direction | No |
| Covariance statistics | No | No | No | ROME, MEMIT, AlphaEdit | No |
| Sealed before-and-after read | Yes | Yes | A development set, not the sealed one | Yes | A fresh one each round |

Covariance size follows from the MLP width squared, in 64-bit numbers: about 19 MB a layer on SmolLM2-135M, 103 MB on Qwen3.5-0.8B, and 679 MB on the 4B file (width 9,216). These are arithmetic, not readings.

### Estimated tracing cost

The following estimates start from learn's p50 readings (the median call) at 128 tokens on 15 Node workers: 122.7 ms at depth 18 on SmolLM2-135M and 1,020.6 ms at depth 24 on Qwen3.5-0.8B (`guides/infer.md` § Costs and limits). The 135M full-depth figure, about 205 ms, is scaled by layer count. Fixed per-call costs are ignored, and a patch is priced as one forward pass.

| Trace | SmolLM2-135M | Qwen3.5-0.8B |
| --- | --- | --- |
| Head: each token's share at one depth | about 8 s (depth 18) | about 66 s (depth 24) |
| Logit lens over every depth, last token | about 6 s | about 26 s |
| Patch every layer and position, one failing and succeeding pair | about 13 min | about 52 min |
| The same with 10 noise repeats | about 2.2 h | about 8.7 h |
| Attribution patching | Unmeasured: no backward pass | Unmeasured |

### Fit with the tenets

- **Objective:** every signal proposed here is `reason`'s verdict, value, or cause. No method needs a judged preference.
- **Provenance:** corrected rows take their labels from `reason` and their text from `interpret` or from learn's own local model. No hosted model writes or labels a row. The ruling names rows and the heads and adapters fitted on them; it says nothing about a hosted model writing weights, as the article does. That is yours to rule.
- **TypeScript end to end:** every method here is linear algebra that can be written in TypeScript with no package.
- **Packages stay apart:** learn and train import no `reason` or `interpret` (`research/subjective.md` § 3), so a correction loop is consumer code that meets them through rows and text.

### Smallest first experiments

**Training with forgetting reads (step 3 and step 4).**

1. When step 3 seals the generated sets, seal beside them a **keep set**: records of domains held out of training, which the plan already holds out, and a fixed list of prompts whose base next-token scores are saved.
2. In step 4, read the SmolLM2-135M adapter before and after: the sealed score, the negative flips on the sealed and keep sets, and how far the saved next-token scores move.
3. Pass and fail conditions are committed before the fit. With no flips among N rows, the 95% upper bound on the flip rate is about 3 / N (Hanley and Lippman-Hand 1983, [JAMA](https://jamanetwork.com/journals/jama/article-abstract/389714), summary), which sizes the keep set.
4. Add arms only if flips exceed the condition: earlier rows replayed in the fit, and LoRA on every matrix against attention alone.

**Head trace and refit (inside step 3), SmolLM2-135M.**

1. On a development set generated under seeds apart from the sealed ones, collect a decision head's errors.
2. For each, embed every prefix of the state at the head's depth. A token's activations depend only on it and earlier tokens, so each prefix's average times its length, minus the shorter prefix's, is that token's feature. The head is linear before calibration (the final rescaling of its scores), so each token's share of each label's score follows, up to rounding. This is derived from the code and has not been run.
3. Instrument check: the shares plus the head's bias, calibrated, reproduce the head's own probabilities.
4. Pair each error with a `reason` record that differs in one value and flips the answer. Tokens before the changed value must give equal shares in both runs (a second check). Read whether the difference sits on the changed value's tokens more often than on the same number of tokens drawn at random (the control).
5. Fix: refit the head with added `reason` records of the same kind (`Trainer`, minutes), then read the sealed set and the keep set before and after.

**Layer trace (deferred).** After step 4, take one error class on SmolLM2-135M, run the logit lens on the verdict token (two `embed` calls a depth give the last token's feature, and the consumer multiplies it by the embedding matrix read from the file), and compare the failing record with its succeeding pair. Add a replace-an-activation seam to learn only if the lens cannot separate the cases. Then run attribution patching through train's backward pass and confirm its top places by real patches.

**Weight edit (deferred).**

- Ship every edit as a LoRA adapter. A rank-one edit and a one-direction removal are each a rank-1 adapter, and llama.cpp adds an adapter's product to the output of the unchanged matrix, a quantized one included ([`llama-graph.cpp`, `build_lora_mm`](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-graph.cpp)). The base file stays unchanged, and deleting the adapter restores it. The article's edit would be about 37 KB of 32-bit numbers (2 layers of 1,024 + 3,584 values). The adapter form is an inference; Ollama loading a LoRA file on `qwen35` is step 3's open risk.
- On SmolLM2-135M: take errors a sealed read isolates, apply a ROME edit and, as the second arm, a LoRA fit on the same corrections with unchanged rows (Gangadhar and Stratos's design). Read fixes, rephrasings through other `interpret` voices, ripple records `reason` derives from the same change, and negative flips.
- On Qwen3.5-0.8B, only if learn shows loops with thinking on: rebuild the article's direction removal as an adapter, run base and edited greedily in the strict mode with the presence penalty equal in both (it applies even at temperature 0, `guides/infer.md` § Agreement with Ollama / tag `learn-step1-closed`), and read loop share and negative flips. Greedy decoding separates the edit from sampling.

**Checked loop (after publication), SmolLM2-135M.**

1. Generate records under a fresh seed; learn answers; `reason` checks.
2. Fit from the pinned base, never from the last candidate, on every accumulated row, right and wrong, each with its provenance line.
3. Accept the candidate only if, on a sealed set generated under a seed never used before, its score beats the standing model's and its negative flips stay inside the committed bound.
4. Otherwise delete the file. Stop when rounds stop gaining.

A head-only round needs no backward pass and can run after step 3.

## 7. Recommendations

Hours use the measured pace: step 1's build units were accepted about 0.7 to 1.5 hours after their types landed on 2026-11-28 (commits `a6843d0` to `fe5883f`), and the plan prices step 3 at 5 to 7 hours and step 4 at 9 to 12.

### Improve by training

- **Take.** It is the plan already. For errors computed from the record, the evidence favors an adapter fit that keeps earlier rows over a weight edit (an inference from §§ 2 and 4).
- **Fit:** objective and provenance as § 6 states.
- **Place:** step 3 seals the keep set; step 4 reads it.
- **Size:** 1 to 2 hours added.

### Trace an error

- **Take** the head trace: it needs no engine change. It fits the objective tenet through `reason`'s paired records. Place: step 3. Size 1 to 2 hours.
- **Defer** layer tracing. Trigger: a sealed read isolates an error class an adapter fit does not fix, or a weight edit needs a layer chosen. Fit: objective through the paired records, and TypeScript end to end. Place: learn `ROADMAP.md` item 20 for the activation seam, with train's backward pass for attribution patching. Size 4 to 6 hours.
- **Leave** sparse autoencoders, transcoders, and attribution graphs. Fit: a trained dictionary per model is a large cost for the small bases the pair targets. Their authors report insight on a minority of prompts, and the advantage of sparse autoencoders over simple baselines is disputed. No place or size. Reopen when a trained dictionary is published for a base learn runs and patching leaves a question open.

### Fix directly

- **Take** the head refit wherever a head errs. It changes no backbone weight, and `reason` labels its rows. Place: step 3 or step 4. Size about 1 hour.
- **Defer** weight edits. Trigger: an error class that is a stored association, or a loop, which an adapter fit does not fix without negative flips. Fit: objective when `reason` supplies the target; provenance holds when no hosted model writes it. Place: train `ROADMAP.md` item 9, after items 2 and 3. Size 4 to 6 hours for the SmolLM2-135M experiment, with the Qwen3.5 loop edit inside it only if loops show.

### Self-correction

- **Take** the checked outer loop after publication: the plan does not hold it, and adding a piece before publication is your call. Fit: `reason` is the check, and every row carries its source. Place: `plan.md` § Deferred. Size 3 to 5 hours for one round with its accept test, after step 4. A head-only round can run after step 3 if you want it earlier.
- **Leave** correction with no outside check, and unlabelled updating while serving. Neither has a checkable signal, which the objective tenet requires, and the cited runs show each degrading. No place or size.
- **Leave** a hosted model writing weights unless you rule it in: the provenance ruling does not cover it, and the article's own authors report that it could not add an ability the model lacked. No place or size.

## 8. Contradictions and unknowns

### Contradictions

- Meng et al. 2022 edit where causal tracing points; Hase et al. 2023 find tracing barely predicts edit success.
- The ranking depends on the setting: ROME beats the careful fine-tuning baseline on single edits to GPT-2 XL (89.2 against 83.1), while that baseline matches or beats specialized editors in mass editing (Gangadhar and Stratos 2024).
- ROME's single-edit locality (75.4 against 78.1 unedited) looks close to harmless; stricter measures (Hoelscher-Obermaier et al. 2023) and general-ability tests (Gu et al. 2024) find damage.
- Biderman et al. 2024 find LoRA learns substantially less at low rank; Thinking Machines 2025 finds it matches full fine-tuning on small and medium supervised sets when applied to every matrix.
- Sparse autoencoders' value is disputed (§ 3).
- The article presents the edit as fixing the weights behind loops; the sampling settings also shape those loops, and turning thinking off raises the base score (Common Questions). Kundu 2026 reaches a larger gain through output-side edits, part of it a temperature change, so a score gain alone does not show which cause an edit removed.
- The article's editor could not tell the sycophant from the weights alone; Kundu 2026's editor did, while the heads it named from the weights failed its check.

### Unknowns

- **Editing at learn's smallest sizes:** the editing tables read here start at 1.5B. No reading on SmolLM2-135M or Qwen3.5-0.8B was found, apart from the article.
- **Gated DeltaNet:** no source found edits or patches its recurrent layers.
- **Whether an edit survives `q8_0`** when written into the weights, and whether Ollama loads an adapter on `qwen35`.
- **Learn's patching and backward-pass speeds,** which no run has read.
- **How often the pair's models err,** and in which classes: step 3's sealed sets give the first reading.
- **The article's further benchmarks and logs,** not read.
- **What the head trace can show:** which tokens' features carry a score. A later token's feature mixes in earlier tokens, and the trace names no backbone weight.
