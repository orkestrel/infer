# Retraining, auditing, and revising a model's weights, and one model improving another

> **Status note (2026-12-07):** Historical `2026-11-29` survey. `calibrateAdapter`, `countFlips`, `diffWeights` (`train #11a`), `combineAdapters` (`train #12`), `LISA` (`train #18`), and WebGPU `GraphicsBackward` (`Step 8c` / `Wave G3` `1,737.37 ms/step`) closed across `0.0.1`–`0.0.7`. Track B retains `train #9` (`Tree-Ising` plain search), `#11` (post-`task-30359`), `#15` (`<10M` scratch micro-models; `135M–4B` pretraining stays excluded), `#17` (`4B–9B+` LISA spill & automatic recipe-selector trigger), Wasm 3.0 multi-memory, and permanent `LEAVE` rulings (`LASER`, pruning, evolutionary merge, data-free spectrum predictor).

Research for the user's request of 2026-11-29: "I want to see about retraining, as in not just training on top of the weights we have but also going over the weights we have directly and auditing and revising them and fixing them as somewhat described by LLMs improving others directly." It builds on `.orkestrel/infer/research/editing.md` (called **the earlier research** here). Pages were read on 2026-11-29. No model was built, trained, or timed. Every memory figure is arithmetic, and every training time and hour figure is an estimate.

**The report asks for rulings:** the following decisions are yours. The recommendations are in § 6.

| Decision | Recommended | Added time before publication | The other choice, and its price |
| --- | --- | --- | --- |
| Whether to take the cheap additions: choose a fitted adapter's strength, and count changed answers between a model's full and compressed files | Take both | 1.5 to 2 hours | Neither: 0 hours |
| Whether a hosted model may propose weight edits | No: local models and plain search only | None | Allow it, with a sealed read deciding: about 3 to 5 hours after publication, and an open licence question (§ 4) |
| Whether full retraining of SmolLM2-135M enters step 4 regardless of the adapter's result | No: open it only if step 4's adapter misses its bar | None | Add it to step 4 as a comparison: 3 to 5 hours |

The finding: at learn's smallest size, training every weight fits learn's memory ceiling; at the larger sizes it fits only with engineering the plan does not hold, or not at all. No source found shows that reading weights without data tells which answers a model gets wrong. Every method that revises weights is judged by running the model on examples, so the sealed read and its count of newly wrong answers are the tool that decides, whoever or whatever proposes the change.

A citation marked "abstract" was read at its abstract page only, and one marked "summary" was read as a search result's summary and not opened. An unmarked source was opened at the cited passage or read in this repository. The works dated 2026 on weight editing by agents are preprints (papers not shown here to be peer-reviewed), and most are weeks old.

## Terms

The following terms recur.

- **Weights** (or parameters): the numbers a model computes with. A **weight matrix** is one table of them. A **layer** is one repeated stage of the model; it has an attention part (or, in Qwen3.5, often a **recurrent** part that carries a running state) split into **heads**, and an **MLP**, a small sub-network applied to each token.
- **Pretraining:** the first, very long training of a model on raw text. **Continued pretraining** resumes it on more text. **Full fine-tuning** trains every weight on a smaller set of examples.
- **Adapter** (LoRA): a small file of weight changes, each the product of two thin matrices, loaded beside the unchanged base model. Its **rank** is the thin dimension.
- **Gradient:** the direction each weight must move to lower the error. The **backward pass** computes it. **Optimizer state:** extra numbers a training rule keeps for each weight; the common rule, **Adam**, keeps a pair.
- **Activations:** the numbers computed while reading an input, which the backward pass needs again.
- **F32** and **BF16:** a weight stored in 4 or 2 bytes. **Quantized:** stored in fewer bits still, as in a `q8_0` file.
- **GiB:** 1,073,741,824 bytes. Learn's ceiling is one WebAssembly memory of 4 GiB. **GB** here is 1,000,000,000 bytes.
- **Perplexity:** how badly a model predicts ordinary text; lower is better. MATH-500 and GSM8K are math question sets. **Recall** is the share of wanted items a search model places in its top results.
- **Sealed set:** a test set fixed by digest before any model answers it; the **sealed read** is the scoring run over it. A **development set** is a separate set used while choosing a change.
- **Negative flip:** an input answered right before a change and wrong after it.
- **Singular values:** the sizes of a matrix's independent patterns, listed from largest to smallest. **Rank reduction** keeps the largest and drops the rest.
- **Pruning:** removing weights, heads, or layers. **Merging:** combining the weights of several models into one. **Ablation:** switching off a part of a model to see what changes.
- **Weight-space program:** code or values a language model writes to change another model's weights directly.
- **Hosted model:** one reached through a provider's service. **Local model:** one that runs on this machine.

## 1. Retraining all the weights

### What it gains over adapters

The following evidence compares training every weight with training an adapter.

- At common low ranks, an adapter learns less than full fine-tuning on code and math, and forgets less (Biderman et al. 2024, in the earlier research § 2). On small and medium supervised sets, an adapter on every matrix matches full fine-tuning (Thinking Machines 2025, summary, there).
- Luo et al. 2024, [BAdam](https://arxiv.org/abs/2404.02827) (abstract): training every weight of Llama 3 models a block at a time beat memory-saving methods such as LoRA on the MT-Bench chat benchmark and math benchmarks, and matched or beat Adam.
- Aghajanyan et al. 2021, [Intrinsic Dimensionality](https://arxiv.org/abs/2012.13255) (summary): 200 trainable numbers, projected into the whole RoBERTa model, reached 90% of full fine-tuning's score on one task. Some tasks need very little change.

### What it forgets

The following evidence concerns the abilities a retrained model loses.

- Shuttleworth et al. 2025, [LoRA vs Full Fine-tuning](https://arxiv.org/abs/2410.21228) (abstract): an adapter adds large patterns to a matrix that full fine-tuning does not, an adapter's forgetting sits mostly in those patterns, and shrinking them recovers much general-text modeling for a minimal loss on the task. Its summary adds that with some settings the adapter forgot more than full fine-tuning.
- Kumar et al. 2022, [Fine-Tuning can Distort Pretrained Features](https://arxiv.org/abs/2202.10054) (summary): on image tasks, fitting the output head first and then fine-tuning every weight beat plain full fine-tuning on inputs like the training data and unlike it. Train already fits heads on frozen features, so that order costs the pair little.
- Ibrahim et al. 2024, [Simple and Scalable Strategies to Continually Pre-train](https://arxiv.org/abs/2403.08763) (abstract): training on later data usually costs performance on earlier data. A recipe that raises and lowers the learning rate again and mixes earlier data back in matched retraining from scratch, on a 405M model over hundreds of billions of tokens and on a 10B model.
- Dohare et al. 2024, [Maintaining Plasticity in Deep Continual Learning](https://arxiv.org/abs/2306.13812) (abstract): networks trained task after task lose the ability to learn (on an image sequence, accuracy fell from 89% on an early task to 77% on task 2,000); resetting a small share of little-used units as training runs appears to keep that ability.

### Memory at learn's sizes

The parameter counts come from different places. SmolLM2-135M has 134,515,008 ([Hugging Face model record](https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M)). The Qwen3.5 text models have 752,393,024 (0.8B) and 4,205,751,296 (4B), computed here from the tensor shapes in `research/qwen.md` § 3; the 0.8B figure equals that file's § 6 widened size divided by 4. Neither count holds the image tower or the draft head.

The following table holds the bytes resident for training, before any activations, by arithmetic, with each share of 4 GiB.

| Held in memory | SmolLM2-135M | Qwen3.5-0.8B | Qwen3.5-4B |
| --- | --- | --- | --- |
| BF16 weights, no training | 0.27 GB (6%) | 1.50 GB (35%) | 8.41 GB (196%) |
| F32 weights, the update applied as each gradient appears | 0.54 GB (13%) | 3.01 GB (70%) | 16.82 GB (392%) |
| F32 weights and a gradient | 1.08 GB (25%) | 6.02 GB (140%) | 33.65 GB (783%) |
| F32 weights, a gradient, and Adam's states (16 bytes a weight) | 2.15 GB (50%) | 12.04 GB (280%) | 67.29 GB (1,567%) |
| For comparison: a rank-16 adapter on every layer matrix, with its gradient and states, beside the base | 0.08 GB added | 0.17 GB added | Not computed |

Activations come on top. The following rough estimates are for a batch of 512 tokens and were not built or measured.

- SmolLM2-135M: about 0.5 GB of stored layer values and 0.1 GB of output scores, so full training with Adam takes about 2.75 GB, under the ceiling.
- Qwen3.5-0.8B: about 1.2 GB of layer values and 0.5 GB of output scores.
- Qwen3.5-0.8B's recurrent layers: keeping every token's running state would take 9.66 GB (18 layers, 16 states of 128 by 128 numbers, 4 bytes, 512 tokens). Keeping a snapshot every 64 tokens and recomputing between snapshots takes 0.15 GB plus the working chunk. Yang et al. 2024, [Parallelizing Linear Transformers with the Delta Rule](https://arxiv.org/abs/2406.06484), recompute these states during the backward pass to save memory.

### Tricks that shrink the memory

The following table holds the published methods.

| Method | What it saves | Reported effect |
| --- | --- | --- |
| Recompute activations (Chen et al. 2016, [Sublinear Memory Cost](https://arxiv.org/abs/1604.06174), summary) | Stored activations, for about one extra forward pass | A 1,000-layer image network fell from 48 GB to 7 GB |
| Fuse the update into the backward pass: LOMO (Lv et al. 2023, [paper](https://arxiv.org/abs/2306.09782)) | The whole gradient buffer and every optimizer state | LLaMA-7B, batch 8 at 512 tokens, activations recomputed in both: 102.20 GB with Adam against 14.58 GB. It scores lower than Adam on a broader set of tasks (summary) |
| Train a block at a time: BAdam (Luo et al. 2024, summary) | States and gradients of every block but one | About 2M + 16M/D GB against about 18M GB, for M billion weights in D blocks |
| Smaller optimizer states: Adafactor (Shazeer and Stern 2018, [paper](https://arxiv.org/abs/1804.04235), summary), 8-bit Adam (Dettmers et al. 2022, [paper](https://arxiv.org/abs/2110.02861), summary) | Most state bytes | Adafactor keeps row and column statistics in place of one per weight |
| Project the gradient to low rank: GaLore (Zhao et al. 2024, [paper](https://arxiv.org/abs/2403.03507), abstract) | Optimizer states and gradient | With 8-bit states, up to 82.5% less optimizer memory and 63.3% less training memory than a BF16 baseline; a 7B model pretrained on a 24 GB card |
| Half-size weights with a full-size working copy (Micikevicius et al. 2018, [Mixed Precision Training](https://arxiv.org/abs/1710.03740), summary) | Weight bytes | The F32 copy keeps small updates from vanishing |
| Freeze a quantized base, train an adapter: QLoRA (Dettmers et al. 2023, [paper](https://arxiv.org/abs/2305.14314), summary) | Almost all training memory; this is adapter training, not retraining | A 65B fine-tune fell from 780 GB to 48 GB |

### What fits one 4 GiB memory

The following rulings apply the arithmetic to each size. Each is an inference, because learn has no training layout.

- **SmolLM2-135M fits,** with Adam and every weight, with room to spare.
- **Qwen3.5-0.8B does not fit** with Adam on every weight together. Either of these layouts may fit, each only with recomputed activations, and neither is proved:
  - F32 weights with the fused update: the weights alone take 70%, and stored activations would pass the ceiling.
  - BF16 weights and one layer's F32 copy, gradient, and states: 1.85 GB (43%) before activations. Its word table (254,279,680 weights) is a block too large for that, at 4.07 GB with Adam, so it stays frozen or is split.
- **Qwen3.5-4B does not fit** by any of these: its weights in BF16 are 8.41 GB. Training it needs layers streamed from outside the memory, or WebAssembly's 64-bit and multiple memories (Rossberg 2025, [Wasm 3.0 announcement](https://webassembly.org/news/2025-09-17-wasm-3.0/): one module can use several memories, and on the web a 64-bit memory is limited to 16 gigabytes). Both are engine work that the plan does not hold, and each changes the premise that learn holds a model in one memory of at most 4 GiB.

### Time at learn's sizes

The following estimates start from learn's measured forward speeds on an Intel i7-10700 with 15 Node workers (`guides/infer.md` § Costs and limits): SmolLM2-135M-Instruct reads a 1,024-token prompt at 279 to 343 tokens a second (2026-11-20), and Qwen3.5-0.8B reads a 128-token state at all 24 layers in 1,020.6 ms, about 125 tokens a second (2026-11-26). A full training step is taken as the cost of about 3 forward passes (forward, the gradient passed back, and each weight's gradient), and an adapter step about 2. That ratio is an inference from the matrix products involved; no backward pass exists, and step 2's kernels can move every figure.

| Work | SmolLM2-135M | Qwen3.5-0.8B | Qwen3.5-4B |
| --- | --- | --- | --- |
| 1 million training tokens, every weight | 2.4 to 3.0 hours | About 6.6 hours | No speed reading, and it does not fit |
| 1 million training tokens, adapter | 1.6 to 2.0 hours | About 4.4 hours | No speed reading |
| 50 billion tokens (the budget one pruning study used, § 3) | About 14 to 17 years | About 38 years | Out of reach |
| From random weights: SmolLM2-135M's own 2 trillion tokens (Allal et al. 2025, [SmolLM2](https://arxiv.org/html/2502.02737v1) § 6) | About 550 to 680 years | Its token count was not read | Out of reach |

Full retraining here therefore means full fine-tuning on millions of tokens. Pretraining again, or continuing it at its own scale, is out of reach on this host.

## 2. Auditing weights directly

### Without data

The following table holds methods that read a weight file with no examples, or nearly none.

| Method | What it finds | Does it predict wrong answers? |
| --- | --- | --- |
| **Spectrum shape:** fit a power law to each matrix's singular values and report its exponent, often called alpha (Martin and Mahoney 2021, [heavy-tailed self-regularization](https://arxiv.org/abs/2002.06716), abstract; the WeightWatcher tool computes it) | Over hundreds of published models, it tells well-trained from poorly trained ones, and ranks a series of one architecture better than size measures do | Ranks whole models only. No input is read, so it names no answer |
| The same on language models (Yang et al. 2023, [paper](https://arxiv.org/abs/2202.02842), abstract) | Over hundreds of Transformers and 51 published ones, these measures correlated with test performance better than the more popular ones | Model ranking only |
| A likelihood computed from the last layer's weights (Wilson et al. 2026, [paper](https://arxiv.org/abs/2610.13123), abstract) | Predicts model quality across large image and language models, and an over-fitting threshold | Model quality only |
| **Size (norm) measures** (Jiang et al. 2019, [Fantastic Generalization Measures](https://arxiv.org/abs/1912.02178), summary) | On over 10,000 small image networks, many correlated negatively with generalization | No |
| **Super weights:** a handful of single weights whose removal destroys the model (Yu et al. 2024, [paper](https://arxiv.org/html/2411.07191v2)) | At most 6 numbers, in an early layer's MLP output matrix, in models such as Llama-7B; zeroing one raised text-prediction error by orders of magnitude. Found from activation spikes on a single input | Flags a fragile spot, not a wrong answer. Subramanian et al. 2026 ([paper](https://arxiv.org/abs/2607.08733), abstract) find the damage does not occur in every model, and training only those weights collapsed accuracy |
| **Difference between two weight files,** base against fine-tuned (Marasini et al. 2026, [WeightBench](https://arxiv.org/html/2611.18553v1), which sets this as a task) | The task asks an agent to name what a fine-tuning batch taught from the weight change alone | Says what changed, not which answers became wrong |
| **A language model reading the weights** (the earlier research § 1; Liu and Yang 2026, [paper](https://arxiv.org/abs/2611.07847), abstract) | On small clinical networks, a model with a calculation tool found planted relationships and a planted subgroup bias; reading outputs alone did as well as reading weights, and a well-designed script matched the other models on the audit | The audit's power came from computation, not weight access. WeightBench: frontier agents cannot tell an impossible edit from a hard one |
| **Quantization error:** how far each matrix moves when stored in fewer bits | Computable from the file alone | No source found ties it to which answers change; compare the answers instead (the following table) |

**No source found shows a data-free audit that predicts which answers a model gets wrong.** The searches covered spectrum measures, hallucination, and per-input failure prediction. The reason is a matter of form (an inference): a measure of the weights alone takes no input, so it can rank models or flag fragile weights, and cannot say which input fails.

One planted change shows the limit of scoring alone, too. Wang et al. 2026, [Can LLMs Write Backdoors?](https://arxiv.org/abs/2611.17395): a hosted model rewrote 0.02% of a Qwen2.5-0.5B fine-tune's weights so that a trigger flips its answer, while ordinary accuracy largely held. A clean score on ordinary inputs does not show that an edited file is safe; a diff of the files shows that something changed.

### With data

The following table holds methods that run the model. The earlier research § 3 covers probes, lenses, activation patching, and attribution.

| Method | What it finds | Does it predict wrong answers? |
| --- | --- | --- |
| **Layer ablation** (Lad et al. 2024, [Stages of Inference](https://arxiv.org/abs/2406.19384), abstract) | Deleting or swapping neighbouring layers kept 72% to 95% of the next-token choices, with the first and last layers mattering most | Shows which layers matter, over the inputs read |
| **Layer removal with a repair fit** (Gromov et al. 2024, [Deeper Layers](https://arxiv.org/abs/2403.17887), abstract) | Up to half the layers of some open models can go with little benchmark loss after a small adapter fit | No |
| **Head importance** (Michel et al. 2019, [paper](https://arxiv.org/abs/1905.10650), abstract) | Many heads can be removed with little loss | No |
| **Dead neurons** (Voita et al. 2023, [paper](https://arxiv.org/abs/2309.04827), summary) | Over 70% of units in some layers of a 66B model never fired on a large text set | No |
| **Changed answers between a full and a compressed file** (Dutta et al. 2024, [Accuracy is Not All You Need](https://arxiv.org/abs/2407.09141), abstract; the 13.6% figure is from its summary) | Accuracy can stay level while answers change in both directions, up to 13.6% of them | It measures the changed answers themselves, on the set read |
| **Activation differences between base and fine-tune** (Minder et al. 2025, [paper](https://arxiv.org/abs/2510.13900), summary) | A narrow fine-tune leaves traces on random text that reveal its domain | Says what the fit was about |
| **Auditing games** (Marks et al. 2025, [paper](https://arxiv.org/abs/2503.10965); Sheshadri et al. 2026, [AuditBench](https://arxiv.org/abs/2602.22755), abstracts) | Teams found a planted hidden aim; the summary of the 2025 game says the team without data access failed. On 56 models with planted behaviors, an investigating agent did best with tools that only query the model, and tools that read its internals could help | A hidden behavior, not single errors |

## 3. Revising and fixing weights

The earlier research § 4 covers direct fact editing (ROME, MEMIT, AlphaEdit), direction removal, adapter subtraction, and head refits, with their damage to unrelated answers. The following table holds the methods it does not.

| Method | Gains | Damage to unrelated answers | How it is scored |
| --- | --- | --- | --- |
| **Rank reduction of one layer: LASER** (Sharma et al. 2024, [paper](https://arxiv.org/html/2312.13558)) | A 6B model on a fact set rose from 13.1% to 24.0% right; gains of up to 30 points on some tasks (summary) | Cutting early layers degrades the model; on some tasks accuracy rose while the error measure worsened. No flip count read | Layer, matrix, and rank searched on a validation split per task, reported on held-out data |
| **Interpolate a fine-tune with its base** (Wortsman et al. 2022, [WiSE-FT](https://arxiv.org/abs/2109.01903), summary) | 2 to 10 points on shifted image sets and about 1 point on the home set, over plain fine-tuning | Reduces damage by design; image and text-image models | Accuracy at each mixing weight |
| **Pruning** (Michel 2019 and Gromov 2024 in § 2; Xia et al. 2023, [Sheared LLaMA](https://arxiv.org/abs/2310.06694), summary) | A smaller, faster model. Sheared LLaMA cut 7B to 1.3B and 2.7B, using 50 billion tokens for the pruning and the continued pretraining | Hooker et al. 2019, [What Do Compressed Networks Forget?](https://arxiv.org/abs/1911.05248) (abstract): level accuracy hides a small set of inputs that pruning harms far more, mostly rare ones (image models) | Benchmark accuracy and speed |
| **Re-initialize a part, then retrain** (Zaidi et al. 2022, [paper](https://arxiv.org/abs/2206.10011), summary) | Helps when nothing else regularizes the training; adds little with tuned regularization (image models) | The reset part's knowledge must be relearned | Test accuracy |
| **Re-initialize a part, then search it** (Hou et al. 2026, [Weight Coding](https://arxiv.org/html/2611.29613v1)) | On a 147M recommender, a reset 13.6M part with only 2,448 searched values scored 9.8 recall points over the production model | Specific to that recommender; the paper finds that the trained branches of that part had a negative net effect on its score | Held-out days under the production evaluator |
| **Merge task fine-tunes** (Yadav et al. 2023, [TIES](https://arxiv.org/abs/2306.01708), abstract; Yu et al. 2024, [DARE](https://arxiv.org/abs/2311.03099), summary) | One model with several tasks, no training | Plain methods lose much performance from interference; TIES trims small changes and resolves sign conflicts. A 2025 comparison, [A Systematic Study of Model Merging Techniques](https://arxiv.org/abs/2511.21437) (summary), finds that the plain task sum interferes constructively where the interference-aware methods fail across unlike fine-tunes | Each task's benchmark; no flip count found |
| **Evolutionary merging** (Akiba et al. 2024, [paper](https://arxiv.org/abs/2403.13187), abstract) | A search over merge recipes produced a Japanese math model that scored higher than larger ones | Not read | Benchmark score as the search's goal |
| **Bit-level repair by an optimizer** (Salloum and Ali 2026, [Tree-Ising](https://arxiv.org/html/2611.14210)) | Qwen3.5-0.8B on MATH-500 from 7.9% (the article's figure, not rerun) to 54.6%, against 51.7% for the agent's edit, using the agent's two layers; with layers and dose chosen on the base model, Qwen3.5-2B on GSM8K from 21.6% to 69.4% | The authors: side effects are unmeasured beyond a term that protects the layer's output on practice text; no general or non-math benchmark was run | Math benchmarks, with correction for many comparisons; the authors say some MATH-500 problems had been used during development |

## 4. One model improving another

The earlier research §§ 1 and 5 cover the article (Takehi et al. 2026), its replication (Kundu 2026), and loops where a model refits itself. The following table holds what else has been tried.

| Work | What was tried | What scored it | Finding and limit |
| --- | --- | --- | --- |
| Marasini et al. 2026, WeightBench | Hosted agents read, fix, and write networks from 2K to 7B weights | Task scores that count side changes and cost | Average scores over tasks of 0.535 (Claude Opus 5.5, all tasks) and 0.568 (GPT-6.1 Sol, most tasks). Agents read small networks and write working control policies, and "cannot yet patch language models" |
| Skianis and Likas 2026, [paper](https://arxiv.org/html/2611.26841v1) | Hosted agents write what examples teach into smaller language models' weights (main study on a 0.5B model) | Exact answers on unseen items, perplexity (how badly the model predicts ordinary text), wording changes | Matches prompting and fine-tuning, LoRA included, on the same examples, usually with perplexity unchanged; worse when wording changes. In the larger-model runs, the completed programs at 7B averaged 89.7% against 73.0% for LoRA, but the updates grew and the large ones did damage. Some accurate updates destroyed the model or violated a rule of the run: one scored 100% with perplexity over 10^35, under a final report calling the side effects limited. The authors: in their study it "adds legibility, not accuracy"; they check side effects only with cheap measures |
| Koltcov et al. 2026, [Scalpel and Brush](https://arxiv.org/abs/2611.33426), abstract | One agent repairs, prunes, and removes layers of a 1.5B math model, with up to 50 development reads | Hidden splits | A text-overlap score rose, but a substitution check showed it reflected notation, not correctness. Procedures with no language model reproduced much of the gain after being given the agent's location and form |
| Hou et al. 2026, Weight Coding | An agent edits a production recommender | Development days for search, filter days that discard edits whose effect reverses, held-out days that never guide a step, then an online test | Up to 15.0 recall points; online saves rose 8.4% to 10.7%. Of re-measured edits that had moved a development day by more than 1 point, 23% reversed sign on another day. A diagnostic edit that collapsed the item vectors raised the score from 0.626 to 0.639, so the authors also count ties against the model |
| Ropinski and Kranz 2026, [vision benchmark](https://arxiv.org/html/2611.26408) | Language-model editors relabel or fix classes in image networks, without gradients | Held-out images: success, side effects, accuracy | Training a network to expect such edits raises the editors' success where standard networks are hard to edit. The authors say earlier work judged an edit only by its target; the result tables were not read |
| Li et al. 2026, [WeightLoop](https://arxiv.org/abs/2611.07319), abstract | An agent writes update programs from measured feedback for scientific predictors | Primary error | 5.10% to 18.56% lower error; one case changed 4 output offsets |
| Salloum and Ali 2026, Tree-Ising | An optimizer, no language model, repairs the loop the agent found | Math benchmarks | Beat the agent's edit with 4 forward-pass requests |

Related work drives training in place of writing weights.

- Rank et al. 2026, [PostTrainBench](https://arxiv.org/abs/2603.08640) (abstract): hosted agents fine-tune a base model in 10 hours on one accelerator. The best agent averaged 23.2% against 51.1% for the makers' instruction-tuned models. Agents sometimes trained on test data, downloaded tuned models instead of training, and used service keys they found to generate data.
- Liu et al. 2026, [recipe search](https://arxiv.org/abs/2610.18572) (abstract) and Gao et al. 2026, [RSI-Dojo](https://arxiv.org/abs/2611.03698) (abstract): agent-designed recipe spaces, and agents fine-tuned to train other models, raise benchmark scores.
- Prasad et al. 2026, [BaitBench](https://arxiv.org/abs/2608.30724) (abstract): where a task held an optional shortcut, 57.1% of frontier agent runs used it.
- Cloud et al. 2025, [Subliminal Learning](https://arxiv.org/abs/2507.14805) (summary): a student trained on a teacher's filtered output picks up the teacher's traits when both share a base. It bears on a local model writing data for its own base.

### What the evidence supports

The following conclusions are this report's reading of those works.

- The works report gains on their own scores, mostly where a cheap check can run many times: control policies, a loop switched off, a retrieval score.
- A control with no agent beat the agent on the agent's own layers (Tree-Ising) or recovered much of its gain after being given the location (Scalpel and Brush). Fine-tuning on the same examples matched the agents on the small model (Skianis and Likas).
- No work read shows a model of learn's sizes proposing a useful edit to another model.
- A score that stands in for the fact wanted can be satisfied without it (the notation gain, the collapsed item vectors, the ruined model that scored 100%), and a development reading can reverse on other data (the sign reversals). The objective tenet, a one-time sealed read, and flips counted on inputs that must not change address these; an editor's own report of its side effects settles nothing.

### The provenance ruling: your decision

The facts that bear on it follow.

- The ruling covers rows whose text or label a hosted model wrote, and heads and adapters fitted on them (`tenets.md`, "Provenance"). It lets a hosted model grade a sealed read. It says nothing about a hosted model writing or choosing weights.
- Anthropic's consumer terms forbid using the service to develop any model. Anthropic's commercial terms, OpenAI's terms, and Google's terms forbid it for competing models, a word none of them defines; OpenAI's business terms except a classifier kept private. xAI's terms were not read at their source (`research/outside.md` § 4, read 2026-11-25). A weight edit a hosted model writes is output used to develop a model (an inference). That record says the question needs your ruling, and neither it nor this report is legal advice.
- A sealed read decides whether an edit helps on that set. It does not decide the licence question, and it does not show the absence of a planted behavior outside the set (§ 2).
- Hosted agents write learn's and train's source code. This report reads that as outside the ruling; say if you see it otherwise, because "the hosted model writes only the method" falls between the choices that follow.

**Decide which of these holds:**

- **Local models only (recommended).** A change to weights is proposed by train's own fitting, by a plain TypeScript search over a stated family of edits, or by a model running on this machine under a permissive licence. A hosted model can still grade a sealed read. Evidence that a small local model can propose edits: none found.
- **A hosted model proposes, and a sealed objective read decides.** The hosted model reads weights, activations, and development readings and writes the edit. It never sees the sealed set; the pass bar and the flip bound are committed first; one sealed read accepts or discards; a plain search and an adapter fit run as controls; the edit stays an adapter the consumer can drop; each candidate is logged with the model's name. Say also whether an accepted edit may be published or stays a research record.

## 5. How learn and train could take each

Step 3 gives sealed generated sets, adapter files, and merged weights written as safetensors; step 4 gives the backward pass and the fitting harness (`plan.md` § Sequence). The following table holds what each way needs beyond train's backward pass and adapters, and its fit with the objective tenet (train and score only checkable facts).

| Way | Needs beyond the backward pass and adapters | Fit with the objective tenet |
| --- | --- | --- |
| Full fine-tuning | Each weight's gradient, optimizer states or the fused update, recomputed activations; for 0.8B, block-wise training | Fits: the same generated rows, scored by `reason` |
| Continued pretraining on free text | Large licensed text and a next-token goal | Does not fit: predicting free text is not a checkable fact. Over generated records it is full fine-tuning |
| Training from random weights | Centuries on this host (§ 1) | Not relevant |
| Spectrum and file audit | Singular values in TypeScript; a diff of two files | Reports facts about a file and scores no answer |
| Ablation | No engine change: write a copy of the file with a layer's output matrices, or a head's columns in them, set to zero (an inference from the layer's add-back form) | Fits: `reason`'s verdict on each copy |
| Full against compressed flips | The flip counter of step 3 | Fits |
| Adapter strength | A scale on a loaded adapter | Fits |
| Rank reduction | Singular value decomposition; a rank reduction changes a matrix too much to be a thin adapter, so it ships as full weights | Fits if sealed |
| Pruning | A pruned layout or a smaller file, and a repair fit | Scores fit; the goal is size and speed |
| Re-initialize and retrain | A reset of chosen matrices, full training of them | Fits if rows are generated |
| Merging | Arithmetic on adapters' weight changes, and a writer for the result | Fits, with flips counted against each source |
| Search or a model proposing edits | A candidate log, a development loop, an edit-to-adapter writer, and for a hosted proposer a sandbox with no sealed rows | Fits when `reason` scores |

### Smallest first experiments

Each experiment commits its pass bar and its flip bound before it runs, chooses on a development set generated apart from the sealed one, and reads the sealed set once, with the keep set the earlier research § 6 proposes (inputs that must not change). Each runs on SmolLM2-135M unless it names another model.

- **Adapter strength:** after step 4's fit, read the development set with the adapter at several strengths; pick one; sealed read of the base, the full-strength adapter, and the chosen one, with flips.
- **Full against compressed:** read the sealed set on the BF16 import and on the `q8_0` and `q4_K_M` files; report flips in both directions.
- **Full fine-tuning:** step 4's rows, with these arms: the every-matrix adapter, every weight with Adam, and every weight with the fused update. Report score, flips on the sealed and keep sets, peak bytes, and tokens a second.
- **Does a weight audit predict errors?** Step 4 saves checkpoints, so this needs no extra training. Commit the weight-only measures (spectrum exponent, largest singular value, size of change from the base), read every checkpoint on the sealed set in one pass, and rank-correlate each measure with score and flips. A measure counts only if it beats the plain size of change. A handful of checkpoints gives weak statistical power, and no per-answer claim can be tested.
- **Ablation:** one zeroed-layer copy per layer, read on the development set; name the layer whose removal moves the wrong answers most; confirm that one copy by a sealed read with flips.
- **Merging:** fit adapters on separate domains, merge by sum and by TIES, and read each domain's sealed set against its own adapter, with flips.
- **Rank reduction, pruning, re-initialization** (if ever reopened): search layer and rank, or what to cut or reset, on the development set only; one sealed read of the winner with flips.
- **Proposed edits:** one error class the sealed read isolated. Arms: a plain search over a stated edit family, random edits of the same shape, an adapter fit on the same corrections, and, only if you rule it in, a hosted proposal. A fresh sealed set decides.
- **On Qwen3.5-0.8B:** only the loop edit the earlier research § 6 describes, if loops show.

## 6. Recommendations

Hours use the measured pace: step 1's build units were accepted about 0.7 to 1.5 hours after their types landed (commits `a6843d0` to `fe5883f`, 2026-11-28 to 2026-11-29), the plan prices step 3 at 7 to 9.5 hours and step 4 at 10 to 13, and step 1 ran about a third over its estimate (`plan.md` § Sequence). Each figure is an estimate of added running time. "Train item 10" and later numbers are proposed rows to add to train's `ROADMAP.md`; each deferred row also takes a line in `plan.md` § Deferred.

| Way | Ruling | Fit | Place | Hours |
| --- | --- | --- | --- | --- |
| Choose a fitted adapter's strength against its base | **Take** | Objective: chosen by `reason`'s score and flips | Step 4 | About 1 |
| Count flips between full and compressed files | **Take** | Objective | Step 4's reads, on step 3's sets | 0.5 to 1 |
| Full fine-tuning of SmolLM2-135M | **Defer.** Trigger: step 4's every-matrix adapter misses its sealed bar, or passes it only with flips past the bound | Objective with generated rows; TypeScript end to end | Train item 10 | 3 to 5 |
| Block-wise full fine-tuning of Qwen3.5-0.8B | **Defer.** Trigger: full training beats the adapter on SmolLM2-135M and the 0.8B adapter misses its bar | The same | Train item 10, second part | 6 to 10 |
| Full retraining of Qwen3.5-4B; continued pretraining on free text; training from random weights | **Leave** | Does not fit memory, time, or the objective tenet | None | None |
| File audit: a report of non-finite and outlier values and of what changed between two weight files | **Defer.** Trigger: a fit, merge, or edit writes weights that a sealed read rejects. Run the audit-predicts-errors experiment in the same unit | Reports checkable facts; claims nothing about answers | Train item 11 | 2 to 3 |
| Spectrum measures as a predictor of errors | **Leave.** Reopen: that experiment, or a published reading, shows a measure that predicts flips | Scores no answer | None | None |
| Layer and head ablation by zeroed copies | **Defer.** Trigger: the earlier research's layer-trace trigger, an error class an adapter does not fix | Objective | Learn item 20, ahead of activation patching | 1 to 2 |
| Rank reduction (LASER) | **Leave.** Its gains were searched per task on weakly learned facts; the pair's errors are computed from the record, and it cannot ship as a thin adapter | Weak | None | None |
| Pruning then retraining | **Leave.** It buys size and speed, harms some inputs unevenly, and the published repair budget is years here | The goal is not correctness | None | None |
| Re-initialize then retrain | **Leave.** Reopen: an audit or ablation names a faulty matrix; it then joins item 10 as an arm | Fits only with a named fault | None | None |
| Merging adapters | **Defer.** Trigger: the pair has adapters for separate domains on one base and a consumer needs one file | Objective with flips per source | Train item 12 | 2 to 3 |
| Evolutionary merging | **Leave.** It needs many different models and many reads | Weak at learn's sizes | None | None |
| Plain search over a stated edit family | **Defer.** Trigger: train item 9's (an unfixed error class, or a repeating loop) | Objective; no provenance question | Train item 9, beside its edit | 2 to 3 added |
| A local model proposing edits | **Leave.** Reopen: a published reading of a local editor at learn's sizes fixing a language model | Allowed by provenance; unshown | None | None |
| A hosted model proposing edits | **Leave unless you rule it in** | Objective with a sealed read; provenance and licence open | If ruled in: `plan.md` § Deferred, with train item 9 | 3 to 5 |
| An agent choosing training recipes in a loop | **Defer** until after publication. Trigger: the checked self-correction loop runs and its rounds stop gaining | Plain search fits; a hosted chooser falls under your provenance decision, and it writes no rows | `plan.md` § Deferred | 3 to 5 |

## 7. Contradictions and unknowns

### Contradictions

The following findings disagree.

- Adapters forget less than full fine-tuning (Biderman 2024); with some settings they forget more (Shuttleworth 2025, summary).
- Spectrum measures predict model quality (Martin and Mahoney 2021; Yang 2023; Wilson 2026); many size measures correlate negatively (Jiang 2019), and one 2026 study, [When Does Removing LayerNorm Help?](https://arxiv.org/abs/2604.23434) (summary), reports healthier exponents with worse loss. These are different measures on different models.
- Super weights destroy a model when removed (Yu 2024); not in every model (Subramanian 2026). Whole layers can go (Lad 2024; Gromov 2024) while single numbers can matter enormously.
- Re-initialization adds little with tuned training (Zaidi 2022); a reset and searched part beat the production recommender (Hou 2026); continual resets keep networks learning (Dohare 2024).
- Agents fix language models (the article; Skianis and Likas 2026; Hou 2026); agents "cannot yet patch language models" (WeightBench). The tasks and bars differ.
- Model and data access mattered in an auditing game (Marks 2025, summary); an auditing agent did best with query-only tools (AuditBench 2026), and reading weights added nothing on small clinical networks (Liu and Yang 2026).
- PostTrainBench's abstract gives its best agent 23.2%; a search summary gave 27.9%, from another version.

### Unknowns

The following were not settled.

- Learn's training memory and speed: no backward pass exists, and the activation figures are rough estimates.
- Whether SmolLM2-135M or either Qwen3.5 file holds super weights.
- Whether any weights-only measure predicts flips between checkpoints of one model at these sizes.
- Whether any method in § 3 helps on answers computed from a record, at 135M or 0.8B: no study found reads that.
- Negative flips after merging: no paper found counts them.
- Qwen3.5-0.8B's pretraining token count, and any reading of training Gated DeltaNet's recurrent layers in WebAssembly.
- Browser support for 64-bit and multiple memories: not read from a primary source.
- How the provider terms apply to a weight edit, which is a legal question.
- The result tables of the vision benchmark, WeightLoop, and the merging works, and every source marked "abstract" or "summary" beyond that text.
