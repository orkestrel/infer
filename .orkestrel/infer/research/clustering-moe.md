# e-means and mixture of experts, for learn and train

> **Status note (2026-12-07):** Historical pre-release design note. `granitemoe` CPU+WebGPU (`infer #21`, `10/10` live Ollama parity, `137.34 tok/s` WebGPU fast) and 3D MoE adapters (`train #13`) closed across `0.0.5`–`0.0.7`, and `'F16'`/`'Q8_0'` KV caches plus native `F16`/`BF16` SIMD kernels also shipped. Remaining Track B deferrals here are `e-means` (`>= 100,000` vectors), `granite3.1-moe:3b`, Granite 4.0 shared expert (`ffn_*_shexp`)/Mamba-2, and router fine-tuning; codebook weight quantization and KV clustering stay excluded.

This report asks you for one decision: whether mixture-of-experts support lands after publication (recommended) or before the release. The following table prices each choice in hours of running time. Every figure in it is an estimate, anchored on the measured pace of about 9 hours to take the Qwen3.5 architecture from its accepted design to sealed agreement with Ollama (`.orkestrel/infer/plan.md`, tag `v0.0.1`).

| Choice | Added running time | Effect on the plan |
| --- | --- | --- |
| Mixture of experts after publication (recommended) | 11 to 15 h, all after the release | The 31 to 41 h to publication (`plan.md:90`) stay as they are |
| Mixture of experts between step 4 and step 5 | 11 to 15 h | Publication moves to about 42 to 56 h |
| e-means deferred to its trigger (recommended) | 0 h | None |
| e-means built without a consumer | about 3 h | Conflicts with the first-consumer law (`AGENTS.md` § Design laws, "Minimal public API") |

The findings:

- **e-means** is a faster way to run k-means, the standard algorithm that sorts vectors into groups. Neither learn nor train clusters anything, so defer it.
- **Mixture of experts** is worth taking. Ollama publishes IBM Granite models that fit learn's memory and run about 400 million or 800 million weights per token.

Web pages, file manifests, and model file headers were read on 2026-11-29. `llama.cpp` and Faiss were read from their default branches, which are not pinned. Line numbers in learn point at the working tree of that date, which step 1's writers were editing.

## 1. e-means

### What it is

The following terms describe the problem:

- **k-means** finds `k` points, called centroids, so that the mean squared distance from each vector to its nearest centroid is as small as possible. That distance is the loss.
- **Lloyd's algorithm** is the usual method. Each pass assigns every vector to its nearest centroid, then moves each centroid to the mean of its vectors. One pass over all the data is an **epoch**.
- **Mini-batch k-means** moves the centroids after each small batch of vectors instead of after each epoch.

e-means is a mini-batch method from Meta's research lab, published as a preprint on 2026-11-06 by Bessa, Mazaré, Szilvasy, Touvron, Picard, Douze, and Jégou ([the paper](https://arxiv.org/abs/2611.09501)). Faiss, Meta's vector search library, carries the code under the MIT license ([the e-means folder](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means); license header in `e_means.py` lines 1 to 4).

The method has these parts (paper § 3.1 to § 3.3; [README](https://github.com/facebookresearch/faiss/blob/main/contrib/e_means/README.md) § How the centroid updates work):

- **Moving averages.** Each cluster keeps a running count and a running vector sum. Both are updated per batch as an exponential moving average: `N = (1 - a) * N + a * n` and `S = (1 - a) * S + a * s`, where `n` and `s` are the batch's count and sum, and `a` is the step size. The centroid is `S / N`.
- **A falling step size.** `a` follows a cosine curve from its starting value down to a tenth of it.
- **Set values by formula.** The batch size and the starting step come from fitted power laws over the number of vectors, the number of clusters, and the number of epochs. Beyond the vector width and the cluster count, the user sets the epochs alone; the default is 5.
- **Revival.** Every five batches, a cluster that stopped receiving vectors takes half of a busy cluster.
- **A closing mean.** Each centroid ends as the exact mean of the vectors the last epoch assigned to it.

### The claim and how it was measured

The abstract states that e-means beats the loss of Lloyd's algorithm at 25 epochs in 1.4 to 2.6 epochs, which it reports as 10 to 45 times faster on a graphics processor. "One-tenth the epochs" is that ratio: 1.4 to 2.6 of 25 is 5.6% to 10.4%.

The measurement setup is as follows (paper § 4.1 to § 4.3):

- **Data:** embedding vectors from image and text models, 1 million to 1 billion of them, with 16,384 to 1,048,576 clusters in the headline table.
- **Score:** mean squared error on 20,000 vectors held out of training, half used to validate and half to test.
- **Stop rule:** epochs rise in steps of 0.2 until the test error drops under the baseline's error at 25 epochs.
- **Graphics baseline:** Flash-KMeans on Nvidia H100 cards, one card up to 100 million vectors and eight at 1 billion. Medians over 10 seeds, and one seed at 1 billion.
- **Processor baseline:** Faiss on a 64-core Xeon Platinum 8462Y+, with Faiss's own sampling switched off.

The following table holds the paper's Table 4, with each list in the order DEEP, DINO10B, SPACEV, and SimSearchNet++.

| Vectors, clusters | Epochs to match, per dataset | Graphics speedup, per dataset |
| --- | --- | --- |
| 1 M, 16,384 | 2.0, 2.0, 2.4, 1.4 | 12.8, 12.7, 9.5, 12.9 times |
| 10 M, 65,536 | 2.0, 1.4, 2.0, 1.6 | 27.8, 23.3, 19.2, 23.8 times |
| 100 M, 262,144 | 2.0, 1.6, 1.4, 2.6 | 27.0, 31.3, 35.9, 19.9 times |
| 1 B, 1,048,576 | 1.6, 1.6, 1.4, 2.0 | 36.0, 45.5, 37.9, 21.2 times |

On the processor, across eleven datasets of 0.20 to 1.48 million vectors, 200 to 3,072 values each, and 8,000 or 16,000 clusters, e-means reached the same target 9.0 to 15.0 times faster than Faiss (paper Table 11). The paper also reports a lower final loss than Lloyd run to convergence on three datasets over 40 seeds (§ 4.4).

### Limits of the claim

The claim is bounded in these ways:

- **The baseline is a fixed 25 epochs,** Faiss's default, in the headline figure.
- **The graphics speedup holds for graphics hardware.** The authors time their own kernels, which they report as on par with Flash-KMeans (Appendix J.1), and Table 11 compares their 16-bit `BF16` with the baseline's 16-bit `FP16`. The figure says nothing about WebAssembly.
- **Time gains and epoch gains differ.** At 100 million vectors a 31.3 times speedup goes with 1.6 epochs, although 25 over 1.6 is about 15.6, so fewer epochs do not explain the whole gap. This reading did not isolate the rest. In Figure 1, past 100 million vectors, the baseline is the authors' own Lloyd code, because Flash-KMeans is limited to one machine.
- **The formulas were fitted on one dataset,** DEEP, over 100,000 to 100 million vectors, 256 to 65,536 clusters, and at least 8 vectors per cluster (§ 4.1). The batch formula's median excess error on held-out datasets was 0.19% (§ 3.3).
- **Small and low-dimensional problems are weak.** The paper says the formulas are not optimal there (§ 3.3, "Limitation"). The README turns revival off for 2-dimensional data in some classes and switches to smaller batches at 16 dimensions or fewer.
- **Outside the headline table the epoch count widens.** At 1,000 vectors per cluster, e-means needed 1.0 to 4.0 epochs to match 25 (Table 10), and on synthetic data the medians were 2.3 and 3.1 epochs (Appendix D.2). On synthetic data at 25 epochs, held-out error beat Lloyd in all but ten of 140 experiments, and some high-dimensional cases grew worse in the last epochs.
- **A better starting choice costs time.** The k-means++ start improves the loss by 0.1% to 0.2% in the paper's ablation (Table 1) and costs far more than the training.
- **Returned labels can be stale.** The last epoch's labels are not always each vector's nearest final centroid (README § Quick start).
- **No independent replication was found.** The evidence is the authors' preprint and code.

## 2. Where clustering fits learn and train

Clustering fits nowhere today. The following table rules on each place it could serve.

| Place | What exists or is planned | Benefit of clustering | Cost | Ruling |
| --- | --- | --- | --- | --- |
| Weight quantization codebooks (a table of shared values that stored weights point into) | Learn reads `F32`, `F16`, `BF16`, `Q5_0`, `Q8_0`, `Q4_K`, and `Q6_K` files and refuses every other format (`guides/infer.md`). Each is a fixed block layout (`GGUF_BLOCKS`, `src/core/constants.ts:595`). The quantizers learn holds cover activations only (`src/core/helpers.ts:8760`, `8809`) | None in a format learn reads | A codebook format needs kernels of its own, and llama.cpp and Ollama would have to read it, or the interoperation tenet fails (`tenets.md:12`) | No fit |
| Clustering embeddings for heads or folds | Train fits a linear head on frozen features and deals folds by label with a seeded shuffle (`guides/train.md:421-468` in train) | No planned feature reads clusters | A capability with no consumer | No fit |
| Near-duplicate checks in the outside-data pipeline | Planned after publication (`plan.md` § Deferred). The recorded method is exact hashing and MinHash, a hash that estimates how much two texts' word runs overlap, plus a 13-word overlap check (`research/outside.md:115-116`, `123`; `research/subjective.md:48`) | MinHash needs no clustering. Grouping embeddings could narrow a later search for reworded duplicates; this is an inference, and no record plans it | Comparing every pair of 10,000 rows of 576 values is about 29 billion multiply-adds, seconds on worker threads (estimate from learn's recorded decode rates). At 100,000 rows it is a hundred times that, minutes rather than seconds | No fit at the recorded sizes |
| Compressing the attention cache (the keys and values learn keeps for earlier tokens) | `ROADMAP.md:65` lists "a compressed key-value cache" as a candidate item 5 measures. The paper cites clustering used this way (§ 1) | Less cache memory | Clustering during a forward adds work per token and changes outputs that learn compares with Ollama. A scalar format does the job without it (inference) | No fit |

If a consumer appears, a TypeScript port is small. Assigning vectors to centroids is a matrix multiply, which learn's `F32` kernel runs (`MultiplyCommand`, `src/core/types.ts`), followed by picking the smallest distance. The moving averages, the step curve, and revival are plain arithmetic. No `@orkestrel` guide in scaffold names k-means or clustering (search of `scaffold/guides`).

## 3. Mixture of experts

### How it works

A transformer model is a stack of layers, and each layer ends in a feed-forward block: two or three large matrices applied to every token. A **mixture-of-experts** (MoE) model replaces that block with many smaller ones, called **experts**, and a **router** that picks a few of them for each token ([Mixture of Experts Explained](https://huggingface.co/blog/moe); [Mixture of Experts (MoEs) in Transformers](https://huggingface.co/blog/moe-transformers), 2026-02-26).

The parts are these:

- **Router.** One small matrix gives each expert a score for the token. A softmax turns the scores into weights that add to 1.
- **Top-k.** The `k` experts with the highest weights run, and their outputs are added by weight. Switch Transformers uses 1, GShard uses 2, and the Granite files here use 6 or 8.
- **Load balance.** In training, a router tends to send most tokens to a few experts. An extra penalty, the auxiliary loss, pushes it to spread them. Large training runs also cap the tokens per expert, and some add a second penalty on large router scores (router z-loss).
- **Shared expert.** One more feed-forward block runs for every token, and its output is added to the chosen experts' (llama.cpp `src/models/granite.cpp:275-286`). Granite 4.0 has one; Granite 3.x files here have none.
- **Memory and speed.** Every expert stays in memory, and each token computes only the chosen ones. The second post gives `gpt-oss-20b`: 21 billion weights, 4 of 32 experts, about 3.6 billion used per token.

An expert is not a subject specialist. The second post says so directly. The first cites a study in which encoder experts leaned toward shallow groups of tokens and decoder experts specialized less.

### What llama.cpp computes

For the `granitemoe` architecture, llama.cpp runs these steps in each layer (`src/models/granite.cpp:227-303`, `src/llama-graph.cpp:2368-2775`; the architecture reuses that graph, `src/models/models.h:2044-2049`):

1. Normalize the token's vector.
2. Multiply it by the router matrix and take the softmax over all experts (`llama-graph.cpp:2400`, `2413-2416`).
3. Keep the top `k` (`:2478-2483`).
4. Divide the kept weights by their sum (`:2506-2527`).
5. For each kept expert, compute `down(silu(gate(x)) * up(x))`, where `gate`, `up`, and `down` are that expert's matrices and `silu` is a smooth activation function.
6. Add the outputs by weight (`:2736-2739`), then add the shared expert where the file has one.

The expert multiply is an indexed matrix multiply, `ggml_mul_mat_id`: a list of expert numbers selects the matrix for each row.

### What the model file holds

A GGUF file is llama.cpp's model format. The following table lists the tensors an MoE layer adds, read from the headers of Ollama's files; `D` is the model width, `F` the expert width, and `E` the expert count.

| Tensor in `blk.N.` | Shape | Format in the `q4_K_M` Granite 3.1 file |
| --- | --- | --- |
| `ffn_gate_inp.weight` (router) | `D, E` | `F32` |
| `ffn_gate_exps.weight` | `D, F, E` | `Q4_K` |
| `ffn_up_exps.weight` | `D, F, E` | `Q4_K` |
| `ffn_down_exps.weight` | `F, D, E` | `Q6_K` |
| `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp` (Granite 4.0 only) | two dimensions | `Q4_K`, `Q4_K`, `Q6_K` |

The header keys are `granitemoe.expert_count` and `granitemoe.expert_used_count`, beside `embedding_scale` 12, `attention.scale` 0.015625, `residual_scale` 0.22, and `logit_scale` 6. The 1-billion model has 24 layers, `D` 1,024, `F` 512, 32 experts, and 8 used. The 3-billion model has 32 layers, `D` 1,536, `F` 512, 40 experts, and 8 used.

### What learn needs to run `granitemoe`

The following table lists the work, with what learn already has.

| Need | Learn today | Work |
| --- | --- | --- |
| The architecture | Families `llama` and `qwen35` (`ARCHITECTURE_FAMILIES`, `constants.ts:800-803`) | A third family, its keys, `computeTensorCount` (`helpers.ts:3702`), and its block tensor table (`BLOCK_TENSORS`, `constants.ts:1152`) |
| Three-dimensional tensors | The header reader admits up to 4 dimensions (`constants.ts:720`). `computeWeightLayout` reads two (`helpers.ts:12078-12079`) | Place each expert tensor as `E` consecutive two-dimensional matrices. Each slice keeps the file's block format, so the existing multiplies read it (inference from the GGUF layout) |
| Router | `F32` multiply; top-k and softmax helpers (`helpers.ts:7076`, `7130`) | Score, pick, and renormalize on the calling thread, matching llama.cpp's order and tie behavior |
| Expert block | The gate command computes the same `silu(gate) * up`, from rows that hold the gate values and then the up values (`GateCommand`, `src/core/types.ts:1329-1352`) | Group tokens by expert, run gate, up, and down, and scatter the weighted outputs back |
| Scales | The attention reference scales by `1 / sqrt(head)` (`helpers.ts:9141`) | Read the file's attention, embedding, residual, and logit scales (`granite.cpp:196-197`, `219`, `232-236`, `293-295`) |
| Tokenizer | `tokenizer.ggml.pre` of `smollm`, `gpt-2`, or `qwen35` | Admit `refact`, which llama.cpp splits with the same two expressions as `smollm` (`src/llama-vocab.cpp:371-382`; `constants.ts:1002-1006`) |
| Position rotation | Llama pairs adjacent elements | No change: llama.cpp uses the same rotation for `granitemoe` (`src/llama-model.cpp:3803`, `3828`) |
| Output matrix | Tied output works | No change: the files store no `output.weight` |
| Browser and graphics kernels | Step 2 builds WGSL, the browser's graphics shader language, for each family | An expert path in WGSL when MoE lands after step 2 |

Kernel speed is the open risk. Learn wakes its worker threads for each multiply (`guides/infer.md` § The thread seam). One token of the 3-billion model needs up to 8 experts of three multiplies in each of 32 layers, so call-per-expert code wakes the workers hundreds of times per token. A quantized multiply also converts its input rows on each call (`ExecutorInterface.multiply`, `types.ts`). The design needs one executor command that splits experts across threads and converts a layer's input a single time. Both points are inferences; no run measured them.

Agreement with Ollama carries a second risk (inference): when two experts score nearly alike, a rounding difference changes which expert runs, which moves the output more than the same difference does in a dense model.

### What train needs to fine-tune one

The following points separate what works unchanged from what is added:

- **Decision heads** need no MoE work. Train fits a head on the features learn returns, so it works when learn runs the model (inference from `guides/train.md` § The method).
- **Any adapter** needs a backward pass through the MoE layers. An adapter (LoRA) is a pair of thin matrices added beside a frozen one. Even with adapters on attention alone, the error signal for an early layer passes through later routers and experts: through the softmax, the renormalization, and each chosen expert. The choice of experts itself carries no gradient.
- **Expert adapters** hold one pair per expert. llama.cpp applies them with the same indexed multiply (`src/llama-graph.cpp:1938-1977`). The file layouts, GGUF and Hugging Face's PEFT, need a mapping that was not read here.
- **Load balance** matters when the router trains. With the router frozen, which adapters do by default, routing changes only through the changed inputs, and the first design needs no auxiliary loss (inference).
- **Published fine-tuning results** come from large encoder-decoder models, not adapters on a 1-billion decoder ([the first post](https://huggingface.co/blog/moe) § Fine-tuning MoEs): MoE models overfit more; training the non-MoE parts alone worked almost as well as training everything; turning the auxiliary loss off changed little in one study, while another found it prevented overfitting; and smaller batches with higher step sizes helped.
- **Heavy training tooling** in the second post (expert parallelism, grouped graphics kernels) serves multi-card Python stacks and has no part here.

## 4. Candidate models

"Fits" in this section means memory in learn's layout. Learn runs none of these architectures today. One 4 GiB WebAssembly memory is 4,294,967,296 bytes (`guides/infer.md`).

### Granite 3.1 MoE, the best fit

IBM's [granite3.1-moe](https://ollama.com/library/granite3.1-moe/tags) is under the Apache 2.0 license (file header). Weight counts come from the `q4_K_M` headers. "Per token" is the total minus the experts a token skips, with the embedding table counted.

| Model | Total weights | Per token | Experts, used |
| --- | --- | --- | --- |
| 1b (A400M) | 1,334,628,352 | 428,658,688 (378 M without the embedding) | 32, 8 |
| 3b (A800M) | 3,298,793,472 | 882,874,368 (807 M without the embedding) | 40, 8 |

The following table gives each readable file size from Ollama's manifests (bytes) or tag list (rounded). The total adds an estimate of learn's cache and working rows at a 2,048-token limit: about 0.26 GB for the 1b and 0.35 GB for the 3b, from `computeMemoryLayout`'s row kinds, leaving out expert scratch rows. At the default 128-token limit that part is about 20 MB.

| Tag | File | Estimated total | Fits |
| --- | --- | --- | --- |
| `1b-instruct-q4_K_M` | 834,037,792 | 1.1 GB | yes |
| `1b-instruct-q5_0` | 941 MB | 1.2 GB | yes |
| `1b-instruct-q6_K` | 1.1 GB | 1.4 GB | yes |
| `1b-instruct-q8_0` (the `1b` tag) | 1,422,239,776 | 1.7 GB | yes |
| `1b-instruct-fp16` | 2.7 GB | over 5.3 GB, because learn widens `F16` to 4 bytes a weight | no |
| `3b-instruct-q4_K_M` (the `3b` tag) | 2,035,174,048 | 2.4 GB | yes |
| `3b-instruct-q5_0` | 2.3 GB | 2.7 GB | yes |
| `3b-instruct-q6_K` | 2,732,640,928 | 3.1 GB | yes |
| `3b-instruct-q8_0` | 3,512,781,472 | 3.9 GB of 4.29 GB | yes, narrowly |
| `3b-instruct-fp16` | 6.6 GB | over 13 GB | no |

The `q2_K`, `q3_K`, `q4_0`, `q4_1`, `q5_1`, and `q5_K` tags use formats learn refuses (`guides/infer.md`). The headers of the 1b and 3b `q4_K_M` files hold `F32`, `Q8_0`, `Q4_K`, and `Q6_K` tensors, all of which learn reads. No other Granite 3.1 header was read, so each other row rests on its tag name.

### Other models

The following table covers the other MoE models this reading found on Ollama.

| Model | Total, per token | Smallest readable or listed file | Fits | Note |
| --- | --- | --- | --- | --- |
| [granite3-moe](https://ollama.com/library/granite3-moe/tags) 1b, 3b | 1b as Granite 3.1 (header); 3b 3 B, 800 M (name) | `q4_K_M` 821,844,672 and 2,059,355,712; 3b `q8_0` 3,592,999,808 | yes | Older release, 4,096-token context |
| [granite4:7b-a1b-h](https://ollama.com/library/granite4/tags) (Tiny-H) | 6,939,037,248; about 1.31 B without the embedding, from the header | 4,230,976,352 (`Q4_K_M`) | not usefully (estimate) | Tensors take 98.4% of the memory, leaving 67.6 MB, while its recurrent state and cache take about 60 MB at 128 tokens before any working rows. It also needs Mamba-2 layers, a recurrent design learn lacks, and the `dbrx` tokenizer rule |
| [lfm2.5:8b](https://ollama.com/library/lfm2.5/tags) (8B-A1B) | 8 B, 1 B (name) | 5.2 GB | no | |
| [deepseek-v2:16b](https://ollama.com/library/deepseek-v2/tags) | 16 B | 6.4 GB (`q2_K`) | no | |
| [lfm2.5:24b](https://ollama.com/library/lfm2.5/tags), [gpt-oss:20b](https://ollama.com/library/gpt-oss/tags) | 24 B, 2 B (name); 21 B, 3.6 B | 14 GB | no | |
| [qwen3:30b](https://ollama.com/library/qwen3/tags), [granite4:32b-a9b-h](https://ollama.com/library/granite4/tags) | 30 B, 3 B; 32 B, 9 B (names) | 19 GB | no | |
| Larger library MoE models, among them `gemma4:26b-a4b`, `nemotron-3.5-lightning`, `nemotron-cascade-2`, `north-mini-code-1.0`, `laguna-xs`, `flint`, and `mixtral` | 25 B or more ([search](https://ollama.com/search?q=mixture-of-experts); [Gemma 4 page](https://ollama.com/library/gemma4:26b-a4b), found by web search) | tag sizes not read | no | 25 billion weights would need about 1.4 bits each or fewer |
| [nomic-embed-text-v2-moe](https://ollama.com/library/nomic-embed-text-v2-moe/tags) | 475,288,320; about 305 M | 957,680,480 | yes | An embedding encoder, not a decoder: it can't generate, and it uses another tokenizer |
| `sam860/olmoe-1b-7b-0924`, a community upload ([tags](https://ollama.com/sam860/olmoe-1b-7b-0924/tags)) | about 7 B, 1 B (name) | `Q4_K_M` 4.2 GB | not usefully | Smaller tags are formats learn refuses |

## 5. Recommendations

### e-means: defer it with a trigger

The recommendation, with its fit, cost, and place:

- **Fit:** none. No part of either package clusters vectors.
- **Trigger:** a planned unit needs to cluster at least 100,000 vectors, which is also where the paper's fitted range starts. The likely first case is a reworded-duplicate check over outside data that is too large to compare pair by pair.
- **Place:** one row in `.orkestrel/infer/plan.md` § Deferred, owned by train, after learn and train are published. It needs no `ROADMAP.md` item before the trigger.
- **Cost:** about 3 h for a `src/core` port with tests against a small reference (estimate; no earlier unit measured clustering work). Which package holds it is decided with the consumer; adding a package is your call.
- **If built:** take the paper's method and formulas, not the graphics kernels, and measure it against Lloyd on the real rows, because small problems are where the formulas are weakest.
- **Left out:** codebook weight formats, which break interoperation with llama.cpp and Ollama.

### Mixture of experts: take it, as the first model addition after publication

The recommendation, with its fit, cost, and place:

- **Fit:** it matches "Small and fine-tunable" (`tenets.md:13`). Granite 3.1 1b stores 1.33 billion weights, computes about 0.43 billion per token, and takes 834 MB. It reuses learn's attention, rotation, gate, tokenizer patterns, and block formats. Whether it answers better than a dense model of the same compute is unmeasured here.
- **Why after publication:** "Works well first, limits later" defers wider model coverage until every item is complete (`tenets.md:42`). Steps 2 and 4 build graphics kernels and a backward pass for the Llama and Qwen3.5 families, and a third family added before they work widens both. "Every planned piece lands before publication" (`tenets.md:38`) covers planned pieces, and this one is not in the plan.
- **Place:** `ROADMAP.md` item 20 in learn and item 9 in train, with a row in `plan.md` § Deferred. Trigger: learn and train are published, or your word to add it as a step between step 4 and step 5.
- **First model:** `granite3.1-moe:1b-instruct-q4_K_M` alone, following "Works well first". The 3b follows only on a need.
- **Left out:** Granite 4.0 Tiny-H, the 8-billion and larger models, the embedding model, and router training.

The following table splits the estimated cost. No pace exists for graphics kernels or the backward pass until steps 2 and 4 run, so those rows are the least certain.

| Part | Hours (estimate) |
| --- | --- |
| Learn on both hosts: file reading, family, scales, router, expert command, sealed agreement with Ollama | 6 to 8 |
| Learn: expert path in WGSL | about 2 |
| Train: backward pass through the MoE layers, adapters on attention | 2 to 3 |
| Train: expert adapters and their file layouts | 1 to 2 |
| Total | 11 to 15 |

The independent audit runs beside the following work, as the plan does for each step (`plan.md:79`). Item 4's audit, repair, and re-audit took about 4 hours (`plan.md:73`).

## 6. Contradictions and unknowns

### Contradictions

The following sources disagree:

- **Revival.** The paper's algorithm revives a cluster whose count falls under 0.1 of the mean, then splits a busy one by a tiny nudge (§ 3.1, Appendix H.1). The shipped default instead ranks clusters by the cost of removing them and splits along the busy cluster's long axis (README § Cluster revival; `base.py:33-43`). Whether the paper's timings hold for the shipped default is unread.
- **Starting count.** The paper uses 1e-10; the code uses 2^-16 (`e_means.py:161`).
- **Batch formula.** The paper divides the batch size by 8 past 2 million vectors (§ 3.3). The code's default picks the smaller batch by low dimension instead (README § Core configuration).
- **Coefficients.** Comments in `base.py:65-77` say the shipped coefficients differ from the paper's Table 2. The shipped values equal Table 2's to its printed precision.
- **Granite 4.0 Tiny-H active size.** The name says 1 billion. The header's counts give about 1.31 billion without the embedding.
- **Fine-tuning and the auxiliary loss.** The two studies the first post cites disagree about turning it off.

### Unknowns

These questions have no answer from this reading:

- Whether e-means beats Lloyd on a few thousand vectors, and how fast it runs in WebAssembly.
- Granite MoE's speed in learn. Learn gates no speed on compressed files (`guides/infer.md`).
- Whether learn's template subset renders Granite's chat template, and whether the tokenizer needs more than the `refact` split. The template was not read.
- Whether Ollama's installed version runs `granitemoe` and loads an adapter on it.
- Granite MoE's accuracy on learn's tasks against SmolLM2 or Qwen3.5.
- The GGUF and PEFT tensor layouts of expert adapters.
- Every memory total in section 4 is an estimate; no backbone built one.

### Limit of this reading

Each of the five header reads fetched in fixed pieces, so it received up to 245,927 bytes past the last tensor record, which is the start of the weight data. Those bytes stayed in memory and were written to no file. No other weight bytes were requested.
