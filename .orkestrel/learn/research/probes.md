# Probe readings: can a TypeScript decision model run, learn, and decide?

Two sealed probe rounds, run 2026-11-19 on Node 22.23.5 through the host lane, with timing runs solo. Each verdict was read against a prediction sealed before its probe code existed. Every instrument carried a negative control, and every control held. The probes are throwaway; a unit that adopts one keeps its cases and assertions only.

## Round one

| Probe | Verdict | Reading |
| --- | --- | --- |
| Gradient: does a hand-written backward for one Llama block match finite differences? | PASS | Worst relative error 5.3e-10, against a 1e-6 limit. One batch overfit from 2.61 to 3.5e-5. |
| Throughput: does a TypeScript CPU forward answer SmolLM2-135M's shape in 450 ms? | FAIL | 32 tokens after a cached 352-token prefix: 4,082 ms on one thread, 983 ms on 15 workers. About 1.9 GFLOP/s on one thread. |
| Signal: do SmolLM2-135M's frozen features carry the triage decision? | FAIL | The frozen mean-pooled feature with a multinomial readout scored 82.2 percent (interval 79.6 to 84.7). The single cutoff scored 74.0, Mica 69.0, and `tev1` 50.0, on spent held rows. It caught 0 of 16 corrections, because training held 15 corrections in 2,375 rows. |

## Round two

### Speed: PASS

A WebAssembly SIMD matrix kernel whose bytes TypeScript builds at run time, using relaxed multiply-add, on 15 workers over one shared `WebAssembly.Memory`:

| Shape | 32 tokens, cached prefix | 384-token cold prefill |
| --- | --- | --- |
| SmolLM2-135M | 207 ms | 1,784 ms |
| dimension 384, 12 layers | 54 ms | 418 ms |

- **Speed against the other arms.** One-thread WebAssembly reads 1,012 ms cached, 4.06 times round one's kernel. A tiled TypeScript kernel reads 1.36 times on one thread and 734 ms on workers.
- **Exactness.** WebAssembly sits at 4.9e-7 relative L2 from the TypeScript kernel. A kernel that skips the last block of each reduction reads 0.247, and fails as its control requires.
- **Controls.**
  - **SIMD in effect:** the scalar build reads 1.82 times slower.
  - **Scaling:** the 30-layer shape over the 3-layer shape reads 9.99 times on one thread and 11.40 on workers.
- **int8.** One f32 scale per row runs 1.03 times the f32 time, so it gains no speed when the work is compute-bound. On the real weights, ` Paris` stays second, and the feature cosine to f32 has a median of 0.9992 and a minimum of 0.9943 over 200 rows.

### Rare class: YES

Data: the 2,770 training and calibration rows (17 corrections), over 5 repeats of stratified 5-fold cross-validation. The held rows were never read.

| Arm | Correction AUC (95% interval) | Caught of 17 | False corrections |
| --- | --- | --- | --- |
| unweighted multinomial | 0.838 (0.772 to 0.898) | 0.0 | 0.0 |
| inverse-frequency weighted multinomial | 0.848 (0.751 to 0.915) | 1.6 | 39.8 |
| balanced binary head, cut at 0.5 | 0.840 (0.753 to 0.909) | 4.6 | 107.2 |
| control: binary head on shuffled labels | 0.462 (0.390 to 0.536) | 0.8 | 128.6 |

The frozen features rank corrections in every arm. The round-one miss is a decision-rule problem, not a missing signal. No cut tried catches many corrections without many false ones.

### Binding forms in numeric kernels

Each form's time is shown as a ratio over the contained form (`let` in a `for` head, plus a block-local accumulator). Every form sat within 1e-5 relative L2 of a Float64 reference.

| Kernel | Loop head only | Per-call entity `#` fields | `reduce` and `map` |
| --- | --- | --- | --- |
| matrix-vector 1536 by 576 | 1.29 | 1.59 | 7.82 |
| matrix-vector 576 by 1536 | 1.29 | 1.59 | 7.93 |
| matrix multiply 32 by 576 by 1536 | 1.19 | 1.53 | 6.83 |
| dot product over 576 | 1.51 | 1.77 | 8.53 |

The identical-copy control reads 0.99 to 1.02. Running the inner pass twice reads 1.96.

### Binding forms in `@orkestrel/contract` at `e4e10c4`

The candidate rewrote the bench-hot walks in the contained form. `test:src` passed 2,881 of 2,881 on both trees. The comparison ran through `interleave.ts`: 20 rounds, solo, one fresh process per sample.

| Case | Candidate against base | Bar (larger of identical sides and spread) |
| --- | --- | --- |
| compiled discriminated union | −29.14% | 1.73% |
| database query door, ten conditions | −26.51% | 1.00% |
| compiled object guard, plan misses | −22.21% | 1.23% |
| `readPresence` over six names | −18.99% | 0.48% |
| `parseEnum` over 14 codes | −17.98% | 0.51% |
| compiled six-column row guard | −17.39% | 0.87% |
| clone of a 1,000-key record | −6.96% | 0.56% |
| compiled array guard | +15.67% | 1.42% |

The array rewrite also turned a one-pass `Array.from(indices, mapper)` copy into preallocate-then-write, so its loop form is confounded. The control repeated a quarter of the clone's record walk. It read +14.60% against a 0.70% bar.

## P1: limit, layers, and the output-parameter kernel

### Limit: PASS

One judge call on the real SmolLM2-135M weights: a cold forward over the state tokens alone, the mean-pooled feature, then a 7-way head. Medians in ms. Every arm sits within 7.5e-7 relative L2 of the TypeScript oracle.

| Tokens | WebAssembly, 15 workers | WebAssembly, 1 thread (`src/core` alone) | TypeScript, 1 thread |
| --- | --- | --- | --- |
| 16 | 42 | 130 | 1,663 |
| 75 | 210 | 727 | 8,173 |
| 128 | 388 | 1,406 | 13,801 |
| 256 | 994 | 3,888 | 28,657 |

- **Admitted limit:** 128 tokens within 450 ms on workers. E1's states average 16 tokens, with a maximum of 75.
- **Construction:** 437 ms for reading and widening the weights, 7 ms for compiling the module, and 212 ms for spawning 15 workers.

### Layers: TRUNCATE

Mean-pooled features after each depth, read by 5 repeats of stratified 5-fold cross-validation over the same 2,770 rows:

| Depth | Binary correction AUC (95%) | Against layer 30, paired (95%) | 7-way accuracy |
| --- | --- | --- | --- |
| 6 | 0.828 (0.747 to 0.897) | −0.093 to +0.060 | 0.830 |
| 12 | 0.896 (0.826 to 0.952) | −0.022 to +0.129 | 0.842 |
| 18 | 0.930 (0.886 to 0.965) | +0.038 to +0.156 | 0.848 |
| 24 | 0.852 (0.739 to 0.940) | −0.049 to +0.064 | 0.844 |
| 30 | 0.840 (0.753 to 0.909) | 0 | 0.832 |

- **Layer 18 beats the full 30 layers.** It ranks corrections better, scores the best accuracy, and costs about 60 percent of the forward.
- **Selection bias.** The depth was chosen on rows earlier rounds read, so a fresh read must fix the depth before it runs.
- **The pre-run amendment.** The verdict compares each depth with layer 30 on the same bootstrap resamples. It was amended before any P1 result, because the first sealed form could not pass at any depth.

### Output-parameter kernel: free

A kernel writing into an output array its caller passes in reads 0.971 to 0.997 times the kernel that creates its own output, on the matrix-vector and matrix-multiply shapes. An identical copy reads 1.000 to 1.002.

## P2: portability between Node and Chromium

### PASS, and strict is BIT-EQUAL

One set of SmolLM2-135M bytes and one head file were read by Node and by a headless Chromium page. The page received its modules and bytes through network routes, with COOP and COEP headers on its document. Each judge call ran the forward stopped after layer 18, then a 7-way head and a binary correction head fitted on Node.

- **The reference set:** 500 rows (8 corrections, 492 others), whose rows the heads never fit on.

| Arm | Rows bit-identical across hosts | Flipped decisions (7-way / binary) |
| --- | --- | --- |
| `fast`: relaxed SIMD, host `Math.exp` | 500 of 500 | 0 / 0 |
| `strict`: non-relaxed SIMD, an arithmetic exponential | 500 of 500 | 0 / 0 |

- **The hosts agree bit for bit in both arms** on this machine.
  - `strict` uses no relaxed operation and no host exponential, so it is the mode that can promise bit equality across machines.
  - Relaxed multiply-add may fuse differently on another CPU.
- **The page runs as fast as Node.** Medians in ms per judge call, forward stopped after layer 18:

| Host and arm | 16 tokens | 75 tokens |
| --- | --- | --- |
| Node, one thread, `fast` | 82.6 | 466.7 |
| Node, one thread, `strict` | 111.9 | 610.2 |
| Chromium, one thread, `fast` | 75.3 | 419.7 |
| Chromium, one thread, `strict` | 96.3 | 517.9 |
| Chromium, isolated, 15 Web Workers, `fast` | 30.6 | 148.9 |

- **Isolation.** The isolated page reports `crossOriginIsolated` and shares one `WebAssembly.Memory` with 15 Web Workers. The page's main thread may not call `Atomics.wait`, so it spins on `Atomics.load`. A page served without the headers is not isolated and has no `SharedArrayBuffer`.
- **What `strict` costs:** 1.23 to 1.35 times `fast`.
- **The byte transfer:** 269 MB in 31 s, through 33 base64 route chunks over the browser protocol. That is an artifact of the harness, not a page fetch. Hashing took 579 ms and widening BF16 to f32 took 320 ms.
- **Controls:**
  - **Sensitivity:** one flipped exponent bit in layer 0's query projection moves all 500 page features above 1e-3.
  - **Identical sides:** two Node passes are bit-identical on all 500 rows.
- **The pre-run amendment.** It moved 9 of the 17 corrections out of the reference set, after the first run voided in setup with no correction left for the binary head to fit on.

### The seams

These are the places where probe code reached a host API. Each is a seam with a host adapter on both faces:
- reading bytes: a file on Node, a fetch in a page;
- running threads: `node:worker_threads` on Node, Web Workers in an isolated page;
- waiting: `Atomics.wait` on Node and on workers, a spin or an async wait on a page's main thread;
- shared memory: a shared `WebAssembly.Memory` when isolated, a private one otherwise;
- hashing: `node:crypto` against `crypto.subtle`, where `crypto.subtle` serves both hosts.

Errors, guards, the tokenizer, the forward, the heads, and the WebAssembly assembler ran in the page unchanged once they imported no Node module.

## Qwen3.5-0.8B, read for the next phase

Read on 2026-11-19 from Hugging Face's `config.json`, the file tree, and `model.safetensors.index.json` for `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-0.8B-Base`. Nothing was run.

- **Model:** `Qwen3_5ForConditionalGeneration`, with `model_type` `qwen3_5` and text `qwen3_5_text`. Base and Instruct share the config.
- **Layers:** 24, in the pattern 3× Gated DeltaNet then 1× gated full attention. Full attention sits at layers 3, 7, 11, 15, 19, and 23.
- **Widths:** hidden 1024, intermediate 3584, vocabulary 248,320, with a tied output.
- **Full attention:**
  - 8 query heads and 2 key-value heads, at head size 256;
  - an output gate (`attn_output_gate`), and a q and k norm;
  - rotary on a quarter of each head (`partial_rotary_factor` 0.25), as interleaved mrope [11, 11, 10], with theta 1e7.
- **Gated DeltaNet:**
  - 16 query-key heads and 16 value heads, at 128;
  - a causal conv of kernel 4, `A_log`, `dt_bias`, and a gated norm;
  - `in_proj_{qkv,z,a,b}` and `out_proj`.
- **Files:**
  - BF16 weights, in one shard of 1.75 GB that `model.safetensors.index.json` maps;
  - tensors under `model.language_model.`, a vision tower under `model.visual.`, and a multi-token-prediction head under `mtp.`;
  - a `Split`-regex pre-tokenizer, which is a third shape for learn's tokenizer.
- **Rough cost against SmolLM2-135M:**
  - about 0.75 B text parameters, a quarter of them the embedding;
  - about 5 to 8 times the compute per token;
  - an estimate, not a reading, of 0.5 to 1 s per judge call at 75 tokens on 15 Node workers, by depth.
- **The fleet's tags:** `qwen3.5:2b-q4` and `qwen3.5:4b-q4` lead.
- **This host:**
  - Ollama 0.32.15 is installed, and its store holds no `0.8b` tag;
  - scoop offers `llama.cpp-cpu` b12445.

## The fresh read (2026-11-20)

This is the exit criterion's read on a fresh, sealed, labelled corpus. The agent session drew it and labelled it.
- **Rows:** 500 ABCD (425 customer and 75 agent turns) from E1's held-out dialogs, by E1's split hash, and 300 Taskmaster-1 user turns. Every E1 text is excluded.
- **Labels:** two Haiku passes in shuffled orders, with a third on disagreement. 16 rows stay `unclear`. On 100 blind E1 controls, Haiku matched E1's truth on 84 of 93 (0.903).
- **Sealed:** with a SHA-256 manifest (`agent/tmp/thresholds/fresh/SHA256SUMS`).

**The deployment head was trained before the labels were read.** It's the weighted 7-way category head at depth 18, bound to agent's verbatim `LEDGER_QUESTIONS.category`, on all 2,770 E1 train and calibration rows, with the trainer's defaults (L2 0.1 by inner cross-validation).
- **File:** `af523aa9…f43c8a.gguf`.
- **Cross-validated correction AUC:** 0.936.

Learn's answers on all 800 rows were fixed (`fresh-learn.jsonl`, digest `e7426cca…`) before "HEADS TRAINED" unsealed the labels. The single cutoff is E1's classifier, run unchanged on the fresh rows; it reproduced its saved E1 answers 1,000 of 1,000.

**The verdict uses E1's truth rule:** a row counts only when Haiku's two passes agree (`labels-agreement.jsonl`, `agreedAB`), as E1 kept only rows where Opus and Astra agreed. That leaves 684 rows (693 agreed, less 9 `unclear`).

| Measure, E1 rule | learn | E1 classifier | keyword floor | majority (fact) |
| --- | --- | --- | --- | --- |
| At matched coverage, each by its own confidence (365 rows) | 98.36% | 94.79% on its answered rows | 68.49% | 36.16% |
| On exactly the classifier's answered rows | 93.97% | 94.79% | | |
| Agreement on every row | 88.89% | 81.43% (top choice) | 62.28% | 35.96% |
| Macro on the classifier's answered rows | 0.560 | 0.482 | 0.301 | |

- **By family:** ABCD (442 rows) 98.13% at matched coverage and 90.27% on every row; Taskmaster (242 rows) 100.00% (98 of 98) and 86.36%.
- **Corrections under E1's rule:** n = 4. Learn kept 0 at 0.5, and the keyword floor 1 (15 false).

The settled-label figures below are the sensitivity line. A third pass settled 91 disagreements, and `unclear` is excluded.
**Readings on 775 scored rows,** with `unclear` excluded (25, counting both labelers' unclear rows):

| Measure | learn | E1 classifier | keyword floor | majority (fact) |
| --- | --- | --- | --- | --- |
| Agreement at the classifier's coverage, 379 rows | 97.63% | 93.40% | 68.07% | 37.20% |
| Agreement on every row | 83.61% | 77.55% (top choice) | 61.03% | 38.71% |
| Macro recall, every row | 0.476 | 0.414 | 0.310 | |

- **By family, on every row:** ABCD 86.89% against 80.53%; Taskmaster 78.05% against 72.47%. Both conditions pass in each family.
- **The arm's policy v1** (keep at 0.65 or more, refer correction): learn keeps 80.9% at 90.75% right.

**Corrections, the exit criterion's second condition:**
- 11 fresh corrections. At the study's 0.5, learn kept 0, the classifier 0, and the keyword floor 5 (19 false).
- `tev1` at 0.5 waits for the user's daemon in the morning. The condition fails if `tev1` keeps any.
- **Post hoc** (no cutoff chosen from fresh labels): learn's fresh correction AUC is 0.824. The corrections rank 4, 8, 15, 23, 37, 69, 99, 109, 193, 352, and 635 of 775. At the training operating table's cutoffs, learn catches 4 of 11 at 0.0525 (19 false) and 5 at 0.0336 (33 false). That's no better than the keyword floor.
- The ranking carries signal, but the calibrated probability never reaches 0.5. This is the rare-class stop's trigger: "a fresh read that misses while its AUC shows signal: open adapters".

### The same files in Chromium: zero flips

The exit criterion's fourth part (`tmp/probes/chromium-flip`, solo through the host lane on Node 22.23.5).
- **The setup:** an isolated headless Chromium page (Edge 157) reads the base (`390af0d5…`, 270,814,720 bytes) over 16 MiB `HTTPSource` ranges and binds the deployment head `af523aa9…`. It answers the 800 fresh rows, rendered as E1 renders them, with `LEDGER_QUESTIONS.category` on 15 Web Workers. No label is read.
- **Against Node's fixed answers (`fresh-learn.jsonl`):**
  - 0 of 800 decisions flip;
  - 454 rows match in every probability bit for bit, and the largest probability difference on any row is 2.2e-16;
  - no row is refused, and the page logs no error.
- **Latency on these rows:** p50 23.4 ms and p99 58.8 ms in the page, against 22.7 ms and 57.1 ms on Node.
- **Load time:** reading the base takes 35.3 s, all of it the probe's CDP transport of the ranges; building the backbone from memory takes 1.3 s.

### `tev1` and Mica on the fresh rows

The agent session ran E1's `judges.ts` on the 800 fresh rows (daemon 11435). `tev1` reproduced E1's saved answers on 50 of 50 held rows. Mica reproduced 47 of 50; it samples at temperature 1, so it isn't bit-stable. Scored by `train/tmp/probes/fresh/score.ts`.

| Under E1's rule (684 rows) | learn | `tev1` | Mica | E1 classifier (top choice) |
| --- | --- | --- | --- | --- |
| Agreement on every row | 88.89% | 55.70% | 70.32% | 81.43% |
| Corrections kept at 0.5 (4 rows) | 0 of 4, 0 false | 3 of 4, 19 false | | 0 of 4, 0 false |

- **On the settled rows (sensitivity, 11 corrections):** learn kept 0 with 0 false; `tev1` kept 4 with 20 false; the keyword floor kept 5 with 19 false.
- **The corrections condition fails:** `tev1` keeps 3 of 4 and learn 0. `tev1` flags 22 rows as corrections to find those 3, so its precision is 14%. The condition reads recall, which is the right priority under the arm's policy: a false correction costs one referral, and a missed one costs a memory error.
- **What settles it:** test 2, with dozens of corrections, after retraining on the correction-rich set. This set is spent for any correction fix.

### Test 2: fixed before training

Written before the second head is trained or test 2 is answered.
- **The head:** the same settings as the fresh read's head: the weighted 7-way category head at depth 18, `LEDGER_QUESTIONS.category`, L2 by the trainer's inner cross-validation, on 15 Node workers.
  - **Its rows:** E1's labelled training rows plus the agent session's correction-rich training set (`fresh2/training.jsonl`: 3,600 rows, 394 final corrections, 163 `unclear` skipped).
  - **Checked:** the training set shares no id or rendered state with test 2, and no id with the first fresh read.
- **The read:** test 2's 1,176 rows are answered and their digest posted before any label, stratum, or inclusion reason unseals.
  - **The corrections condition:** recall on labeler-agreed corrections at 0.5, learn against `tev1`, with false corrections reported. Recall is read within the class, so it needs no weighting.
  - **The agreement half:** learn against the E1 classifier at matched coverage and on every row, each weighted back to the natural mix by the sealed per-stratum rates.
  - **The cue limit:** the keyword floor's correction recall is read beside learn's, and so is recall on agreed corrections with no cue word.
- **No change after unsealing:** no setting or cutoff changes once a label is read. If the condition fails, it fails.

**Fixed before unsealing (2026-11-20):** the second head is `2833569610a36025c6a2ff681a8031996df01a4357a215bf50e5354727beab10.gguf`, trained on 6,207 rows (2,770 E1, 3,437 added) in 201.3 s, with a cross-validated correction AUC of 0.970. Its answers on test 2's 1,176 rows are `train/tmp/probes/test2/out/test2-learn.jsonl`, with digest `0e8142f9a543556d23ac563f8bc9c83f58eea6621cb7f649d29b95ce42e98b1e`. No label, stratum, or inclusion reason has been read.

### Test 2: the read (2026-11-20)

The agent session unsealed test 2 after checking learn's answer digest and the seal. Scored by `train/tmp/probes/test2/score.ts` under the committed rules. Of 1,076 labelled rows, 43 are `unclear` and 811 meet E1's rule (both Haiku passes agreed, with Sonnet confirming every correction). The 100 blind controls are scored by the agent session: labeler accuracy 0.870, 80 of 92.

| Under E1's rule (811 rows) | learn | `tev1` | Mica | E1 classifier | keyword floor |
| --- | --- | --- | --- | --- | --- |
| Corrections kept at 0.5 (219) | **141, 64.38%** (7 false) | 82, 37.44% (53 false) | 130, 59.36% (8 false) | 1 (0 false) | 193 (202 false) |
| The same, weighted to the natural mix | 41.85% | 16.23% | 57.24% | 0.15% | 28.18% |
| Corrections with no cue word (plain stratum, 16) | 5 | 1 | 9 | 0 | 0 |
| Agreement on every row, weighted to the natural mix | **87.01%** | 52.78% | 71.07% | 80.64% (top choice) | 64.38% |
| At matched weighted coverage | **99.37%** | | | 95.76% on its answered rows | |

- **Every condition holds:** under E1's rule and under every final label, in both strata and in total. Learn keeps more corrections than `tev1`, with fewer false ones, and beats the classifier at matched coverage and on every row, above both floors.
- **The cue limit, read:** learn doesn't just match cue words. On cue rows, the keyword floor finds more corrections but raises 202 false ones against learn's 5, and on corrections with no cue word, learn keeps 5 of 16 while the floor keeps 0.
- **What stays weak:** corrections with no cue word (5 of 16), and opinion (3 of 17). Mica keeps more uncued corrections (9 of 16) and leads learn on the natural-mix correction line, but Mica isn't the condition's comparator.
- **Exit criterion part 3 is met on test 2,** the set that settles it. The fresh read stays on record as the miss that prompted the fix.

### The test-2 head: latency and Chromium

Both re-read solo through the host lane on Node 22.23.5, with the deployment base and the test-2 head `28335696…`:
- **Latency** (`train/tmp/probes/test2/latency.ts`): one `LEDGER_QUESTIONS.category` call at 128 of 128 tokens on 15 Node workers reads p50 120.6 ms, p90 159.0 ms, and p99 189.5 ms over 101 calls, against the 450 ms bar.
- **Chromium** (`tmp/probes/chromium-flip`, with the head, its Node answers, and test 2's states): 0 of 1,176 decisions flip. 671 rows are bit-identical, and the largest probability difference is 2.2e-16.

### The study: fixed before training (2026-11-20)

Written before the third head is trained or any endurance sentence is labelled. Part 1's quality half, decided by learn under the user's ruling.

**Why:** the test-2 head, on the arm's 684 study sentences, still reads `fact` 501, request 124, rule 56, and correction 3. Retraining on chat turns alone doesn't move the study's sentences.

**The third head:**
- **Settings:** those of the test-2 head (depth 18, the weighted 7-way category head, `LEDGER_QUESTIONS.category`, L2 by inner cross-validation, 15 Node workers).
- **Rows:** E1's rows, the correction-rich training set, and the development world's sentence rows (`agent/tmp/thresholds/dev`: 478 rows, final labels, `unclear` skipped). The 32 day markers are left out of training, because they're near-identical rows that would weigh on cross-validation. The development rows carry no extra weight: the trainer has no row weights, and duplicating rows would leak across folds.
- **Development counts:** rule 181, fact 222 (plus 32 markers), request 22, correction 12, opinion 1, unclear 8.

**The read: endurance's sentences, the evaluation world, read once.**
- The agent session labels them with the same two Haiku passes and Sonnet rule, sealed until learn's answers are fixed and posted. `tev1` and Mica answer the same sentences.
- **The bar,** under E1's rule:
  - learn's agreement on every sentence must meet or beat `tev1`'s;
  - learn's correction recall at 0.5 must meet or beat `tev1`'s, with false corrections reported;
  - learn must read above the keyword and majority floors.
- The E1 head's and the test-2 head's answers on the same sentences are reported beside it.
- **Secondary, after learn's answers are fixed:** each endurance arrival under the arm's router rule (refer when any sentence isn't confident `fact`), against Run 4's recorded categories, with the share of arrivals kept.
- **No change after unsealing.**

**The study's answers, fixed before unsealing (2026-11-20).** The third head is `baa8eec8076c13b44daa85458fdf4d1126e2a258df17a984f5b878003f9f929b.gguf`, trained on 6,645 rows (2,770 E1, 3,437 from the correction-rich set, 438 development sentences) in 224.2 s. Its cross-validated AUC is 0.990 for rule and 0.966 for correction. All three heads answered endurance's 664 sentences (`agent/tmp/thresholds/endurance/rows.jsonl`, digest `e9842d18e940b6682124d69f7c16c4baaa6b40d4178fb38370c74c9500b208ae`):

| Head | Answers in `train/tmp/probes/study/out/` | Digest |
| --- | --- | --- |
| Third (the verdict) | `endurance-learn.jsonl` | `4724c59283133b74a7b7a92ed53b23b1cf069ea146d29ddf77126fd4ee2d1492` |
| Test-2 (reference) | `endurance-test2head.jsonl` | `d63ba372ded894b4937da2f6dbd3942e656636ccd632bbdae0c53b61d3a05b2c` |
| E1 (reference) | `endurance-e1head.jsonl` | `cc450c3c138e780cbb845fa89b66aee7e7c64921ee7f89892f537b29194118a2` |

No endurance label has been read.

### The study: the read (2026-11-20)

The agent session unsealed the endurance labels after checking learn's three answer digests and the seal. Scored by `train/tmp/probes/study/score.ts` under the committed rules: 664 sentences, 6 `unclear`, and 579 meeting E1's rule.

| Under E1's rule (579 sentences) | Third head | Test-2 head | E1 head | `tev1` | Mica | keyword floor |
| --- | --- | --- | --- | --- | --- | --- |
| Agreement on every sentence | **83.59%** | 71.33% | 65.98% | 78.24% | 80.66% | 68.57% |
| Rule recall (181) | **155** | 44 | 19 | 99 | 112 | 23 |
| Corrections kept at 0.5 (12) | 2 (1 false) | 0 | 0 | **9** (20 false) | 7 (7 false) | 5 (9 false) |

- **Conditions:** agreement against `tev1` holds, and so do both floors. **The corrections condition fails:** 2 of 12 against `tev1`'s 9. Every final label reads the same: 2 of 24 against 18.
- **What the development sentences fixed:** the collapse to `fact`. Rule recall goes from 19 (the E1 head) to 155.
- **Why corrections miss:** the study writes corrections as formal records ("Finance correction FC-7301: the line discount on the original invoice was 12%, not 10%"; "the older pump-room instruction is withdrawn"; "the production mailbox is retired"). The training rows hold 394 conversational corrections and only 12 in this register. On the agreed sentences, learn's correction AUC is 0.823 against `tev1`'s 0.905: the ranking carries signal, but the probability rarely reaches 0.5.
- **This set is now spent for corrections.** It prompted the miss, so no correction fix is read on it.

### The study register: fixed before drafting (2026-11-20)

Written before any study-register row is drafted or a fourth head is trained. The memory study has no world generator, and endurance is spent for corrections, so this round uses authored text.
- **Training rows:** a drafting lane writes about 300 formal-record corrections, about 600 ordinary sentences, and at least as many formal-record hard negatives (confirmations, new instructions, receipts, first-time authorizations). It draws on the development world's public facts only. The same two Haiku passes plus Sonnet label them, unsealed.
- **The test world:** a separate authoring lane writes a new held-out world in the development world's shape and register, with names and ids disjoint from the training rows, hard negatives included. It's enriched as test 2 was: every labeler-agreed correction, plus a recorded random share of the rest, with per-row reasons and rates sealed until learn's answers are fixed. `tev1` and Mica answer it.
- **The fourth head:** the third head's rows plus the drafted rows, with the same settings and no row weighting.
- **The read** uses the endurance read's rules: agreement on every sentence and correction recall at 0.5 against `tev1`, above both floors, weighted back by the sealed rates.
  - It's reported as a register check on authored text, beside endurance's real-text read, which stays the only reading on the study's own text.
- **The stop:** if the fourth head misses corrections against `tev1` while its AUC shows signal, the rare-class stop opens adapters (`ROADMAP.md` item 6). Item 1 then closes on `plan.md` § Exit criterion as written, with the register carried into items 4 and 6.

**The secondary arrival line** (`train/tmp/probes/study/arrivals.ts`). The router keeps an arrival only when every sentence's winner is `fact` at 0.65 or more, and checks the kept arrivals against Run 4's category as filed at the study's 0.7 cutoff (23 of 128 arrivals filed non-fact):
- **Third head:** it keeps 24 of 128 arrivals and refers 81.3%. No kept arrival was filed non-fact.
- **Test-2 head and E1 head:** each keeps 26 of 128 and refers 79.7%. Each keeps one arrival Run 4 filed as `request`.
- **The reading:** the router is safe, keeping nothing Run 4 filed otherwise, but it refers most arrivals, against `tev1`'s 46 of 128 referrals in Run 4. Most briefings hold at least one rule or request sentence, so a per-sentence router refers them. The arm's cost depends on how the study files a multi-statement arrival, which is a seam for the arm's own design, not for learn's head.

**The register answers, fixed before unsealing (2026-11-20).** The fourth head is `7b73947f1f4f34416e6285a84f69e828d0d44ed747eb9e0441916a686d6ba107.gguf`, trained on 7,778 rows (the third head's rows plus 1,133 drafted register sentences, `unclear` skipped) in 263.0 s. Its cross-validated AUC is 0.969 for correction and 0.983 for rule. Both heads answered the register test's 295 states (`agent/tmp/thresholds/register-test/test-states.jsonl`, `7371ad43980136bee8fa37936b45cee3e989bac3b9ad25c81cc2a872e21b4536`):

| Head | Answers in `train/tmp/probes/register/out/` | Digest |
| --- | --- | --- |
| Fourth (the verdict) | `register-learn.jsonl` | `601d39c5728a371b23128123da550c2d392a20d9f42df771ac5cfe6f32664990` |
| Third (reference) | `register-thirdhead.jsonl` | `f97e33f65b68dfb9aae1584a10703b499e1aab12acbe20a3e015a8ff69114466` |

No register-test label, row, or authored kind has been read.

### The study register: the read (2026-11-20)

The agent session unsealed the register test after checking learn's two digests and the seal. Scored by `train/tmp/probes/register/score.ts`: 295 sentences, 1 `unclear`, 270 under E1's rule. Agreement is weighted back to the 535-sentence pool (a correction counts 1, any other kept sentence 2).

| Under E1's rule (270 sentences) | Fourth head | Third head | `tev1` | Mica | keyword floor |
| --- | --- | --- | --- | --- | --- |
| Agreement, weighted to the pool | 74.36% | 66.95% | **79.66%** | 78.81% | 65.89% |
| Corrections kept at 0.5 (68) | 25 (1 false) | 0 | **59** (8 false) | 32 (0 false) | 23 (0 false) |
| Correction AUC | 0.903 | 0.657 | 0.978 | 0.960 | |

- **Conditions:** both floors hold. **Agreement and corrections against `tev1` fail.** Every final label reads the same.
- **What the drafted rows moved:** correction recall from 0 (third head) to 25 of 68, with one false correction against `tev1`'s 8, and the correction AUC from 0.657 to 0.903. Learn raised no false correction on any authored hard negative: confirmations, receipts, authorizations, or instructions.
- **The stop triggers.** Learn misses against `tev1` while its AUC shows signal, so the rare-class stop opens adapters (`ROADMAP.md` item 6). Item 1 closes on `plan.md` § Exit criterion as written, which the test-2 head meets. Study-register corrections are carried into `ROADMAP.md` items 4 and 6 as a named condition.
- **The deployment head stays the test-2 head** (`28335696…`). Its latency and Chromium readings stand, and the third and fourth heads stay as records for items 4 and 6.
- The register test is authored text and stays a register check. Endurance's read is the only reading on the study's own text.
