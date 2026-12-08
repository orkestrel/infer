# Quality & Performance Bottleneck Ledger (`.orkestrel/infer/research/bottlenecks.md`)

Living non-hardware quality, performance, and regression record for `@orkestrel/infer` and `@orkestrel/train`, seeded with verified Step 1–4 baselines and governed by the opt-in `metric` event contract (`ROADMAP.md` `#30`, `../train/ROADMAP.md` `#21`). The ledger sits at `.orkestrel/infer/research/bottlenecks.md` from Step 6a Phase 1 (`2026-12-02`) onward.

## 1. Zero-Overhead Telemetry Architecture (`infer` `#30`, `train` `#21`)

- **Hot-path contract (`infer` owns types; `train` adds training names):** Emit an opt-in `metric` event on the existing `@orkestrel/emitter` of `Backbone` and `BatchScheduler` (`on: { metric(name, value) {} }`, typed `readonly metric: readonly [name: InferMetricName, value: number]`, with `TrainMetricName` for `@orkestrel/train`), gated by `emitter.count('metric') > 0` so the off path costs one branch `< 1 ns`. `trace` stays exclusive to causal attribution in `@orkestrel/train` `traceHead` and `traceSections`. Closed metric union with fixed unit per name — zero event objects, prompt strings, token ids, filesystem paths, kernel/WGSL-loop instrumentation, or extra GPU readbacks (`GraphicsBackward` already reads back `(loss, count, normSq)` in 12 bytes).
- **Concurrent load pin & host key:** Releases record the median of five runs plus spread into `studies/bottlenecks/<version>.json` alongside host key, CPU busy share, free RAM (`@orkestrel/test/server` `#17`), and `FIRST_BAND` `[0.8, 1.25]` calibration, then render this ledger deterministically through committed rendering helpers with zero banned prose words.
- **Zero-overhead proof (`@orkestrel/probe`):** Sealed parity digests stay bit-identical with a `metric` listener attached vs absent, the `interleave.js` readings put off-path decode at `+1.16%`, inside the `1.34%` noise floor of identical sides, and on-path decode at `+1.60%`, within the `<= 2%` bar, and every declared metric name fires at least one time in a tiny fixture (a deleted `metric` emission fails the probe).

The next table separates the two collection tiers (`src/` boundary events and `studies/` quality readings).

| Tier | Collection Surface | Tracked Metrics & Units |
| --- | --- | --- |
| Runtime | `src/` boundaries (opt-in `metric` event on `Backbone`, `BatchScheduler`, and `Finetuner`) plus public surfaces already reused | `INFER_METRICS`: `first` (`ms`), `prefill` (`rows/s`), `decode`, `draft`, `restore`, `gap`, `stall` (`ms`); `TRAIN_METRICS`: `step`, `accumulate`, `update`, `rotation` (`ms`); reused: `BatchScheduler.stats()` (`hits`, `misses`, `bytes`), the `evict` event, `GenerationResult.drafter` (`accepted`, `generated`), `Encoder.encode()` call time (`ms`). |
| Quality | `studies/` over public exports | Held `ECE`, `Brier`, Platt & Venn–Abers `[p_0, p_1]` ambiguity `width`; `countFlips` `negative`, Ville `e`-value, rows read; draft top-32 entropy `H` & varentropy `V`; Empirical Fisher `F`, mean-norm `M`, cancellation `M/(N*F)`; `diffWeights` spectral norm, `SVHT` rank, intruder residual angle; quantization `cos`, logit MSE, token differences. |

## 2. Step 4 (`0.0.1`) Non-Hardware Baselines (`485abdae` / `train` `5a2d038`)

Every figure in this section comes from committed Step 1–4 logs (`plan.md`, `guides/train.md`, `ledger.md`, `finetune-and-perf.md`, `ssd-paging.md`). The first automated `studies/bottlenecks/0.0.1.json` snapshot was committed in `a7c6c4b`.

### Quality Baselines

The next table records verified `0.0.1` model quality, calibration, quantization, and adaptation baselines alongside active `0.0.2+` targets.

| Seam | `0.0.1` Measured Baseline | Root Non-Hardware Bottleneck | `0.0.2+` Target / Trigger |
| --- | --- | --- | --- |
| `SmolLM2-135M` zero-CoT inequality | Floor `0.50` (`parseable 1.00`, `Head 0.85`, reword `0.7685`) | Smooth `SiLU` width limit on sharp threshold rules in small models | `Safe [3/2]` Padé rational arm in `<10M` scratch (`train` `#15`); Step 7 self-correction (`#16`) |
| `SmolLM2-135M` `BF16` LISA vs LoRA | LISA reword `0.603` (`13/16` prompts) vs LoRA `0.670` (`16/16`) | Sub-ULP update erasure under `BF16` RNE compaction (`cos 0.679` vs `F32`) | Seeded `BF16` `SR` (`#33`, `train` `#18`): reword `>= 0.650`, `>= 15/16` prompts |
| `Qwen3.5-0.8B` `LoRA` / `Q8_0` section | Unified `LoRA` `0.975/0.828` (`+78/-0`), `Q8_0` section `0.975/0.752` (`+66/-0`) | Opposite-polarity cancellation in mean-grad `traceSections`; `<0.5%` section RTN loss | Empirical Fisher `traceSections` (`train` `#19`) & opt-in `Q8_0` `SR` (`#18`) |
| `calibrateAdapter` & `Head` | Score `0.1573 -> 0.6379` (`+11/-0`), fixed `160` rows | Slow `2k`-Adam parametric fit; no ambiguity width; no early bad-scale reject | Betting `e`-process early-reject (`<= 40` rows at `0.15`) + Venn–Abers width (`#20`) |
| Quantized vs `F32` decode & `mergeGGUF` | `120` (`q8_0`), `156` (`q6_K`), `145` (`q4_K_M`) diffs (`9` outside top-5); `mergeGGUF` `cos >= 0.99907` | RoPE channel outliers when compressing KV past `Q8_0` | Track B `U_32` `'Q4_0'` KV (`#35`) on KV memory budget trigger |
| `Drafter` acceptance at `T > 0` | Greedy proposal vs independent draw collapses acceptance (`33.6%` modeled at `T = 0.8`) | Uncoupled `Backbone.#walk` sampling rejects matching draft tokens | Maximal Coupling at `T > 0` (`#31`, **Step 6b Phase 1**): synthetic `peaked` `TV = 0.00436` (`92.07%` vs `92.0%`) & `shifted` `TV = 0.00264` (`81.88%` vs `82.0%`) over `50k` draws; live `Qwen3.5-0.8B` `T = 0.8` (`rehearseCoupling.ts`, `busy 0.0632`, cal `0.9985–1.0028`) `moon 0.7968x` (`83.24%`), `week 0.7655x` (`86.39%`), `product 0.7104x` (`97.47%`), median `0.7655x` (`23.45%` faster), `T = 0` bit-identical |

### Performance Baselines

The next table records verified `0.0.1` throughput, memory, and evaluation wall-time baselines alongside `0.0.2+` targets and regression bars.

| Seam | `0.0.1` Measured Baseline | Root Non-Hardware Bottleneck | `0.0.2+` Target / Regression Bar |
| --- | --- | --- | --- |
| Vision `Encoder` (`640x480`, `0.8B`) | First token `9,330 ms` (`4.25x` Ollama `2.0–2.9 s`); `6,042 ms` CPU encode (`1,200` patches after GELU LUT) | CPU-only patch & attention loops | WebGPU `GraphicsEncoder` (`#23`, **Step 6b Phase 1**): Chromium Turing (`fallback: false`, `subgroups: true`, `f16: true`) `1,751.4 ms` median vs CPU (15 workers) `5,466.4 ms` (`3.12x` speedup, `cos 0.999997`, `0` steady `createBuffer` calls, `383.7 MiB` maxBuffer) |
| `Backward` (`Qwen3.5-0.8B`, `C = 64`) | CPU `Q8_0` `56.4 s/step`; WebGPU `9.68 s/step` at `1,051.8 MiB` peak; `65.0 MiB (68.16 MB)/block` sequential `S` | `O(C)` sequential DeltaNet state storage & memory-bound rank-1 recurrences | Step 8 Compact `WY` (`#34`) **shipped** (`GraphicsBackward.ts:6077-6412`): `M4` + Phases `1c–3` measured **`2,085.2 ms/step`** (`4.64x` speedup, `1,027.6 MiB` peak GPU, bit-identical losses `1.8519 -> 1.6505 -> 1.4680`); remaining `~2.1 s/step` comes from `52` per-layer `#record`/`batch.submit()` boundaries (`1 + L + 1 + L + 1 + 1`) |
| Prefix `DeltaState` cache (`0.8B`) | `19.3 MiB/slot` (`4` cached in `77.2 MiB`) | Uncompressed `F32` snapshots at rest | Resting `'F16'` `DeltaSnapshot` (`#32`, **Step 6b Phase 1**): `20,201,472 -> 10,100,736` snapshot B (`0.50x`, scheduler `81.99 MB -> 61.19 MB`), `maxRelReadError 0.0001918`, `100%` prefix-hit token parity, `F32` fallback past `DELTA_SNAPSHOT_MAX` / `NaN` / `Infinity` |
| Plain & Drafted Decode (`0.8B`/`135M`) | `0.8B` WebGPU `31.88 tok/s`, `B=8` `130.51 tok/s`; `135M` CPU `52.85 tok/s` (`3.10x–3.38x` slower than Ollama); drafted `0.908–1.054x` plain | Prefill slab contention (`ITL` spike) & `DeltaMixer.replay` cost on rejected drafts | `max(5%, 2 * spread)` release regression alarm (`FIRST_FLOOR 0.85`); `M_knee = 32` pacing (`#29`) |
| Memory & storage bandwidth | `2 GiB` GPU / `4 GiB` WASM32 ceiling; VRAM `336–1,800` vs RAM `40–90` vs OPFS `0.5–2.5 GB/s` | Synchronous stall on cold layer reads | `0.22`-residual 1-layer MoE lookahead + Hawkes-`GDSF` eviction (`#21`/`#27`) |
| Fixed Study / Gate duration | `compressed` `~19 min`, `recording` `~10 min`, `train` `studies` `~32 min`, `calibrate` `160` rows | Fixed-horizon exhaustive sweep without bad-candidate early abort | `@orkestrel/study` `#15` resumable groups + `e`-process early abort (`#20`) |

### Automated Release Snapshots

The table between the following markers renders from `studies/bottlenecks/*.json` through `studies/renderBottlenecks.ts`; each snapshot comes from `studies/collectBottlenecks.ts`. A cell shows the median with its spread, the share of the median between the lowest and highest run.

<!-- bottlenecks:begin -->

Each cell is the median of five runs on the host its snapshot names.

| Seam | Unit | 0.0.1 median (spread) | 0.0.2 median (spread) | 0.0.7 median (spread) | Busy median | Delta |
| --- | --- | --- | --- | --- | --- | --- |
| `smollm2.first` | ms | 114.9 (0.139) | 113.9 (0.135) | 167.1 (0.042) | 0.201 | +0.466 |
| `smollm2.decode` | tok/s | 46.0 (0.069) | 47.0 (0.053) | 55.4 (0.059) | 0.201 | +0.180 |
| `qwen.first` | ms | 548.5 (0.050) | 562.0 (0.024) | 759.8 (0.061) | 0.177 | +0.352 |
| `qwen.decode` | tok/s | 19.4 (0.034) | 19.5 (0.028) | 19.1 (0.055) | 0.177 | -0.022 |
| `batch.hits` | count | 3 (0.000) | 3 (0.000) | 3 (0.000) | 0.175 | +0.000 |
| `batch.bytes` | bytes | 2949120 (0.000) | 2949120 (0.000) | 2949120 (0.000) | 0.175 | +0.000 |
| `calibration.first` | ratio | 0.987 (0.219) | 0.963 (0.271) | 1.014 (0.066) | – | +0.053 |
| `qwen.prefill` | rows/s | – | 115.944 (0.067) | 92.195 (0.063) | 0.103 | -0.205 |
| `batch.gap.p50` | ms | – | 21.7 (0.209) | 17.1 (0.058) | 0.101 | -0.213 |
| `batch.gap.p95` | ms | – | 31.8 (0.042) | 32.4 (0.223) | 0.101 | +0.021 |
| `batch.stall.p50` | ms | – | 56.6 (0.144) | 56.4 (0.102) | 0.101 | -0.004 |
| `batch.stall.p95` | ms | – | 57.6 (0.090) | 59.7 (0.095) | 0.101 | +0.036 |

- `0.0.1` on `Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz x16 128GiB win32-x64` at commit `42f55acb` (2026-12-02); calibration inside `FIRST_BAND`.
- `0.0.2` on `Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz x16 128GiB win32-x64` at commit `4374c2c2` (2026-12-02); calibration inside `FIRST_BAND`.
- `0.0.7` on `Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz x16 128GiB win32-x64` at commit `2f3268f6` (2026-12-07); calibration inside `FIRST_BAND`.

<!-- bottlenecks:end -->

- `qwen.prefill` and `qwen.first` measure different spans. `prefill` is the rate of one prompt forward over its own rows, in rows per second, read from the `metric` event; `first` is the time from the start of the generation to its first token, in milliseconds, which adds sampling and the generator's start to the same forward. The two do not convert into each other.
- `busy` is the share of the host's CPU time that other processes used between a seam's two readings, with this collector's own process excluded. A `busy` near `0.08` means the host sat nearly idle beside the 15 workers.
- `batch.gap` is a decode-only step's time and `batch.stall` a step's time while a request prefilled beside decoding ones. Each run staggers three followers behind one decoding lead, so every run reads at least 2 stall values and `p50` and `p95` come from distinct samples.

## 2b. Post-`0.0.5` Performance & Bottleneck Ledger (Phases 0b–3, 2026-12-04–2026-12-05)

The following Phase 0b–3 measurements come from solo runs of `tests/services/ollama/performance.test.ts` and `tests/services/ollama/generation.test.ts` on the reference host (`i7-10700` + `GTX 1660 SUPER`, Chromium Turing WebGPU + Ollama native daemon), committed across `39823ba` through `793f0f6`.

### Throughput & Latency Progression (`0.0.1` -> `M4` -> `1c` -> `Phase 2 & 3`)

| Seam | `0.0.1` / Pre-`M4` | `M4` (`@orkestrel/wgsl@0.0.4`) | Phase `1c` (`#41`, `wgsl@0.0.5`) | Phase `2 & 3` (`#42`, `#29 3d`) | Net Gain |
| --- | --- | --- | --- | --- | --- |
| `Qwen3.5-0.8B Q8_0` WebGPU greedy (`fast`, `M = 1`) | `31.88 tok/s` | `36.44 tok/s` | `83.59 tok/s` (`select(1)`); `87.47 tok/s` (`perf`) | `96.11 tok/s` (`advance(4)` `bench`); `100.34 tok/s` (`perf`) | **`3.01x–3.15x` faster** (`0` steady `createBuffer`) |
| `Qwen3.5-0.8B Q8_0` WebGPU `strict: true` (`M = 1`) | `31.88 tok/s` | – | `39.52 tok/s` (`select(1)`) | `41.89 tok/s` (`advance(4)`), `40.88 tok/s` (`select(1)`) | **`1.31x` strict** (`0` ULP drift) |
| `SmolLM2-135M BF16` WebGPU (`fast` / `strict`) | `~60.8 tok/s` (`16.46 ms/tok`) | – | `173.23` / `118.33 tok/s` (`select(1)`) | `188.38` / `140.06 tok/s` (`advance(4)`) | **`3.10x` fast** (`32/32` exact match) |
| `Granite 3.1 MoE Q4_K_M` WebGPU (`fast` / `strict`) | `~30.2 tok/s` (`33.12 ms/tok`) | – | `100.36` / `76.85 tok/s` (decode-only `select(1)`) | `90.75` / `82.95 tok/s` (`advance(4)` end-to-end incl. 16-tok prefill vs `80.02` / `67.46` `select(1)`) | **`~3.3x` decode-only**; `32/32` exact match |
| `BatchScheduler B = 8` WebGPU (`Qwen3.5-0.8B Q8_0`) | `~24.7 tok/s` | – | `87.63 tok/s` (`1.26x` vs isolated) | `99.67 tok/s` vs `79.85 tok/s` isolated (`1.24x`) | **`4.04x` faster** (`tokensMatch: true`) |
| `GraphicsBackward` (`Qwen3.5-0.8B`, `C = 64`) | `9,680 ms/step` (`1,051.8 MiB`) | `2,098.5 ms/step` | `2,095.5 ms/step` | `2,085.2 ms/step` (`1,027.6 MiB`) | **`4.64x` faster**, bit-identical losses `1.8519 -> 1.6505 -> 1.4680` |
| `GraphicsEncoder` (`640x480`, `Qwen3.5`) | `6,042 ms` CPU (`0.0.1`) | `1,751.4 ms` (`0.0.3`/`0.0.4`) | `1,823.1 ms` | `1,804.1 ms` vs `5,640.4 ms` CPU (`3.13x`) | **`3.13x` over CPU**, `0` steady `createBuffer` |
| `SmolLM2-135M Q8_0` CPU decode (`15` workers) | `52.85 tok/s` (`3.10x–3.38x` Ollama) | – | – | `71.76 tok/s` (`perf`, first `99.2 ms`, 1024-tok prefill `2490.9 ms`); `84.35–91.01 tok/s` prompt medians (`79.85–93.33` rounds) vs Ollama (`1.892x–2.059x`), `q8_0`/`q6_K`/`q4_K_M` gates `67.45`/`65.34`/`61.39` | **Cut Ollama CPU gap by ~40%** (`3.1x–3.4x -> 1.89x–2.06x`) |
| `Qwen3.5-0.8B Q8_0` CPU prefill / judge (`15` workers) | `562.0 ms` first; `1,677.9 ms` judge | – | – | `23.26 tok/s` decode; `372.6 ms` judge p50 (`365.4 ms` min); prefill `1.379x` Ollama (from `2.357x`), decode `1.472x–1.528x`, drafted `1.220x–1.322x`; `B=8` `157.02 tok/s` vs `77.65` (`2.03x`) | **Judge `4.50x` faster**; `B=8` `2.03x` scaling |

### Active Non-Hardware Bottlenecks, Regressions & Empirically Closed Paths *(refreshed `2026-12-07` against `0.0.6`–`0.0.7`)*

1. **WebGPU `512`-tok prefill host/queue wait (`664.3 ms` vs `615.2 ms` pre-`M4`, `P5`) & MoE `128`-tok prefill:**
   - **Prefill coalescing status (`Speed Wave 3c`):** Adaptive prefill grouping `(k)` was dropped under its stop rule (`+1.46 ms` vs `>= 40 ms` bar; GPU `99.04%` busy post-`@orkestrel/wgsl@0.0.7`). `FORWARD_CHUNK = 320` and `fusePasses` `multiply.Q8_0.fast` `count <= 16` stay until long-context prefill opens.
   - **MoE `tile32` status (`Tri-Env Wave A`):** `expertBucket` + MoE `tile32` landed in `0.0.6`, lifting `Granite 3.1 MoE` `1B` to `137.34 tok/s` WebGPU (`5.764 ms/tok` pure decode on `@orkestrel/wgsl@0.0.7`); gathered expert-major `tile32` remains unbuilt for higher-`M` prefill/backward triggers.
2. **Greedy `GraphicsDrafter` (`53.71 tok/s`) trails unrolled `advance(4)` (`94.72–100.34 tok/s`) on technical prompts:**
   - Because `GraphicsDrafter` adds draft `propose` + target `verify` + conditional `restore` overhead on every draft round (`46.9%` greedy acceptance on the technical Phase 2 benchmark prompt), plain unrolled `advance(4)` wins handily at `T = 0`. `GraphicsDrafter` pays off where `advance(4)` cannot run: **coupled `T > 0` sampling** (`86.4%` acceptance at `count = 2` on `Qwen3.5-0.8B` `draft.gguf`), or when `count = 1–2` targets domain text with higher acceptance (`> 70%`).
3. **`BatchScheduler` WebGPU `B = 8` (`CLOSED` in `Speed Wave 3c`) & `B = 4` cliff (`CLOSED` in Wave `B1`, `21b647e`):**
   - `Speed Wave 3c` shipped `(i-1)` `.slots`/`slotsFast` (`432 -> 54` dispatches, `3.0x` slot GPU), `(i-2)` `array<vec4<f32>, 256>` `q80BatchTile` (`-25.5%` GEMV), and `(i-3)` `schedJsMs` reductions (`130.08 -> 36.14 ms`), lifting `Qwen3.5-0.8B` `B = 8` WebGPU to `146.11–159.22 tok/s` end-to-end (`384.58 tok/s` pure decode).
   - Wave `B1` (`TB-11a`, `21b647e`) shipped batched `multiply.{F32,BF16,Q8_0,Q4_K,Q6_K}.{fast,gateFast}` for `count` 1–16 under `!strict`, lifting WebGPU `SmolLM2-135M BF16` `B = 4` to `317.80 tok/s` (`+69.1%` vs `B0`) and `Granite 3.1 MoE 1B` `B = 4` to `124.71 tok/s` (`+24.0%`), alongside `Qwen3.5-0.8B` `B = 4` `144.97` / `B = 8` `214.87 tok/s` (`+25.0%`). `M_knee = 32` concurrency prefill pacing (`infer #29`) remains open behind measured inter-token stalls.
4. **CPU WASM 128-bit SIMD ceiling vs native AVX2+FMA & CPU vision (`CLOSED` for vision in `Wave G2`):**
   - Bounded worker busy-spin (`THREAD_SPIN_MS = 0.25`) + `Speed Wave 3a–3b` (`EXPONENTIAL_FAST` `f32x4`, hoisted `$gemv*`, `ThreadExecutor` tail-share) + `Wave G1` (`P1` fixed-arity dispatch + `P2` command ring + `copy`) lifted `SmolLM2-135M q8_0` to `123.59 tok/s` `M=1` / `287.38 tok/s` `B=8` and `Qwen3.5-0.8B` to `29.37 tok/s` `M=1` / `58.77 tok/s` `B=8`, while `Wave G2` cut `640x480` CPU vision `Encoder` from `4,578 ms` (`5,640.4 ms` pre-`3a`) to `2,307.94 ms` (`1.98x`, matching Ollama CPU `2,264 ms`).
5. **Multi-worker `DeltaMixer` Compact WY single-thread trap (`CLOSED` in Phase 3):**
   - Non-strict `DeltaMixer` Compact WY ran `128`-tok prefill on 1 calling thread (`1,677.9 ms` judge) instead of `15` workers (`372.6 ms` p50). Closed by gating Compact WY out when `executor.shared && context.module !== undefined`, restoring parallel `decay` + `recur`.
6. **`GraphicsBackward` (`CLOSED` skinny LoRA `Wave G3`; `52` submits deferred):**
   - `Wave G3` shipped skinny-`F32` LoRA GEMM (`skinnyMultiply` `3.47x`, `skinnyTranspose` `3.30x`), cutting `Qwen3.5-0.8B` `GraphicsBackward` clean wall from `2,099.4` to `1,737.37 ms/step` (`1,770.76 ms` GPU); static coalescing across the `52` `#record` / `batch.submit()` boundaries stays permanently `KILL` due to WDDM TDR risk.
7. **`#41` `dot4I8Packed` empirical stop (`CLOSED` `< 1.5x` whole-token GPU bar):**
   - Coalesced `u32` block-hoisted `fast` kernels (`multiply.fast`, `multiply.gateFast`, `expert.fast`, `expertGate.fast`, `routeFused`) outperformed `dot4I8Packed` after activation quantization + multi-pass overhead were included (`dp4aWithQuant`: `1.070x` `2048x1024`, `0.855x` `3584x1024`, implied `1.26x` `qwen35`, `1.18x` `granite3.1-moe`), so `dot4I8Packed` stayed stopped and only coalesced `fast` kernels shipped in Phase `1c`.

## 2c. Phase 4 (`Wave 2A`: `train #6`, `infer #25`, Live `train #16`) Measurements & Findings (2026-12-05)

Measured under solo `lane.js` in `@orkestrel/train` pinned to local `@orkestrel/wgsl@0.0.5` (`58bfd6d`) and Phase `0b–3` `@orkestrel/infer` (`3f6cb00`) tarballs on the reference host (`i7-10700` + `GTX 1660 SUPER`, Chromium Turing WebGPU + Ollama `tev1:0.8b` daemon):

1. **`InferJudge` `noul` result contract, `readout` prior bias, and cross-domain calibration behavior:**
   - `InferJudge` returns `{ form: 'noul', noul }` without `.probabilities` on `noul` questions (`choice`/`score` populate `.probabilities`). Consumers mapping `noul` to `{ true: noul, false: 1 - noul }` must validate finiteness before scoring.
   - Uncalibrated `InferJudge(readout: true)` on `FinQA` (`' consistent'` vs `' discrepant'`) collapsed toward majority/length prior bias (`0.50` uncalibrated on `base`/`clean`/`shuffled`, `0.515` on `raw`), addressed through disjoint train-side `fitCalibration` on a strictly 3-way company-disjoint `40`-row `cal-verify.jsonl` (`22` companies, `0` ticker, filing-group, or 13-word overlap against `87` fit companies and `27` sealed companies).
   - In `eval-a`, `Trainer` heads already fitted fold-0 Platt `fitCalibration` (`smollm2` `depth: 18`, `qwen35` `depth: 12`); elevated sealed Brier (`0.9997` on `smollm2` / `0.6562` on `qwen35`) came from cross-domain covariate shift (`berth+loan+lease` -> `shipment+permit`), not missing calibration.
2. **`FinQA` outside-data WebGPU LoRA pipeline (`train #6`) & `eval-c` (`infer #25(c)` — 3-way disjoint `87 / 22 / 27` companies, `200` sealed rows across `90` clusters):**
   - Committed `studies/finqa/results.json` telemetry: `clean` ran `167,391 ms` (`2,606.6 ms/step`, `1,299.3 ms` accumulate, `220.0 MiB` host-wide `nvidia-smi` delta), `raw` ran `165,649 ms` (`2,578.6 ms/step`, `195.0 MiB`), and `shuffled` ran `165,971 ms` (`2,584.7 ms/step`, `1,065.0 MiB` VRAM spike).
   - On generative `finqa-calc`, `clean` lifted `calcParseableRate` to `0.5833` (`14/24`) over `raw` (`0.2083`, `5/24`) and `base`/`shuffled` (`0.0833`, `2/24`), was the sole arm with non-zero `calcExactRate` (`0.0417`, `1/24` vs `0` elsewhere), eliminated `<think>` leaks (`0` vs `base` `0.9167`), and yielded the lowest verification calibration error (`ECE 0.0193` vs `0.0242` `base`, `0.0323` `raw`, `0.0347` `shuffled`).
   - On binary `finqa-verify` over unseen companies (`0.8B`, `rank = 8`, `64` steps), all arms sat within sampling noise near chance: `base` `0.510` (`AUC 0.4977`), `raw` `0.530` (`0.5479`), `clean` `0.535` (`0.5389`, `cleanVsRaw +0.005` `p = 1.0`, `cleanVsBase +0.025` `p = 0.515`, `cleanVsShuffled -0.025` `95% CI [-0.1154, +0.0543]` `p = 0.644`), `shuffled` `0.560` (`0.5700`), and Ollama `tev1:0.8b` `0.560` (`0.5814` AUC, `967.6 ms` p50, `cleanVsTev1 -0.025` `p = 0.725`). Identifies small-model multi-table arithmetic verification capacity and `~2.6 s/step` LoRA cost as the active bottlenecks.
3. **`eval-b` register-correction discrimination vs Ollama `tev1:0.8b` (`infer #25(b)`, `280` sealed rows, `68` corrections, `64` hard negatives):**
   - `smollm2-head` (`depth: 18`, `8.13 s` fit) achieved `f1 = 0.9778`, `auc = 0.9995`, **`hardNegativeFpr = 0`** (`0/64`), and **`11.9 ms` p50** (`115.9x` faster than Ollama `tev1:0.8b`: `f1 = 0.9855`, `auc = 1.0`, `hardNegativeFpr = 0.03125` `2/64`, `1,379.1 ms` p50; `smollm2HeadVsTev1 delta = -0.0036`, `95% CI [-0.0210, +0.0107]`, `p = 1.0`) and far ahead of `keyword-floor` (`f1 = 0.3188`, `hardNegativeFpr = 0.75` `48/64`).
   - `qwen35-head` (`depth: 12`, `18.57 s` fit) reached `auc = 1.0`, `hardNegativeFpr = 0`, `f1 = 0.9032` at `32.1 ms` p50 (`43.0x` faster than `tev1:0.8b`); `qwen35-lora-readout` (`64.16 s` LoRA fit, native raw `InferJudge(readout: true)` without `fitCalibration`) reached `f1 = 0.9510`, `auc = 0.9781`, `ECE = 0.0198`, `hardNegativeFpr = 0.1094` (`7/64`) at `617.0 ms` p50; `qwen35-lora-head` (Platt-calibrated inside `Trainer`, `ECE = 0.0399`) reached `auc = 1.0`, `hardNegativeFpr = 0`, `f1 = 0.7048` (`p = 0.0010` accuracy regression vs `tev1:0.8b`, `recall = 0.5441` at `0.5` cutoff from `14.3% -> 24.3%` class-prevalence and cross-domain score shift) at `35.1 ms` p50 (`39.3x` faster than `tev1:0.8b`); `shuffled-control` stayed at chance (`f1 = 0.3833`, `auc = 0.5308`). Overall head inference speedup vs `tev1:0.8b` is **`39.3x–115.9x`**; marginal `p('correction')` calibration on 7-class category judges (`tev1`, `qwen35-lora-readout`) accompanies 7-class argmax classification.
4. **Sealed `studies/records` head scaling (`eval-a`, `200` rows):**
   - `qwen35` head (`depth: 12`, CV `0.9539`, `11.21 s` fit) beat `smollm2` (`depth: 18`, CV `0.8128`, `4.09 s` fit) by `+0.165` accuracy (`0.665` vs `0.50`, `95% CI [+0.1199, +0.220]`, `p = 0.0010`) and `0.8545` vs `0.5974` AUC at `105.3 ms` vs `35.1 ms` (`35.05 ms`) WebGPU p50 (`339.8 ms` vs `103.6 ms` CPU-15 p50).
5. **Live `executeCheckedCorrection` (`train #16`, `2` rounds + `3` planted controls, live `fitRes.base` binding):**
   - Baseline sat at `valScore 0.3125`, `finalScore 0.25` (`verdict 0.50`, `reword 0`, `thinkLeak 0.0417`), and `permit` `N = 160` accuracy `0.50`.
   - Round 1 (`S_1`, `20` mixed `verdict`/`reword` prompts, `73` sampled, `15` admitted = `15` `verdict` + `0` `reword` -> `255` rows, `48` steps in `92.98 s` / `1,929.2 ms/step`, `156.0 MiB` host-wide VRAM delta) lifted `valScore` `+0.125` (`0.3125 -> 0.4375`) and flipped `+80` wrong permit items positive, while causing `18/160` negative keep-set flips (`rate 0.1125`), so `advanceFlipWager` (`alpha = 0.05`, `wagerBalance = 3.0007`) rejected promotion ahead of `executeCheckedCorrection`'s post-wager `limit = 0` check. Round 2 (`S_2`, `70` sampled, `15` admitted = `15` `verdict` + `0` `reword`, `92.70 s` / `1,923.2 ms/step`, `147.0 MiB` host-wide VRAM delta, `valScore = 0.25`, `80/160` negative flips, `wagerBalance = 4.2376`) also rejected, retaining `0/160` negative keep-set regressions (`promotions: 0`) and passing `3/3` planted controls (`wager-flips-rejection`, `binding-mismatch-refusal` `BINDING`, `empty-batch-stop` `empty`). Confirms small incremental LoRA updates (`48` steps on self-taught verdict rows with zero passing reword candidates) shift adjacent decision boundaries without keep-set replay constraints or head recalibration.

## 2d. Speed Wave 3, Tri-Environment Waves A–G, & Phase 6 (`0.0.6`–`0.0.7`, `2026-12-06`–`2026-12-07`)

Measured across `@orkestrel/wgsl@^0.0.7` (`df7a311`/`189e07f`), `@orkestrel/infer@0.0.6`–`0.0.7` (`ca170e0`, `793f0f6`), and `@orkestrel/train@0.0.6`–`0.0.7` (`e8f2eeb`, `1805776`) on the reference host (`i7-10700` + `GTX 1660 SUPER`, `15` Node workers, Chromium Turing WebGPU):

- **CPU (`15` workers, `strict: false`):** `SmolLM2-135M q8_0` `123.59 tok/s` `M = 1` (`8.091 ms/tok`), `287.38 tok/s` `B = 8`; `SmolLM2-135M q4_K_M` `117.20 tok/s` (`Speed Wave 3b`); `Qwen3.5-0.8B q8_0` `29.37 tok/s` `M = 1`, `58.77 tok/s` `B = 8`; `Granite 3.1 MoE 1B q4_K_M` `58.24 tok/s` `M = 1` (`325.1 ms` prefill); vision `Encoder` (`640x480`) `4,578 -> 2,307.94 ms` (`1.98x`, Ollama CPU `2,264 ms`, `0` relaxed opcodes, identical `ImageEmbedding.digest`).
- **WebGPU (`@orkestrel/wgsl@^0.0.7` + `Speed Wave 3c` + `Wave G3`):** `Qwen3.5-0.8B q8_0` `M = 1` `110.74 tok/s`, `B = 8` `146.11–159.22 tok/s` end-to-end (`384.58 tok/s` pure decode, `0`-ULP strict exactness); `SmolLM2-135M BF16` `243.82 tok/s`; `Granite 3.1 MoE 1B` `137.34 tok/s`; `GraphicsEncoder` `1,451.9 ms`; `GraphicsBackward` (`Qwen3.5-0.8B` `L = 256, K = 64, r = 8`) `2,099.4 -> 1,737.37 ms/step` clean wall (`1,770.76 ms` GPU, `skinnyMultiply` `3.47x`, `skinnyTranspose` `3.30x`, strict `0` mismatches, fast `lossRel = 0`, `relL2 = 1.93e-7`).
- **Phase `6` (`Wave 3A` & `Wave 3B` / `train #7`, `train/studies/{rewrite,preference}/results.json`):** `F*` (`plain` + `prose:reasons:sentence`) `40/40` `shipmentReword`, `108/160` `permit` (`0/160` neg flips vs base), `15/16` `basePrompts`, `25/40` `shipmentVerdict` (`15/240` neg flips vs base); `judge` `40/40` (`ece 0.039484`); standalone `simpo` (`P*`) `31/40` (`0.775`) vs `12/40` `base` & `12/40` `simpo-shuffled` (`p = 0.000999`, `0/240` standalone flips); `exact-stack` (`F* + simpo@1`) `0/240` neg flips vs `F*`, `113/160` `permit`, `0/40` pair agreement (`task-30359`: `F*` and `P*` already `96.5%`–`99.8%` orthogonal in weight space, so weight-space thin-QR projection did not remove functional `pvNeg = 1` drift and `#11` orthogonalization stayed unshipped with `preference-15/16/18/20` at `owed 11`).
- **Open & Recently Closed Track B bottlenecks (`Waves B0–B2`, `2026-12-07`):**
  - `studies/bottlenecks/0.0.7.json` captured in `B0` (`calibration.inside: true`, `1.0138`, `smollm2.decode` `55.44 tok/s`, `qwen.decode` `19.12 tok/s`, `qwen.prefill` `92.19 rows/s`, `batch.gap.p50` `17.08 ms`, `batch.stall.p50` `56.41 ms`).
  - `TB-11a` (`B = 4` WebGPU cliff) closed locally in Wave `B1` (`21b647e`: `SmolLM2-135M BF16` `B=4` `317.80 tok/s` `+69.1%`, `Granite 1B` `B=4` `124.71 tok/s` `+24.0%`, `Qwen3.5-0.8B` `B=4` `144.97` / `B=8` `214.87 tok/s`), and `Gap G1` schema mask cache closed with a `288.48 ms` hit saving.
  - `executeCheckedCorrection` (`promotions=1`, `sFinal` verdict `0.50 -> 1.0`, `permit` `+59/-0`, sealed `studies/holdout/` `0/360` negative flips) and `#11` composition (`TB-18b` settled on 2 separate adapters, retiring `preference-15/16/18/20` to `out`) plus frozen-weight `calibrateHead` (`weightsPreserved=true`) closed locally in Wave `B2` (`@orkestrel/train` `b8bf13b`).
  - Solo `GraphicsBackward` (`Qwen3.5-0.8B`, `L = 256, K = 64, r = 8`) measured `stepMedianMs = 1,753.265 ms` (against recorded `deltaRecurBwd.wySolve` `34.189 ms` = `1.95% <= 5%` trigger) -> **`W13` `TRSV` stays deferred (`NO-GO`)**.
  - **Open:** `FinQA` small-model binary verify ceiling (`0.535`), `M_knee = 32` prefill pacing (`#29`), and `@orkestrel/infer` `#26` HF Safetensors loader (`Wave B3`, active).

## 3. Settled Empirical `KILL`s & Regression Escalation Rule

- **Never re-probe without a domain shift:** Head-wide `U_256` Hadamard KV (crest inflation on i.i.d. Gaussian blocks), Riemannian `ScaledGD` LoRA (`AdamW` already normalizes coordinate scaling), Kahan 2-`BF16` overlay (`F32` exact + `BF16 SR` suffice), and `Muon` on anisotropic `<10M` scratch micro-models (`13.9x` worse loss than `AdamW`).
- **Release regression rule:** Every release checks medians across five runs on the matching host key inside `studies/bottlenecks/`. Any speed regression worse than `max(5%, 2 * spread)` flags the orchestrator for a settle-or-fix ruling; any moved sealed digest or excess negative flip fails hard.
