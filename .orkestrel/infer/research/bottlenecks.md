# Quality & Performance Bottleneck Ledger (`.orkestrel/infer/research/bottlenecks.md`)

Living non-hardware quality, performance, and regression record for `@orkestrel/infer` and `@orkestrel/train`, seeded with verified Step 1–4 baselines and governed by the opt-in `metric` event contract (`ROADMAP.md` `#30`, `../train/ROADMAP.md` `#21`). The ledger sits at `.orkestrel/infer/research/bottlenecks.md` since Step 6a Phase 1 (2026-12-02).

## 1. Zero-Overhead Telemetry Architecture (`infer` `#30`, `train` `#21`)

- **Hot-path contract (`infer` owns types; `train` adds training names):** Emit an opt-in `metric` event on the existing `@orkestrel/emitter` of `Backbone` and `BatchScheduler` (`on: { metric(name, value) {} }`, typed `readonly metric: readonly [name: InferMetricName, value: number]`, with `TrainMetricName` for `@orkestrel/train`), gated by `emitter.count('metric') > 0` so the off path costs one branch `< 1 ns`. `trace` stays exclusive to causal attribution in `@orkestrel/train` `traceHead` and `traceSections`. Closed metric union with fixed unit per name — zero event objects, prompt strings, token ids, filesystem paths, kernel/WGSL-loop instrumentation, or extra GPU readbacks (`GraphicsBackward` already reads back `(loss, count, normSq)` in 12 bytes).
- **Concurrent load pin & host key:** Releases record the median of five runs plus spread into `studies/bottlenecks/<version>.json` alongside host key, CPU busy share, free RAM (`@orkestrel/test/server` `#17`), and `FIRST_BAND` `[0.8, 1.25]` calibration, then render this ledger deterministically through committed rendering helpers with zero banned prose words.
- **Zero-overhead proof (`@orkestrel/probe`):** Sealed parity digests stay bit-identical with a `metric` listener attached vs absent, the `interleave.js` readings put off-path decode at `+1.16%`, inside the `1.34%` noise floor of identical sides, and on-path decode at `+1.60%`, within the `<= 2%` bar, and every declared metric name fires at least once in a tiny fixture (a deleted `metric` emission fails the probe).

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
| Prefix `DeltaState` cache (`0.8B`) | `19.3 MiB/slot` (`4` cached in `77.2 MiB`) | Uncompressed `F32` snapshots at rest | Resting `'F16'` `DeltaSnapshot` (`#32`, **Step 6b Phase 1**): `20,201,472 -> 10,100,736` snapshot B (`0.50x`, scheduler `81.99 MB -> 61.19 MB`), `maxRelReadError 0.0001918`, `100%` prefix-hit token parity, `F32` fallback above `DELTA_SNAPSHOT_MAX` / `NaN` / `Infinity` |
| Plain & Drafted Decode (`0.8B`/`135M`) | `0.8B` WebGPU `31.88 tok/s`, `B=8` `130.51 tok/s`; `135M` CPU `52.85 tok/s` (`3.10x–3.38x` slower than Ollama); drafted `0.908–1.054x` plain | Prefill slab contention (`ITL` spike) & `DeltaMixer.replay` cost on rejected drafts | `max(5%, 2 * spread)` release regression alarm (`FIRST_FLOOR 0.85`); `M_knee = 32` pacing (`#29`) |
| Memory & storage bandwidth | `2 GiB` GPU / `4 GiB` WASM32 ceiling; VRAM `336–1,800` vs RAM `40–90` vs OPFS `0.5–2.5 GB/s` | Synchronous stall on cold layer reads | `0.22`-residual 1-layer MoE lookahead + Hawkes-`GDSF` eviction (`#21`/`#27`) |
| Fixed Study / Gate duration | `compressed` `~19 min`, `recording` `~10 min`, `train` `studies` `~32 min`, `calibrate` `160` rows | Fixed-horizon exhaustive sweep without bad-candidate early abort | `@orkestrel/study` `#15` resumable groups + `e`-process early abort (`#20`) |

### Automated Release Snapshots

The table between the following markers renders from `studies/bottlenecks/*.json` through `studies/renderBottlenecks.ts`; each snapshot comes from `studies/collectBottlenecks.ts`. A cell shows the median with its spread, the share of the median between the lowest and highest run.

<!-- bottlenecks:begin -->

Each cell is the median of five runs on the host its snapshot names.

| Seam | Unit | 0.0.1 median (spread) | 0.0.2 median (spread) | Busy median | Delta |
| --- | --- | --- | --- | --- | --- |
| `smollm2.first` | ms | 114.9 (0.139) | 113.9 (0.135) | 0.088 | -0.008 |
| `smollm2.decode` | tok/s | 46.0 (0.069) | 47.0 (0.053) | 0.088 | +0.021 |
| `qwen.first` | ms | 548.5 (0.050) | 562.0 (0.024) | 0.078 | +0.025 |
| `qwen.decode` | tok/s | 19.4 (0.034) | 19.5 (0.028) | 0.078 | +0.010 |
| `batch.hits` | count | 3 (0.000) | 3 (0.000) | 0.083 | +0.000 |
| `batch.bytes` | bytes | 2949120 (0.000) | 2949120 (0.000) | 0.083 | +0.000 |
| `calibration.first` | ratio | 0.987 (0.219) | 0.963 (0.271) | – | -0.025 |
| `qwen.prefill` | rows/s | – | 115.944 (0.067) | 0.090 | – |
| `batch.gap.p50` | ms | – | 21.7 (0.209) | 0.077 | – |
| `batch.gap.p95` | ms | – | 31.8 (0.042) | 0.077 | – |
| `batch.stall.p50` | ms | – | 56.6 (0.144) | 0.077 | – |
| `batch.stall.p95` | ms | – | 57.6 (0.090) | 0.077 | – |

- `0.0.1` on `Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz x16 128GiB win32-x64` at commit `42f55acb` (2026-12-02); calibration inside `FIRST_BAND`.
- `0.0.2` on `Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz x16 128GiB win32-x64` at commit `4374c2c2` (2026-12-02); calibration inside `FIRST_BAND`.

<!-- bottlenecks:end -->

- `qwen.prefill` and `qwen.first` measure different spans. `prefill` is the rate of one prompt forward over its own rows, in rows per second, read from the `metric` event; `first` is the time from the start of the generation to its first token, in milliseconds, which adds sampling and the generator's start to the same forward. The two do not convert into each other.
- `busy` is the share of the host's CPU time that other processes used between a seam's two readings, with this collector's own process excluded. A `busy` near `0.08` means the host sat nearly idle beside the 15 workers.
- `batch.gap` is a decode-only step's time and `batch.stall` a step's time while a request prefilled beside decoding ones. Each run staggers three followers behind one decoding lead, so every run reads at least 2 stall values and `p50` and `p95` come from distinct samples.

## 2b. Post-`0.0.5` Performance & Bottleneck Ledger (Phases 0b–3, 2026-12-04–2026-12-05)

All Phase 0b–3 measurements below come from `tmp/runs/perf-1c-bench.json`, `tmp/runs/perf-phase2-bench.json`, `tmp/runs/perf-41-dp4a-probe.json`, and solo `tests/services/ollama/performance.test.ts` + `generation.test.ts` runs on the reference host (`i7-10700` + `GTX 1660 SUPER`, Chromium Turing WebGPU + Ollama native daemon).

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

### Active Non-Hardware Bottlenecks, Regressions & Empirically Closed Paths

1. **WebGPU `512`-tok prefill host/queue wait (`664.3 ms` vs `615.2 ms` pre-`M4`, `P5`) & MoE `128`-tok prefill (`381.9 ms` `#40`):**
   - `FORWARD_CHUNK = 320` yields `size = max(1, floor(320 / count)) = 1` block per flush in `computePassSubmissions`, triggering `~48` `WGSLBatch.flush()` -> `queue.submit()` + 2-error-scope round-trips per `512`-tok prefill (`P5`: `48` `submitCalls`, `100` `scopePushCalls`). In addition, `fusePasses` restricts `multiply.Q8_0.fast` to `1 <= count <= 16`, leaving `prefill512` `fast` (`669.3 ms`) essentially tied with `strict` (`647.6 ms`). Separately, `Granite 3.1 MoE` `128`-tok prefill sits at `381.9 ms` (`fast`) / `452.3 ms` (`strict`) because gathered expert-major `tile32` GEMM remains deferred under `#40`. Both sit comfortably under existing gates and wait for long-context / MoE prefill triggers.
2. **Greedy `GraphicsDrafter` (`53.71 tok/s`) trails unrolled `advance(4)` (`94.72–100.34 tok/s`) on technical prompts:**
   - Because `GraphicsDrafter` adds draft `propose` + target `verify` + conditional `restore` overhead on every draft round (`46.9%` greedy acceptance on the technical Phase 2 benchmark prompt), plain unrolled `advance(4)` wins handily at `T = 0`. `GraphicsDrafter` pays off where `advance(4)` cannot run: **coupled `T > 0` sampling** (`86.4%` acceptance at `count = 2` on `Qwen3.5-0.8B` `draft.gguf`), or when `count = 1–2` targets domain text with higher acceptance (`> 70%`).
3. **`BatchScheduler B = 8` WebGPU `1.24x` scaling (`99.67` vs `79.85 tok/s`, and `B = 4` `44.6 tok/s` cliff):**
   - `lane-prof-b8-kern.log` isolates `50.421 ms/step` (`651` dispatches) to two exact causes: (a) `multiply.Q8_0.fast` (`28.404 ms` / `56.3%`, with the `248,320x1024` LM head alone taking `12.154 ms` at `31,040` WGs because `loadActTile` writes stride-32 shared memory with 4-way bank conflicts and runs 8 sequential `writeRow` reductions), and (b) `recur.slot` (`144` dispatches, `12.864 ms` / `25.5%` running 8 single-slot passes per DeltaNet layer instead of slot-batched kernels). `lane-prof-sweep.log` also flags a `B = 4` drop (`44.6 tok/s`, `89.68 ms` vs `B = 2` `81.25 tok/s`) where `PASS_GEMM_MIN = 4` engages. (Does not affect single-stream `Wave 2A` / `Wave 3A–3B`; domain-triggered under `#29` concurrency.)
4. **CPU WASM 128-bit SIMD ceiling vs native AVX2+FMA (`SmolLM2-135M` `1.89x–2.06x`, `Qwen3.5` `1.47x–1.53x` Ollama CPU):**
   - Bounded worker busy-spin (`THREAD_SPIN_MS = 0.25`) + per-worker wake slots + adaptive core pinning removed roughly half of the CPU gap on `SmolLM2-135M`, leaving WASM's fixed `128-bit` `v128` vector width (versus AVX2 `256-bit` + hardware FMA) as the primary remaining CPU throughput floor.
5. **Multi-worker `DeltaMixer` Compact WY single-thread trap (fixed in Phase 3):**
   - Non-strict `DeltaMixer` Compact WY ran `128`-tok prefill on 1 calling thread (`1,677.9 ms` judge) instead of `15` workers (`372.6 ms` p50). Closed by gating Compact WY out when `executor.shared && context.module !== undefined`, restoring parallel `decay` + `recur`.
6. **`GraphicsBackward` `52` submit boundaries (`2,085.2 ms/step`, domain-triggered under `Wave 3B` / `train`):**
   - Remaining backward wall time stems from `1 + L + 1 + L + 1 + 1 = 52` separate `#record` -> `batch.submit()` boundaries per `Qwen3.5-0.8B` step (`L = 24`); non-blocking for `Wave 2A` (`~67–84 s` per 32–40 step `Finetuner` run).
7. **`#41` `dot4I8Packed` empirical stop (`1.26x` / `1.18x < 1.5x` whole-token GPU bar):**
   - Coalesced `u32` block-hoisted `fast` kernels (`multiply.fast`, `multiply.gateFast`, `expert.fast`, `expertGate.fast`, `routeFused`) outperformed `dot4I8Packed` once activation quantization + multi-pass overhead were included (`dp4aWithQuant`: `1.070x` `2048x1024`, `0.855x` `3584x1024`, implied `1.26x` `qwen35`, `1.18x` `granite3.1-moe`), so `dot4I8Packed` stayed stopped and only coalesced `fast` kernels shipped in Phase `1c`.

## 3. Settled Empirical `KILL`s & Regression Escalation Rule

- **Never re-probe without a domain shift:** Head-wide `U_256` Hadamard KV (crest inflation on i.i.d. Gaussian blocks), Riemannian `ScaledGD` LoRA (`AdamW` already normalizes coordinate scaling), Kahan 2-`BF16` overlay (`F32` exact + `BF16 SR` suffice), and `Muon` on anisotropic `<10M` scratch micro-models (`13.9x` worse loss than `AdamW`).
- **Release regression rule:** Every release checks medians across five runs on the matching host key inside `studies/bottlenecks/`. Any speed regression worse than `max(5%, 2 * spread)` flags the orchestrator for a settle-or-fix ruling; any moved sealed digest or excess negative flip fails hard.
