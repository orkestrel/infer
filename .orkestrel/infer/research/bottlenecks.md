# Quality & Performance Bottleneck Ledger (`.orkestrel/infer/research/bottlenecks.md`)

Living non-hardware quality, performance, and regression record for `@orkestrel/infer` and `@orkestrel/train`, seeded with verified Step 1–4 baselines and governed by the opt-in `metric` event contract (`ROADMAP.md` `#30`, `../train/ROADMAP.md` `#21`). The ledger sits at `.orkestrel/infer/research/bottlenecks.md` since Step 6a Phase 1 (2026-12-02).

## 1. Zero-Overhead Telemetry Architecture (`infer` `#30`, `train` `#21`)

- **Hot-path contract (`infer` owns types; `train` adds training names):** Emit an opt-in `metric` event on the existing `@orkestrel/emitter` of `Backbone` and `BatchScheduler` (`on: { metric(name, value) {} }`, typed `readonly metric: readonly [name: InferMetricName, value: number]`, with `TrainMetricName` for `@orkestrel/train`), gated by `emitter.count('metric') > 0` so the off path costs one branch `< 1 ns`. `trace` stays exclusive to causal attribution in `@orkestrel/train` `traceHead` and `traceSections`. Closed metric union with fixed unit per name — zero event objects, prompt strings, token ids, filesystem paths, kernel/WGSL-loop instrumentation, or extra GPU readbacks (`GraphicsBackward` already reads back `(loss, count, normSq)` in 12 bytes).
- **Concurrent load pin & host key:** Workers aggregate locally and attach summaries onto replies they already send. Releases record the median of five runs plus spread into `studies/bottlenecks/<version>.json` alongside host key, CPU busy share, free RAM (`@orkestrel/test/server` `#17`), and `FIRST_BAND` `[0.8, 1.25]` calibration, then render this ledger deterministically through committed rendering helpers with zero banned prose words.
- **Zero-overhead proof (`@orkestrel/probe`):** Sealed parity digests stay bit-identical with a `metric` listener attached vs absent, off-path decode stays within `[0.995, 1.005]` of the prior commit (`<= 2%` on-path cost), and every declared metric name fires at least once in a tiny fixture (a deleted `metric` emission fails the probe).

The table below separates the two collection tiers (`src/` boundary events and `studies/` quality readings).

| Tier | Collection Surface | Tracked Metrics & Units |
| --- | --- | --- |
| Runtime | `src/` boundaries (opt-in `metric` event on `Backbone`, `BatchScheduler`, and `Finetuner`) plus public surfaces already reused | `INFER_METRICS`: `first` (`ms`), `prefill` (`rows/s`), `decode`, `draft`, `restore`, `gap`, `stall` (`ms`); `TRAIN_METRICS`: `step`, `accumulate`, `update`, `rotation` (`ms`); reused: `BatchScheduler.stats()` (`hits`, `misses`, `bytes`), the `evict` event, `GenerationResult.drafter` (`accepted`, `generated`), `Encoder.encode()` call time (`ms`). |
| Quality | `studies/` over public exports | Held `ECE`, `Brier`, Platt & Venn–Abers `[p_0, p_1]` ambiguity `width`; `countFlips` `negative`, Ville `e`-value, rows read; draft top-32 entropy `H` & varentropy `V`; Empirical Fisher `F`, mean-norm `M`, cancellation `M/(N*F)`; `diffWeights` spectral norm, `SVHT` rank, intruder residual angle; quantization `cos`, logit MSE, token differences. |

## 2. Step 4 (`0.0.1`) Non-Hardware Baselines (`485abdae` / `train` `5a2d038`)

Every figure below comes from committed Step 1–4 logs (`plan.md`, `guides/train.md`, `ledger.md`, `finetune-and-perf.md`, `ssd-paging.md`). The first automated `studies/bottlenecks/0.0.1.json` snapshot commits right after Step 5 publishes.

### Quality Baselines

The table below records verified `0.0.1` model quality, calibration, quantization, and adaptation baselines alongside active `0.0.2+` targets.

| Seam | `0.0.1` Measured Baseline | Root Non-Hardware Bottleneck | `0.0.2+` Target / Trigger |
| --- | --- | --- | --- |
| `SmolLM2-135M` zero-CoT inequality | Floor `0.50` (`parseable 1.00`, `Head 0.85`, reword `0.7685`) | Smooth `SiLU` width limit on sharp threshold rules in small models | `Safe [3/2]` Padé rational arm in `<10M` scratch (`train` `#15`); Step 7 self-correction (`#16`) |
| `SmolLM2-135M` `BF16` LISA vs LoRA | LISA reword `0.603` (`13/16` prompts) vs LoRA `0.670` (`16/16`) | Sub-ULP update erasure under `BF16` RNE compaction (`cos 0.679` vs `F32`) | Seeded `BF16` `SR` (`#33`, `train` `#18`): reword `>= 0.650`, `>= 15/16` prompts |
| `Qwen3.5-0.8B` `LoRA` / `Q8_0` section | Unified `LoRA` `0.975/0.828` (`+78/-0`), `Q8_0` section `0.975/0.752` (`+66/-0`) | Opposite-polarity cancellation in mean-grad `traceSections`; `<0.5%` section RTN loss | Empirical Fisher `traceSections` (`train` `#19`) & opt-in `Q8_0` `SR` (`#18`) |
| `calibrateAdapter` & `Head` | Score `0.1573 -> 0.6379` (`+11/-0`), fixed `160` rows | Slow `2k`-Adam parametric fit; no ambiguity width; no early bad-scale reject | Betting `e`-process early-reject (`<= 40` rows at `0.15`) + Venn–Abers width (`#20`) |
| Quantized vs `F32` decode & `mergeGGUF` | `120` (`q8_0`), `156` (`q6_K`), `145` (`q4_K_M`) diffs (`9` outside top-5); `mergeGGUF` `cos >= 0.99907` | RoPE channel outliers when compressing KV past `Q8_0` | Track B `U_32` `'Q4_0'` KV (`#35`) on KV memory budget trigger |
| `Drafter` acceptance at `T > 0` | Greedy proposal vs independent draw collapses acceptance (`33.6%` modeled at `T = 0.8`) | Uncoupled `Backbone.#walk` sampling rejects matching draft tokens | Maximal Coupling at `T > 0` (`#31`) -> `1 - TV` acceptance |

### Performance Baselines

The table below records verified `0.0.1` throughput, memory, and evaluation wall-time baselines alongside `0.0.2+` targets and regression bars.

| Seam | `0.0.1` Measured Baseline | Root Non-Hardware Bottleneck | `0.0.2+` Target / Regression Bar |
| --- | --- | --- | --- |
| Vision `Encoder` (`640x480`, `0.8B`) | First token `9,330 ms` (`4.25x` Ollama `2.0–2.9 s`); `6,042 ms` CPU encode (`1,200` patches after GELU LUT) | CPU-only patch & attention loops | Step 6 WGSL WebGPU Vision `Encoder` (`#23`), measured under `#30` |
| `Backward` (`Qwen3.5-0.8B`, `C = 64`) | CPU `Q8_0` `56.4 s/step`; WebGPU `9.68 s/step` at `1,051.8 MiB` peak; `65.0 MiB (68.16 MB)/block` sequential `S` | `O(C)` sequential DeltaNet state storage & memory-bound rank-1 recurrences | Step 8 Compact `WY` (`#34`), rehearsal `GO` 2026-12-02: WebGPU 1-block `15.6 ms` -> `3.2 ms` median (`79.5%`, gate `>= 15%`); CPU `390.5525 ms` -> `117.4783 ms`; scratch `65.5625 MiB (68.747264 MB)` -> `3.265625 MiB (3.424256 MB)` = `5.92%` of peak (gate `>= 10%` missed); parity `<= 9.8e-7` both regimes, naive quotient `79,872` non-finite at `Lambda = -256` |
| Prefix `DeltaState` cache (`0.8B`) | `19.3 MiB/slot` (`4` cached in `77.2 MiB`) | Uncompressed `F32` snapshots at rest | Step 6 resting `F16` snapshot (`#32`): `<= 0.52x` bytes (`9.65 MiB`), err `<= 5e-4` |
| Plain & Drafted Decode (`0.8B`/`135M`) | `0.8B` WebGPU `31.88 tok/s`, `B=8` `130.51 tok/s`; `135M` CPU `52.85 tok/s` (`3.10x–3.38x` slower than Ollama); drafted `0.908–1.054x` plain | Prefill slab contention (`ITL` spike) & `DeltaMixer.replay` cost on rejected drafts | `max(5%, 2 * spread)` release regression alarm (`FIRST_FLOOR 0.85`); `M_knee = 32` pacing (`#29`) |
| Memory & storage bandwidth | `2 GiB` GPU / `4 GiB` WASM32 ceiling; VRAM `336–1,800` vs RAM `40–90` vs OPFS `0.5–2.5 GB/s` | Synchronous stall on cold layer reads | `0.22`-residual 1-layer MoE lookahead + Hawkes-`GDSF` eviction (`#21`/`#27`) |
| Fixed Study / Gate duration | `compressed` `~19 min`, `recording` `~10 min`, `train` `studies` `~32 min`, `calibrate` `160` rows | Fixed-horizon exhaustive sweep without bad-candidate early abort | `@orkestrel/study` `#15` resumable groups + `e`-process early abort (`#20`) |

### Automated Release Snapshots

The table between the following markers renders from `studies/bottlenecks/*.json` through `studies/renderBottlenecks.ts`; each snapshot comes from `studies/collectBottlenecks.ts`. A cell shows the median with its spread, the share of the median between the lowest and highest run.

<!-- bottlenecks:begin -->

Each cell is the median of five runs on the host its snapshot names.

| Seam | Unit | 0.0.1 median (spread) | 0.0.2 median (spread) | Busy median | Delta |
| --- | --- | --- | --- | --- | --- |
| `smollm2.first` | ms | 114.9 (0.139) | 114.2 (0.170) | 0.380 | -0.006 |
| `smollm2.decode` | tok/s | 46.0 (0.069) | 47.3 (0.045) | 0.380 | +0.029 |
| `qwen.first` | ms | 548.5 (0.050) | 532.9 (0.107) | 0.464 | -0.028 |
| `qwen.decode` | tok/s | 19.4 (0.034) | 19.1 (0.031) | 0.464 | -0.013 |
| `batch.hits` | count | 3 (0.000) | 3 (0.000) | 0.489 | +0.000 |
| `batch.bytes` | bytes | 2949120 (0.000) | 2949120 (0.000) | 0.489 | +0.000 |
| `calibration.first` | ratio | 0.987 (0.219) | 1.029 (0.057) | – | +0.043 |
| `qwen.prefill` | rows/s | – | 107.123 (0.043) | 0.645 | – |
| `batch.gap.p50` | ms | – | 31.1 (0.076) | 0.553 | – |
| `batch.gap.p95` | ms | – | 35.9 (0.054) | 0.553 | – |
| `batch.stall.p50` | ms | – | 106.9 (0.170) | 0.553 | – |
| `batch.stall.p95` | ms | – | 106.9 (0.170) | 0.553 | – |

- `0.0.1` on `Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz x16 128GiB win32-x64` at commit `42f55acb` (2026-12-02); calibration inside `FIRST_BAND`.
- `0.0.2` on `Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz x16 128GiB win32-x64` at commit `6efb335b` (2026-12-02); calibration inside `FIRST_BAND`.

<!-- bottlenecks:end -->

## 3. Settled Empirical `KILL`s & Regression Escalation Rule

- **Never re-probe without a domain shift:** Head-wide `U_256` Hadamard KV (crest inflation on i.i.d. Gaussian blocks), Riemannian `ScaledGD` LoRA (`AdamW` already normalizes coordinate scaling), Kahan 2-`BF16` overlay (`F32` exact + `BF16 SR` suffice), and `Muon` on anisotropic `<10M` scratch micro-models (`13.9x` worse loss than `AdamW`).
- **Release regression rule:** Every release checks medians across five runs on the matching host key inside `studies/bottlenecks/`. Any speed regression worse than `max(5%, 2 * spread)` flags the orchestrator for a settle-or-fix ruling; any moved sealed digest or excess negative flip fails hard.
