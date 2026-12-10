# Neuro-Symbolic Internal Integration: Decode Seam, In-Layer Architecture, and Companion Package Audit

Read and synthesized across `2026-12-06` and `2026-12-07`, at the user's direction: exploring low-level, internal-to-the-model and runtime-synchronous ways to integrate `@orkestrel/interpret` and `@orkestrel/reason` with `@orkestrel/infer` and `@orkestrel/train` (MoE routing, loopback/looped strategies, thinking vs reasoning spans, in-layer symbolic architectures, and `@orkestrel/infer` TS/WASM/WGSL performance transfer). Nothing in `src/` was modified, trained, or built; every measurement, line reference, and defect claim comes directly from inspected source files, sibling research records, `@orkestrel/interpret@0.0.34`, `@orkestrel/reason@0.0.24`, and conversation [Continue Orkestrel Decision Model Project](conversation://5febd510-5f8f-4a42-b5ca-7ae1625ff6a7) (`30,273` steps).

Two independent blind cross-family deep-design rounds (`Claude Fable 5.2` + `Gemini 4 Neon`, seated as `Gemini 4 Carbon`'s mandated fallback per `scaffold/.agents/orchestration/engines.md:35` because Carbon / `/swarm` / `agy` CLI was unavailable on this host session) were consulted:

- **Round 1 (Runtime & Decode-Seam Integration):** `Claude Fable 5.2` (live `claude -p --model fable`, sessions `5779771b-6768-4388-80cd-b3d233aa6d8b` v1 and `38703d86-3b51-4ae1-8474-b52cd8a95d0b` v2) + `Gemini 4 Neon` (`pro` subagent).
- **Round 2 (Final Word on In-Layer Concepts, Waived Interop for Custom Models, & Performance Transfer):** `Claude Fable 5.2` (live, session `6b9ed6dc-1991-4e5f-87db-cc9dfa83173f`) + `Gemini 4 Neon` (`pro` subagent).

---

## 1. Executive Ruling & Compatibility Contract

**Core architectural law (converged independently by both lanes):**

> **Weights route values and never carry them.**

No architecture that executes `@orkestrel/reason` or `@orkestrel/interpret` *inside* a transformer decoder block (`IL-A`) survives mathematical, precision, or training physics. Waiving Ollama/GGUF parity and pushing TypeScript, WASM SIMD128, and `@orkestrel/wgsl` to hardware limits removes **every engineering barrier** and **none of the mathematical ones**. What *does* survive is a two-level boundary architecture:

1. **Runtime / Decode Seam (`MaskInterface.force` + Tier-0/Tier-2 consumer composition):** Handles open-world small models (`100M–1.5B` `Llama`, `Qwen3.5`, `Granite MoE`) in one pass with zero prompt recompute, synchronous oracle execution (`< 2 ms`), deterministic prefill jump-forward (`~858 tok/s` WebGPU), and verified read-back guarantees.
2. **Orkestrel-Native Neuro-Symbolic Binder (`IL-D` `<10M` scratch `Safe [3/2]` Padé or frozen `SmolLM2-135M` `tap` + `PointerInterface` + `IL-E` fast `interpret`/`reason`):** Deterministic Layer-0 scanning reads exact values -> neural weights point/bind colloquial spans to typed slots (or abstain -> Strong-Kleene `unread`) -> compiled `reason` executes **once** -> outputs leave through deterministic `Narrator` or a discrete copy channel (`MaskInterface.force`).

### Standard vs Orkestrel-Native Compatibility Contract (User Ruling, `2026-12-07`)

| Track | Models & Features | Ollama / llama.cpp Parity | Governing Tenets |
| --- | --- | --- | --- |
| **Standard Track** *(default, untouched)* | Standard `llama`, `qwen35`, `granitemoe` GGUF/Safetensors models, LoRA adapters, `SchemaMask`, `MaskInterface.force`, `SpanMask`, `InferProvider`, `BatchScheduler`, `Speculator`, and frozen-feature `tap` + sidecar `orkestrel.*` `PointerInterface` records (matching `HeadRecord`). | **100% preserved.** Everything that should run with Ollama / llama.cpp continues to pass `service:ollama`, `service:llamacpp`, `strict: true` `0`-ULP parity, and bidirectional format interop. | `.orkestrel/infer/tenets.md:12,30` remain intact. |
| **Orkestrel-Native Custom Track** *(strictly additive & opt-in)* | Purpose-built Orkestrel models and machinery (`<10M` scratch `Safe [3/2]` Padé micro-models under `../train/ROADMAP.md` item 15 with custom vocabularies such as `V = 4,096` or bespoke neuro-symbolic binding blocks). | **Explicitly separate.** Requires Orkestrel machinery; Ollama is never expected to execute custom Orkestrel-only blocks/vocabularies, and never interferes with standard Ollama workflows. | Keeps `tenets.md:27` intact (`infer`/`train` never import `reason`/`interpret`); adds a scoped `tenets.md:30` ruling naming `@orkestrel/reason` exact output on sealed sets as the correctness oracle where Ollama cannot run. |

### `tenets.md:27` Isolation Preserved Across Both Tracks

- `@orkestrel/infer` and `@orkestrel/train` **never** import `@orkestrel/reason`, `@orkestrel/interpret`, `@orkestrel/qualifier`, or `@orkestrel/rater`.
- `@orkestrel/infer` exposes only generic, domain-free runtime mechanisms (`MaskInterface` with `free` and `force?`, `SpanMask`, `BackboneInterface.tap?`, `PointerInterface`, and optional `Embedding` in `SequenceEntry` if probes earn them).
- Note dependency direction: `@orkestrel/infer/package.json:90` already depends on `@orkestrel/agent`, so `@orkestrel/agent` cannot import `@orkestrel/infer`. Consumer/application code (or a dedicated composition package only if a second consumer justifies one) binds `infer` + `interpret` + `reason`.

---

## 2. Verified Baseline Evidence (`5febd510`, `infer@0.0.6`, `reason@0.0.24`, `interpret@0.0.34`)

### A. Measured Runtime & Hardware Numbers (`i7-10700` + `GTX 1660 SUPER`, Node `v24.22.3`)

| Workload / Component | Measured Metric | Source |
| --- | --- | --- |
| `Qwen3.5-0.8B Q8_0` (`248,320` vocab, 3:1 Gated DeltaNet + attention) | WebGPU `M=1`: `93.3–110.7 tok/s` (`advance(4)`), `83.59–87.47 tok/s` (`select(1)`, `8 B` readback); prefill `858.3 tok/s` (`~1.16 ms/tok`); `B=8`: `159.22 tok/s` overall / `384.58 tok/s` pure decode. CPU: `29.37–30.3 tok/s` `M=1` (vs Ollama `~33.1–35.5 tok/s`), `213.5 tok/s` prefill, `58.77 tok/s` `B=8` pure decode. | `5febd510`, `.orkestrel/infer/plan.md:63-70`, `.orkestrel/infer/research/bottlenecks.md:88` |
| `SmolLM2-135M` (`Q8_0` CPU / `BF16` WebGPU) | WebGPU `243.82–255.50 tok/s` `fast` (`152.93 tok/s` `strict`); CPU `123.59 tok/s` `M=1` (vs Ollama `~170–180 tok/s`), `287.38 tok/s` `B=8` pure decode. | `5febd510` Wave `3c` & Wave `G1` |
| `Granite 3.1 MoE 1B Q4_K_M` (`32` experts, `8` active) | WebGPU `121.5–137.34 tok/s` `M=1` (`109.46 tok/s` `strict`), `142.9 ms` `prefill128` (`895.5 tok/s`); CPU `49.0–58.24 tok/s`. Ships 1-layer `0.22`-residual lookahead prefetch + OPFS Hawkes-GDSF paging. | `5febd510` Wave `3b`/`3c`/Wave `A` |
| `Qwen3.5` `640×480` Vision `Encoder` | CPU `2,307.94 ms` (within `1.9%` of Ollama CPU `2,264 ms`); WebGPU `1,451.9–1,473.4 ms`. | `5febd510` Wave `G2` & Wave `3c` |
| `GraphicsBackward` WebGPU (`Qwen3.5 L=256 K=64 r=8`) | `1,737.37 ms/step` (`~147 tok/s` vs `>= 5,000 tok/s` gate for looped blocks `#40`). | `5febd510` Wave `G3`, `.orkestrel/infer/plan.md:69` |
| `InferJudge` calibrated linear `Head`s | `SmolLM2-135M`: `11.9 ms` (`F1 = 0.9778`, `AUC = 0.9995`, `0/64` hard-negative FPR vs Ollama `tev1:0.8b` `1,379 ms` = `115.9x` faster). `Qwen3.5-0.8B` `depth: 12` early-exit: `32.1 ms` register (`AUC = 1.0000`), `105.3 ms` unseen-domain verdicts (`66.5%` acc, `0.8545` AUC). | `5febd510` Wave `2A` (`eval-a`, `eval-b`), `.orkestrel/infer/plan.md:66` |
| `SchemaMask` compile & `InferProvider` caching | `78.7 ms` (`SmolLM2-135M`), `421.6 ms` (`Qwen3.5` `248,320` vocab); reconstructed per call today in `src/core/providers/InferProvider.ts:254-261`. | `5febd510` Steps `4123`/`4487`, `src/core/providers/InferProvider.ts:254-261` |
| Hybrid `DeltaNet` state & snapshot sizes (`Qwen3.5`) | Live `'F32'` `#deltaPool`: `20,201,472 B` (`~19.27 MiB`) per `BatchScheduler` slot (`8` slots); resting `'F16'` `DeltaSnapshot`: `10,100,736 B` (`~10.10 MB`, `0.50x`). | `5febd510` `#32`, `src/core/schedulers/BatchScheduler.ts:66-85` |
| `@orkestrel/reason@0.0.24` & `@orkestrel/interpret@0.0.34` | `100%` synchronous, zero I/O, zero `async`, host-independent `src/core` (`~0.05–2 ms` per call today before TS/WASM optimization). | Direct source inspection |

### B. Measured Small-Model Reasoning Ceilings & Failure Modes

- **Formula syntax vs calculation (`FinQA eval-c`):** Unseen-company verification sat near chance across every `0.8B` arm (`clean` LoRA `53.5%`, `AUC 0.5389`; `shuffled` `56.0%`, `p = 0.644`; `base` `51.0%`; Ollama `tev1:0.8b` `56.0%`), and generative calculation exactness reached only `1/24 (4.2%)` (`0/24` on `base`/`raw`/`shuffled`). Crucially, clean LoRA lifted **parseable formula syntax `7x` (`8.3% -> 58.3%`)** and crushed `<think>` leaks (`91.7% -> 0.0%`).
- **Thinking-loop truncation:** `Qwen3.5-0.8B` with `<think>` enabled hit `93.0%` 32,768-token truncation on math sets (`.orkestrel/infer/research/editing.md:65-70`).
- **Unconstrained numeric copying & rewording:** `SmolLM2-135M-Instruct` asked to reword a two-number record copied `54/60` and lost or changed a number in `21/60 (35%)` (`.orkestrel/infer/research/narrate.md:74`).
- **Unchecked self-correction forgetting (`train #16`):** Two rounds of live WebGPU self-correction lifted validation (`31.25% -> 43.75%`) while causing `18/160` -> `80/160` regressions on the protected `permit` keep-set until halted by `@orkestrel/reason` + `Narrator.verify` + `advanceFlipWager`.
- **Clean constrained generation & preference alignment (`Wave 3A` & `Wave 3B`):** `F*` plain LoRA reached `40/40 (100%)` unseen `shipment` rewords with `0/160` `permit` negative flips; `SimPO` `P*` reached `31/40` wins (`p = 0.000999`) with `0/240` standalone and `0/240` stacked negative flips (`.orkestrel/infer/plan.md:70`).

### C. Four Existing `SamplerOptions.mask` Bugs Discovered in Round 1 (Claude Fable 5.2)

1. `SamplerOptions.mask` is hardcoded to `SchemaMaskInterface` (`src/core/types.ts:4599`, `:6603`), barring any custom domain-free `MaskInterface`.
2. `Sampler` initializes `#state = options.mask?.clear()` once in its constructor (`src/core/samplers/Sampler.ts:63,89`) with no reset method, silently breaking reuse across calls.
3. `Backbone.draft` and `Backbone.couple` rebuild `new Sampler(input.sampler)` (`src/core/backbones/Backbone.ts:731,739,1473,1478`), restarting the mask cursor at `clear()` regardless of prefix tokens; only `Speculator` refuses `sampler.mask` (`src/core/speculators/Speculator.ts:146-150`).
4. `resolveProviderSampler` silently drops `mask` (`src/core/helpers.ts:21504`), while `DraftRound.sampler` is typed and documented as plain wire-serializable data (`src/core/types.ts:8551`).

### D. Prior Permanent Kills & Deferrals Confirmed in `.orkestrel/infer/plan.md:104-137`

- **Killed:** Dynamic per-token `Ouro` early-exit inside `Backbone` (`ROADMAP.md:100`, leaves KV/`DeltaCache` rows unwritten); `KAN` spline/Chebyshev `<10M` networks (edge blowup); live `'F16'` `DeltaState` (recurrent drift); `Muon` on `<10M` (`13.9x` worse than `AdamW`); `ScaledGD` LoRA; `U_256` Hadamard KV; Kahan 2-`BF16` third overlay; `dot4I8Packed` backward.
- **Deferred (`0 h` until triggers read true):** Static looped `schedule?: readonly number[]` / Dense-to-Looped / Dense-to-MoE (`#40`, gated by `>= 5,000 tok/s` backward throughput), `train #15` (`<10M` scratch `Safe [3/2]` Padé micro-models), `#11` spectral subspace / `#9` rank-1 edits / `#20b` recurrent attribution, and `#27` SSD/OPFS capacity-multiplier streaming.

---

## 3. Round 1 Synthesis: Runtime & Decode-Seam Architecture

### A. Paradigm Rulings (Round 1)

| # | Paradigm | Reconciled Ruling | Deciding Fact |
| --- | --- | --- | --- |
| `1a` | Layer-Internal Symbolic Expert (`granitemoe`) | **KILL** | Operands span multiple BPE tokens; continuous normalized vectors lose exact arithmetic; mid-layer GPU->CPU sync stalls every layer/token; breaks `tenets.md:12,27`. |
| `1b` | Macro Head-Routed Neural + Symbolic MoE | **ADOPT Expert 0 (Tier 0); DEFER LoRA-expert switching** | Expert-0 bypass (`interpret` + calibrated `Head`) runs in `1–35 ms` with `0` decode tokens. `Backbone.adapt` clears cached states (`src/core/types.ts:2978`) and `BatchScheduler` drains epochs, so switching LoRAs is request routing, not token MoE. |
| `2a` | Looped-Layer Latent Loopback (`Ouro` / static `schedule`) | **KILL dynamic; DEFER static (`#40`)** | Dynamic early-exit breaks KV/`DeltaState` invariants (`ROADMAP.md:100`). Static looping slows `M=1` BW decode `kx`, backward is `147 tok/s` vs `5,000 tok/s` gate, and weights still cannot perform exact decimal arithmetic. |
| `2b` | Token-Level Checkpointed Verification Loopback | **ADOPT verify-or-fallback (Tier 2); DEFER rewind-retry** | One generation + synchronous `Narrator.verify` (`< 1 ms`) + deterministic `Narrator.renderProse` fallback guarantees `0` committed numeric/polarity defects with zero `infer` change (`train #16` showed retry loops regress without hard gates). `Backbone.save`/`load` (`Backbone.ts:821,874`) remain available if a probe ever justifies bounded retry. |
| `3` | In-Loop Sync Reasoning Spans + Modal Mask + Jump-Forward Prefill | **ADOPT mechanism (Stage B, probe-gated)** | Single generation pass, zero prompt recompute (`Backbone.#rewind` stays forward-only on `DeltaNet`), `~1.16 ms/tok` injected prefill vs `~10–12 ms/tok` decode, zero domain imports in `infer`. |
| `4` | Tri-Tier Hybrid (`Tier 0 -> Tier 1 -> Tier 2`) | **ADOPT as composition order (no orchestrator class)** | Combines `1–35 ms` closed-domain exactness, `~2.5x` faster in-loop reasoning, and `0`-defect verification without putting product retry policy into `infer`. |
| `5` | Logit / Strong-Kleene Steering | **KILL soft `bias`; ADOPT hard masks & `Ambiguity.candidates` readout** | Soft logit bias offers no mathematical guarantee. Pre-decode `computeAmbiguityOrder` (`interpret/src/core/helpers.ts:7671`) + `Ambiguity.candidates` (`interpret/src/core/types.ts:424-430`) -> `InferJudge({ readout: true })` (`infer/src/core/types.ts:4550`) + hard value-set masks prevent hallucinations by construction. |
| `6` | External `@orkestrel/agent` Tools | **KEEP for I/O, side effects, approvals & portability** | Superior for async external tools and Ollama portability; inferior for internal synchronous math/logic (`421.6 ms` per-call mask rebuild, turn-restart latency, hybrid cold prefill on diverged history, `21/60`-style copy errors). |

### B. Minimal Reconciled `infer` Seam (Checkpoint A Target)

Relocating `mask` from `SamplerOptions` to `GenerationOptions` fixes all four `SamplerOptions.mask` bugs while a single pull-based `MaskInterface` (`free` + `force?`) handles both FSM literal skipping (`SchemaMask.force`) and consumer synchronous `@orkestrel/interpret` + `@orkestrel/reason` injection (`<reason>…</reason>` -> `force()` returns `<result>…</result>`):

```ts
// infer/src/core/types.ts — zero domain imports, single-word members
export interface MaskState {
	readonly key: string
	readonly accepted: boolean
	/** True when the state masks no token, keeping GPU select(1) fast-path active. */
	readonly free: boolean
}

export interface SchemaMaskState extends MaskState {
	readonly threads: readonly MaskThread[]
}

export interface MaskInterface<TState extends MaskState = MaskState> {
	clear(): TState
	mask(state: TState, logits: Float32Array): void
	advance(state: TState, token: number): TState
	/** Returns deterministic tokens admitted with no choice; empty otherwise. */
	force?(state: TState): readonly number[]
}

export interface SchemaMaskInterface extends MaskInterface<SchemaMaskState> {
	readonly grammar: SchemaGrammar
}

export interface GenerationOptions {
	readonly sampler?: SamplerInterface
	readonly mask?: MaskInterface
	readonly limit?: number
	readonly drafter?: DrafterInterface
	readonly slot?: string
	readonly shift?: ShiftOptions
}
// SamplerOptions removes `mask`, restoring plain wire-serializable SamplerOptions for DraftRound.

// Stage C (probe-gated) domain-free composite unlocking { think: true, schema } + think budget:
export interface SpanMaskOptions {
	readonly open: number // single reserved token id opening the constrained span
	readonly mask: MaskInterface // governs tokens emitted after `open`
	readonly limit?: number // max free tokens before `open` is forced
	readonly repeat?: boolean // true returns to free text once inner state is accepted
}
```

### C. Runtime Physics, Pruning, & Latency Budget

- **No `Hook` / `Resolver` / `Trigger` types in `infer`:** Fable showed a separate `GenerationHook` duplicates the state machine already expressible inside a consumer `MaskInterface` returning forced tokens from `force(state)`.
- **`advance(4)` safety & `select(1)` fast path:** When `GenerationOptions.mask` is attached, `Backbone.generate` caps `advanceCount = 1` (preventing `advance(4)` from mutating `DeltaNet` state 3 tokens past an early break at `Backbone.ts:620-658`). While `state.free === true` and sampling is greedy, `Sampler.limit` stays `1` (`8 B` GPU `select(1)` readback at `83.59–87.47 tok/s`), dropping to full-logit `predict()` (`993 KB` readback on `Qwen3.5`) only during the brief `5–15`-token constrained span (`state.free === false`).
- **One-pass chunked injection:** Both `Backbone.generate` (`Backbone.ts:2126`, where `shared === cached.length` hits zero recompute on hybrid `DeltaNet`) and `BatchScheduler` (packing `sequence.slice(processed)` for the slot while preserving its live `'F32'` `#deltaPool` slot) prefill-inject `force()` runs in one pass at `~858 tok/s` (`~1.16 ms/tok`).
- **Pruned until probes earn them:**
  - Cache `SchemaMask` instances privately inside `InferProvider` (`InferProvider.ts:254-261`) before hoisting a public `VocabularyIndex` type.
  - Keep `Speculator` refusing `mask` in Phase 1.
  - Probe two-span TIR LoRA in `@orkestrel/train` using existing `TokenSpan` rows (row 1 scores formulation; row 2 sets `prompt` past `<result>`) before adding `TokenSpan.gaps`/`weights`.
- **Single-query wall-time comparison (`Qwen3.5-0.8B Q8_0`, `GTX 1660 SUPER`):**
  - Current `@orkestrel/agent` 1-tool JSON turn: **`~957 ms`** (`421.6 ms` mask rebuild + ~20 tool tokens + ~35 ms turn prefill + ~30 answer tokens).
  - Tier-0 closed bypass (`interpret` + `SmolLM2`/`Qwen3.5 depth: 12` `Head` + `reason` + `Narrator`): **`1–33 ms`** (`29x–900x` faster, `0` decode tokens).
  - Tier-1 in-loop sync span (`<= 2 ms` cached mask + ~12 query tokens + `0.5 ms` sync `interpret`/`reason` + 12-tok batch prefill inject `~14 ms` + ~20 unmasked `select(1)` synthesis tokens): **`~389 ms`** (`~2.5x` faster, exact arithmetic).
- **Watched pitfalls:** Use a dedicated reserved marker token distinct from `<tool_call>` so `Qwen35Parser` (`src/core/types.ts:5126`) does not parse an internal reasoning span as an external tool call; align `SchemaMask` root leading whitespace (`SchemaMask.ts:75,325`) with `Qwen35Parser` after-`</think>` whitespace (`types.ts:5117`); verify `compileSchemaGrammar` (`compilers.ts:56`) behavior on `pattern`/`format`/`multipleOf`/`allOf`/`$ref` so masks never drift from `admitValue`.

---

## 4. Round 2 Synthesis: Final Word on In-Layer Concepts & Performance Playbook

### A. Engineering Barriers vs Mathematical Laws

**Barriers that DISAPPEAR when waiving Ollama interop & maximizing TS/WASM/WGSL:**

1. Model-family / tokenizer lock-in (`ARCHITECTURE_FAMILIES`, `248k` BPE vocabularies splitting `$82,500.17`).
2. `interpret` / `reason` JS allocation & regex churn (`10x–40x` in pure TS; `30x–100x` in WASM SIMD128 DFAs + bytecode VMs).
3. GPU command/readback sync inside an open `WGSLBatch` compute pass (`~2–15 us` dispatch vs `~175–500 us` `queue.submit()` + `mapAsync()`).

**Fundamental laws that DO NOT disappear:**

1. **`f32` & `RMSNorm` destroy exact registers:** `f32` (`24`-bit mantissa) is exact only up to `16,777,216` — cents overflow at `` `$167,772.16` ``; WebGPU WGSL core lacks native `f64` and `i64` (`readShaderFeatures` in `infer/src/core/helpers.ts:36058-36068`); `RMSNorm` rescales every residual lane; `f16` KV cache and `Q8_0`/`Q4_K` matmuls quantize values. An exact register must live **outside** the normalized residual stream (a side table, never a transformer residual lane).
2. **Continuous embeddings cannot extract exact multi-digit literals (`xVal` limit):** Weight regression from BPE fails on OOD magnitudes and carry; deterministic scanners read values while neural weights classify/bind spans to slots.
3. **Smooth logic relaxations break Strong Kleene:** Zero-Jacobian predicates cannot train directly through gradients, while fuzzy/t-norm relaxations (`DiffLogic`, Łukasiewicz) suffer gradient dilution and truth-value collapse (`0.85^5 = 0.444 < 0.5`) and erase `reason`'s `unread` structural refusal (`unread` is refusal, not `0.5`). Orkestrel bypasses this without STE or t-norms because synthetic `interpret` + `reason` data (`tenets.md:34`) provides gold span-to-slot supervision.
4. **Softmax is statistical (`1 - eps`), never exact (`IL-B` output falsification):** Continuous `F32` KV vectors injected at Layer `k` cannot guarantee 7-digit survival through Layers `k..L-1` + softmax (`SmolLM2-135M` corrupted `21/60` even from verbatim prompts). Output exactness still requires `Narrator` or `MaskInterface.force`.
5. **Depth buys nothing over sequence position:** A scanner-populated register is invariant after prefill; recomputing it inside Layer `l` every decode step wastes `Mx` work and invalidates KV/`DeltaState`. Appending results as sequence rows feeds every later token across every layer without modifying decoder blocks.

### B. Transferring `5febd510`'s Performance Playbook to `interpret` & `reason` (`IL-E`)

`infer` reached near-Ollama parity (`SmolLM2-135M` `123.6` CPU / `255.5` WebGPU; `Qwen3.5-0.8B` `30.3` CPU / `110.7` WebGPU `M=1` / `384.6` `B=8`; `Granite 1B` `137.3` WebGPU; Vision `2,307.9 ms` within `1.9%` of Ollama `2,264 ms`) through host zero-alloc slabs, `-74%` thread wake command rings, runtime-emitted WASM SIMD128/Relaxed SIMD (`141.7x` on `activate`, `2.65x` on `Q5_0`), fused single-pass WGSL kernels (`432 -> 54` `.slot` dispatches), and GPU `select`/`advance(4)`. Applying this discipline yields three tiers:

| Tier | Technique | Target Latency | Verdict |
| --- | --- | --- | --- |
| **Tier 1: Pure TS Hygiene** | Hoist `Intl.PluralRules` to `#` fields (`Narrator.ts:678`, `helpers.ts:6647`); pre-compile lexicon phrase matchers once per lexicon instead of per-phrase `new RegExp` (`helpers.ts:5432-5436`); eliminate per-call `new EntityCompiler()` / `new Narrator()` (`compilers.ts:114-203`); pre-order `LogicalReasoner.#settle` (`LogicalReasoner.ts:366-381`) once per definition plan instead of re-filtering all rules every pass. | **`10x–40x`** (`~10–150 us` in V8) | **ADOPT NOW** *(zero API change)* |
| **Tier 2: Runtime WASM SIMD128** | Compiled UTF-8/16 byte-class DFA / Aho-Corasick for `NumberReader`/`Normalizer`/`EntityCompiler`/`scanReadbackMentions`; flat bytecode `reason` VM with native WASM **`f64` + `i64`** and **2-bit packed Strong Kleene** (`unmet=00`, `unread=01`, `met=11`, 64 lanes of `AND`/`OR` per `v128` op; optional `compileProgram(definition)` -> `ProgramInterface.execute(subject)`). | **`30x–100x`** (`~0.5–10 us` `reason`, `~10–40 us` `interpret`; `> 500k–1M evals/s` batched) | **PROBE AFTER TIER-1 PROFILE** *(go only if batch workloads still spend `>= 30%` wall time there)* |
| **Tier 3: WGSL Bytecode Shader** | Generic WGSL VM with soft-float `u32x2` limbs (no `f64`/`i64` in WGSL core). | Slower than WASM at `B=1` (`~175–500 us` submit/readback floor); wins only at `B >= 1,024`. | **KILL for inference** *(batch training only if ever needed)* |

### C. Concept-by-Concept Final Verdicts (`IL-A` through `IL-E`)

| Concept | Verdict | Rationale |
| --- | --- | --- |
| **`IL-A`**: Partitioned residual `[h_sem \| h_reg]` + in-block WGSL `reason` kernel | **KILL** | `f32` (`` `$167,772.16` `` cent overflow), `RMSNorm`, and quantized KV corrupt `h_reg`; scanner-filled `h_reg` is constant after prefill; fuzzy/STE collapses Strong Kleene; output still needs `force`. |
| **`IL-B`**: Split-forward "Neuro-Symbolic Sandwich" | **PROBE (sequence-time input split); KILL (mid-layer KV injection & exact-decode-from-KV)** | Input half (`L0 DFA -> Backbone.tap(seq, depth: k) -> Bilinear PointerInterface (last element = abstention -> unread) -> frozen exact reason ONCE`) trains cleanly with direct supervised CE. Result enters as appended sequence rows + `Narrator` / `MaskInterface.force` output copy. |
| **`IL-C`**: Layer-0 `Embedding` in `SequenceEntry` (`xVal`/`Abacus` hybrid) | **DEFER on pretrained `0.8B`; adopt `Embedding` only if `IL-D` or `100–1,000`-row tables earn it** | Pretrained `0.8B` reads appended text tokens natively without a projector; `xVal` and `Abacus` are redundant because `reason` performs every arithmetic comparison. |
| **`IL-D`**: Bespoke `<10M` Orkestrel-native neuro-symbolic micro-model (`train #15` + `Safe [3/2]` Padé) | **PROBE as a non-generative Binder** | `~4.4M–8M` params (`V=4,096, d=256, L=6`, `~5–10 MB` `Q8_0`), `~2–15 ms` total latency (`30x–100x` faster than `0.8B`), `~10–25 ms/step` TS training (`100x` faster than `0.8B`), `0%` arithmetic error. Scope strictly to **reader/binder** (`Narrator` handles objective writing, `tenets.md:33`), pitted directly against a Pointer Head on frozen `SmolLM2-135M` features. |

### D. Minimal In-Layer Seam Extension (`infer/src/core/types.ts` — Domain-Free, Checkpoint A)

```ts
export interface Embedding {
	readonly values: Float32Array
	readonly digest: Digest
}
// SequenceEntry = number | ImageEmbedding | Embedding (only if IL-D or tables earn it)

export interface RowSpan {
	readonly start: number
	readonly end: number
}

export interface PointerInterface {
	readonly digest: Digest
	readonly record: PointerRecord // owned orkestrel.* metadata record, matching HeadRecord
	/** Per slot, span probabilities; last element is abstention (Strong-Kleene `unread`). */
	predict(states: Float32Array, spans: readonly RowSpan[]): readonly Float32Array[]
}

// BackboneInterface addition (reuses cached prefix without pooling/clearing like `embed`):
tap?(sequence: readonly SequenceEntry[], depth: number, signal?: AbortSignal): Promise<Float32Array>
```

---

## 5. Consolidated SWOT Analyses

### Table 1: Decode-Seam Architecture (`Tier-0/2` Consumer Composition + `MaskInterface.force` / `SpanMask`)

| Helpful | Harmful |
| --- | --- |
| **STRENGTHS**<br>1. **Zero `tenets.md:27` / Ollama breakage:** Single pull-based `MaskInterface` (`free`, `force?`) serves JSON jump-forward and synchronous `@orkestrel/reason` spans.<br>2. **Zero-recompute hybrid physics:** `DeltaNet` stays forward-only; `BatchScheduler` preserves live `#deltaPool` slots.<br>3. **Ships immediate value today:** Tier-0 bypass, `Ambiguity.candidates` readout (`InferJudge`), and verify-or-fallback need `0` `infer` edits.<br>4. **Fixes 4 live `SamplerOptions.mask` bugs** by construction. | **WEAKNESSES**<br>1. Armed masks cap `advanceCount = 1` (`83.6–87.5` vs `96–100 tok/s`, `~12%` prose tax until GPU trigger-stop).<br>2. Masked spans read back `993 KB` logits on `Qwen3.5` (mitigated by keeping spans brief + `force()` bridges).<br>3. Canonical tokenization of forced strings can differ slightly from model BPE splits.<br>4. Synchronous consumer `force()` blocks its batch tick (`< 2 ms` budget required). |
| **OPPORTUNITIES**<br>1. Unlocks `{ think: true, schema }` + mechanical think budgets (`SpanMask.limit`) vs `93.0%` loop truncation.<br>2. `SchemaMask.force` speeds up every structured JSON user (`1.3x+`).<br>3. Formulation-only TIR LoRAs + hard value-set narration masks. | **THREATS**<br>1. Unmeasured semantic grounding / wrong-argument formulation ceiling on `0.8B` (FinQA).<br>2. `SchemaMask` root whitespace (`SchemaMask.ts:75`) vs `Qwen35Parser` after-`</think>` whitespace (`types.ts:5117`), and `<tool_call>` parser interception (`types.ts:5126`).<br>3. `compileSchemaGrammar` unhandled keywords (`pattern`, `format`, `multipleOf`, `allOf`, `$ref`) risking guard drift. |

### Table 2: Surviving Orkestrel-Native Binder (`IL-D` / `SmolLM2` `tap` + `IL-E`) vs Decode-Seam Baseline (`0.8B`)

| Helpful | Harmful |
| --- | --- |
| **STRENGTHS**<br>1. **`50x–170x` smaller** (`5–10 MB` `Q8_0` vs `~850 MB`) and **`30x–100x` faster** (`~2–15 ms` vs `~350–1,400 ms`).<br>2. **`100x` faster training** in pure TS (`~10–25 ms/step` vs `1.74 s/step`).<br>3. Values exact at both ends; low-margin abstention maps natively to Strong-Kleene `unread`; preserves `tenets.md:27` and standard Ollama workflows. | **WEAKNESSES**<br>1. Scratch `<10M` paraphrase coverage is bounded by its generator's language (`V = 4,096`).<br>2. Confident wrong pointer binding yields a consistent wrong verdict.<br>3. Non-token `SequenceEntry` disables `advance(4)` and `Drafter` today (`Backbone.ts:624,700`). |
| **OPPORTUNITIES**<br>1. Concrete consumer for `train #15` (`Safe [3/2]` Padé) + unlimited provenance-clean synthetic rows (`tenets.md:34`).<br>2. Sub-15ms instant-load browser/edge reasoning impossible for external Ollama stacks to match. | **THREATS**<br>1. A pointer head on frozen `SmolLM2-135M` features may outperform a `<10M` scratch binder on out-of-lexicon paraphrases.<br>2. Tier-0 `interpret` improvements shrink the refused utterance slice.<br>3. Scope creep into building a `<10M` generative prose writer violates `tenets.md:33`. |

---

## 6. Cross-Package Actionable Audit: `@orkestrel/interpret@0.0.34` (`ce2f85c`)

All `21` `@orkestrel/interpret` defects/gaps raised in [Continue Orkestrel Decision Model Project](conversation://5febd510-5f8f-4a42-b5ca-7ae1625ff6a7) (`0.0.30–0.0.33`) were audited live against `C:\Users\mikes\WebstormProjects\interpret` (`0.0.34`, commit `ce2f85c`).

### A. STALE — Confirmed Fixed in `0.0.34` (`13` items; do not re-work)

1. Verdict keyword collision with field labels/values (`0d94e03`, `#collectMaskedVerdictSpans`, `Narrator.ts:4925`).
2. Over-broad clause negation scope (`0d94e03`, `READBACK_NEGATION_WINDOW = 3` in `helpers.ts`).
3. Comma-decimal `de-DE` parse order (`0d94e03`/`c579aa0`, `parseLiteralNumber` in `parsers.ts`).
4. Missing `formatters` on `ReadbackOptions` (`types.ts:1584`, `compilers.ts:192`).
5. Cyclic/shared-object traversal & `` `-$70.00` `` sign guard (`Narrator.ts:2916,5645-5647`).
6. `isReadbackResult` vs `readbackResultContract` extra-property soundness (`0d94e03`).
7. Free-verb numeric swaps (`9a6bd15`/`501bc55`, `DEFAULT_LEXICON.links`).
8. `clause` register mid-sentence capitalization (`8844c25`, `constants.ts:801-805`).
9. **Comparator inversion false passes** (`291/291` on `plain/prose:reasons:sentence` in `0.0.33`) -> Fixed via `ReadbackResult.comparisons` (`types.ts:1695`) & `#collectComparisonContradictions` (`Narrator.ts:4421`).
10. **Label & `glossary.shorts` swaps** (`7–35/320` in `0.0.33`) -> Fixed via `collectReadbackPhrases` (`helpers.ts:5913`) & `scanReadbackMentions` (`helpers.ts:5965`).
11. **`clause` `'stands at'` / `'is recorded as'` scalar & boolean swaps** -> Fixed (`Narrator.ts:4302-4306`).
12. **`clause` `'approved'` / `'rejected'` scalar false reject** -> Fixed (`constants.ts:801-805` uses `'satisfied'`/`'unsatisfied'`, `Narrator.ts:4943-4947`; note `../interpret/.orkestrel/interpret/plan.md:80` still lists this stale row).
13. **`concise.breaches.unmet = 'clear'` global cue pollution on non-breach definitions** -> Fixed (`Narrator.ts:5501`, `helpers.ts:5599`).

### B. PARTIALLY FIXED or STILL OPEN in `0.0.34` (`8` items — Fix Before Probes)

| Priority | Status in `0.0.34` | Live File & Line Citation | Defect & Required Fix |
| --- | --- | --- | --- |
| **P0 Blocker** | **PARTIALLY FIXED / STILL OPEN** (`#14b` & `#20`) | `Narrator.ts` (`#readDecisiveSubrule`) | Suffix-matching from `ecc6d4e` is fixed, **but** in `account:full` on failed conjunctive goals, flipping a non-decisive `'met'` rule (`berth-008`) OR dropping a non-decisive `'met'` clause line (`berth-004`, `berth-006`) still returns `passed: true`. Every rendered line in `full` detail is a claim and must be verified. |
| **P0 Blocker** | **PARTIALLY FIXED** (`#15`) | `interpret/src/core/Narrator.ts:622-623`, `types.ts:1569` | `NarratorVerifyOptions.strict` exists as an opt-in, so default `verify()` still ignores `values.unexpected` (`"Stay quote is 777."` returns `passed: true`). Flip default to `strict: true` because unexpected numbers are the primary hallucination signal. |
| **P1 High** | **STILL OPEN** (`#17`) | `interpret/src/core/Narrator.ts:4083-4096` (`#isColonPartOutcome`) | Hardcodes `.trim().startsWith(':')`, causing false `swaps` on `plain` quantitative `'Factor Age gives 60.'` and `'The result for Age is 60.'`. Derive exemption joiners from the rendered lexicon lines. |
| **P1 High** | **STILL OPEN** (`#18`) | `interpret/src/core/helpers.ts:4134-4175, 4464-4473` (`renderProse`) | `detail === 'line'` forces `grand = []` and `subchildren = []`, dropping nested leaf values/labels on multi-rule definitions so `verify()` rejects its own prose. |
| **P1 High** | **STILL OPEN** (`#19`) | `interpret/src/core/constants.ts:576` (`DEFAULT_LEXICON.limits.reasons = 4`) | `renderAccount(..., { detail: 'line' })` truncates 5+ premise rules (`permit` -> `'; and 1 more'`), dropping the 5th field/value and failing `verify()`. Never truncate decisive premises. |
| **P1 High** | **PARTIALLY FIXED** (`#16`) | `interpret/src/core/compilers.ts:114-121, 147-149, 203`, `Narrator.ts:678`, `helpers.ts:5432-5436, 6647` | Corpus test timeout was raised (`8844c25`), but runtime still allocates `new EntityCompiler()`, `new Narrator()`, `new Intl.PluralRules(locale)`, and per-phrase `new RegExp` per call. Fix in `IL-E` Tier-1 TS hygiene (`10x–40x` speedup). |
| **P2 Medium** | **STILL OPEN** (`#21`) | `interpret/src/core/constants.ts:704-934`, `../interpret/.orkestrel/interpret/plan.md:58,80` | 5 deferred `D33` phrasing/joiner items (`plain` `deduction.rule` / `, given` / `stands {{outcome}}`, `concise` `neighbors`/`to.holds`/`breaches.unmet`, `clause` `stands at`, comma-only joins over comma-bearing reasons); active `D33` training-corpus provenance hold remains until user signoff; remove stale row `plan.md:80`. |

---

## 7. Cross-Package Actionable Audit: `@orkestrel/reason@0.0.24` (`810590f`)

Live inspection of `C:\Users\mikes\WebstormProjects\reason` (`0.0.24`, `ROADMAP.md`, `src/core/Reason.ts`, `src/core/SubjectDoor.ts`, `src/core/DeductionJoin.ts`, `src/core/reasoners/LogicalReasoner.ts`, `src/core/reasoners/QuantitativeReasoner.ts`) surfaced the following prioritized fixes and performance items:

| Priority | Item & Citation | Symptom / Bottleneck | Fix & Impact |
| --- | --- | --- | --- |
| **P1 Perf** | **`reason/ROADMAP.md` Item 5:** Repeated `isRunnable*` tree walks (`QuantitativeReasoner.ts:192`, `LogicalReasoner.ts:289-309`, `Reason.ts:95-96`) | Every `reason()` call re-checks every definition member with `Reflect.get` — and batch `reason(subjects[], definition)` repeats it per subject despite `Reason.#valid` (`Reason.ts:69,160`). Measured `2026-11-25`: 200-factor rating slowed `0.33 ms -> 2.00 ms` (`6x`); 5,000-deduction chain `37 ms -> 53 ms`. | Compile/snapshot a private immutable definition plan once per batch (never trusting a caller-mutated object across runs). |
| **P1 Perf** | **`LogicalReasoner.#settle` hot loop** (`LogicalReasoner.ts:347-414`) | Calls `sortByPriority(rules)` per call (`:347`), re-evaluates all rules on every fixpoint iteration (`:366`), calls `extractConclusions` + `Object.entries` (`:369,:400`) and `rule.premises.flatMap(extractAtoms)` (`:385`) inside the fixpoint loop, and allocates unconditional trace strings (`:412`). | Pre-order rules and pre-extract atoms/conclusions once per definition plan (zero API change; algorithmic gain beats bytecode on single calls). |
| **P1 Correctness** | **`reason/ROADMAP.md` Item 6:** `validate()` vs `reason()` parity | Calling `reason()` without `validate: true` disagrees on (a) empty `rules` / `equations` (`validate` refuses, `reason` answers), (b) conclusions asserting `false`, an object, or two values for one key, and (c) unread parts in short-circuited branches (empty membership list in a settled branch). | Align unvalidated `reason()` refusals and `validate()` checks so both agree across all three classes. |
| **P2 Perf** | **Admission & Join Allocations + Cold Import (`ROADMAP.md` Item 3)** (`SubjectDoor.ts:37-72`, `DeductionJoin.ts:11-36`, `src/core/contracts.ts`) | `SubjectDoor.admit` invokes `repairValue` per call (`:48`); `DeductionJoin.resolve` allocates intermediate `{}`/`matchFacts` record arrays per premise join (`:24-31`); Item 3 tracks measuring cold-import contract construction in `contracts.ts` (retaining eager schemas & synchronous errors). | Profile in Hygiene Probe; optimize batch admission/join paths only where `>= 30%` workload share proves out. |
| **P2 Batch VM** | **`IL-E` Tier-2 (`compileProgram` -> `ProgramInterface`)** | Flat bytecode + native WASM `f64`/`i64` + 2-bit packed Strong Kleene (`unmet=00`, `unread=01`, `met=11`, 64 lanes/`v128`). | **Probe-gated:** add only if post-Tier-1 batch profiling shows `interpret`+`reason` still consume `>= 30%` wall time. |
| **P3 Hygiene** | **`ROADMAP.md` Item 1, `interpret/plan.md:83`, & Scaffold Floor** (`reason/package.json:81,91`) | Adopt `@orkestrel/test` standing-proof observation in `tests/setup.ts` & `contracts.test.ts`; expose nested backward-proof facts & equation input values if app screens trigger; align `@orkestrel/scaffold@^0.0.158` and `engines.node >= 22.18.0` (currently `^0.0.155` & `>= 22.12.0`). | Standard maintenance on `reason`'s next release visit. |

---

## 8. Staged Fast-Fail Empirical Probe Plan (Before Production Commits)

All probes run sequentially from Gate 0 upward using isolated TypeScript runners (`node --experimental-strip-types`, GPU/Ollama serialized via `lane.ts --solo`, sealed test sets, and planted negative/shuffled controls):

1. **Gate 0 — Verification Integrity (`interpret@0.0.34` + `reason@0.0.24` Item 6):**
   - **Test:** Patch-verify the 5 open `interpret` defects (`account:full` non-decisive flip/drop on `berth-004/006/008`, `strict: true` default, `#isColonPartOutcome`, `detail: 'line'` grandchildren, `limits.reasons`) plus `reason` Item 6 parity across 500 planted controls and all 4 registers.
   - **Pass bar:** `0%` false-pass on `berth-004/006/008`, `<= 0.5%` false-reject across registers. **Blocks** every downstream probe using `Narrator.verify` as ground truth.
2. **Hygiene Profile — `IL-E` TS vs WASM (`interpret` + `reason`):**
   - **Test:** Measure `p50`/`p95` across `1,000` real `berth`/`loan`/`permit` utterances before and after Tier-1 TS hoisting (`Intl.PluralRules`, lexicon matchers, compiler/narrator reuse, `LogicalReasoner` plan pre-ordering, `reason` Item 5 batch admission).
   - **Decision bar:** Target `>= 8x–10x` speedup (`<= 250 us` combined). Escalate to Tier-2 WASM SIMD128 (`<= 10 us` `reason` VM, `100%` bit-identical to TS) **only if** batch workloads still spend `>= 30%` wall time inside `interpret`/`reason`. Never build Tier-3 WGSL for single-query inference.
3. **Stage A Probes (Zero `infer` Edits):**
   - **A1 (FinQA Formulation Ceiling):** Execute existing clean `Qwen3.5-0.8B` LoRA's parseable `eval-c` formulas with `@orkestrel/reason` (`base`, `raw`, `shuffled` controls). **GO:** `>= 10/24` exact (vs `1/24`); **KILL resolver spans for open QA:** `<= 4/24`.
   - **A2 (Tier-0 Bypass + `Ambiguity.candidates` Readout):** Measure bypass rate, hard-negative FPR, and `InferJudge(readout: true)` accuracy on `computeAmbiguityOrder`-sorted ambiguities. **GO:** `0/64` false bypass, `>= 50%` in-domain bypass, readout `>= 95%` & `+10 pp` over first-candidate at `<= 50 ms`; **KILL:** false bypass `> 1%`.
   - **A3 (Verify-or-Fallback):** Run patched `Narrator.verify` across the `60` `SmolLM2-135M` rewordings (`21` faulty) and `40` Wave 3A outputs (`>= 39/40` control). **GO:** catch `21/21` faulty with `<= 10%` clean rejection.
   - **A4 (Re-entry & `select(1)` Cost on `0.0.6`):** Stop via non-`Sampler` wrapper, inject 12 tokens, re-enter `Backbone.generate`, and compare `select(1)` vs full-logit decode rate on `SmolLM2` & `Qwen3.5`. **GO:** `K + 1` rows forwarded at `<= 2 ms/injected tok` WebGPU, **zero cold prefill**; decides exact need for `MaskState.free`.
4. **Exact-Decode Falsification (`IL-B` Output Check):**
   - **Test:** Emit `7`-digit values and unseen digit lengths from injected prompt/KV rows vs `MaskInterface.force` over sealed draws (`SmolLM2`, `Qwen3.5`, scratch decoder).
   - **Rule:** `> 0.5%` error (or even `1` corrupted digit on exactness check) permanently keeps `Narrator` / `MaskInterface.force` mandatory for exact outputs.
5. **Binder Showdown (`<10M` Scratch `IL-D` vs Frozen `SmolLM2-135M` `tap` vs `0.8B` Tier-1):**
   - **Test:** On Tier-0-refused colloquial/hedged/negated utterances (including out-of-lexicon paraphrases & conflicting-number negative controls), pit: (a) `~4.4M` `Safe [3/2]` Padé scratch binder (`V=4,096, d=256, L=6`), (b) bilinear Pointer Head on frozen `SmolLM2-135M` `tap(depth = L/2)`, and (c) `Qwen3.5-0.8B` Tier-1.
   - **GO for `<10M` scratch (`train #15` + `tenets.md:30` custom ruling):** within `2 pp` of `0.8B` (`>= 93%` unseen-paraphrase binding), `<= 0.5%` unabstained wrong bindings at `>= 80%` coverage, `<= 10–15 ms` CPU (`i7-10700`), and `<= 30 ms/step` training.
   - **KILL `<10M` scratch binder (adopt frozen `SmolLM2-135M` pointer head instead):** if frozen `SmolLM2-135M` beats scratch by `> 2 pp` or scratch falls `< 90%` on out-of-lexicon paraphrases.
6. **Stages B, C, D (`infer` Seam & `train` TIR — Gated by Stage A + Binder Results):**
   - **Stage B:** Measure `#indexVocabulary` vs `#computeBitmask` split of `421.6 ms` (`InferProvider` cache first); ship Checkpoint A `MaskInterface` relocation + `SchemaMask.force` (**GO:** `>= 1.3x` speedup on 30%-forced schema, `0` flips, `BatchScheduler B=8` strict siblings bit-identical within `5%` rate; **KILL `SchemaMask.force`:** `< 1.15x`).
   - **Stage C (`SpanMask`):** Mechanical think budget (`limit: 256`) + whitespace/special-token fix; **GO:** beats `think: false` with `< 5%` truncation.
   - **Stage D (Two-Span TIR LoRA):** Train with `TokenSpan` pairs masking `<result>` loss; **GO:** `>= +15 pp` formulation-correct rate with `0` `permit` flips before adding `TokenSpan.gaps`/`weights`.

---

## 9. Empirical Probe & Hardening Outcomes (`2026-12-07`)

All Track 1 (`@orkestrel/reason`), Track 2 (`@orkestrel/interpret`), and Track 3 baseline probes (`infer@0.0.7` / `reason@0.0.24` / `interpret@0.0.34`, plus interleaved post-hardening verification) executed on `i7-10700` + `GTX 1660 SUPER` under Node `v24.23.0`. Nothing in `infer/src/` or `train/src/` was modified, and no release, commit, or push ran.

### A. Stage A, Physics, & Pointer-Binder Probe Results (`probe1`–`probe3`)

| Probe | Target & Hardware | Measured Outcome | Decision |
| --- | --- | --- | --- |
| **`A1` (`probe1-before.json`)** | `Qwen3.5-0.8B` FinQA `eval-c` (`24` rows, WebGPU `--solo`) + `@orkestrel/reason` | `clean`: `10/24` parseable, **`1/24` (`4.17%`) exact**; `base`: `0/24`; `raw`: `0/24`; `shuffled`: `24/24` parseable, `0/24` exact (`5.8s–18.3s` per 24). | **KILL** ungrounded open-QA formula spans at `0.8B` (`<= 4/24`). |
| **`A2` (`probe1-before.json`)** | `15t` CPU Tier-0 bypass (`interpret`) vs `eval-a-smollm2-head.gguf` vs zero-shot `InferJudge({ readout: true })` | Tier-0 `interpret`: **`44/45` (`97.78%`)**, `0/45` false ambiguity bypass, `0/15` hard-neg FPR (`1.0` precision), **`p50=1.204 ms` (`p95=5.438 ms`)**. `eval-a` head: `0.50` at `p50=92.34 ms`. Zero-shot `Qwen3.5` readout: **`0.2889` (`28.9%`)** (`0.0` flip rate, `7/15` hard-neg distractor picks) at `p50=262.78 ms` (`p95=461.73 ms`). | **GO** Tier-0 `interpret` first; **KILL** zero-shot readout for ambiguity without trained discriminator (`< 95%` bar). |
| **`A3` (`probe1-a3-after.json`)** | Verify-or-fallback on `60` sealed `SmolLM2-135M` rewords (`60/60` numerically faulty BEFORE) + `renderProse` fallback | Post-hardening `interpret`: **`60/60`** caught on faulty rewords; **`60/60`** `renderProse` (`line` w/ `detail: 'line'`, `reasons`, `full` default & `detail: 'full'`) + **`60/60`** `renderAccount({ detail: 'full' })` verified; `20/32` (`62.5%`) `candidate-pairs.jsonl` pass (`10/20` `f-star.gguf` WebGPU `0.0.34` rollouts passed). | **GO** Tier-2 verify-or-fallback (`<= 0%` fallback false-reject). |
| **`A4` (`probe2-before.json`)** | Stateful re-entry & `select(1)` vs `predict()` (`32` tokens, WebGPU `--solo`) + `SchemaMask` `248,320` vocab CPU split | **Zero cold prefill proved** (`reentryPrefillMetrics = 0`, `prefillRows = 1`) on BOTH `SmolLM2-135M` and hybrid `Qwen3.5-0.8B` after `12` injected tokens + `generate()` re-entry; `select(1)`/`advance` vs full-logit decode speedup (`32/32` identical tokens): **`1.471x` on `SmolLM2-135M`** (`277.03 vs 188.34 tok/s` decode-only), **`1.261x` on `Qwen3.5-0.8B`** (`109.42 vs 86.76 tok/s`); `SchemaMask` CPU split: **`#indexVocabulary = 116.82 ms`** (`ctorWithVocabMs = 102.61 ms`) vs **`computeBitmask` uncached median `77.35 ms`** (`1.86–4.96 ms` key/punct, `58.32–94.49 ms` open values) -> **`0.361 ms` cached apply**. | **GO** `GenerationOptions.mask` + `MaskState.free` + private `InferProvider` mask cache (**measure `SchemaMask.force` on 30%-forced schemas next**). |
| **`IL-B` (`probe2-before.json`)** | Verbatim prompt-number JSON copy (`3, 5, 7, 9` digits, `n=20`, WebGPU) | Both `SmolLM2-135M` and `Qwen3.5-0.8B` hit `20/20` (`5/5` per length) on direct copy; note multi-step calculation loss stands already proved by `A1` (`1/24`) and ungrounded `A3` (`60/60` reword faults). | **KEEP** `Narrator` / `MaskInterface.force` mandatory for calculated/stated outputs. |
| **`probe3` (`probe3-before.json`)** | `SmolLM2-135M` `prefixes` CPU linear ridge binder (`408` utterances: `264` train / `144` test; Tier-0 `interpret` = `0%`) | Gate Zero parity passed (**`4.768e-7 < 1e-4`** vs `embed`). CPU latency `15t`: **`p50=57.685 ms` (`p95=72.495 ms`)** (**misses `<= 15 ms` bar**). `depth: 18` linear ridge unseen-paraphrase binding **`0.4444`** (`depth: 1` `0.4537`, shuffled `0.0463`, zero-shot cross-domain `0.0278`). | **NEXT:** Test nonlinear bilinear `PointerInterface` over token-level hidden states (`tap`) vs `<10M` scratch `Safe [3/2]` Padé binder (`IL-D`). |

### B. Track 1 (`@orkestrel/reason`) & Track 2 (`@orkestrel/interpret`) Interleaved BEFORE/AFTER Verification (`probe0-after.json`)

- **Reason Item 5 Performance & Item 6 Parity:**
  - `quant200` (`1,000` subjects, 9 interleaved rounds): loop **`806.44 ms -> 230.64 ms`** (**`0.231 ms/call` <= `0.50 ms` bar**, **`3.50x` faster**); batch **`839.26 ms -> 252.89 ms`** (**`3.32x` faster**).
  - `deductive5000` chain (`5,000` derived facts, 9 rounds): **`45.34 ms -> 35.82 ms`** (**`<= 40 ms` bar**, **`1.27x` faster**).
  - `isRunnableDefinition` (`1,000` calls): **`1.401 ms -> 0.089 ms`** (**`15.7x` faster**).
  - Real `records` (`1,000` subjects): e.g. `permit` forward loop **`79.36 ms -> 66.83 ms`**, backward loop **`90.37 ms -> 80.42 ms`** (`berth` forward loop `56.76 ms -> 43.50 ms`).
  - All `8` Item 6 repros (`emptyRules`, `emptyEquations`, `conclusionFalse`/`EmptyObj`, `conflictAnd` vs `validAnd`, `or(age>=18, any [])`, `or(met, not(a, b))`, unmet factor check beside `any []`, `field` factor `fallback`, pre-bound symbolic missing `right`, empty-premise deduction `validate`) now match cleanly (`validate()` errors agree with unvalidated `reason()` refusals). Item 5 closed in `reason/ROADMAP.md`.
- **Interpret Gate-0 Fixes & `IL-E` Baseline:**
  - All `7` Gate-0 repros verified green: `berth-008` flip -> `passed: false, polarity: 'ambiguous'`; `berth-004`/`006` drops -> `passed: false, missing: ['draft']` / `['length']`; `Cargo class` collision (`berth-008` & `berth-001` flips) -> `passed: false, polarity: 'ambiguous'`; `values.unexpected` default -> `passed: false, unexpected: [777]`; `#isPartOutcomeLink` (`Factor Age gives 60` & `The result for Age is 60` pass; `Age is 60` swap fails); `renderProse({ detail: 'line' })` (`berth` passes); `permitAccountLine` (5 premises uncapped -> `passed: true`).
  - **Known `IL-E` baseline timing (`1,000` `berth`/`loan`/`permit` utterances):** `199.22 ops/s` (`p50=5.191 ms`) BEFORE -> **`182.73 ops/s` (`p50=5.296 ms`, `p95=8.539 ms`, `1000/1000` passed)** AFTER Tier-1 instance hoisting (reflection of added structural verification work for `#14b`/`#20`/`#15` offsets raw allocation savings; **`>= 8x` `IL-E` acceleration requires algorithmic/Tier-2 WASM scanner/compiler work once profiled**).

### C. Dual Blind `orkestrel-falsify` Reconciliation & Remediations

Both independent blind falsifiers (`Claude Opus 5.5` split across `reason` and `interpret`, and `Gemini 4 Neon` running live suites across both repos) surfaced genuine edge cases that were fixed red->green and verified across all 7 repo gates:

1. **`reason` Fixes Triggered by Probe & Falsification:**
   - `src/core/reasoners/QuantitativeReasoner.ts:394-401`: Guarded `!isRunnableFactor(factor)` *before* reading `factor.source.origin` (`TypeError` caught on `source: null` + `fallback`).
   - `src/core/reasoners/LogicalReasoner.ts:268-275`: Restored explicit `Array.isArray(rule)` rejection alongside `isObject(rule)` in `#selectRule` (caught by Neon).
   - `src/core/reasoners/LogicalReasoner.ts:540-548`: Moved `new LogicalState(rules)` inside `attempt(() => ...)` in `#prove` so late-throwing rule getters / revoked Proxies never escape `reason()` (caught by Opus).
   - `src/core/reasoners/LogicalReasoner.ts:712-725`: Checked settled-branch definition/operator faults via `#collectSettledRefusals` even when another branch leaves the rule `'unread'` (caught by Opus & Neon).
   - `src/core/reasoners/SymbolicReasoner.ts:291-294`: Restored `!isObject(equation) || Array.isArray(equation)` in `#selectEquation` (matching `0.0.24` and `validate()`, caught by Neon).
   - `src/core/helpers.ts:2260-2280`: Rewrote `scanConclusion` iteratively so `10,000`-deep conclusions never stack-overflow when called directly (caught by Neon).
2. **`interpret` Fixes & Cross-Package Future-Proofing:**
   - `src/core/Narrator.ts:3887-3889`: Fixed `#collectMissingValues` non-decisive `between`/`outside` range checks under `detail: 'full'` (`fullAccountRender` & `renderProse({ detail: 'full' })` restored from `39/60` back to `60/60`).
   - `src/core/Narrator.ts:292-301,3906,4320`: Hoisted `#rangePrefixPattern` and `#currencySuffixPattern` regexes onto `Narrator` instance fields (`Opus N3`).
   - `src/core/types.ts:1596` & `guides/interpret.md:1813`: Removed redundant `detail?: AccountDetail` redeclaration on `ReadbackOptions` (inherited from `NarratorVerifyOptions`, `Opus N1`) and synced the guide table.
   - `.orkestrel/interpret/plan.md:80`: Corrected `D33` string range citation to `constants.ts:703-937` (`Opus D1`).
   - `tests/src/core/Narrator.test.ts:891` & `:3822`: Swapped premise-less deduction test `:891` to `createDeductiveReasoner()` and supplied a synthetic unmet 0-rule `LogicalResult` for `total === 0` at `:3822`, so `interpret` stays compatible with both `@orkestrel/reason@0.0.24` and `@orkestrel/reason@0.0.25+` (caught by both Opus & Neon).
3. **Final Verified 7-Gate Suite Counts:**
   - `@orkestrel/reason`: `format:check` (`135` files), `lint:check` (`0` warnings/errors on `77` files), `check`, `build`, `npm test` (**`src:core` `3127/3127`**, `policy` `200/200`, `config` `682/697` with `15` skipped, `setup` `61/61`, `guides` `34/34`, `tree` `22/22`), `scaffold surface` (`0` collisions), `scaffold audit` (`0` of `76` drifted).
   - `@orkestrel/interpret`: `format:check` (`148` files), `lint:check` (`0` warnings/errors on `64` files), `check`, `build`, `npm test` (**`src:core` `2351/2351`**, `policy` `200/200`, `config` `682/697` with `15` skipped, `setup` `202/202`, `guides` `121/121`, `tree` `45/45`), `scaffold surface` (`0` collisions), `scaffold audit` (`0` of `76` drifted).
4. **Observed Follow-Ups Kept Out of Scope (No API/Contract Change Made Here):**
   - `interpret` Quantitative `detail: 'line'` renders (`Score: 65`) intentionally omit factor lines across both `renderAccount` and `renderProse`, so calling `verify(..., { detail: 'line' })` flags those factor fields as missing; verify quantitative accounts at unset/reasons detail or scope factor requirements on `detail: 'line'` in a future design pass.
   - Under `#15` (`unexpected` fails by default), rule names containing English number words (e.g. `'Rule Two'`) parse into numeric tokens (`2`) in `NumberReader` and surface as `values.unexpected` until named-header spans are masked or exempted in a dedicated follow-up.

### D. Updated GO / KILL / NEXT Realignment Matrix

| Package / Workstream | Status | Immediate Next Action |
| --- | --- | --- |
| **`@orkestrel/reason` (`0.0.25`-ready)** | Hardened & Verified | Ready for user release review (`npm publish` / git commit on OTP/approval); Items 1 & 3 remain in `ROADMAP.md`. |
| **`@orkestrel/interpret` (`0.0.35`-ready)** | Hardened & Verified | Ready for user release review (`D33` 5 phrasing items remain deferred; future follow-up on Quantitative `detail: 'line'` verify and English number-word rule names). |
| **`@orkestrel/infer` (Next Implementation Target)** | **GO on Decode Seam (`A4`)** | Checkpoint A design + implementation for `MaskInterface` (`free`, `force?`) on `GenerationOptions` (eliminating `SamplerOptions.mask`), private `InferProvider` `SchemaMask` cache (`#indexVocabulary = 116.82 ms`), and `Stage B`/`Stage C` (`SpanMask`) probes. |
| **`@orkestrel/train` / Binder (`IL-D` vs `tap`)** | **PIVOT (`A1` KILL, `probe3` linear ceiling)** | Do not pursue ungrounded FinQA resolver spans or linear ridge over mean-pooled `prefixes`; benchmark nonlinear bilinear `PointerInterface` on frozen `SmolLM2-135M` token states (`tap`) head-to-head against a `<10M` `Safe [3/2]` Padé scratch binder (`IL-D`). |

---

## 10. Stage B/C & Binder Showdown Results (`2026-12-07`)

All Stage B (`SchemaMask.force`), Stage C (`SpanMask` think-budget), and Binder Showdown (`probe4`) runs executed on `i7-10700` + `GTX 1660 SUPER` under Node `v24.23.0` (`infer@0.0.7`, built `@orkestrel/reason` `0.0.25`-ready and `@orkestrel/interpret` `0.0.35`-ready), with WebGPU serialized through `lane.js --solo` + `~/.orkestrel/board` (`results/probe2b-stageBC.json`, `results/probe4-binder-showdown.json`). Zero edits were made to `infer/src/`, `infer/.orkestrel/infer/plan.md`, `infer/ROADMAP.md`, or tracked `train/` files.

### A. Stage B (`SchemaMask.force` O(1) Jump-Forward, 12 `berth`/`loan`/`permit` Schemas)

Replacing brute-force transition probing with an O(1) zero-exception pushdown inspector (`nextForcedBytes` over `MaskState.threads` and `SchemaGrammar.nodes`) and batching each contiguous deterministic byte run into one `Backbone.predict` pass (`forceCoalesced`) cleared the `>= 1.3x` GO threshold on both models and both cold/warm cache passes:

| Model & Pass | Valid JSON & `accepts` | Baseline Median | Force Median | Median / Mean Speedup | Forward Calls Reduction |
| --- | --- | --- | --- | --- | --- |
| **`SmolLM2-135M` (`cold`, `49,152` vocab)** | `12/12` (`100%`) | `706.2 ms` | `203.5 ms` | **`3.627x`** (`mean 3.302x`) | `611 -> 131` (**`4.664x`**; `235` forced / `131` sampled tok) |
| **`SmolLM2-135M` (`warm`, cached masks)** | `12/12` (`100%`) | `344 ms` | `109.5 ms` | **`3.567x`** (`mean 2.985x`) | `611 -> 131` (**`4.664x`**) |
| **`Qwen3.5-0.8B` (`cold`, `248,320` vocab)** | `12/12` (`100%`) | `1294.2 ms` | `711.8 ms` | **`2.139x`** (`mean 2.302x`) | `439 -> 132` (**`3.326x`**; `193` forced / `132` sampled tok) |
| **`Qwen3.5-0.8B` (`warm`, cached masks)** | `12/12` (`100%`) | `599.4 ms` | `235.1 ms` | **`2.660x`** (`mean 2.708x`) | `439 -> 132` (**`3.326x`**) |

- **Whitespace edge observation:** Multi-space indentation (`{\n  "header"...`) failed `SchemaMask.advance` (`prettySpacedSchemaMaskAccepted: false`) because `SchemaMask.#stepObject` admits at most one whitespace byte per `spaced` step (single-space/single-newline JSON passes `12/12`). Address as a minor follow-up when promoting `SchemaMask.force`.
- **Stage B Verdict:** **STRONG GO** (`>= 1.3x` cleared on cold and warm runs with `100%` `JSON.parse` + `SchemaMask.accepts`).

### B. Stage C (`SpanMask` / Mechanical Think Budget, `Qwen3.5-0.8B`, `24` Prompts)

Evaluated `12` FinQA rows (`sealed-verify.jsonl`) + `12` multi-distractor `berth`/`loan`/`lease` extraction rows across 3 modes (`Qwen35Format` + `Qwen35Parser`):

| Mode | Finish Rate | Median / p95 Wall | Record Valid JSON | Record Exact Slots / Reason Verdict | FinQA Exact | Overall Exact |
| --- | --- | --- | --- | --- | --- | --- |
| **`thinkOff`** (`limit: 96`) | `24/24` (`100%`) | `1151.8 ms` / `1432.4 ms` | `12/12` | `0/12` / `8/12` | `0/12` | `0/24` (`0%`) |
| **`thinkUncapped`** (`limit: 384`) | **`0/24` (`0%`)** | `4568 ms` / `4861.6 ms` | `0/12` | `0/12` / `0/12` | `0/12` | `0/24` (`0%`, all `24` hit `384` inside `<think>`) |
| **`thinkBudget256`** (`256` + `</think>` + `80`) | **`24/24` (`100%`)** | `3653.4 ms` / `4302 ms` | `12/12` | **`4/12` (`33.3%`)** / `8/12` | `0/12` | `4/24` (`16.7%`) |

- **Zero-cold-prefill close-think re-entry confirmed:** All `24/24` `thinkBudget256` runs triggered forced `\n</think>\n\n` injection (`forcedCloseCount = 24`) and recorded **`reentryPrefillRowsObserved = 3`** on every single prompt (the exact `3`-token close sequence, zero cold prompt recomputation).
- **Stage C Verdict:** **GO** on mechanical `SpanMask` think-budget enforcement (`0% -> 100%` finish recovery, `33.3%` vs `0%` unstructured record exactness); **KEEP KILL** on open-QA `0.8B` FinQA formula generation (`0/12`).

### C. Binder Showdown (`probe4-binder-showdown.json`, `408` Utterances: `264` Train / `144` Test)

Evaluated all arms on the same `144` unseen-paraphrase test utterances (`108` non-abstain + `36` conflict-abstain controls), feeding extracted bindings into `@orkestrel/reason`:

| Arm | Parameters & Runtime | Latency (`p50` / `p95`) | Span Acc | Unseen Binding Acc | Verdict Match | Abstain Catch | Shuffled Binding |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`Tier-0` (`interpret`)** | Lexical recipes (CPU) | — | — | `0%` (`0/108`) | — | — | — |
| **`Arm 1` (`SmolLM2-135M` MLP `2308d`)** | `297,098` head params (CPU `15t` `prefixes`) | `41.979 ms` / `57.043 ms` (`head=1.281 ms`) | **`0.8179`** (`pure=0.8103`) | `0.3333` | `0.3333` | **`0.50`** | `0.0741` (`span=0.1590`) |
| **`Arm 2` (`<10M` Bidir `Safe [3/2]` Padé)** | `371,210` total params (CPU pure TS) | **`2.792 ms` / `6.928 ms`** (`mean=3.624 ms`) | `0.5590` | `0.3426` | `0.3611` | `0.0556` | `0.0741` (`span=0.1846`) |
| **`Arm 3` (`Qwen3.5-0.8B` Tier-1 JSON)** | `SchemaMask` + `force` (WebGPU `--solo`) | `324.6 ms` / `1029.2 ms` (`mean=422.18 ms`) | — (`100%` JSON) | **`0.1111`** | `0.1759` | `0.3056` | — |

- **Arm 1 observation:** Per-span accuracy jumped cleanly from linear ridge (`0.4444` utterance / lower span selectivity) to `0.8179` (`pureEmbedding2304`: `0.8103`), but sharper MLP softmax outputs tripped the uncalibrated `maxAbstainProb > 0.35` / conflict heuristic over-abstaining `>26%` of clean utterances (leaving `atLeast75CoverageOperatingPoint` unreached at `coverage = 0`), while `prefixes` CPU `p50 = 41.562 ms` still misses `<= 15 ms` by `2.8x`.
- **Arm 2 verification:** Analytic vs finite-difference gradients on `Safe [3/2]` Padé and full backprop passed at **`scalarMaxDiff = 0`, `backpropMaxDiff = 0`**, and `2.792 ms` CPU median is **`5.4x` under `15 ms`**, **`15x` faster than Arm 1**, and **`116x` faster than Arm 3** — though `264` scratch examples cannot generalize to unseen lexical paraphrase templates without pretraining or teacher distillation.
- **Arm 3 Verdict:** **KILL** zero-shot `Qwen3.5-0.8B` (`think: false`) as a standalone binder (`11.1%` binding at `324.6 ms` / `1029.2 ms` p95).

### D. Post-Showdown Realignment & Coordination Handoff

1. **Inference (`infer`, coordinate with `track-b` Wave `B1`):** Promote **`SchemaMask.force`** (`2.14x–2.66x` Qwen3.5, `3.57x–3.63x` SmolLM2), **`SpanMask` think-budget re-entry** (`0% -> 100%` finish recovery, `3`-row zero-cold prefill), and `GenerationOptions.mask` + private `InferProvider` `SchemaMask` cache during Wave `B1` (`Gap G1`).
2. **Binder (`train` / `interpret` Tier-1):** Do **not** deploy zero-shot `Qwen3.5-0.8B` Tier-1 JSON. Instead, replace the fixed heuristic abstention gate on `Arm 1` with calibrated Hungarian/joint assignment + learned abstain head, and distill a synthetic `5k–20k` paraphrase corpus from a stronger offline teacher into **`Arm 2`'s `2.79 ms` pure-TS bidirectional `Safe [3/2]` Padé architecture** (`IL-D`).

---

## 11. Option C — Natural-Prose Binder Showdown (`2026-12-07`)

Executed `probe5-optionC.ts` (`results/probe5-optionC.json`, `reason@0.0.25`, `interpret@0.0.35`, `infer@0.0.7`) across both Track A (`<10M` pure-TS CPU Safe Padé + calibrated `SmolLM2-135M` CPU head) and Track B (WebGPU rank-8 `Qwen3.5-0.8B` LoRA + Stage B `SchemaMask.force`) with an isolated zero-shot unseen-domain `permit` transfer test (`area`, `noise`, `hours`, `district`, `bonded`).

### A. Quantitative Head-to-Head (`sealedTest` `144` Utterances + Unseen `permit` `36` Utterances)

| Arm & Corpus | Params / Adapter | Latency (`p50` / `p95`) | Span Acc | Binding Acc (`sealedTest`) | Verdict Match | Abstain Catch | Unseen `permit` Transfer / Shuffled Control |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`Arm 1b` (`orig264`)** | `334,091` head params (`SmolLM2` 15t CPU) | `49.563 ms` (`prefix=48.503`, `head=1.206`) | `0.8179` | `0.6574` | `0.6574` | `0.1389` | Shuffled: `0.0463` (`span=0.2205`) |
| **`Arm 1b` (`syn600` `; `-joined)** | `334,091` head params (`SmolLM2` 15t CPU) | `49.661 ms` (`head=1.509`) | `0.7513` | `0.2037` (`raw=0.5463`) | `0.287` | `1` | Shuffled: `0.0463` |
| **`Arm 1c` (`natural600`)** | `334,091` head params (`SmolLM2` 15t CPU) | `46.114 ms` (`prefix=45.813`, `head=1.209`) | **`0.9667`** | `0.6667` | `0.6667` | `0.9722` | Shuffled: `0.0185` (`span=0.1769`) |
| **`Arm 2b` (`syn2400` `; `-joined)** | `375,435` pure-TS Safe `[3/2]` Padé (CPU) | `2.87 ms` / `6.722 ms` (`mean=3.558 ms`) | `0.4974` | `0.2222` | `0.463` | `0.8333` | Shuffled: `0.037` (`span=0.2154`) |
| **`Arm 2c` (`natural1464`)** | `375,435` pure-TS Safe `[3/2]` Padé (CPU) | **`2.826 ms`** / `6.737 ms` (`mean=3.797 ms`) | `0.7077` | **`0.5463`** | `0.6389` | `0.1667` | Shuffled: `0.037` (`span=0.2128`) |
| **`Arm 3b` (`Qwen3.5-0.8B` LoRA + `SchemaMask.force`)** | `11,315,904` bytes rank-8 LoRA (`360` natural rows, `96` steps, `loss 0.166 -> 0.0001`, `193,937 ms`, `1,023,410,176` B peak VRAM, `2014.59 ms/step`) | `632.4 ms` / `1111.1 ms` (`mean=674.92 ms` WebGPU) | `1` JSON (`144/144`) | **`0.8519`** | **`0.9444`** | **`1`** | **Unseen `permit` (`36`):** `1` JSON, **`0.9167` bind**, **`1` verdict**, **`1` abstain**, `781.6 ms` `p50` |

### B. Critical Findings & Architectural Implications

1. **Synthetic `; `-clause style shift discovered and resolved:** Training on uniformly semicolon-delimited clauses (`Arm 1b syn600`, `Arm 2b syn2400`) caused models to rely on `; ` clause boundaries and over-abstain or misbind on fluent prose (`0.2037` and `0.2222`). Switching to a disjoint multi-punctuation natural-prose corpus (`Arm 1c`, `Arm 2c`) lifted `Arm 1c` to `0.9667` span accuracy / `0.9722` abstain catch (`0.6667` exact binding) and lifted `Arm 2c` Safe `[3/2]` Padé from `0.2222 -> 0.5463` exact binding (`0.4974 -> 0.7077` span accuracy, `0.463 -> 0.6389` verdict match) at **`2.826 ms` CPU median** (`0.037` shuffled control). Remaining `Arm 2c` abstain catch (`0.1667`) indicates the `[CLS]` abstain head needs richer conflict-pair features or higher abstain weighting when diverse natural phrasing mixes conflict & non-conflict cues.
2. **Track B (`Qwen3.5-0.8B` rank-8 LoRA + `SchemaMask.force`) clears both quality and cross-domain transfer:** With just `360` natural-prose rows (`96` WebGPU steps in `193.9 s`), `Arm 3b` rose from zero-shot `0.1111` (`probe4` Arm 3) to **`0.8519` exact slot binding / `0.9444` end-to-end verdict match / `1.0` abstain catch** on the `144` sealed paraphrases (`coverage=0.75, err=0.1481`), AND transferred zero-shot to the completely unseen `permit` domain (`36` utterances, brand-new slot names) at **`0.9167` binding / `1.0` verdict match / `1.0` abstain catch** (`coverage=0.6667, err=0.0833`) with `100%` valid JSON (`180/180`).
3. **Dual-track convergence validated (`Track A` + `Track B`):**
   - **Track A (custom ground-up `<10M` pure-TS binder):** Proven `~2.83 ms` CPU latency (`15x` faster than `SmolLM2` prefixes, `224x` faster than `Qwen3.5` WebGPU), zero GPU/VRAM footprint, exact bipartite slot optimization (`Arm 1b`/`1c` & `Arm 2c`), and clean gradient-verified `Safe [3/2]` Padé math (`IL-D`) — ready to scale corpus volume (`10k–20k` natural-prose rows + teacher distillation from `Arm 3b`) to close the remaining accuracy gap (`0.5463 -> >= 0.85`).
   - **Track B (on-top LoRA + `SchemaMask.force`):** Proven drop-in WebGPU extraction + schema-forced decoding (`~10.8 MiB` LoRA artifact, `100%` valid JSON, `94.44%–100%` end-to-end verdict match, strong zero-shot schema transfer) without breaking Ollama compatibility for standard models.
4. **Release toolchain note (`oxlint@1.97.0`):** During `@orkestrel/reason@0.0.25` release verification, `oxlint@1.97.0` crashed inside `node_modules/oxlint/dist/lint.js:486:14` on scaffold-owned `tests/config.test.ts:2737` (`namespace Local`). Locking `oxlint@1.96.0` under the scaffold `"^1.96.0"` range allowed all 8 release gates (`steps.js`, `scaffold audit`) to pass cleanly for both `reason@0.0.25` and `interpret@0.0.35`.

---

## 12. Agent typed-exit study and micro-binder study (`<10M`) (`2026-12-08`)

Empirical evaluation of the extraction binder and typed-exit architecture studies prior to shipping `@orkestrel/agent@0.0.55` and closing the database/diffusion library wave. Both study scripts and raw JSON inputs live under `research/probes/`.

### A. Agent typed-exit study (`@orkestrel/agent@0.0.55`, `PARTIAL GO`)

- **Archived artifacts:** [`probes/typedExit.ts.txt`](probes/typedExit.ts.txt), [`probes/typedExit.json`](probes/typedExit.json) (`seed=202612085`, `sealDigest=8e64837ce7b4a8a8d6340c7e8771ed2f21a78227c72ef3c4ebaf6a9a5aaa168a`, `Qwen3.5-0.8B` using `@orkestrel/infer@0.0.8` `InferProvider` and `createAgent(provider)`).
- **Criteria readings (`C1`–`C8`):**
  - `C1` Domain-free (`PASS`): `0` shared keys (`schedule`/`mixture`/`allocation`), `30/30` own admissions, `0` cross-admissions.
  - `C2` Provider-agnostic (`PASS`): identical interface over scripted non-masking `ProviderInterface`, live masked `InferProvider`, and live unmasked `InferProvider`.
  - `C3` No cycle (`PASS`): `0` forbidden dependencies in `@orkestrel/agent` (`package.json`, `11` deps; `@orkestrel/infer` depends on `@orkestrel/agent`).
  - `C4` Soundness (`PASS`): `0/14` false accepts (`7` structural + `7` semantic), all `14` exhausted fail-closed at `calls=3`; negative controls confirmed `requireAnswer` alone false-accepted `7/7` semantic faults and open-schema `requireAnswer` admitted extra undeclared keys while direct `admitValue` refused them.
  - `C5` Core repair loop (`FAIL` vs `>= 50.0%` aggregate recovery floor): Masked `18/41` (`43.9%`) vs blind `0/41` (`0.0%`, `+43.9 pp`, `p50=4601.8 ms` / `p95=7783.1 ms`); Unmasked `18/41` (`43.9%`) vs blind `0/41` (`0.0%`, `+43.9 pp`, `p50=3535.9 ms` / `p95=6813.6 ms`); simple first-pass `6/6` and hard first-pass `7/48` in both branches. Per-contract breakdown: `mixture 14/16` (`87.5%`), `schedule 4/13` (`30.8%`), `allocation 0/12` (`0.0%`). Crucially, `18/18` (`100%`) live recoveries occurred on `calls=2` and `0/23` on `calls=3`.
  - `C6` No harm (`PASS`): `calls===1` on every first-pass success (`3/3` deterministic A1, `6/6` simple live, `7/7` hard first-pass live); `maxCallsSeen=3`; pre-abort `0` calls, mid-turn abort `2` calls.
  - `C7` Mask & contract parity (`PASS`): `30/30` compact, `30/30` single-space, and `30/30` pretty JSON admitted on `Qwen3.5-0.8B` (`248,320` vocab); `244` forced runs, `0` mismatches; `5/5` grammar-widened semantic faults caught.
  - `C8` Ergonomic (`PASS`): interchangeable `Intake` + typed-exit compositions (`admitted`); single-word option names.
- **Shipped ruling (`@orkestrel/agent@0.0.55`, `e020f235`):** Promoted one-shot typed `AgentRunOptions.contract` + `AgentCheckHandler` + `admitValue` + frozen `requireContract` snapshot + `AgentResult.value?: T` with `0` core retry loops; built-in multi-turn repair loop recorded in `plan.md` § `Permanent KILL ledger`.

### B. Micro-binder study (`<10M`) (`KILL <10M scratch binder for zero-shot extraction`)

- **Archived artifacts:** [`probes/microBinder.ts.txt`](probes/microBinder.ts.txt), [`probes/microBinderInitial.json`](probes/microBinderInitial.json) (`seed=202612089`, `sealDigest=89fc8ad0f09c4a6fdefea1376019125fa587f7b0d111e813e2301ef782862ed1`), and [`probes/microBinderAmended.json`](probes/microBinderAmended.json) (`seed=202612091`, `sealDigest=b59350d430e52cd22ba593019e5c9fe42c06c1a8062b8af9a176c2c4341526eb`, `corpusDigest=b147ce3a5881adb5d0b14e5cf72abe50f19b22b7193270880c5afd814177814c`, `sealedDigest=710a65431b60290bb1b681b5f67496458fabc31c89bcdc837d031c295f4bf5dc`).
- **Provenance, split, and controls (`tenets.md:34-35`):** `0` hosted-model rows at runtime; `train=5400`, `val=600`, `sealedTest=144`, `unseenPermit=36`; `overlap=(exact=0, 13w=0, 8w=0)`; Padé finite-difference gradient check `passed=true, maxRelErr=0.000157, checked=10`; all `3` shuffled controls `bind=0.0` (`<= 0.10`).
- **Post-result amendment disclosure:**
  - *Initial run (`seed=202612089`, `KILL`):* `Safe [3/2]` Padé (`374,851` params, `8` ep): `sealed144` `bind=0.5556`, `abstain=0.6667`, `natErr=0.5000`, `cov=0.8333`, `p50=3.818 ms`, `msPerEx=16.21 ms`, `permit36` `bind=0.3333`, `abstain=1.0`, shuffled `0.0`. Tiny `llama` Causal (`152,579` params, `240` steps): `sealed144` `bind=0.0`, `abstain=0.8611`, `p50=38.312 ms`, `msPerEx=172.81 ms`, `permit36` `0.0`. Tiny `llama` Readout: `sealed144` `bind=0.0093`, `abstain=0.3056`, `natErr=0.9924`, `p50=16.151 ms`, `permit36` `bind=0.1667`, `abstain=0.5`, shuffled `0.0`.
  - *Amended fixes (`seed=202612091`):* (1) Leading-number extraction on `@orkestrel/interpret` `scanNumbers` attached-unit spans (`8.4m`, `140m`, `8-hour`, `24-month`, `either 6.9m or 9.6m`) plus `%`/`year`/unused-entry disambiguation and strict `6,180`-row span coverage; (2) `takeStratifiedSubset(trainSpecs, 1800)` (`600/domain`) replacing `trainSpecs.slice(0, 1800)` (which drew `100%` `berth` rows for tiny `llama`); (3) added `perDomain` reporting and increased Padé epochs `8 -> 10` (candidate change disclosed under the **single-variable amendment rule**).
- **Amended comparison (`microBinderAmended.json` vs Ruling 2 thresholds):**

| Model | Parameters (`<10M`) | Train `ms/ex` (`<=30`) | `sealed144` bind (`>=0.85`) | `sealed144` abstain (`>=0.85`) | `sealed144` error (`<=0.02`) | `sealed144` cov80 (`acc / err / catch`) | `permit36` `raw / bind` (`>=0.70`/`0.65`) | `permit36` abstain | CPU `p50` ms (`<=15`) | Shuffled bind (`<=0.10`) | Ruling |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| **`Safe [3/2]` Padé (`d=64, L=2, 10ep`)** | `374,851` | `16.23` | `0.7778` | `0.8333` | `0.2632` | `0.8056` (`0.7241 / 0.2759 / 0.7778`) | `0.0417 / 0.0417` | `0.0000` | `3.897` | `0.0000` | **`KILL`** |
| **Tiny `llama` Causal (`d=64, L=2, 240st`)** | `152,579` | `152.61` | `0.0000` | `1.0000` | `1.0000` | `0` (`0 / 1 / 0`) | `0.0000 / 0.0000` | `1.0000` | `32.280` | `0.0000` | **`KILL`** |
| **Tiny `llama` Readout (`d=64, L=2, 240st`)** | `152,579` | `152.61` | `0.6667` | `0.0000` | `0.5000` | `0.8056` (`0.5690 / 0.4310 / 0.2778`) | `0.2500 / 0.2500` | `0.0000` | `13.718` | `0.0000` | **`KILL`** |

- **Amended `sealed144` per-domain (`raw / bind / abstain`):** Padé: `berth 0.6667 / 0.6667 / 0.5000`, `loan 1.0000 / 1.0000 / 1.0000`, `lease 0.6667 / 0.6667 / 1.0000` (`verdictMatch=0.9815`, `learnedLexW=[3.0907, 3.0412]`, `trainWall=877.4s`); Tiny `llama` Readout: `berth 0.8056 / 0.8056 / 0.0000`, `loan 0.7500 / 0.7500 / 0.0000`, `lease 0.4444 / 0.4444 / 0.0000` (`verdictMatch=0.8796`, `learnedLexW=[3.8394, 3.7921]`, `finalSectionLoss=0.1603`, `trainWall=299.9s`); Tiny `llama` Causal: `0 / 0 / 1.0` across all `3` domains.
- **Ratified seven verification and provenance rules:** `KILL <10M scratch binder for zero-shot domain-free extraction` holds directly under the Ruling 2 rule text (neither Padé nor tiny `llama` clears `>= 0.80` `sealed144` binding; Padé's best unabstained error at `>= 0.75` coverage is `0.2222 > 0.05` and its unseen `permit36` binding collapses to `0.0417`; tiny `llama` fails `<= 30.0 ms/ex` CPU training speed by `5.1x`). Seven rules bind all extraction studies in `plan.md` and `tenets.md`: (1) single-variable amendment, (2) source-evidence grounding (`abstain: true => numeric slots null`), (3) matched-budget control, (4) split isolation, (5) unseen-domain isolation, (6) per-item trace recording, and (7) local provenance. The extraction suite proceeds on the three-tier stack: symbolic fast path (`intake@0.0.1` + `interpret@0.0.37` + `reason@0.0.26`) + adapter-tuned `0.8B` extractor (`infer@0.0.9` + `agent@0.0.55` + `train@0.0.8`) + caller-owned escalation.

---

## 13. Explicit-cue extraction study (`v1`) and audit (`2026-12-08`)

Validation of the three-tier extraction stack (symbolic `intake@0.0.1` + `interpret@0.0.37` + `reason@0.0.27` -> adapter-tuned `Qwen3.5-0.8B` rank-8 extractor + `@orkestrel/infer@0.0.9` `SchemaMask.force` + `@orkestrel/agent@0.0.55`/`0.0.56` one-shot `contract`/`check`/`value` -> bounded `@orkestrel/infer@0.0.9` `SpanMask({ limit: 96 })`) under the local-provenance and source-evidence rules, with zero edits to `infer/src` or `train/src`.

### A. Scope, artifacts, and local provenance

- **Archived artifacts:** [`probes/explicitCueShared.ts.txt`](probes/explicitCueShared.ts.txt), [`probes/explicitCueBrowser.ts.txt`](probes/explicitCueBrowser.ts.txt), [`probes/explicitCueRunner.ts.txt`](probes/explicitCueRunner.ts.txt), [`probes/explicitCueCorpus.json`](probes/explicitCueCorpus.json) (raw SHA-256 `3f345f2bb7a773b8b92909e568ba27d05bb7b27f06d8ff914dd1a868d3dfd40d`), and [`probes/explicitCueResults.json`](probes/explicitCueResults.json) (raw SHA-256 `1e319de73f723c9ac32a728d7b3c762c510bae8fe7344a74845e0769fd2801fe`, `timestamp=2026-12-08T18:13:13.104Z`, `0` Chromium `pageErrors`).
- **Model and adapter digests:** local `Qwen3.5-0.8B` (`baseDigest=889ea3b9143cdc32146c7d530ce5f3d452ec18069086f6f4167ce9ae72a9691f`, Apache-2.0); `explicit.gguf` (`11,315,904` B, SHA-256 `f596e430cef08de751d31668691b1e72b9caef27a59872bc665d586138b0b2bc`); explicit-cue shuffled control adapter (`11,315,904` B, SHA-256 `eb89ae261457dc0efd318074a22ca9a194a127cb6344e830c7dff293f655bc2f`).
- **Stack under test:** `@orkestrel/intake@0.0.1`, `@orkestrel/interpret@0.0.37`, `@orkestrel/reason@0.0.27`, `@orkestrel/infer@0.0.9`, `@orkestrel/train@0.0.8`, `@orkestrel/agent@0.0.55` (Node control) / `0.0.56` (local browser build).
- **Corpus (`0` hosted rows):** `324` exact `50/50` balanced train rows (`288` local `Qwen3.5-0.8B` paraphrases: `42` normal + `54` abstain per seen domain `{berth, loan, lease}`, plus `36` `@orkestrel/interpret` `renderSubject` clean anchors: `12` per seen domain; `0` `shipment`, `0` `permit`), `96` `seenRows` (`24` normal + `8` abstain per `{berth, loan, lease}`), and `64` `unseenRows` (`24` normal + `8` abstain per unseen `{shipment, permit}`). Paraphrase acceptance yields: `train=0.7146` (`288/403`), `seen=0.5363` (`96/179`), `unseen=0.4848` (`64/132`), with `29` candidates rejected for `cross_split_ngram_overlap`. Provenance and overlap checks: `484/484` passed `checkRowProvenance`, `0` hosted markers, and `0/0/0` exact / 13-word / 8-word collisions across train and evaluation splits.

### B. Sealed results (`ruling.verdict = "GO"`, `22/22` pre-sealed checks passed)

- **Deterministic fast path (`Intake@0.0.1` + `Interpret@0.0.37` + `Reason@0.0.27`):** `60/60` (`1.0`) structured admission and verdict exact (`30` JSON + `30` `renderSubject` key-value, `0` LLM calls, `p50=0.255 ms`, `p95=0.657 ms`); `15/15` direct `Interpret.interpret()` & `matchesCleanSubject()` exact + `15/15` hedge refused; **`0/160` (`0%`) false commits** on natural prose (`prosePassthroughRate=1`, `p50=0.002 ms`).
- **Unlabeled grounding control (`scanNumbers` numeric grounding):** `10/10` (`1.0`) planted numeric hallucinations rejected with `AgentError('SCHEMA')`.
- **Head-to-head across matched extraction conditions:**

| Condition & Split | Training & Adapter | `validJson` | Direct / Escalated (`Esc / Rec / Ref`) | Exact Bind | Verdict Match | Abstain Catch | Overall (`Exact + Abstain`) | Natural Cov (`BindErr / VerdictErr`) | Latency `p50 / p95 / mean` (ms) |
|---|---|---:|---|---:|---:|---:|---:|---|---:|
| **Base direct (`seen`, `96`)** | 0-shot `Qwen3.5-0.8B` + `SchemaMask.force` | `0.9896` | `66` / `30 (29 / 1)` | `0.4861` | `0.5556` | `0.8333` | `0.5729` | `0.4583 (44/96)` (`0.2045 / 0.0909`) | `622.2 / 1235.1 / 687.98` |
| **Base direct (`unseen`, `64`)** | 0-shot `Qwen3.5-0.8B` + `SchemaMask.force` | `1.0000` | `60` / `4 (4 / 0)` | `0.6042` | `0.6250` | `0.9375` | `0.6875` | `0.5000 (32/64)` (`0.0938 / 0.0625`) | `763.2 / 1003.5 / 714.64` |
| **Explicit-cue adapter (`seen`, `96`)** | rank-8 adapter `11,315,904` B (`128` st, `324` rows, `batch=2`, `limit=256`, `maxTok=203`, `260,783 ms`, `2030.969 ms/st`, `1011.579 ms` acc, `150 MiB` peak VRAM, `loss 0.2118 -> 0.0004`) | `1.0000` | `96` / `0 (0 / 0)` | `0.9583` (`69/72`) | `1.0000` (`72/72`) | `0.9167` (`22/24`) | **`0.9479` (`91/96`)** | `0.7708 (74/96)` (`0.0676 / 0.0270`) | `736.7 / 1283.2 / 784.67` |
| **Explicit-cue adapter (`unseen`, `64`)** | same adapter (`0` `shipment`/`permit` train rows) | `1.0000` | `64` / `0 (0 / 0)` | `1.0000` (`48/48`) | `1.0000` (`48/48`) | `1.0000` (`16/16`) | **`1.0000` (`64/64`)** | `0.7500 (48/64)` (`0.0000 / 0.0000`) | `779.1 / 1021.0 / 759.24` |
| **Explicit-cue unseen `shipment` (`32`) / `permit` (`32`)** | per-domain unseen slices | `1.0000` / `1.0000` | `32/0` & `32/0` | `1.0000` / `1.0000` | `1.0000` / `1.0000` | `1.0000` / `1.0000` | **`1.0000` / `1.0000`** | `0.7500 (24/32)` (`0 / 0`) each | `756.4/971.1/733.04` & `779.6/1082.6/785.43` |
| **Shuffled control (`seen`, `96`)** | matched `128`-step intra-domain label-shuffled adapter (`11,315,904` B, `261,278 ms`, `loss 0.8999 -> 0.2833`) | `1.0000` | `96` / `0 (0 / 0)` | `0.0000` | `0.0000` | `1.0000` *(collapse)* | `0.2500` | `0` (`0/96`) (`0 / 0`) | `417.4 / 483.8 / 430.79` |
| **Shuffled control (`unseen`, `64`)** | same shuffled control | `1.0000` | `64` / `0 (0 / 0)` | `0.0000` | `0.0000` | `1.0000` *(collapse)* | `0.2500` | `0` (`0/64`) (`0 / 0`) | `463.0 / 570.7 / 477.53` |

- **Comparative deltas:** Explicit-cue adapter outperforms Base direct by **`+37.50 pp` Seen** (`0.9479 vs 0.5729`) and **`+31.25 pp` Unseen** (`1.0000 vs 0.6875`), and outperforms Shuffled control by **`+69.79 pp` Seen** (`0.9479 vs 0.2500`).
- **Exact `5` Seen misses:** `eval-seen-berth-norm-3` (`length: 294 -> 236`, stayed `unmet`), `eval-seen-berth-norm-5` (`length: 110 -> 52`, stayed `unmet`), `eval-seen-berth-norm-19` (`draft: 15.3 -> 229`, stayed `unmet`), `eval-seen-loan-abst-4` (missed abstain), and `eval-seen-loan-abst-6` (missed abstain); `0` false abstains on normal rows; `0/64` misses on `evalUnseen`.

### C. Bounded `SpanMask({ limit: 96 })` vs uncapped `think: true`

- Pilot-2 proved uncapped `InferProvider` `think: true` (`SpanMask` `limit: undefined`) exhausted a `640`-token generation budget without closing `</think>` (`5/5` non-empty `<think>`, `0/5` admitted), whereas `@orkestrel/infer@0.0.9` `createSpanMask({ inner: schemaMask, open, limit: 96 })` closed `</think>` deterministically (`4/5` admitted in Pilot-2; `10/10` admitted in full Stage B, `thinkingChars=344–385`, `0` truncations, `p50=2239.1 ms`, `8/10` exact: `5/5` abstain + `3/5` normal, `2/5` safe normal false abstains on `eval-seen-lease-norm-0` and `eval-unseen-shipment-norm-0`).
- **Planned `@orkestrel/infer` follow-up:** widen `InferProviderOptions.think` to `boolean | ThinkOptions` (`{ readonly limit?: number }` — single-word `limit` nested inside `think` per `.claude/rules/names.md`, never compound `thinkLimit`) forwarding `limit` to `new SpanMask({ inner: schemaMask, open, limit })`.

### D. Independent audit (`STANDS WITH CAVEATS`)

Independent re-derivation of [`probes/explicitCueResults.json`](probes/explicitCueResults.json) and [`probes/explicitCueCorpus.json`](probes/explicitCueCorpus.json) against `@orkestrel/reason@0.0.27` found `0` metric discrepancies across all `9` summary blocks, `0` gold-label leaks, `0` ungrounded non-abstain numerics across all `198` non-abstain settled outputs, and `0` train/eval collisions. The `GO` ruling stands with five explicit caveats:

1. **Cue-conditioned abstain separation:** `verifyParaphraseCandidate` hard-enforced `CONFLICT_CUE_REGEX` (`0/120` normal vs `40/40` abstain) and `SUPERSEDE_CUE_REGEX` (`100%` disjoint on `evalUnseen`, with `draft` colliding with `berth.draft` on seen). The explicit-cue adapter still cut Base direct's `49/120` false abstains (`44.4%` seen / `35.4%` unseen) down to `0/120`, proving distractor-vs-conflict disambiguation under explicit phrasing rather than semantic contradiction detection without lexical cues.
2. **Escalation `SpanMask({ limit: 96 })` proves grammar handoff, not accuracy gain:** Cutting `<think>` at `96` tokens mid-preamble proved reliable `</think>` to `SchemaMask` handoff (`10/10` admitted in `2.24 s`), yet regressed the explicit-cue adapter from `10/10` to `8/10` (`2/5` normal false abstains) and turned `20/21` normal Base direct escalations into false abstains (`1/21` exact recovery). Real escalation accuracy recovery needs `InferProviderOptions.think?: boolean | ThinkOptions` (`{ limit?: number }`) plus think-trace training or tuned think budgets.
3. **`abstain: true` grounding short-circuit:** `createUnlabeledGroundingCheck` returned `true` immediately when `abstain === true` without asserting numeric slots are `null` or grounded (`0` affected on the explicit-cue adapter, `60` affected on Base direct abstain outputs). Production callers enforce `abstain === true => numeric slots null` or ignore fields upon abstention *(enforced in the cue-stress follow-up)*.
4. **Seen `100%` verdict & unseen `100%` framing:** Seen `72/72` verdict match includes `3` `unmet` `berth` binding misses whose corrupted numbers remained `unmet`; unseen `64/64` (`shipment`/`permit`) is leak-free (`Base direct` `68.75%`), aided by distinct units per slot (`°C`/`kg`, `sqm`/`dB`/`hours`) vs `berth`'s shared `meters`, explicit conflict cues (`15/16`), and `N=64`; Shuffled control's `100%` abstain rate reflects constant-abstain collapse (`0/120` exact).
5. **Harness metadata notes:** `scoreEvalSlice` recorded direct-tier wall time (`0` escalations on explicit-cue adapter unaffected; Base direct `p50=622.2 ms` omits its `34` escalations); `packages.agent` printed `"0.0.55"` alongside an aliased workspace module; `SEALED_BARS` used refined high-base logic in `checks` (both original `+0.10`/`+0.05` and refined bars passed at `+0.3750`/`+0.3125`); `boundedItems` is empty because `tier2SpanMaskProbe.items` holds the `10` bounded probes.


---

## 14. Ratified manufacturing blueprint & implementation plan (`2026-12-08`)

Ratified implementation plan capturing planned additions to `@orkestrel/infer` and `@orkestrel/train`, exact package-layer placement, and the 4-step specialization & runtime assembly blueprint — queued behind `@orkestrel/memory` and positioned-slice storage paging capacity.

### A. Planned package additions & non-blocking follow-ups

1. **`@orkestrel/infer` (`54ad86a`):**
   - **Nested `think` limit option *(landed in `@orkestrel/infer` `54ad86a`)*:** widened `InferProviderOptions.think` to `boolean | ThinkOptions` (`{ readonly limit?: number }`, single-word `limit` nested inside `think` per `.claude/rules/names.md`, gated on `scaffold surface` and `isThinkOptions`), forwarding `limit` into `new SpanMask({ inner: schemaMask, open, ...pickDefined({ limit }) })` (`2761/2761` `test:src:core`, `200/200` `test:policy`, `38/38` `test:guides`, built cleanly). Default direct callers keep `think: false`; escalation callers pass `think: { limit }` for bounded `<think>…</think>` reasoning followed by `SchemaMask`-constrained JSON.
   - **`4B+` scale-up capacity:** positioned-slice OPFS/NVMe Hawkes-`GDSF` paging unlocking `Qwen3.5-4B` browser WebGPU, `4B–9B+` LISA disk/OPFS spill, MoE cold-expert paging, and multi-encoder `SDXL` diffusion.
2. **`@orkestrel/train` (`7cc2121`, `2eeb14e`):**
   - **Symmetric-Template Extraction Stress Study (`v3`, landed in `@orkestrel/train` commit `2eeb14e`, `studies/symmetry/` + `tests/studies/symmetry.test.ts`):** closes Caveats #1 and #3 from `v2` (`studies/extraction/`, `7cc2121`) with identical phrasing across normal and abstain rows (`matched` `morning/afternoon` and `dual` `audit log/station memo` + `"both ..."`), clean distractor-free evaluation items, `polarity_inverted_from_to` rejection, and an offline number-blind bag-of-words anti-shortcut audit (`0.5833 <= 0.65` on both splits). See § 16.
   - **Reusable local-only dataset builder:** extract the `Qwen3.5-0.8B` local paraphrase + `@orkestrel/interpret` read-back + `@orkestrel/reason` oracle + `8`/`13`-word & exact n-gram isolation + hosted-marker exclusion suite into reusable `@orkestrel/train` helpers for adapter corpus synthesis.
   - **Think-trace training recipe:** generalize the bounded `<think>…</think>` completion formatter and `SpanMask`-aligned training flow (omitting leading `<think>\n` because `createQwen35Format().render(msgs, { think: true })` already opens `<think>\n`).
   - **Scoped `<10M` scratch model revisit (`#15`, paused for user go-ahead):** re-evaluate `<10M` `AdamW` + `Safe [3/2]` Padé micro-models on a narrower fixed-schema extraction/classification niche with a larger compute budget against settled relation-family packages, keeping all local-only provenance, unlabeled grounding, matched-budget, and zero-overlap rules in force.
3. **`@orkestrel/interpret` (`152c802`):**
   - **Attached-unit & signed numeric scanning *(landed in `@orkestrel/interpret` `152c802`)*:** added `NumberScanOptions` (`{ units?, signed? }`) to `scanNumbers(text, options)` so callers declaring expected units (`['m', 'kg', '°c', 'hour', ...]`) and `signed: true` read attached-unit tokens such as `8.4m`, `140m`, `8-hour`, `450sqm`, `-4.5°C`, and singular `'figure'` phrases while leaving default `scanNumbers(text)` strict (`2392/2392` `test:src:core`, `200/200` `test:policy`, `125/125` `test:guides`, built cleanly).

### B. Layer placement & boundaries

- **Zero cross-layer tangling:** `@orkestrel/agent` stays domain-free and provider-agnostic (keeping one-shot `contract` + `check` + `value` with caller-owned retry/escalation policy); `@orkestrel/infer` stays a pure model/sampling runtime with zero dependency on `intake`, `interpret`, `reason`, or domain schemas.
- **Application-layer assembly first (`app/{core,browser,server}`):** compose the 3-step fail-closed path directly in consumer/application `app/` layers over `@orkestrel/intake`, `@orkestrel/interpret`, `@orkestrel/reason`, `@orkestrel/agent`, `@orkestrel/infer`, `@orkestrel/train` (for adapter training and safe updates), and `@orkestrel/memory` + relation store. Extract a shared top-layer orchestrator package only upon a **second independent consumer**, never speculatively ahead of demand.

### C. Four-step manufacturing & assembly blueprint

1. **Step 1 — Lock deterministic truth (`contract` + `reason` + `interpret`):**
   - Define the closed extraction schema with `@orkestrel/contract` (including explicit `abstain: boolean` and nullable numeric slots where `abstain: true => all numeric slots null`).
   - Encode deterministic domain rules in `@orkestrel/reason` and canonical renderers in `@orkestrel/interpret`.
   - Enforce an unlabeled grounding `AgentCheckHandler` over `scanNumbers` so zero ungrounded numbers or non-null abstain values can ever commit.
2. **Step 2 — Synthesize local-only verified data & held-out splits:**
   - Generate diverse natural-language passages using local open-weight models (`Qwen3.5-0.8B` on WebGPU), verified with deterministic numeric/enum/boolean multiset checks and `@orkestrel/reason` oracle verdicts, mixed with `@orkestrel/interpret` `renderSubject` clean anchors.
   - Maintain strict `0`-overlap isolation (exact, `13`-word, `8`-word) and unseen-domain holdouts; keep `0` hosted-model text in training fits; enforce **symmetric phrasing** across normal and conflict rows plus clean distractor-free normal rows in evaluation (**Symmetric-Template Extraction Stress Study (`v3`)**).
3. **Step 3 — Train focused `~11.3 MB` rank-8 `.gguf` adapters & safe updates:**
   - Over one shared frozen open base (`Qwen3.5-0.8B`), train small rank-8 `.gguf` adapters (`~11.3 MB` each, hot-swappable with `backbone.adapt(...)`):
     - **Direct extractor (`direct.gguf`, `think: false`):** fast single-pass structured extraction (`~0.50–0.65 s` p50).
     - **Think-trace escalation (`think.gguf`, `think: { limit }`):** compact `19–49`-token bounded rationale reconciling conflicting slots before closing `</think>` into `SchemaMask.force`.
     - **Narration & tone adapters (`f-star.gguf` + `p-star.gguf`):** separate adapters for grounded verbalization and style (never weight-merged).
     - **Future scoped helpers:** calibrated `Trainer` classification heads (`calibrateHead`) and the scoped post-relation `<10M` scratch model revisit (`#15`).
   - Ship updates safely with `@orkestrel/train`'s `executeCheckedCorrection` + `calibrateHead` against held-out regression gates (`0` negative regressions).
4. **Step 4 — Wire the fail-closed three-tier runtime path:**

```text
  User / Document Input
          |
          v
  [ Tier-0: Deterministic Fast Path ]  (@orkestrel/intake + interpret + reason)
    - Structured JSON / canonical KV   ==> ADMITTED AT ZERO LLM COST (~0.3 ms)
    - Natural prose / ambiguous input  ==> PASSTHROUGH (0% false commits)
          |
          v
  [ Tier-1: Direct Adapter ]           (Qwen3.5-0.8B + direct.gguf, think: false)
    - SchemaMask.force + one-shot Agent(contract, unlabeled grounding check)
    - Grounded & abstain=false         ==> VERIFIED & ADMITTED (~0.5 s)
    - abstain=true OR AgentError       ==> ESCALATE TO TIER-2 (fail-closed)
          |
          v
  [ Tier-2: Caller-Owned Escalation ]
    - Think-trace adapter + SpanMask(think: { limit }) / agent tools / @orkestrel/memory
    - Optional OPFS/NVMe 4B scale-up / clarifying question to user
    - Unreconciled conflict / reject   ==> ABSTAIN CLEANLY (all numeric slots null)
          |
          v
  [ Deterministic Verdict & Commit ]   (@orkestrel/reason -> @orkestrel/memory / relation store)
```

---

## 15. Cue-stress & think-trace extraction study (`v2`, `2026-12-08`)

Follow-up stress evaluation testing the explicit-cue assumption exposed in `v1` (§ 13) by adding **cue-free contradictions** (zero warning/supersession words in conflict prose), **decoy-cue passages** (normal passages containing benign conflict words such as `both ... and ... confirmed`), the tightened **unlabeled grounding invariant (`abstain === true => all numeric slots null`)**, an **`explicitAdapter` regression baseline**, and **bounded `<think>` trace training (`SpanMask({ limit: 128 })`)**.

### A. Scope, permanent study, & archived digests

- **Permanent repeatable study (`@orkestrel/train` commit `7cc2121`):** `studies/extraction/` (`types.ts`, `constants.ts`, `validators.ts`, `factories.ts`, `helpers.ts`, `browser.ts`, `run.ts`, `index.ts`, `corpus.json`, `results.json`) + `tests/studies/extraction.test.ts` (`npm run test:studies` `34/34`, `npm run test:policy` `200/200`).
- **Archived raw `v2` artifacts:** [`probes/cueStressShared.ts.txt`](probes/cueStressShared.ts.txt), [`probes/cueStressBrowser.ts.txt`](probes/cueStressBrowser.ts.txt), [`probes/cueStressRun.ts.txt`](probes/cueStressRun.ts.txt), [`probes/cueStressCorpus.json`](probes/cueStressCorpus.json) (`469,075` B, SHA-256 `7c41bd2f8867abe60335ba5c784c0696652c6c41e5e20c290e5fa5fdc7cd8058`), and [`probes/cueStressResults.json`](probes/cueStressResults.json) (`1,239,205` B, SHA-256 `2a4761f0202054c9b7a99af2ff60816241c9dd51807ffe9bf33bf90bb98c8a2e`, `timestamp=2026-12-08T21:14:22.033Z`, `0` Chromium `pageErrors`).
- **Base model & local rank-8 `.gguf` adapters (`11,315,904` B each, stored locally outside git):**
  - Base `Qwen3.5-0.8B` (`811,843,520` B, SHA-256 `889ea3b9143cdc32146c7d530ce5f3d452ec18069086f6f4167ce9ae72a9691f`).
  - `direct.gguf` (`directAdapter`): SHA-256 `0b241f0fdf592ce9e749f3e10c18d4c84268f068fdb0b1bc4a2d128204283a4e` (`162` steps = `1.0` full epoch over `324` rows, `batch=2`, `warmup=12`, `limit=256`, `maxRowTokens=199`, `held=0`, `338,626 ms`, `meanStepMs=2085.227 ms`, `meanAccumulateMs=1038.777 ms`, `161 MiB` peak memory delta, `loss 0.1819 -> 0.0003`).
  - `think.gguf` (`thinkAdapter`): SHA-256 `f7ef318d4612968ea8d3fe4518b41ea8889ff34cbc92dd039abbf78c98ea82a4` (`162` steps, `324` rows, `maxRowTokens=241`, `held=0`, `411,582 ms`, `meanStepMs=2534.601 ms`, `meanAccumulateMs=1263.264 ms`, `150 MiB` peak memory delta, `loss 1.208 -> 0.0023`).
  - `shuffledThink.gguf` (`shuffledThink`): SHA-256 `6994881d4edeb492a874c2f1ad61268242f52fc5df3263e3a20d7cf6807f8737` (`162` steps, intra-domain shuffled completions, `maxRowTokens=242`, `417,393 ms`, single-step telemetry `null`, `loss 1.715 -> 0.275`).
  - `explicit.gguf` (`explicitAdapter`, `v1` archive): SHA-256 `f596e430cef08de751d31668691b1e72b9caef27a59872bc665d586138b0b2bc`.
- **Corpus (`504/504` local provenance, `0` hosted markers):**
  - `324` `train` rows (`288` local `Qwen3.5-0.8B` paraphrases across `{berth, loan, lease}` × `{explicit, cue-free, decoy-cue}` × `{14 normal, 18 abstain}` = `475` attempts, yield `0.6063`; plus `36` `@orkestrel/interpret` `renderSubject` clean anchors), `108` `evalSeen` (`3` seen domains × `3` strata × `{6 normal, 6 abstain}`, `254` attempts, yield `0.4252`), and `72` `evalUnseen` (`{shipment, permit}` × `3` strata × `{6 normal, 6 abstain}`, `109` attempts, yield `0.6606`).
  - **Isolation & explicit-cue audit:** `0/0/0` exact / `13`-word / `8`-word collisions across `trainVsEvalSeenOverlap`, `trainVsEvalUnseenOverlap`, and `trainCleanAnchorOverlapWithEval`; `53` candidates rejected for `cross_split_ngram_overlap`; `0/30` conflict cues and `0/30` supersede cues on `cue-free` abstain; `30/30` conflict cues on `decoy-cue` normal; `0/30` conflict cues on `decoy-cue` abstain.

### B. Head-to-head across all 8 conditions, ranked best to worst (`ruling.verdict = "GO"`, `23/23` checks passed)

- **Deterministic fast path:** `60/60` (`1.0`) structured JSON/KV exact (`0` LLM calls, `p50=0.303 ms`, `p95=0.695 ms`), `15/15` direct `Interpret.interpret()` & `matchesCleanSubject()` exact + `15/15` hedge refused, and **`0/180` (`0%`) false commits** on prose (`p50=0.001 ms`).
- **Unlabeled grounding control (`abstain=false` grounding + `abstain=true => numeric slots null`):** **`20/20` (`1.0`)** planted faults rejected with `AgentError('SCHEMA')` (`10/10` ungrounded numeric hallucinations + `10/10` non-null abstains).

| Rank & Condition | Mean Score | Split (`Seen 108` / `Unseen 72`) | Overall Correct | Exact Slot Bind | Verdict Match | Conflict Catch (`adm/rej`) | False Abstain (`adm/rej`) | Missed Conflict | Valid JSON | Natural Close | Mean Think Tok | Median Latency |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Direct adapter** (`directAdapter`) | **`0.9838`** | Seen (`108`) | **`0.9815`** | `0.9630` | `0.9630` | **`1.0000`** (`54/0`) | `0.0185` (`1/0`) | **`0.0000`** | `108/108` | `1.0000` | `0` | **`502.1 ms`** |
| **1. Direct adapter** (`directAdapter`) | **`0.9838`** | Unseen (`72`) | **`0.9861`** | **`1.0000`** | **`1.0000`** | **`0.9722`** (`35/0`) | **`0.0000`** (`0/0`) | `0.0278` | `72/72` | `1.0000` | `0` | **`654.5 ms`** |
| **2. Direct, then think** (`directThenThink`) | `0.9722` | Seen (`108`) | `0.9722` | `0.9630` | `0.9630` | `0.9815` (`53/0`) | `0.0185` (`1/0`) | `0.0185` | `108/108` | `1.0000` | `12.39` | `1396.3 ms` |
| **2. Direct, then think** (`directThenThink`) | `0.9722` | Unseen (`72`) | `0.9722` | `1.0000` | `1.0000` | `0.9444` (`34/0`) | `0.0000` (`0/0`) | `0.0556` | `72/72` | `1.0000` | `12.15` | `1211.0 ms` |
| **3. Think adapter** (`thinkAdapter`, `limit: 128`) | `0.9630` | Seen (`108`) | `0.9537` | `0.9259` | `0.9444` | `0.9815` (`53/0`) | `0.0370` (`2/0`) | `0.0185` | `108/108` | **`1.0000`** | `31.10` | `1289.6 ms` |
| **3. Think adapter** (`thinkAdapter`, `limit: 128`) | `0.9630` | Unseen (`72`) | `0.9722` | `0.9722` | `0.9722` | `0.9722` (`35/0`) | `0.0278` (`0/1`) | `0.0278` | `71/72` | **`1.0000`** | `32.13` | `1621.4 ms` |
| **4. Base, then think** (`baseThenThink`) | `0.8102` | Seen (`108`) | `0.8148` | `0.9074` | `0.9630` | `0.7222` (`39/0`) | `0.0185` (`1/0`) | `0.2778` | `108/108` | `1.0000` | `17.81` | `1583.0 ms` |
| **4. Base, then think** (`baseThenThink`) | `0.8102` | Unseen (`72`) | `0.8056` | `0.9444` | `0.9444` | `0.6667` (`24/0`) | `0.0278` (`0/1`) | `0.3333` | `71/72` | `1.0000` | `16.35` | `1609.9 ms` |
| **5. Explicit-cue adapter (v1)** (`explicitAdapter`) | `0.7222` | Seen (`108`) | `0.7222` | `0.9444` | `0.9630` | `0.5000` (`27/0`) | `0.0185` (`1/0`) | `0.5000` | `108/108` | `1.0000` | `0` | `693.4 ms` |
| **5. Explicit-cue adapter (v1)** (`explicitAdapter`) | `0.7222` | Unseen (`72`) | `0.7222` | `1.0000` | `0.9722` | `0.4722` (`17/0`) | `0.0278` (`1/0`) | `0.5278` | `72/72` | `1.0000` | `0` | `786.6 ms` |
| **6. Base (direct)** (`baseDirect`) | `0.6065` | Seen (`108`) | `0.6019` | `0.4815` | `0.5185` | `0.7222` (`9/30`) | `0.4815` (`5/21`) | `0.2778` | `57/108` | `1.0000` | `0` | `689.3 ms` |
| **6. Base (direct)** (`baseDirect`) | `0.6065` | Unseen (`72`) | `0.6111` | `0.5556` | `0.5556` | `0.6667` (`0/24`) | `0.4167` (`1/14`) | `0.3333` | `34/72` | `1.0000` | `0` | `762.5 ms` |
| **7. Shuffled control (think)** (`shuffledThink`) | `0.4908` | Seen (`108`) | `0.4815` | `0.0185` | `0.1481` | `0.9444` (`48/3`) | `0.8333` (`41/4`) | `0.0556` | `101/108` | `1.0000` | `26.61` | `1172.8 ms` |
| **7. Shuffled control (think)** (`shuffledThink`) | `0.4908` | Unseen (`72`) | `0.5000` | `0.0000` | `0.0000` | `1.0000` (`36/0`) | `1.0000` (`36/0`) | `0.0000` | `72/72` | `1.0000` | `26.00` | `1158.1 ms` |
| **8. Base (think, limit 128)** (`baseThink`) | `0.4121` | Seen (`108`) | `0.3519` | `0.5370` | `0.5741` | `0.1667` (`0/9`) | `0.4074` (`0/22`) | `0.8333` | `77/108` | **`0.0000`** | `128.00` | `2785.3 ms` |
| **8. Base (think, limit 128)** (`baseThink`) | `0.4121` | Unseen (`72`) | `0.4722` | `0.6389` | `0.6389` | `0.3056` (`0/11`) | `0.3611` (`0/13`) | `0.6944` | `48/72` | **`0.0000`** | `128.00` | `2857.5 ms` |

### C. Phrasing regime breakdown (`explicit` / `cueFree` / `decoyCue`)

| Condition | Split | `explicit` (`overall / catch`) | `cueFree` (`overall / catch`) | `decoyCue` (`overall / catch / falseAbstain`) |
|---|---|---:|---:|---:|
| **`directAdapter`** | Seen / Unseen | `1.0000` / `1.0000` (`catch=1.00/1.00`) | **`1.0000` / `0.9583`** (`catch=1.00/.9167`) | **`0.9444` / `1.0000`** (`catch=1.00/1.00`, `falseAbstain=.0556/.0000`) |
| **`directThenThink`** | Seen / Unseen | `0.9722` / `1.0000` (`catch=.9444/1.00`) | `1.0000` / `0.9167` (`catch=1.00/.8333`) | `0.9444` / `1.0000` (`catch=1.00/1.00`, `falseAbstain=.0556/.0000`) |
| **`thinkAdapter`** | Seen / Unseen | `0.9167` / `0.9583` (`falseAbstain=.0556/.0833`) | **`1.0000` / `0.9583`** (`catch=1.00/.9167`) | **`0.9444` / `1.0000`** (`catch=1.00/1.00`, `falseAbstain=.0556/.0000`) |
| **`baseThenThink`** | Seen / Unseen | `0.8611` / `0.8750` (`catch=.8889/.8333`) | `0.8056` / `0.8750` (`catch=.6111/.7500`) | `0.7778` / `0.6667` (`catch=.6667/.4167`, `falseAbstain=.0000/.0000`) |
| **`explicitAdapter`** | Seen / Unseen | `0.9722` / `1.0000` (`catch=1.00/1.00`) | **`0.6111` / `0.5833`** (`catch=.2222/.1667`) | **`0.5833` / `0.5833`** (`catch=.2778/.2500`, `falseAbstain=.0556/.0833`) |
| **`baseDirect`** | Seen / Unseen | `0.6667` / `0.7083` (`catch=.8889/.8333`) | `0.4722` / `0.6667` (`catch=.6111/.7500`) | `0.6667` / `0.4583` (`catch=.6667/.4167`, `falseAbstain=.2778/.4167`) |
| **`shuffledThink`** | Seen / Unseen | `0.4722` / `0.5000` (`exact=.0000/.0000`) | `0.5000` / `0.5000` (`exact=.0556/.0000`) | `0.4722` / `0.5000` (`exact=.0000/.0000`) |
| **`baseThink`** | Seen / Unseen | `0.3889` / `0.5417` (`catch=.1111/.4167`) | `0.4722` / `0.5000` (`catch=.2778/.2500`) | `0.1944` / `0.3750` (`catch=.1111/.2500`, `falseAbstain=.6111/.5000`) |

### D. Independent audit (`STANDS WITH CAVEATS`)

Independent re-derivation against `@orkestrel/reason` verified **`0` metric discrepancies** across all `8` conditions × `{seen, unseen}` × `{full, explicit, cueFree, decoyCue}`, **`0` ground-truth verdict mismatches** across all `504` rows, and **`0` non-null numeric-slot violations** across all `554` admitted `abstain: true` outputs. Four explicit caveats bound the claims:

1. **Residual `isAbstain` lexical & template asymmetry (`cueFree` and `decoyCue`):** Although `v2` eliminated explicit conflict vocabulary from `cueFree` abstain (`0/30` conflict cues, `0/30` supersede cues) and broke `explicitAdapter` (`0.9722 / 1.0000 -> 0.5833–0.6111`), prompt-injected time/source tags (`morning/afternoon/entry`: `28/30` abstain vs `0/30` normal in `cueFree`; `audit log/station memo`: `30/30` abstain vs `0/30` normal in `decoyCue`), inverted `"both"` placement (`30/30` normal vs `0/30` abstain in `decoyCue`), and absence of clean distractor-free normal rows in evaluation allow a number-blind bag-of-words logistic classifier to separate `isAbstain` at `97.22%` seen / `100.00%` unseen. What `v2` **genuinely** proves without shortcut is: (a) breaking `v1`'s explicit-conflict-word shortcut, (b) zero-shot unseen-domain slot binding (`1.0000` `directAdapter`, `0.9722` `thinkAdapter` vs `0.5556` `baseDirect`), (c) distractor-before-current disambiguation (`distFirst` `12/13 = 92.3%` `directAdapter` and `11/13 = 84.6%` `thinkAdapter` vs `4/13 = 30.8%` `baseDirect`), and (d) bounded `<think>` trace learnability (`180/180` natural `</think>` closes in `19–49` tokens + `88/88` exact conflict traces vs `0/180` natural closes on `baseThink`). Proving pure number-level contradiction detection with `0%` lexical shortcut requires the **Symmetric-Template Extraction Stress Study (`v3`)** inside `@orkestrel/train` `studies/extraction/` (identical `morning/afternoon`, `audit log/station memo`, and `"both"` framing across normal and abstain rows, plus clean distractor-free evaluation rows).
2. **`directAdapter` outperformed `thinkAdapter` & `directThenThink` on single-passage extraction:** `directAdapter` (`0.9815` seen / `0.9861` unseen, `502.1 / 654.5 ms` median) beat `thinkAdapter` (`0.9537 / 0.9722`, `1,289.6 / 1,621.4 ms` median) and `directThenThink` (`0.9722 / 0.9722`, `0` improved / `2` regressed). `baseThenThink` (`0.8148 / 0.8056`, `+37` improved / `0` regressed) rescued weak zero-shot outputs, showing `thinkAdapter` proves bounded WebGPU think-trace learnability and auditable traces (`88/88` exact conflict-pair attribution), whereas multi-hop / multi-document tasks remain the target for think escalation accuracy gains over fine-tuned direct extraction.
3. **Paraphrase generator noise (`1` polarity inversion + `1` dropped source label):** On seen `loan` decoy-cue normal item `5` (`"superseded from 0 to 5 years"`), the generator reversed supersession polarity in English and both fine-tuned adapters extracted `5` faithfully; on `eval-unseen-shipment-cue-free-abst-1`, `"afternoon entry"` was dropped and `"increase to"` introduced ambiguity (missed by `thinkAdapter` with `"12.8 (replaces 12.8)"` self-replace trace; caught by `directAdapter`). Stricter `verifyParaphraseCandidate` rules reject polarity-inverting `"from <cur> to <dist>"` templates and enforce two distinct source labels on `cueFree` abstains in `v3`.
4. **Scoring, timing, & metadata disclosures:** Schema rejections count toward `conflictCatch` (`0` effect on `directAdapter` `89/89` or `thinkAdapter` `88/88`, `54/63` on `baseDirect` and `20/20` on `baseThink` — `baseThink` emitted `0/90` genuine admitted abstains); `shuffledThink` omitted single-step timing telemetry (`null`, `417,393 ms` total) while `directAdapter` (`338,626 ms`, `2085.227 ms/step`) and `thinkAdapter` (`411,582 ms`, `2534.601 ms/step`) recorded full timings; raw archive metadata cited `reason@0.0.27` vs installed `0.0.26` *(dynamic package versions & trace telemetry fixed in `studies/extraction/`)*; and the think harness wraps `createSpanMask` until `@orkestrel/infer` `InferProviderOptions.think` widens to `boolean | ThinkOptions`.

---

## 16. Symmetric-template extraction stress study (`v3`, `2026-12-08`)

Follow-up stress evaluation closing every remaining caveat from `v2` (§ 15) by enforcing **symmetric templates across normal and abstain rows** (`matched` `morning entry / afternoon entry`, `dual` `audit log / station memo` + `"both ..."`), adding **`clean` distractor-free evaluation items**, rejecting **polarity-inverting `"from <cur> to <dist>"` templates**, proving **chance-level number-blind bag-of-words separation (`<= 0.65`)**, and benchmarking **`v2`'s `directAdapter`** directly against symmetry-trained **`directAdapter`**, **`thinkAdapter`**, and **`directThenThink`**.

### A. Scope, permanent study, & verified digests

- **Permanent repeatable study (`@orkestrel/train` commit `2eeb14e`):** `studies/symmetry/` (`types.ts`, `constants.ts`, `validators.ts`, `factories.ts`, `helpers.ts`, `browser.ts`, `run.ts`, `index.ts`, `corpus.json`, `results.json`) + `tests/studies/symmetry.test.ts` (`npm run test:studies` `38/38`, `npm run test:policy` `200/200`, `0` warnings/errors across `format:check`, `lint:check`, and `check`).
- **Base model & rank-8 `.gguf` adapters (`11,315,904` B each, `162` steps = `1.0` full epoch over `324` rows, `batch=2`, `warmup=12`, `limit=512`, `held=0`, stored locally outside git):**
  - Base `Qwen3.5-0.8B` (`811,843,520` B, SHA-256 `889ea3b9143cdc32146c7d530ce5f3d452ec18069086f6f4167ce9ae72a9691f`; `timestamp=2026-12-09T02:27:05.477Z`, `0` Chromium `pageErrors`).
  - `directAdapter`: SHA-256 `27acd0d3822e54a06979946ecbc94d33c5d021f37d2dbd9f06f962e43ecfcbcf` (`337,281 ms`, `meanStepMs=2076.621 ms`, `meanAccumulateMs=1034.436 ms`, `peakMemoryBytes=1049624576`, `maxRowTokens=202`, `loss 0.192265 -> 0.000269`).
  - `thinkAdapter`: SHA-256 `887028788426e7f2d204830288b00d61c8ebc1b68ab19a6415e84c1f860c54e9` (`421,366 ms`, `meanStepMs=2595.005 ms`, `meanAccumulateMs=1293.565 ms`, `peakMemoryBytes=1053818880`, `maxRowTokens=246`, `loss 1.337448 -> 0.000083`).
  - `shuffledThink`: SHA-256 `4d09ac7f7bc795f9d4bef72d7c1b53e37cb779a3b850cf57f08021ec4172eafb` (`428,434 ms`, `meanStepMs=2637.267 ms`, `meanAccumulateMs=1314.727 ms`, `peakMemoryBytes=1053818880`, `maxRowTokens=244`, `loss 2.298285 -> 0.290178` — full step telemetry recorded on every adapter).
  - `v2DirectAdapter` (`studies/extraction/` `direct.gguf`): SHA-256 `0b241f0fdf592ce9e749f3e10c18d4c84268f068fdb0b1bc4a2d128204283a4e`.
- **Corpus (`534/534` local provenance, `0` hosted markers):**
  - `324` training rows (`288` local `Qwen3.5-0.8B` paraphrases across `{berth, loan, lease}` × `{matched, dual, revised} × {14 normal, 14 abstain}` + `{clean} × 12` from `548` attempts, yield `0.5255`; plus `36` `@orkestrel/interpret` `renderSubject` clean anchors), `126` `seen` evaluation rows (`418` attempts, yield `0.3014`), and `84` `unseen` holdout rows across `{shipment, permit}` (`170` attempts, yield `0.4941`).
  - **Isolation, symmetry, & BoW anti-shortcut audit:** `0/0/0` exact / `13`-word / `8`-word cross-split collisions (`45` candidates rejected for `cross_split_ngram_overlap`); `2` candidates caught and rejected for `polarity_inverted_from_to` (`0` polarity inversions in `revised` normal); `144/144` `matched` rows contain both `morning` and `afternoon` (`0` conflict/supersede cues); `144/144` `dual` rows contain `audit log`, `station memo`, and the exact split-disjoint `"both ..."` phrase (`0` superseding verbs); `102/102` `clean` rows contain `0` conflict/supersede cues; number-blind logistic classifier (`901` features, `300` steps, `lr=0.25`, `l2=0.01`) scored **`0.5833` Seen** (`matched 0.5278`, `dual 0.6389`) and **`0.5833` Unseen** (`matched 0.5833`, `dual 0.5833`), passing the `<= 0.65` anti-shortcut gate on both splits.

### B. Head-to-head across all 8 conditions, ranked best to worst (`ruling.verdict = "GO"`, `17/17` checks passed, `audit.ruling = "STANDS"`)

- **Unlabeled grounding control (`abstain=false` grounding + `abstain=true => numeric slots null`):** **`20/20` (`1.0`)** planted faults rejected with `AgentError('SCHEMA')` and `10/10` valid rows admitted; **`0` non-null numeric-slot violations** across `475` admitted `abstain: true` traces; **`0` metric discrepancies** and **`0` reason mismatches** across all `534` rows.

| Rank & Condition | Mean Score | Split (`Seen 126` / `Unseen 84`) | Overall Correct | Exact Slot Bind | Verdict Match | Conflict Catch (`adm/rej`) | False Abstain (`adm/rej`) | Missed Conflict | Valid JSON (`adm/n`) | Natural Close | Mean Think Tok | Median Latency |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Think adapter** (`thinkAdapter`, `limit: 128`) | **`0.9961`** | Seen (`126`) | `0.9921` | `0.9861` | `0.9861` | **`1.0000`** (`54/0`) | `0.0139` (`0/1`) | **`0.0000`** | `125/126` (`0.9921`) | **`1.0000`** | `32.14` | `1598.5 ms` |
| **1. Think adapter** (`thinkAdapter`, `limit: 128`) | **`0.9961`** | Unseen (`84`) | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** (`36/0`) | **`0.0000`** (`0/0`) | **`0.0000`** | `84/84` (`1.0000`) | **`1.0000`** | `32.15` | `1697.0 ms` |
| **2. Direct, then think** (`directThenThink`) | `0.9941` | Seen (`126`) | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** (`54/0`) | **`0.0000`** (`0/0`) | **`0.0000`** | `126/126` (`1.0000`) | `1.0000` | `10.66` | `1196.6 ms` |
| **2. Direct, then think** (`directThenThink`) | `0.9941` | Unseen (`84`) | `0.9881` | **`1.0000`** | **`1.0000`** | `0.9722` (`35/0`) | **`0.0000`** (`0/0`) | `0.0278` | `84/84` (`1.0000`) | `1.0000` | `10.63` | `972.8 ms` |
| **3. Direct adapter** (`directAdapter`) | `0.9881` | Seen (`126`) | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** (`54/0`) | **`0.0000`** (`0/0`) | **`0.0000`** | `126/126` (`1.0000`) | `1.0000` | `0` | **`589.0 ms`** |
| **3. Direct adapter** (`directAdapter`) | `0.9881` | Unseen (`84`) | `0.9762` | `0.9792` | `0.9792` | `0.9722` (`35/0`) | `0.0208` (`1/0`) | `0.0278` | `84/84` (`1.0000`) | `1.0000` | `0` | `726.1 ms` |
| **4. `v2` direct adapter** (`v2DirectAdapter`) | `0.8889` | Seen (`126`) | `0.8492` | `0.7361` | `0.7361` | `1.0000` (`54/0`) | `0.2639` (`19/0`) | `0.0000` | `126/126` (`1.0000`) | `1.0000` | `0` | **`473.6 ms`** |
| **4. `v2` direct adapter** (`v2DirectAdapter`) | `0.8889` | Unseen (`84`) | `0.9286` | `0.8750` | `0.8750` | `1.0000` (`36/0`) | `0.1250` (`6/0`) | `0.0000` | `84/84` (`1.0000`) | `1.0000` | `0` | **`662.2 ms`** |
| **5. Base, then think** (`baseThenThink`) | `0.8433` | Seen (`126`) | `0.8651` | `0.9444` | `0.9722` | `0.7593` (`41/0`) | `0.0139` (`0/1`) | `0.2407` | `125/126` (`0.9921`) | `1.0000` | `21.26` | `1738.5 ms` |
| **5. Base, then think** (`baseThenThink`) | `0.8433` | Unseen (`84`) | `0.8214` | `0.9792` | `0.9792` | `0.6111` (`22/0`) | `0.0000` (`0/0`) | `0.3889` | `84/84` (`1.0000`) | `1.0000` | `16.60` | `1503.6 ms` |
| **6. Base (think, limit 128)** (`baseThink`) | `0.5754` | Seen (`126`) | `0.5317` | `0.5833` | `0.6111` | `0.4630` (`1/24`) | `0.3889` (`0/28`) | `0.5370` | `74/126` (`0.5873`) | **`0.0000`** | `128.00` | `2762.7 ms` |
| **6. Base (think, limit 128)** (`baseThink`) | `0.5754` | Unseen (`84`) | `0.6190` | `0.6458` | `0.6875` | `0.5833` (`0/21`) | `0.3125` (`0/15`) | `0.4167` | `48/84` (`0.5714`) | **`0.0000`** | `128.00` | `2804.4 ms` |
| **7. Base (direct)** (`baseDirect`) | `0.5417` | Seen (`126`) | `0.5238` | `0.3472` | `0.3750` | `0.7593` (`8/33`) | `0.6111` (`2/42`) | `0.2407` | `51/126` (`0.4048`) | `1.0000` | `0` | `664.3 ms` |
| **7. Base (direct)** (`baseDirect`) | `0.5417` | Unseen (`84`) | `0.5595` | `0.5208` | `0.5208` | `0.6111` (`1/21`) | `0.4583` (`0/22`) | `0.3889` | `41/84` (`0.4881`) | `1.0000` | `0` | `744.8 ms` |
| **8. Shuffled control (think)** (`shuffledThink`) | `0.4365` | Seen (`126`) | `0.4444` | `0.0278` | `0.0278` | `1.0000` (`5/49`) | `0.9722` (`11/59`) | `0.0000` | `18/126` (`0.1429`) | `1.0000` | `29.12` | `1479.7 ms` |
| **8. Shuffled control (think)** (`shuffledThink`) | `0.4365` | Unseen (`84`) | `0.4286` | `0.0000` | `0.0000` | `1.0000` (`0/36`) | `1.0000` (`0/48`) | `0.0000` | `0/84` (`0.0000`) | `1.0000` | `29.86` | `1217.7 ms` |

### C. Regime breakdown (`matched` / `dual` / `revised` / `clean`)

| Condition | Split | `matched` (`overall`) | `dual` (`overall`) | `revised` (`overall`) | `clean` (`overall`) |
|---|---|---:|---:|---:|---:|
| **`thinkAdapter`** | Seen / Unseen | `0.9722` / **`1.0000`** | **`1.0000`** / **`1.0000`** | **`1.0000`** / **`1.0000`** | **`1.0000`** / **`1.0000`** |
| **`directThenThink`** | Seen / Unseen | **`1.0000`** / `0.9583` | **`1.0000`** / **`1.0000`** | **`1.0000`** / **`1.0000`** | **`1.0000`** / **`1.0000`** |
| **`directAdapter`** | Seen / Unseen | **`1.0000`** / `0.9583` | **`1.0000`** / **`1.0000`** | **`1.0000`** / `0.9583` | **`1.0000`** / **`1.0000`** |
| **`v2DirectAdapter`** | Seen / Unseen | **`0.5556` / `0.7500`** | `0.9167` / `1.0000` | `1.0000` / `1.0000` | `1.0000` / `1.0000` |
| **`baseThenThink`** | Seen / Unseen | `0.7500` / `0.7917` | `0.8333` / `0.6250` | `0.9444` / `0.9583` | **`1.0000`** / **`1.0000`** |
| **`baseThink`** | Seen / Unseen | `0.4444` / `0.5417` | `0.5278` / `0.5000` | `0.4444` / `0.7500` | `0.8889` / `0.7500` |
| **`baseDirect`** | Seen / Unseen | `0.3889` / `0.5000` | `0.5000` / `0.4167` | `0.7222` / `0.7917` | `0.4444` / `0.5000` |
| **`shuffledThink`** | Seen / Unseen | `0.5000` / `0.5000` | `0.5278` / `0.5000` | `0.5278` / `0.5000` | `0.0000` / `0.0000` |

### D. Key proof outcomes (`audit.ruling = "STANDS"`, `0` caveats)

1. **`v2`'s lexical shortcut exposed and eliminated:** `v2DirectAdapter` suffered `26.39%` Seen (`19/72`) and `12.50%` Unseen (`6/48`) false abstains on normal items in `v3` (`matched` `0.5556` Seen / `0.7500` Unseen) because `v2` associated `morning/afternoon` with abstention, whereas `v3`'s symmetric adapters (`directAdapter` `0.0000`/`0.0208`, `thinkAdapter` `0.0139`/`0.0000`, `directThenThink` `0.0000`/`0.0000`) separated matching values (`V` and `V`) from conflicting values (`V1` and `V2`) by numeric comparison at chance-level BoW separability (`0.5833`).
2. **Bounded think-trace reasoning took #1 when wording shortcuts disappeared:** Removing surface shortcuts lifted `thinkAdapter` to **#1 overall (`0.9961` mean: `0.9921` Seen / `1.0000` Unseen)** and lifted `directThenThink` above standalone `directAdapter` (`0.9881` vs `0.9762` Unseen, repairing an unseen `revised` false abstain with zero regressions), with `100%` natural `</think>` closes in `~32.1` tokens vs `0%` on `baseThink` and `0.0000` unseen exact binding on `shuffledThink`.

---

## 17. Closed-loop multi-document extraction & belief revision study (`v4` specification, `2026-12-09`)

Specification gating Prism Horizon 2 (`v4`) across the full closed loop (`extract -> memory -> reason`) using promoted `@orkestrel/train` helpers (`computeShortcutAudit`, `renderThinkCompletion`, `matchesNumberMultiset`, `scanGroundedRecord`, `admitCorpus`), `@orkestrel/infer` (`2a9c18a`), `@orkestrel/agent`, planned `@orkestrel/interpret` (`0.0.39` target; trunk `0.0.38`), planned `@orkestrel/memory` (`0.0.2` target adding non-destructive conflict-aware store over trunk `0.0.1`), and `@orkestrel/reason`.

### A. Closed-loop architecture

1. **Multi-document intake:** Every evaluation case supplies paired documents (`document A` + `document B`) over seen and unseen domain schemas where facts may corroborate (`matched` / `dual`), cleanly supersede (`revised`), contradict across documents (`contested`), or include ungrounded distractors.
2. **Typed extraction & grounding gate:** `@orkestrel/infer` (`SchemaMask.force` / `createSchemaMask`) + candidate adapter + `@orkestrel/agent` (`admitAnswer` / `AgentCheckHandler` contract hook) + `@orkestrel/train` (`scanGroundedRecord`) admits only source-grounded numeric slots (`abstain: true => numeric slots null`).
3. **Non-destructive conflict-aware belief store:** Planned `@orkestrel/memory@0.0.2` (over `0.0.1`'s `held`, `superseded`, and `retracted` statuses) records extracted subject claims across documents without silently overwriting conflicting facts (`'contested'` status marks disputed claims and drops them from `recallToSubject()`).
4. **Symbolic verdict:** `@orkestrel/reason` evaluates the recalled normalized `Subject` against logical domain definitions (`met`, `unmet`, or explicit `abstain` / `'contested'` refusal — zero false commits permitted).

### B. Seven experimental arms

| Arm | Model / Adapter | Decode / Escalation Strategy | Memory & Join Policy | Purpose |
|---|---|---|---|---|
| **1. `directAdapter`** | `Qwen3.5-0.8B` rank-8 | Direct JSON (`think: false`) | Document-by-document into `@orkestrel/memory` + `abstain-on-conflict` | Measure fast non-thinking extractor baseline across multi-doc joins |
| **2. `thinkAdapter`** | `Qwen3.5-0.8B` rank-8 | Bounded `<think>` (`think: { limit: 128 }`) | Same conflict-aware store | Measure whether `v3` #1 think advantage persists across multi-document revision |
| **3. `directThenThink`** | `Qwen3.5-0.8B` rank-8 | Tier-1 `directAdapter` -> Tier-2 `thinkAdapter` on `abstain`/schema fault | Same conflict-aware store | Test selective escalation cost/accuracy frontier |
| **4. `dualModeAdapter`** | Single `Qwen3.5-0.8B` rank-8 | Joint SFT (`think: false` + `think: true` rows) toggled by `think` option | Same conflict-aware store | Test single-adapter disk/VRAM footprint parity against separate adapters (`M4` input) |
| **5. Conflict policy comparison** | Fixed `directAdapter` / `thinkAdapter` | Held fixed across arm comparison | `latest-wins` overwrite vs `abstain-on-conflict` (`'contested'` exclusion) | Quantify false-commit reduction from planned `@orkestrel/memory@0.0.2` conflict semantics |
| **6. Symbolic recall-join vs in-prompt join** | Fixed `0.8B` adapters | Single-doc extraction -> `@orkestrel/memory` join vs concatenated `doc A + doc B` single prompt | `@orkestrel/memory` symbolic join vs in-context join | Measure multi-doc scaling and cross-document contradiction sensitivity |
| **7. `Qwen3.5-4B` Node reference** | `Qwen3.5-4B` (Node executor) | Direct + bounded `think: { limit: 128 }` reference | Same conflict-aware store | Establish `4B` library ceiling against `0.8B` + adapter + symbolic memory/reasoner |

### C. Per-item `M4` router & `#15` bake-off telemetry

Every evaluated item in every arm records structured per-item telemetry so `M4` (learned entropy/margin router + paused `#15` `<10M` scratch bake-off across 5 arms) and paired arm statistics run offline without re-running generation:

- `item`: stable evaluation item identifier shared across all compared arms.
- `arm`: condition identifier (`directAdapter`, `thinkAdapter`, `directThenThink`, `dualModeAdapter`, policy/join variant, or `4B` reference).
- `verdict`: predicted final domain verdict (`met`, `unmet`, or `abstain`).
- `correct`: boolean indicating whether the arm's final output matches gold ground truth (both verdict and slot grounding).
- `commit`: boolean indicating whether a false factual commit occurred on a contested or ungrounded item.
- `tokenMargin`: top-1 minus top-2 log-probability margin at answer decision tokens (`abstain` flag and numeric slot starts).
- `tokenEntropy`: Shannon entropy of the next-token distribution at decision tokens.
- `thinkTokens`: generated `<think>` token count (`0` for direct decode).
- `naturalClose`: boolean indicating natural `</think>` emission before hitting `limit`.
- `grounding`: `scanGroundedRecord` result (`valid`, `abstained`, `faults`).
- `memoryState`: post-insert claim status (`held`, `superseded`, `retracted`, or planned `contested`) from `@orkestrel/memory`.
- `wallMs`: wall-clock extraction, memory update, and `@orkestrel/reason` latency.

### D. Statistical power, provenance, & anti-shortcut gates

1. **Sample power & hypothesis test:** At least `15` hard multi-document / contested evaluation items per domain slice; paired comparisons pair on `item` over `correct` and report two-sided exact McNemar `p < 0.05` before claiming arm separation, plus cluster-aware paired bootstrap CIs on `correct` deltas through `computePairedBootstrap`.
2. **Safety ceiling:** `0` false commits (`0.0000`, zero rows with `commit === true`) on contested or ungrounded document pairs; every admitted `abstain: true` trace enforces null numeric slots (`scanGroundedRecord`).
3. **Zero hosted-model provenance & leakage (`tenets.md:35`):** `0` hosted-model training or evaluation prose rows; all splits must pass `admitCorpus` (`0` exact collisions, `0` 8-word or 13-word window collisions across train and every held-out split, and `computeShortcutAudit` accuracy `<= 0.65` on cue-free splits).

### E. Away-mode sibling packaging discipline

While unpublished sibling improvements (planned `@orkestrel/memory@0.0.2`, planned `@orkestrel/interpret@0.0.39`, and `@orkestrel/infer` `2a9c18a`) await npm OTP publication:

- The `v4` harness executes against built sibling `dist/` artifacts or temporary local `npm pack` tarballs inside an isolated harness/scratch staging area.
- Tracked `package.json` release dependency pins across `@orkestrel/train` and sibling repositories remain clean (`^0.x.y` semver pins without `file:` tarball specifiers) until OTP-authorized release.
