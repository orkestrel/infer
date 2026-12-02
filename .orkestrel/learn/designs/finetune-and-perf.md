# Step 4 Architecture & Performance Design: Cross-Host Fine-Tuning, Surgical/LISA Retraining & Shared Runtime Acceleration (`@orkestrel/learn`, `@orkestrel/train`)

- **Scope:** Step 4 of `.orkestrel/learn/plan.md:59-75` (`@orkestrel/learn` `ROADMAP.md:18-35` item 6, `@orkestrel/train` `../train/ROADMAP.md:21-70` items 2–3) united with core, server, and browser runtime acceleration across `@orkestrel/learn` (`ROADMAP.md:42-47, 110-129` items 9, 22, 23, 24) and `@orkestrel/train` (`../train/ROADMAP.md:105-108` item 14).
- **Governing posture:** Single host-independent `src/core` contract (`../scaffold/AGENTS.md:25`, `.orkestrel/learn/tenets.md:5-8`), pure TypeScript end to end without Python (`.orkestrel/learn/tenets.md:9-10`), strict provenance barring hosted-model rows (`.orkestrel/learn/tenets.md:35`), side-package runtime isolation (`.orkestrel/learn/tenets.md:27`), immutable quantized base weights, and hard host memory bounds (`<= 4 GiB` WASM32 linear memory and `<= 2 GiB` Windows Chromium WebGPU `maxBufferSize`, `.orkestrel/learn/tenets.md:13`, `guides/learn.md:924-936`).

---

## 1. Architectural Synthesis: One Shared Substrate for Training & Serving

Fine-tuning and high-throughput inference bottleneck on the identical hardware primitives: multi-row tiled matrix multiplication (`M >= 4`), fused normalization/rotary/residual bandwidth, bounded state memory across attention and Qwen3.5 Gated DeltaNet recurrent blocks, and off-main-thread asynchronous execution. Designing Pillar 1 (fine-tuning) and Pillar 2 (inference performance) together avoids building two parallel engines and joins them across four shared mechanisms:

1. **One Immutable Weight & Overlay Layout (`src/core/types.ts:752-860`):**
   - Base weights (`Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`, `BF16`, `F32`) remain immutable in WASM `context.memory` (`src/core/helpers.ts:10158-10174`) and WebGPU buffer `1` (`src/core/helpers.ts:19986-20020`).
   - Extend `WeightLayout` with optional `readonly output?: MatrixLayout` (`src/core/types.ts:854-860`) and lift `Backbone.#admit`'s tied-only gate (`src/core/backbones/Backbone.ts:631-637`) so readout (`weights.output ?? weights.embedding`) serves both tied (`SmolLM2-135M`, `Qwen3.5-0.8B`) and untied (`SmolLM2-1.7B`, `Qwen3.5-9B`, surgically untied LM heads) models identically across inference, `score`, and backward passes.
   - Dynamic LoRA (`AdapterInterface`, GPU buffer `2`) and full-rank surgical/LISA overlays (`SectionOverlay`, GPU buffer `3` or host `F32` override map) layer cleanly on top of the frozen base without mutating base bytes.
2. **One Tiled Compute Kernel Library (`buildKernel` WASM SIMD + `PASS_PROGRAMS` WGSL):**
   - Multi-row `M = 4..8` WASM SIMD micro-kernels (`src/core/helpers.ts:4705-4800`) and 2D `var<workgroup>` tiled WGSL GEMMs (`BM = 32, BN = 32, BK = 32`) accelerate three workloads at the same time: prompt prefill, continuous-batch `BatchScheduler.step` coalesced decode (`M = B` active requests), and 64-token training forward/backward passes (`dX = dY @ W`, `dB = dY^T @ H`, `dA = dH^T @ X`, `dW = dY^T @ X`).
   - Feature-gated WGSL `subgroups` (`subgroupAdd`) and `shader-f16` (`f32` accumulation) plus WASM fused `normalize`, `rotate`, `unit`, `decay`, and `add` exports (`ROADMAP.md:42-47` item 9) accelerate forward inference and backward recomputation through the same entry points.
3. **One Segmented & Ragged Row Planner (`computeRowPasses` at `src/core/helpers.ts:20073-20105`):**
   - Inference chunks long prompts and coalesces ragged multi-request batches into `count <= chunk` (`64` or `128`) rows; fine-tuning partitions each sequence into `segment = 64`-token windows, keeping Windows WebGPU command submissions well under the 2 s TDR ceiling (`computePassSubmissions`, `src/core/helpers.ts:20132-20154`) and bounding DeltaNet checkpointed state memory under `250 MiB`.
4. **One Paged KV & Recurrent State Pool:**
   - Block-paged KV tables (`block = 16` tokens, copy-on-write reference counting) plus a fixed-slot `DeltaState` pool serve concurrent `LearnProvider` calls, `O(L)` single-pass `Backbone.prefixes` (`traceHead` acceleration), batched `studies/records/` evaluation (640 sealed rows sharing domain system/rule prefixes), and 64-token training boundary snapshots.

### 1.1 Public Surface & Single-Word Naming Law (`../scaffold/.claude/rules/names.md:10-80`, `../scaffold/.claude/rules/patterns.md:23-42`)

Every added class takes an options-object constructor (`new Entity(options)`), exports from its environment barrel alongside a `createEntity` factory in `factories.ts` (`../scaffold/.claude/rules/architecture.md:14-90`), and uses single-word member and option leaf names:

- **`@orkestrel/learn` (`src/core`, `src/server`, `src/browser`):**
  - `BackboneInterface` (`src/core/types.ts`):
    - `score(sequence: readonly SequenceEntry[], options?: ScoreInput): Promise<ScoreResult>` where `ScoreInput = { readonly prompt?: number; readonly signal?: AbortSignal }` and `ScoreResult = { readonly loss: number; readonly count: number; readonly logprobs: Float32Array }`.
    - `prefixes(tokens: Uint32Array, options?: PrefixInput): Promise<Float32Array>` (the single-word surface realization of single-pass `embedPrefixes`, returning packed `[tokens.length, dimension]` mean-pooled prefix vectors at `options?.depth ?? layers` in one forward pass).
    - `section(patch?: SectionInterface, options?: SectionInput): Promise<void>` (attaches or clears an immutable `Section` full-rank weight patch beside or instead of `adapt`, invalidating `#cached`, `#state`, and `#parked` on digest change).
  - `Section` (`src/core/sections/Section.ts`, `createSection`, `readSection`): immutable value entity (`SectionOptions = { readonly digest: Digest; readonly family: ArchitectureFamily; readonly base: Digest; readonly entries: readonly SectionEntry[] }`) holding full-rank `F32`/`BF16`/`Q8_0` replacement tensors keyed by `(layer, target)` or top-level `'output_norm' | 'output'`.
  - `BackwardInterface` (`KernelBackward` in `src/core/backwards/KernelBackward.ts`, `ThreadBackward` in `src/server/backwards/ThreadBackward.ts`, `GraphicsBackward` in `src/browser/backwards/GraphicsBackward.ts`):
    - Single-word methods: `configure(plan: TrainPlan): Promise<void>`, `zero(): Promise<void>`, `accumulate(example: TokenSpan, signal?: AbortSignal): Promise<StepReading>`, `step(update: OptimizerStep, signal?: AbortSignal): Promise<number>`, `snapshot(signal?: AbortSignal): Promise<readonly ParameterState[]>`, `restore(states: readonly ParameterState[], signal?: AbortSignal): Promise<void>`, `export(signal?: AbortSignal): Promise<AdapterOptions | SectionOptions>`, `destroy(): Promise<void>`.
  - `BatchScheduler` (`src/core/schedulers/BatchScheduler.ts`, `createBatchScheduler`):
    - Single-word methods: `step(signal?: AbortSignal): Promise<number>` (the single-word iteration scheduler realization of `stepBatch`), `generate(sequence, options?)`, `predict(sequence, signal?)`, `score(sequence, options?)`, `prefixes(tokens, options?)`, `adapt(adapter?, options?)`, `stats(): BatchStats`, `destroy(): Promise<void>`.
    - Options (`BatchSchedulerOptions`): `{ readonly forward: BatchForwardInterface; readonly tokenizer: TokenizerInterface; readonly architecture: Architecture; readonly digest: Digest; readonly slots?: number; readonly block?: number; readonly chunk?: number; readonly cache?: CacheFormat; readonly prefixes?: number; readonly on?: EmitterHooks<BatchEventMap>; readonly error?: EmitterErrorHandler }`.
  - `SchemaMask` (`src/core/masks/SchemaMask.ts`, `createSchemaMask`, `compileSchemaGrammar` in `src/core/compilers.ts`): single-word methods `reset(): MaskState`, `mask(state: MaskState, logits: Float32Array): void`, `advance(state: MaskState, token: number): MaskState`, `accepts(state: MaskState): boolean`.
  - `WorkerForward` (`src/browser/forwards/WorkerForward.ts`, `createWorkerForward`): dedicated Module Worker proxy hosting `GraphicsForward` off the browser UI thread while implementing `ForwardInterface`.
- **`@orkestrel/train` (`../train/src/core`, `../train/src/server`, `../train/src/browser`):**
  - `Finetuner` (`../train/src/core/finetuners/Finetuner.ts`, `createFinetuner`, distinct from `Trainer` which fits linear `Head` classifiers so `scaffold surface` stays at `0` collisions):
    - Single-word methods & properties: `readonly emitter: EmitterInterface<FinetunerEventMap>`, `execute(signal?: AbortSignal): Promise<FinetunerResult>`.
    - Grouped single-word options (`FinetunerOptions`):
      - `mode: 'adapter' | 'section'`
      - `backward: BackwardInterface`
      - `tokenizer: TokenizerInterface`
      - `architecture: Architecture`
      - `base: Digest`
      - `rows: readonly FinetuneRow[]`
      - `optimizer?: { readonly rate?: number; readonly decay?: number; readonly first?: number; readonly second?: number; readonly epsilon?: number; readonly clip?: number; readonly warmup?: number; readonly schedule?: 'cosine' | 'constant' }`
      - `loop?: { readonly epochs?: number; readonly batch?: number; readonly segment?: number; readonly limit?: number; readonly seed?: number; readonly fold?: number; readonly folds?: number }`
      - `adapter?: { readonly rank: number; readonly alpha: number; readonly targets?: readonly AdapterTarget[]; readonly layers?: readonly number[] }`
      - `section?: { readonly blocks?: number; readonly interval?: number; readonly targets?: readonly SectionTarget[]; readonly layers?: readonly number[]; readonly norms?: boolean }`
      - `checkpoint?: { readonly store: CheckpointStoreInterface; readonly id: string; readonly every: number; readonly resume?: boolean }`
      - `on?: EmitterHooks<FinetunerEventMap>`, `error?: EmitterErrorHandler`.
  - Standalone helpers (`../train/src/core/helpers.ts`): `calibrateAdapter`, `refitTracedHead`, `buildSectionGGUF`, `readSectionGGUF`, and `mergeGGUF` extended with `section?: SectionInterface` and `format?: 'F32' | 'BF16' | 'Q8_0'`.

---

## 2. Pillar 1A: Teacher-Forced `score`, Differentiable Backward Pass & 64-Token Checkpointing

### 2.1 Teacher-Forced `score` & Strip-Mined Vocabulary Cross-Entropy

For token sequence $x_{0:L-1}$ (`2 <= L <= limit`) and prompt boundary $p \in [1, L-1]$ (`prompt = options?.prompt ?? 1`), `score` evaluates next-token targets $y_t = x_{t+1}$ over positions $t \in [p-1, L-2]$ ($N_{\text{tok}} = L - p$ target tokens):

1. Run blocks $0 \dots \text{layers} - 1$ over chunks of `segment = 64` tokens (`computeRowPasses`, `src/core/helpers.ts:20073-20105`), applying final `RMSNorm` (`weights.norm`) to produce normalized hidden states $h_t \in \mathbb{R}^D$ for $t \in [p-1, L-2]$.
2. **Vocabulary strip-mining (`VOCABULARY_STRIP = 16_384`):** Full logit materialization for $K = 64$ tokens on Qwen3.5 (`V = 248,320`) would allocate $64 \times 248{,}320 \times 4 = 63.57\text{ MiB}$ per segment. Strip-mining readout rows `[v_0, v_1)` of width $V_{\text{strip}} = 16{,}384$ keeps scratch at $64 \times 16{,}384 \times 4 = 4.0\text{ MiB}$:
   - Pass 1 (online `logsumexp` per row $t$ in `Float64` on CPU, `f32` on WGSL): maintain running maximum $m_t$ and sum of exponentials $s_t = \sum_{v} \exp(z_{t,v} - m_t)$ across strips, capturing target logit $z_{t, y_t}$. After the final strip, $\log p(y_t \mid x_{\le t}) = z_{t, y_t} - (m_t + \ln s_t)$ and $\mathcal{L} = -\frac{1}{N_{\text{tok}}} \sum_{t=p-1}^{L-2} \log p(y_t \mid x_{\le t})$.
   - Pass 2 (backward only): re-evaluate strip logits $z_{t, v}$ (or retain when $V \le 65{,}536$, which takes `12.0 MiB` on `SmolLM2-135M`), form exact scaled logit gradient $dz_{t, v} = \frac{1}{N_{\text{tok}}}(\exp(z_{t, v} - m_t - \ln s_t) - \mathbb{1}[v = y_t])$, accumulate $dh_t \mathrel{+}= \sum_{v \in \text{strip}} dz_{t, v} W_{\text{out}}[v, :]$ through quantized/F32 transpose multiply, and when `output` is unfrozen in `section` mode accumulate $dW_{\text{out}}[v, :] \mathrel{+}= \sum_t dz_{t, v} h_t$.

### 2.2 Exact Backward Derivatives Across `llama` & `qwen35`

Every backward operator mirrors the exact forward operator in `src/core/helpers.ts`, `src/core/mixers/AttentionMixer.ts`, `src/core/mixers/DeltaMixer.ts`, and `src/core/forwards/KernelForward.ts`:

1. **Tied & Untied Embeddings + Final `RMSNorm`:**
   - When `weights.output === undefined` (tied) and `'embedding'` is unfrozen, $dW_{\text{emb}}[v, :]$ receives both the readout outer product $\sum_t dz_{t, v} h_t$ and the input token scatter-add $\sum_{t: x_t = v} dx^{(0)}_t$. Under LoRA (`mode: 'adapter'`) and block-only LISA, embeddings and readout remain frozen in `Q8_0`, so readout backward computes only $dh_t = dz_t W_{\text{out}}$ and block `0` skips input scatter-add.
   - **`RMSNorm` backward** (`writeNormedRows`, `src/core/helpers.ts:9882-9898`, used for `block.attention`, `block.delta`, `block.feedforward`, `weights.norm`, per-head `block.query`/`block.key`, and shared per-head `block.norm` / `ssm_norm`):
     For row $x \in \mathbb{R}^W$, gain $\gamma \in \mathbb{R}^W$, scale $r = (\frac{1}{W}\sum_{i=0}^{W-1} x_i^2 + \epsilon)^{-1/2}$, and upstream gradient $dy \in \mathbb{R}^W$:

     $$d\gamma_i \mathrel{+}= \sum_{\text{rows}} dy_i \, x_i \, r, \qquad c = \frac{r^2}{W} \sum_{j=0}^{W-1} \gamma_j \, dy_j \, x_j, \qquad dx_i = r \bigl(\gamma_i \, dy_i - c \, x_i\bigr)$$

     On CPU, dot products $x_i^2$, $\sum \gamma_j dy_j x_j$, and $d\gamma_i$ accumulate in `Float64` before `Math.fround` stores; on WGSL, `subgroupAdd` + workgroup shared reduction accumulates in `f32`. For per-head `query`, `key`, and `ssm_norm`, $d\gamma \in \mathbb{R}^{d_h}$ sums across all $T \times H$ head rows.

2. **`SwiGLU` Feed-Forward & Gated Readout Backward (`src/core/helpers.ts:9600-9606`, `src/core/mixers/DeltaMixer.ts:168-173`):**
   - Forward computes $y = \text{silu}(g) \cdot u$ where $\sigma(g) = (1 + e^{-g})^{-1}$ and $\text{silu}(g) = g \sigma(g)$ (in `KernelForward.#feed`, $g$ is `ffn_gate` and $u$ is `ffn_up`; in `DeltaMixer.mix`, $g$ is `attn_gate` in the leading `inner` half and $u$ is `ssm_norm(o_t)` in the trailing `inner` half).
   - Exact derivatives:

     $$du = dy \cdot g \, \sigma(g), \qquad dg = dy \cdot u \cdot \sigma(g)\bigl(1 + g(1 - \sigma(g))\bigr)$$

3. **`RoPE` Backward (`llama` Interleaved, `qwen35` Partial Half-Split & Multi-Axis):**
   - Forward rotates pair $(a, b) \mapsto (a \cos\theta - b \sin\theta,\; a \sin\theta + b \cos\theta)$ (`AttentionMixer.ts` rotary step and `src/core/helpers.ts:11401-11423`).
   - Because rotation is orthogonal, the exact transpose applies $-\theta$:

     $$(da, db) = (da' \cos\theta + db' \sin\theta,\; -da' \sin\theta + db' \cos\theta)$$

     For `llama` (`interleaved: true`, `rotary === head`), pairs sit at $(2p, 2p+1)$; for `qwen35` (`interleaved: false`, `rotary = 64 < head = 256`), pairs sit at $(p, p + \text{rotary}/2)$ for $p < \text{rotary}/2$ while lanes $[\text{rotary}, \text{head})$ pass their gradients through unchanged.

4. **Causal `GQA` Attention + `qwen35` Post-Attention Sigmoid Gate Backward (`src/core/mixers/AttentionMixer.ts:75-185`):**
   - **Post-attention gate (`qwen35`, `gated: true`):** Forward computes $y_{\text{gated}} = a \odot \sigma(g_q)$ where $a$ is attended output and $g_q$ is the raw gate sliced from interleaved `attn_q` (`[Q_0, Gate_0, Q_1, Gate_1, ...]`). Backward computes $da = dy_{\text{gated}} \odot \sigma(g_q)$ and $dg_q = (dy_{\text{gated}} \odot a) \odot \sigma(g_q)(1 - \sigma(g_q))$; after query `RoPE` and `attn_q_norm` backward, $dQ_h$ and $dg_{q,h}$ interleave back into `[2 * queries * head]` before `attn_q` transpose/LoRA backward.
   - **Flash-style tiled causal `GQA` backward (zero $O(L^2)$ matrix storage):** During forward recomputation of a 64-token segment, save per-query-head logsumexp statistics $(m_{t,h}, l_{t,h})$ (`2 * 64 * Hq * 4` bytes = `4 KiB` on Qwen3.5) and attended output $a_{t,h}$. Precompute $D_{t,h} = a_{t,h}^\top da_{t,h}$. Sweep causal key tiles $s \le t$ (`ATTEND_TILE = 32`), recomputing $p_{t,s} = \exp\bigl(\frac{q_{t,h}^\top k_{s,g}}{\sqrt{d_h}} - m_{t,h}\bigr) / l_{t,h}$ where $g = \lfloor h / R \rfloor$ and $R = H_q / H_{kv}$:

     $$dv_{s,g} \mathrel{+}= \sum_{h: \lfloor h/R \rfloor = g} p_{t,s} \, da_{t,h}, \qquad ds_{t,s,h} = p_{t,s}\bigl(da_{t,h}^\top v_{s,g} - D_{t,h}\bigr), \qquad dq_{t,h} \mathrel{+}= \frac{ds_{t,s,h}}{\sqrt{d_h}} k_{s,g}, \qquad dk_{s,g} \mathrel{+}= \sum_{h: \lfloor h/R \rfloor = g} \frac{ds_{t,s,h}}{\sqrt{d_h}} q_{t,h}$$

5. **Hybrid `qwen35` Gated DeltaNet Exact Reverse-Time Recurrence (`src/core/mixers/DeltaMixer.ts:75-185`, `src/core/helpers.ts:9629-9997`):**
   - **Recurrent core (`recurRows`, `src/core/helpers.ts:9690-9830`):** For value head $h \in [0, G_v)$ reading key/query head $g = h \bmod G_k$ (`1:1` on `0.8B` where $G_k = G_v = 16$; `2:1` on `4B` where $G_k = 16, G_v = 32$), scale $\alpha_s = d_h^{-1/2}$, decay $\gamma_{t,h} \in (0, 1]$, and gate $\beta_{t,h} \in (0, 1)$, forward step $t$ transitions from incoming state $S_{t-1} \in \mathbb{R}^{d_h \times d_h}$ through:

     $$S'_t = \gamma_{t,h} S_{t-1}, \qquad p_t = S'_t k_{t,g}, \qquad c_t = \beta_{t,h}(v_{t,h} - p_t), \qquad S_t = S'_t + c_t k_{t,g}^\top, \qquad o_{t,h} = \alpha_s S_t q_{t,g}$$

   - Within active segment $[t_0, t_1)$ ($K \le 64$), recompute forward from saved boundary snapshot $S_{t_0 - 1}$ and store the segment's trajectory $S_{t_0 - 1}, S_{t_0}, \dots, S_{t_1 - 1}$ (`65 * 16 * 128 * 128 * 4 = 68.16 MiB` for the single active block, freed as soon as that segment finishes!). Sweep $t = t_1 - 1$ down to $t_0$ carrying incoming future state adjoint $dS_{\text{next}} \in \mathbb{R}^{d_h \times d_h}$ ($0$ at $t = L - 1$):
     1. Readout adjoint: $dq_{t,g} \mathrel{+}= \alpha_s S_t^\top do_{t,h}$ and $dS = dS_{\text{next}} + \alpha_s do_{t,h} q_{t,g}^\top$.
     2. Rank-1 update adjoint ($S_t = S'_t + c_t k_{t,g}^\top$, where $S'_t = \gamma_{t,h} S_{t-1}$ and $c_t = \beta_{t,h}(v_{t,h} - S'_t k_{t,g})$):
        - $dc_t = dS \, k_{t,g} \in \mathbb{R}^{d_h}$
        - $dv_{t,h} = \beta_{t,h} \, dc_t$
        - $d\beta_{t,h} = dc_t^\top (v_{t,h} - p_t)$
        - $dp_t = -\beta_{t,h} \, dc_t$
        - $dk_{t,g} \mathrel{+}= dS^\top c_t + (S'_t)^\top dp_t$
        - $dS'_t = dS + dp_t k_{t,g}^\top = dS \bigl(I - \beta_{t,h} k_{t,g} k_{t,g}^\top\bigr)$
     3. Decay adjoint ($S'_t = \gamma_{t,h} S_{t-1}$):
        - $d\gamma_{t,h} = \sum_{r=0}^{d_h - 1} \sum_{c=0}^{d_h - 1} dS'_{t,r,c} \, S_{t-1,r,c}$
        - $dS_{\text{prev}} = \gamma_{t,h} \, dS'_t$ (handed to step $t - 1$, and across segment boundary $t_0$ to segment $[t_0 - K, t_0)$!).
     Note that when $G_v > G_k$, $dq_{t,g}$ and $dk_{t,g}$ sum across every value head $h$ with $h \bmod G_k = g$.
   - **Decay & Beta Gate Adjoints (`computeSigmoid`, `computeSoftplus`, `computeDecay` at `src/core/helpers.ts:9951-9997`):**
     - $d\text{raw\_beta}_{t,h} = d\beta_{t,h} \cdot \beta_{t,h}(1 - \beta_{t,h})$.
     - Let $z_{t,h} = \text{raw\_alpha}_{t,h} + b_{\text{dt}, h}$, $s_{t,h} = \text{computeSoftplus}(z_{t,h})$ (`z > 20 ? z : log1p(exp(z))`), and $\gamma_{t,h} = \exp(s_{t,h} \cdot A_h)$ where $A_h$ mirrors `ssm_a`:

       $$ds_{t,h} = d\gamma_{t,h} \cdot \gamma_{t,h} \cdot A_h, \qquad dA_h \mathrel{+}= \sum_t d\gamma_{t,h} \cdot \gamma_{t,h} \cdot s_{t,h}, \qquad s'(z) = \begin{cases} 1 & z > 20 \\ \sigma(z) & z \le 20 \end{cases}$$

       $$d\text{raw\_alpha}_{t,h} = ds_{t,h} \cdot s'(z_{t,h}), \qquad db_{\text{dt}, h} \mathrel{+}= \sum_t d\text{raw\_alpha}_{t,h}$$

   - **Per-Head L2 Unit Normalization Backward (`writeUnitRows`, `src/core/helpers.ts:9919-9937`):**
     For unnormalized post-conv head $u \in \mathbb{R}^{d_h}$, $r = (\|u\|_2^2 + \epsilon)^{-1/2}$, and unit output $y = r u$:

     $$du = r \bigl(dy - y (y^\top dy)\bigr)$$

     Applied to the $G_k$ query heads and $G_k$ key heads; the $G_v$ value heads skip `writeUnitRows` in forward (`src/core/mixers/DeltaMixer.ts:138-145`) and pass $dv$ straight to `conv1d` backward.
   - **Causal 4-Tap Depthwise `conv1d` + Inline `SiLU` Backward (`convolveRows`, `src/core/helpers.ts:9629-9666`):**
     For channel $c \in [0, C)$ ($C = (2 G_k + G_v) d_h = 6{,}144$ on `0.8B`), taps $w_{c,0..3}$ (`oldest`, `older`, `old`, `own`), pre-conv inputs $x_{t,c}$ (with $x_{-3}, x_{-2}, x_{-1}$ read from the segment's saved 3-row `window`), and pre-SiLU sum $s_{t,c} = \sum_{k=0}^3 w_{c,k} x_{t - 3 + k, c}$:

     $$ds_{t,c} = dy_{\text{conv}, t, c} \cdot \sigma(s_{t,c})\bigl(1 + s_{t,c}(1 - \sigma(s_{t,c}))\bigr), \qquad dw_{c,k} \mathrel{+}= \sum_{t=t_0}^{t_1 - 1} ds_{t,c} \, x_{t - 3 + k, c}$$

     $$dx_{t,c} = \sum_{k=0}^3 w_{c,k} \, ds_{t + 3 - k, c}$$

     where $ds_{\tau, c}$ for $\tau \in [t_1, t_1 + 2]$ arrives through the 3-row `dWindow` buffer carried backward from the succeeding segment (zero at sequence end), and $dx_{\tau, c}$ for $\tau \in [t_0 - 3, t_0 - 1]$ writes the outgoing `dWindow` handed to the preceding segment.

6. **Quantized Base Transpose Multiply, LoRA Gradients & Section Gradients:**
   - **Base input gradient (`dX = dY @ W`):** Forward multiplies `X [T, cols]` by `W^T` (`W` stored row-major `[rows, cols]` in quantized blocks). Backward needs `dX[t, c] += sum_r dY[t, r] * W[r, c]`. Add `multiplyTranspose*` (`F32`, `BF16`, `Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`) in `buildKernel` and `PASS_PROGRAMS`: each workgroup/thread share decodes one quantized block of `W[r, colBlock]` in registers and scatters/accumulates across a tile of `T` token rows into `dX[:, colBlock]`, never widening `801 MiB` of base weights to `3.01 GiB` `F32`!
   - **LoRA pair (`down: A [r, cols]`, `up: B [rows, r]`, `factor = scale * alpha / r`):**
     - Recompute $H = X A^\top$ (`[T, r]`).
     - $dB \mathrel{+}= \text{factor} \cdot dY^\top H$ (`[rows, r]`), $dH = \text{factor} \cdot dY B$ (`[T, r]`), $dA \mathrel{+}= dH^\top X$ (`[r, cols]`), and $dX \mathrel{+}= dH A$ (`[T, cols]`).
   - **Full-rank active section (`W_sec [rows, cols]` in `F32`):**
     - When `(layer, target)` is active in `section` mode, `W_sec` replaces the quantized base run in both forward (`Y = X W_sec^T`) and backward (`dW_sec += dY^T X`, `dX += dY W_sec`).

### 2.3 Two-Tier Central Finite-Difference Verification Protocol

Every backward equation is gated by central finite differences $\hat{g}_i = \frac{\mathcal{L}(\theta + \epsilon e_i) - \mathcal{L}(\theta - \epsilon e_i)}{2\epsilon}$ before any real training run:

- **Tier 1 — Exact `Float64` Mathematical Reference (`tests/src/core/backwards/finiteDifference.test.ts`):**
  - Pure `Float64` forward/backward mirror over synthetic tiny `llama` (`layers = 2, dim = 16, width = 32, queries = 4, groups = 2, head = 4, vocab = 24`, both tied and untied `output.weight`) and synthetic tiny `qwen35` (`layers = 4`, interval `2` -> 2 DeltaNet + 2 full-attention blocks, tested at both $G_k = G_v = 2$ and 4B-style grouped $G_k = 2, G_v = 4$, partial `rotary = 4` of `head = 8`, inputs spanning both $z \le 20$ and $z > 20.5$ around the `computeSoftplus` threshold, and sequence length $L = 16$ segmented at $K = 5$ to exercise 4-segment `dS` and `dWindow` boundary handoffs!).
  - Step $\epsilon = 10^{-5}$; every element of every projection, `RMSNorm` gain, `ssm_conv1d`, `ssm_dt`, `ssm_a`, LoRA `down`/`up`, embedding, and untied `output` must satisfy $|\hat{g}_i - g_i| \le 10^{-7} \max(1, |\hat{g}_i|, |g_i|)$.
- **Tier 2 — Production `Float32` WASM SIMD & Chromium WGSL Kernels (`tests/src/core/backwards/KernelBackward.test.ts`, `tests/src/browser/backwards/GraphicsBackward.test.ts`):**
  - Central differences at $\epsilon \in \{10^{-3}, 10^{-4}\}$ over quantized (`Q8_0`, `Q4_K`) base weights + `F32` LoRA (`rank = 4`) and `F32` section overlays on both `KernelBackward`/`ThreadBackward` and Playwright Chromium `GraphicsBackward`.
  - Pass bar: cosine similarity $\ge 0.99995$ and elementwise error $\le 2 \times 10^{-3} \max(1, |\hat{g}_i|, |g_i|)$ across all 12 `AdapterTarget` and 21 `SectionTarget` parameter kinds.

### 2.4 `segment = 64` Activation Checkpointing & Exact Memory Budgets

Uncheckpointed backward through `Qwen3.5-0.8B` at $L = 512$ would hold $18 \times 512 \times 16 \times 128^2 \times 4 = 9.66\text{ GiB}$ of DeltaNet $S_t$ states (`.orkestrel/learn/research/retraining.md:73`), exceeding both WASM32 (`4 GiB`) and GTX 1660 SUPER VRAM (`6 GiB`). Segment activation checkpointing with $K = 64$ ($S_{\text{seg}} = \lceil L / 64 \rceil = 8$ segments at $L = 512$) stores **only**:

1. **Block-entry residuals** $x^{(\ell)}_{0:L-1}$ for $\ell \in [0, \text{layers}]$: $(\text{layers} + 1) \times L \times D \times 4$ bytes (`18.0 MiB` on `SmolLM2-135M`; `52.4 MiB` on `Qwen3.5-0.8B`).
2. **DeltaNet segment-start snapshots** $(w^{(\ell)}_{s}, S^{(\ell)}_{s})$ at segment boundaries $s \in [0, S_{\text{seg}})$:
   - Per delta layer per boundary: $(3 \times 6{,}144 + 16 \times 128^2) \times 4 = 1{,}122{,}304\text{ B}$ (`1.07 MiB`).
   - Across 18 delta layers and 8 segments ($L = 512$): $18 \times 8 \times 1.07\text{ MiB} = \mathbf{154.1\text{ MiB}}$ (a **64x reduction** from `9.66 GiB`!).
3. **Attention KV prefixes per active block:** Recomputed per block during the reverse layer sweep (`512 * 2 * 2 * 256 * 4 = 2.0 MiB` on `Qwen3.5-0.8B`; `512 * 2 * 3 * 64 * 4 = 0.75 MiB` on `SmolLM2-135M`) — zero cross-layer KV retention needed during backward!
4. **Single-block active 64-token segment scratch:** Recomputing one DeltaNet block's 64 steps holds $65 \times 16 \times 128^2 \times 4 = 68.2\text{ MiB}$ for $S_{t_0-1 \dots t_1-1}$, `16.0 MiB` for intra-block forward/gradient activations (`projected`, `gated`, `product`, `dS`, `dX`), and `4.0 MiB` for strip-mined readout (`16,384` strip) = **`88.2 MiB` reusable scratch**.

| Component (`L = 512`, `K = 64`) | `SmolLM2-135M` (`q8_0`) LoRA (`r=8`, 7 targets) | `SmolLM2-135M` (`q8_0`) LISA (`2` blocks) | `Qwen3.5-0.8B` (`q8_0`) LoRA (`r=8`, 12 targets) | `Qwen3.5-0.8B` (`q8_0`) LISA (`1` block) |
| --- | --- | --- | --- | --- |
| Frozen `q8_0` base weights | `138.4 MiB` | `138.4 MiB` | `800.9 MiB` | `800.9 MiB` |
| Trainable `param + grad + adam.m + adam.v` (`16 B/param`) | `39.1 MiB` (`2.56M` params) | `107.6 MiB` (`7.05M` params) | `145.5 MiB` (`9.54M` params) | `319.1 MiB` (`20.91M` params) |
| Inactive modified block `BF16` overlays (up to 24 blocks) | — | `50.4 MiB` (all 30 blocks) | — | `200.8 MiB` (`<= 5` blocks) or `Q8_0` `0 MiB` delta |
| Checkpointed block residuals (`(layers+1) * 512 * D * 4`) | `18.0 MiB` | `18.0 MiB` | `52.4 MiB` | `52.4 MiB` |
| Checkpointed DeltaNet 64-tok boundary states | `0 MiB` | `0 MiB` | `154.1 MiB` | `154.1 MiB` |
| Reusable single-block 64-tok forward/backward scratch | `24.0 MiB` | `24.0 MiB` | `88.2 MiB` | `88.2 MiB` |
| **Total Peak Resident Memory** | **`219.5 MiB`** | **`338.4 MiB`** | **`1,241.1 MiB` (`1.21 GiB`)** | **`1,615.5 MiB` (`1.58 GiB`)** |
| **Largest Single WebGPU `GPUBuffer`** | **`138.4 MiB`** (`< 2 GiB`) | **`138.4 MiB`** (`< 2 GiB`) | **`800.9 MiB`** (`< 2 GiB`) | **`800.9 MiB`** (`< 2 GiB`) |

Every configuration fits comfortably inside Chromium's `4 GiB` WASM32 address space and Windows Dawn's `2,147,483,648`-byte (`2.0 GiB`) `maxBufferSize` and `2,147,483,644`-byte `maxStorageBufferBindingSize` (`guides/learn.md:926-930`).

---

## 3. Pillar 1B: Unified Cross-Host Training Harness, Surgical/LISA Retraining & Sealed `studies/records/` Pipeline

### 3.1 Unified `Finetuner` Loop, On-Device AdamW & Checkpoint Resume (`@orkestrel/train`)

`Finetuner` (`../train/src/core/finetuners/Finetuner.ts`) executes a single deterministic TypeScript loop over `BackwardInterface`, running identically on Node (`ThreadBackward` over `NodeThreadHost` WASM SIMD) and Chromium (`GraphicsBackward` over WebGPU):

1. **Row Admission & Group-Preserving Folds:** Before step `0`, validate every `FinetuneRow` through `checkRowProvenance` (`.orkestrel/learn/tenets.md:35`, refusing hosted-model markers with `LearnError` `'ARGUMENT'`), render chat turns through `@orkestrel/template` (`ChatTemplate`), tokenize `(prompt, completion)` spans, and when `loop.folds !== undefined` partition train vs held-out validation rows using `assignFolds` and `checkFolds` over `row.group` (`../train/src/core/helpers.ts`).
2. **Deterministic PRNG & Cursor Ordering:** Sample LoRA initialization (`down` Kaiming uniform through `stepRandom`, `up` zeros so step `0` is exact identity), epoch permutations, and LISA active-block selections exclusively through `stepRandom(rng)` (`../train/src/core/types.ts:854-877`), advancing `step`, `epoch`, `cursor`, and `rng` in lockstep.
3. **On-Device Gradient Clipping & Decoupled AdamW (`zero` -> `accumulate` -> `step`):**
   - Accumulate `batch` examples per optimizer step, dividing loss by total target tokens in the step.
   - Compute global squared gradient norm $\|g\|_2^2 = \sum_k \|g_k\|_2^2$ on device (`Float64` on CPU, `subgroupAdd` reduction on GPU) so **only 12 scalar bytes** (`loss`, `tokens`, `normSquared`) cross PCIe per WebGPU step — zero `145–319 MiB` per-step tensor readbacks!
   - Apply global norm clip $\text{clipScale} = \min(1, \text{clip} / (\|g\|_2 + 10^{-12}))$ and decoupled AdamW update in place (`WASM` SIMD or `WGSL` `adamw` pass):

     $$m_t = \beta_1 m_{t-1} + (1 - \beta_1)(\text{clipScale} \cdot g_t), \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)(\text{clipScale} \cdot g_t)^2$$

     $$\theta_t = \theta_{t-1}(1 - \eta_t \lambda) - \eta_t \frac{m_t / (1 - \beta_1^t)}{\sqrt{v_t / (1 - \beta_2^t)} + \epsilon}$$

4. **Bit-Exact GGUF v3 Checkpoint Resume (`FileCheckpointStore` & `IndexedDBCheckpointStore`):**
   - Every `checkpoint.every` steps (and on cooperative abort when configured), `backward.snapshot()` materializes ordered `F32` triples `(param.<k>, adam.m.<k>, adam.v.<k>)` into Step 3's GGUF v3 `Checkpoint` (`mode: 'adapter' | 'section'`, `base`, `dataset`, `step`, `epoch`, `cursor`, `seed`, `rng`, omitted `fold` when absent, `config`, `targets`; `../train/src/core/types.ts:854-877`).
   - On `resume: true`, `readCheckpoint` verifies `base` and `dataset` digests (`'BINDING'` on mismatch), `backward.restore` uploads exact `F32` parameter and moment tensors, and `Finetuner` resumes at `(epoch, cursor, step, rng)`, producing bit-identical weights on the same host and matching Node vs Chromium loss trajectories within `Float32` tolerance (`<= 1e-4` per step).
5. **`@orkestrel/worker` Evaluation & Outer Job-Queue Composition (`../train/ROADMAP.md:67-69`, `ROADMAP.md:126-128`):**
   - **Evaluation finding:** `@orkestrel/worker` (`../worker/guides/worker.md:1-155`) composes `@orkestrel/queue` with `@orkestrel/pool` (`createWorker` in `src/core`, `createNodeWorker` in `src/server`), acquiring one pooled resource per enqueued job over `context.signal`. It is an **outer job-lifecycle orchestrator**, not an intra-operator SIMD barrier (`ThreadExecutor` synchronizes 100+ sub-millisecond `Atomics.wait`/`notify` barriers per token across shared `WebAssembly.Memory`).
   - **Design decision:** Keep `ThreadExecutor` (`src/core/executors/ThreadExecutor.ts`) untouched for inner SIMD fan-out, and declare `@orkestrel/worker` in `../train/package.json` `dependencies` to power `createTrainQueue` (`createWorker` over pooled `{ backbone, backward }` resources). Callers enqueue fine-tuning runs, held-fold `calibrateAdapter` sweeps, checkpoint exports, and streaming `mergeGGUF` jobs with built-in FIFO backpressure, `pause`/`resume`/`abort`, typed `emitter` events, and `destroy` barrier semantics on both Node and browser without bespoke queue code.

### 3.2 Full-Rank Surgical Retraining & LISA (`mode: 'section'`)

`mode: 'section'` (`../train/ROADMAP.md:51-57`, `.orkestrel/learn/research/retraining.md:83, 120-165`) supports two full-rank patterns through one `SectionSettings` contract while keeping base GGUF bytes immutable:

1. **Static Surgical Unfreezing (`section.interval === undefined`):**
   - Unfreezes only caller-named `(layers, targets)` — for example, top 2–4 decoder blocks (`layers: [22, 23]` on `Qwen3.5-0.8B` or `[26, 27, 28, 29]` on `SmolLM2-135M`), specific mixer/MLP matrices (`ffn_down`, `ssm_out`, `attn_output` — matching the MLP/output surgical scope noted in `.orkestrel/learn/research/editing.md:72`), or `output_norm` + untied `output`.
2. **Layerwise Importance Sampled AdamW — LISA (`section.blocks = 1 | 2`, `section.interval = 5..20`):**
   - Keeps lightweight anchor gains (`norms: true` -> all `RMSNorm` gains across all layers: `24 * 2 * 1024 + 18 * 128 + 6 * 512 + 1024 = 55,552` floats = **`217 KiB`**, always active with persistent Adam moments!) unfrozen throughout training, while uniformly sampling `blocks` (`1` block = `20.9M` params = `319 MiB` active AdamW state on `Qwen3.5-0.8B`; `2` blocks = `7.0M` params = `107 MiB` on `SmolLM2-135M`) every `interval` optimizer steps through `stepRandom(rng)`.
   - **Block rotation mechanics (`~0.5 GiB` active working set):** When block $\ell_{\text{old}}$ rotates out and $\ell_{\text{new}}$ rotates in:
     1. Convert $\ell_{\text{old}}$'s updated `F32` matrices into compact `BF16` (`41.8 MiB`/block) or `Q8_0` (`22.2 MiB`/block) copy-on-write section runs in host/GPU overlay storage so subsequent forward/backward passes read $\ell_{\text{old}}$'s updated weights while freeing its `251 MiB` (`grad + adam.m + adam.v`) working buffers!
     2. Widen $\ell_{\text{new}}$'s current overlay (or base `Q8_0` if untouched) into the single reusable `319 MiB` active `F32` `(param, grad, m, v)` slab and zero `(grad, m, v)` for the fresh LISA interval (with 3-step micro-warmup cosine/linear ramp into the active learning rate so freshly rotated moments never spike).
3. **Immutable Export Formats:**
   - **Compact `SectionPatch` GGUF v3 (`buildSectionGGUF` / `readSectionGGUF`):** `general.type = 'patch'`, `orkestrel.patch.version = 1`, `orkestrel.base = <sha256>`, storing only modified tensors (`blk.<N>.<target>.weight`, `output_norm.weight`, `output.weight`) in `F32`, `BF16`, or `Q8_0`. Loads directly into `@orkestrel/learn` through `backbone.section(patch)`.
   - **Standalone Merged GGUF (`mergeGGUF`):** Streams the base GGUF, replacing modified section tensors (or adding `Adapter` deltas, or both) in `Q8_0`, `BF16`, or `F32` so `ollama.exe` `0.40.19`, `llama-server.exe`, and `@orkestrel/learn` load the retrained model as a normal base file.

### 3.3 Attribution-Guided Selection, Held-Fold Calibration & Sealed `studies/records/` Pipeline

Step 4 executes a four-stage discipline over `../train/studies/records/` (`seal.json` SHA-256 `a6d4e09c424675c5b66f1f4402f090f050fd9ecdb62aee0c74a773958f6518e3`, zero touches to `shipment.jsonl` or `permit.jsonl` during development):

1. **Stage 1 — `O(L)` `traceHead` Error Attribution & `Head` Refit (`../train/ROADMAP.md:46-47`):**
   - Rewire `traceHead` (`../train/src/core/helpers.ts`) to call `backbone.prefixes(tokens, { depth: record.depth, signal })` when available (falling back to per-prefix `embed` only on custom mocks), cutting 128-token trace cost from `128` forwards (`~8,000 ms` on `SmolLM2-135M`, `~66,000 ms` on `Qwen3.5-0.8B`) to **1 forward** (`~135 ms` / `~560 ms`) while preserving the `Float64` identity $\text{bias}[k] + \sum_{t=0}^{L-1} s_{t,k} = z_k(e_L)$ (`<= 1e-5` max error).
   - Fit an initial `Head` on `berth` + `loan` (`160` rows), trace misclassified development rows on `lease` (`80` rows) to verify causal negative token shares land on the violated rule clause (for example `Monthly revenue is $5,953`), refit through `refitTracedHead` (`Trainer` over augmented development folds), and record `countFlips` showing error reduction with bounded negative flips.
   - Use token/layer gradient norms on development rows (`berth`, `loan`, `lease`) to select the highest-sensitivity blocks for static surgical `mode: 'section'` comparison against uniform LISA rotation.
2. **Stage 2 — Held-Fold `Adapter.scaled(scale)` Strength Calibration (`../train/ROADMAP.md:48-50`):**
   - Split the 240 training rows (`berth`, `loan`, `lease`, 120 `verdict` + 120 `reword`, 120 subject groups) into 5 group-preserving folds (`assignFolds(..., groups)`). Train on folds `1..4` (`192` rows) and sweep `adapter.scaled(scale)` (`O(1)` zero-copy views, zero GPU weight re-upload) across `scale in [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]` on held fold `0` (`48` rows) plus a development non-regression prompt check.
   - `calibrateAdapter` selects the scale maximizing `0.5 * verdictAccuracy + 0.5 * rewordOverlap` subject to `countFlips.negative === 0` against base-correct held-fold verdicts.
3. **Stage 3 — Full-vs-Compressed Decision Shift Reading (`countChanges` & `countFlips`):**
   - Compare `SmolLM2-135M` `BF16` (`importBase`) against `Q8_0` and `Q4_K_M` before and after adapter/section application using `countChanges` (label-free shift rate) and `countFlips` (net accuracy vs quantization-induced flips).
4. **Stage 4 — Live End-to-End Sealed Evaluation & Four-Runtime Interop:**
   - **Empirical diagnosis of `headroom.json` (`../train/studies/records/headroom.json`):** Untrained `smollm2:135m-instruct-q8_0` scores `0.05` (`1/20`) on `verdict` because it answers `"\nYes.\n\nAnswer"` instead of `"met"`/`"unmet"` (`parseableRate: 0.20`), and `0.270386` token overlap on `reword`. Untrained `qwen3.5:0.8b` scores `0.50` (`10/20`) on `verdict` because it predicts `"met"` on 100% of rows followed by `\n\n<think>\nThinking Process` (`0/10` on `"unmet"`!), and `0.700485` overlap on `reword`.
   - **Training recipe (`berth` + `loan` + `lease` only, `240` rows):** Format supervised prompt/completion pairs teaching direct `"met"` / `"unmet"` verdicts and canonical `@orkestrel/interpret` causal prose (`"<Outcome> holds, because ..."` / `"<Outcome> does not hold, because ..."`), masking prompt loss (`prompt = promptTokens.length`).
   - **Sealed pass bars (both `mode: 'adapter'` rank-8 LoRA AND `mode: 'section'` LISA/surgical):**
     - `smollm2:135m-instruct-q8_0`: paired `headroom.json` slice AND full `shipment` held-out test (`40` verdict + `40` reword) reach **`verdict >= 0.75`** (up from `0.05`, `+0.70` gain) and **`reword meanTokenOverlap >= 0.55`** (up from `0.270`, `+0.28` gain).
     - `qwen3.5:0.8b`: paired `headroom.json` slice AND full `shipment` held-out test reach **`verdict >= 0.80`** (up from `0.50`, `+0.30` gain, ending `"met"` collapse on `"unmet"` rows) and **`reword meanTokenOverlap >= 0.80`** (up from `0.700`, `+0.10` gain).
     - **Keep-set forgetting gate (`permit.jsonl`, `N = 160` verdict rows + `prompts.jsonl` 16 general prompts):** On `prompts.jsonl` general-capability exact next-token matches (`14/16` SmolLM2, `15/16` Qwen3.5) and `permit` (`N = 160`, evaluated against base-correct rows and rule-consistent keep checks), `countFlips` achieves **`negative === 0` (`bound <= 0.01875`)** on `permit` keep rows (`STUDY_RECORDS_KEEP_BOUND_CAP`, `../train/studies/records/constants.ts:45-50`) and `<= 1` exact-token drop on `prompts.jsonl`.
   - **Four-runtime proof:** Trained GGUF LoRAs load and agree across (1) `@orkestrel/learn` (`KernelForward`, `ThreadForward`, `GraphicsForward`), (2) bundled `llama-server.exe --lora` + `POST /lora-adapters`, (3) `ollama.exe` `0.40.19` through streaming `mergeGGUF` (`Q8_0` & `F32`, alongside section-retrained merged GGUF), and (4) `ggufToPEFT` -> `peftToGGUF` bit-exact tensor round-trip.

---

## 4. Pillar 2: Core, Server & Browser Performance Architecture

### 4.1 Continuous Batching, Paged KV/DeltaNet Pool & Prefix Cache (`src/core` + `ThreadForward` + `GraphicsForward`)

At `f85c7438`, `BackbonePool` (`src/core/pools/BackbonePool.ts:1-210`) leases an entire `Backbone` (duplicating its `WebAssembly.Memory` and weight copy!) for the full duration of one `generate()` stream, running memory-bandwidth-bound `M = 1` GEMVs. `BatchScheduler` (`src/core/schedulers/BatchScheduler.ts`) replaces exclusive full-generation locking with **iteration-level continuous batching (`step`)** over **one** weight copy:

1. **Coalesced Ragged Iteration (`BatchScheduler.step`):**
   - Active decoding sequences ($B_{\text{dec}} \le \text{slots}$, default `slots = 8`) contribute `1` token each (`B_dec` rows).
   - Waiting or in-progress prefill sequences contribute chunked slices filling remaining row budget up to `chunk` (`64` on GPU, `32` on CPU; `rows_prefill <= chunk - B_dec`).
   - All `M = B_dec + rows_prefill` token rows pack contiguously into the single activation slab `[M, dimension]`! Every linear projection (`block.projection`, `block.output`, `block.gate`, `block.down`, plus active LoRA pairs when requests share an adapter) executes **one** tiled `M`-row GEMM (`4x4`/`4x8` WASM SIMD or `32x32` WGSL workgroup GEMM), amortizing `801 MiB` of weight reads across $M$ tokens (`3.2x–5.5x` aggregate decode tok/s at `B = 8`!).
2. **Paged Attention KV + Pooled `DeltaState` Arena:**
   - **Attention blocks:** Replace flat `[slots, limit, groups * head]` slabs with a block-paged KV arena (`block = 16` tokens per page; page table `Int32Array [slots, ceil(limit / 16)]`). Pages allocate on demand and free immediately on EOS/abort, cutting idle multi-slot KV memory by `4x–8x`.
   - **Hybrid `qwen35` DeltaNet blocks:** Recurrent `DeltaState` (`window [3, 6144]` + `matrix [16, 128, 128]` = `1.07 MiB`/block = `19.3 MiB`/sequence across 18 blocks) is fixed-size regardless of sequence length! `BatchScheduler` preallocates `slots` (`8 * 19.3 = 154.4 MiB`) indexed `DeltaState` slots; during `BatchScheduler.step`, `convolve` and `recur` step each sequence's assigned slot over its ragged span `[offset_b, offset_b + len_b)`.
3. **Radix Prefix Cache & Hybrid Checkpoints:**
   - Hash full `16`-token blocks `(adapterDigest, tokenIds[0..15], priorHash)` into an LRU radix tree. Attention KV pages share read-only through reference counting (`refCount > 1` triggers copy-on-write on partial-page append). For `qwen35`, caching a prefix boundary also snapshots its `19.3 MiB` `DeltaState` (up to `prefixes = 4` hot prefix snapshots = `77.2 MiB`), eliminating redundant system-prompt, tool-schema, and domain-glossary prefill across `LearnProvider` turns and `studies/records/` (`640` rows across `5` domains share `5` domain rule preambles!).
4. **`F16` and `Q8_0` Attention KV Cache Quantization (`cache: 'F32' | 'F16' | 'Q8_0'`):**
   - Optional attention KV page compression: `'F16'` halves KV memory & attention bandwidth (`2x`); `'Q8_0'` (`34` bytes per `32` elements through `quantizeQ8_0Row` / WGSL `quantizeKv`) cuts KV memory by **`3.76x`** (`4K` context on `SmolLM2-135M` drops from `90 MiB` to `23.9 MiB`). `DeltaState` matrices always remain `'F32'` because recurrent state errors compound multiplicatively across steps.
5. **Single-Pass `Backbone.prefixes` (`O(L^2) -> O(L)`) & True `O(1)` `Adapter.scaled`:**
   - Adds a lightweight accumulator inside `KernelForward` / `ThreadForward` / `GraphicsForward` at target `depth`: after block `depth - 1` (plus final `RMSNorm` when `depth === layers`), running sum $S_t = S_{t-1} + h_t$ in `Float64` writes $e_{t+1} = S_t / (t + 1)$ for every $t \in [0, L-1]$ in **one** chunked prefill pass (`0` extra weight reads), accelerating `traceHead` by **60x–120x**.
   - At `f85c7438`, `Adapter.scaled(scale)` (`src/core/adapters/Adapter.ts:94-109`) shares `down` and `up` `Float32Array` storage (`O(1)` space) while re-running `checkAdapterOptions` -> `isAdapterPair` `Number.isFinite` scans (`O(weights)` time) on `new Adapter(...)`. Construct scaled views through a private static `Adapter` fast path over already-validated frozen `#pairs` so `scaled(scale)` runs in **strict `O(1)` time and `O(1)` space**.

### 4.2 WASM SIMD, Fused Kernels & Server Worker Architecture (`compileKernel`, `ThreadForward`, `NodeThreadHost`)

`buildKernel` (`src/core/helpers.ts:7253-7342`) already emits `i32x4.dot_i16x8_s` (`0xba`) for `Q8_0`/`Q5_0`/`Q4_K`/`Q6_K`, `2x4` register tiles (`KERNEL_BAND = 2`, `KERNEL_GROUP = 4`) in `emitMultiply`, and `f32x4.relaxed_madd` (`0x105`) in `fast` mode. Step 4 targets the four remaining CPU bottlenecks measured in `guides/learn.md:915-990`:

1. **Register-Blocked Multi-Row Tiling (`2x4` `F32`/`BF16`, `4x4` Quantized), Worker-Parallel `quantize`, Quantized Transpose & Relaxed `i8 * u7` Dot:**
   - Upgrade `emitFastBlockMultiply` (`Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`, which stepped 1 activation row at a time at `f85c7438`) to `4x4` multi-row register-tiled loops while keeping `emitFastMultiply` (`F32`, `BF16`) at `2x4` register tiling (8 vector accumulators) to avoid x86-64 16-XMM register spills measured with `4x8` tiling on `BF16`, and fan `quantizeQ8_0` / `quantizeQ8_K` out across worker token shares instead of quantizing on the calling thread.
   - Feature-detect WebAssembly Relaxed SIMD `i32x4.relaxed_dot_i8x16_i7x16_add_s` (`0xfd 0x93 0x02`) through `WebAssembly.validate` at module compile time in `fast` mode (`strict === false`). Because the WebAssembly Relaxed SIMD instruction computes `i8 * u7` (its second operand is strictly unsigned 7-bit `0..127`), `Q5_0`, `Q4_K`, and `Q6_K` (unsigned weight codes `0..31` / `0..15` / `0..63`) use `relaxedDot`, while signed `Q8_0` (`-128..127` weights and `-127..127` activations) retains `i32x4.dot_i16x8_s` everywhere (`PARITY_DIGEST` unchanged in `strict` mode).
2. **Fused WASM `normalize`, `rotate`, `unit`, `decay`, and `add` Exports (`ROADMAP.md:42-47` item 9):**
   - At `f85c7438`, `writeNormedRows`, `writeUnitRows`, `computeDecay`, rotary pair turns, and residual `add` run in single-threaded calling-thread JS loops (`~15 ms` per 128-token judge call on `SmolLM2-135M` and `~45 ms` on `Qwen3.5-0.8B` 24 blocks!).
   - Emit `normalize`, `rotate`, `unit`, `decay`, and `add` directly in `buildKernel` (`src/core/helpers.ts:7253-7342`) and dispatch them across worker shares inside `ThreadExecutor` without returning to the main JS thread between mixer sub-steps. Under `strict === true`, `normalize` and `unit` sum squares in `f64` lane order (`f64.promote_f32` -> sequential `f64.add` -> `f64.sqrt` -> `f32.demote_f64`) so `PARITY_DIGEST` remains **100% bit-identical**!
3. **Shared-Weight `SharedArrayBuffer` Across `BackbonePool` & Zero-Alloc Decode Slabs:**
   - Allow `BackbonePool` / `ThreadForward` instances on the same base file to bind a single read-only `SharedArrayBuffer` weight region (or use `BatchScheduler` directly), eliminating `N * 801 MiB` duplicate weight allocations across pooled server slots.
   - Preallocate reusable `Int32Array` command descriptors and `Float32Array` top-logit return slots in `ThreadForward` / `ForwardWorker` (`src/server/forwards/ThreadForward.ts`, `src/server/forwards/ForwardWorker.ts`), eliminating per-token `slice()` structured-clone allocations of `993 KiB` (`248,320 * 4` B) logits on `Qwen3.5-0.8B` when greedy/sampled decoding runs inside the worker or returns top-$K$ candidates.
4. **Adaptive Worker Sizing (`src/server/hosts/NodeThreadHost.ts` + `ThreadExecutor`):**
   - `NodeThreadHost` (`src/server/hosts/NodeThreadHost.ts`) defaults to `Math.max(1, availableParallelism() - 1)` = `15` workers on an 8-core / 16-thread SMT CPU (`i7-10700`), while `ThreadExecutor` adaptively caps `M = 1` multiplies to `Math.max(1, Math.floor(workers / 2))` = `8` active workers and uses all `15` workers for prefill, batching, and training.
   - **Settled paired `interleave.js` proof (2026-12-01, `--solo`, `SmolLM2-135M` `q8_0`, identical-side calibration `-1.10%`):** `threads: 8` tied adaptive `threads: 15` on `M = 1` decode (`49.24` vs `49.18 tok/s`, `+0.12%`, inside calibration noise) while `threads: 15` beat `threads: 8` by **`1.40x`** on `1,024`-token prefill (`3,150.6` vs `4,401.2 ms`, `+39.70%` slower at `8` workers), confirming adaptive `15`-worker pool + `8`-worker `M = 1` cap over a fixed 8-worker cap.

### 4.3 Browser WebGPU, Worker Offload, Constrained Decoding & `Q8_0` Re-Quantization

Guided by W3C [WebGPU](https://www.w3.org/TR/webgpu/), [WGSL](https://www.w3.org/TR/WGSL/), and WICG [Prioritized Task Scheduling](https://wicg.github.io/scheduling-apis/) standards alongside the measured gaps in `src/browser/forwards/GraphicsForward.ts` (`guides/learn.md:924-960`):

1. **Persistent Double-Buffered Staging, Uniform Ring & Cached `GPUBindGroup`s (`GraphicsForward.ts:420-455`):**
   - At `f85c7438`, `GraphicsForward.#run` calls `device.createBuffer` and `buffer.destroy()` for `uniform` and `staging` buffers on **every forward call** (`GraphicsForward.ts:426-436`, costing `~4 ms` per decode token!) and recreates `GPUBindGroup` objects inside every pass loop.
   - Replace per-call buffer creation with a persistent `256`-byte-aligned uniform slab (`writeBuffer` one time per submission), cached `GPUBindGroup` tables keyed by `(pipeline, bufferSet, dynamicOffset)`, and **two persistent ping-pong `MAP_READ | COPY_DST` staging buffers** (`staging[step & 1]`) so buffer `A` maps on the CPU while buffer `B` receives the next GPU `copyBufferToBuffer`.
2. **GPU-Side `argmax` / `topK` Readback Kernel (`993 KiB -> 8–512 B` per token!):**
   - Reading back all `248,320 * 4 = 993,280` bytes of `Qwen3.5-0.8B` logits through `mapAsync` on every decoded token wastes PCIe/UMA transfer and JS scan time. Add a two-pass WGSL `selectTopK` (`k = 1` for greedy `argmax` -> `8` bytes `[tokenId, logit]`; `k <= 64` for `topK <= 64` sampling -> `512` bytes), falling back to full logit readback only when `presence !== 0`, `topK > 64`, `options.schema` mask is active on CPU, or `predict()` explicitly requests full logits.
3. **Feature-Gated `subgroups` (`subgroupAdd`), `shader-f16` & 2D Workgroup-Tiled GEMM:**
   - Request optional `'subgroups'` and `'shader-f16'` in `requestDevice` when `adapter.features` advertises them (`src/browser/helpers.ts`), passing `features: { subgroups: boolean; f16: boolean }` into `compileShader` / `PASS_PROGRAMS`:
     - When `subgroups === true`, emit `enable subgroups;` and replace the 6-barrier shared-memory reduction loops (`sumPartials` / `writeRow` in `src/core/constants.ts`) with `subgroupAdd(partial)` + one `workgroupBarrier()` over `workgroupSize / subgroup_size` lanes, cutting per-dispatch barrier latency across `normalize`, `unit`, `multiply` (`M = 1`), and `attend` by `30%–45%`. Keep the 6-barrier workgroup tree reduction intact as the fallback when `subgroups === false`.
     - When `shader-f16 === true`, emit `enable f16;` for `vec4<f16>` shared-memory tile staging and `'F16'` KV pages while keeping all dot-product and `RMSNorm`/`recur` accumulators strictly in **`f32`** (4-byte aligned buffers throughout).
     - For `count >= 4` (prefill, `BatchScheduler.step`, and `GraphicsBackward`), dispatch a 2D `var<workgroup>` tiled GEMM (`32 x 32` output tile, `32`-element K-strip cached in shared memory) instead of repeating 1-row `MULTIPLY_PARTS` `count` times.
4. **Off-Main-Thread `WorkerForward`, Async Pipeline Warmup & `scheduler.yield()`:**
   - Add `WorkerForward` (`src/browser/forwards/WorkerForward.ts`) spawning a dedicated Module Worker (`new Worker(new URL('./GraphicsWorker.js', import.meta.url), { type: 'module' })`) that owns the `GPUDevice`, `GraphicsForward`, and `GraphicsBackward`, keeping 100% of `writeBuffer`, `submit`, and `mapAsync` continuations off the main UI thread.
   - Replace serial lazy `device.createComputePipeline` compilation with parallel startup warmup through `await Promise.all(programs.map((code) => device.createComputePipelineAsync(...)))`, cutting cold first-token shader compilation stall by `3x–5x`.
   - On any main-thread tokenization, chat-template rendering, or streaming consumer loop exceeding a `16 ms` frame slice (and well inside the `50 ms` long-task ceiling), yield cooperatively through `'scheduler' in globalThis && 'yield' in scheduler ? await scheduler.yield() : await new Promise((r) => setTimeout(r, 0))`.
5. **High-Impact Runtime & Parity Extensions (Scoped with Explicit Dependencies & Ceilings):**

| Capability | Roadmap Anchor | Design & Mechanism | Dependencies & Ceiling | Wave Tier |
| --- | --- | --- | --- | --- |
| **`LearnProvider` `options.schema` Constrained Decoding** | `learn` item 22 (`ROADMAP.md:110-114`) | `compileSchemaGrammar` (`src/core/compilers.ts`) compiles `@orkestrel/contract` JSON Schemas (`object` with `properties`/`required`/`additionalProperties: false`, `array`, `string`, `enum`, `const`, `number`/`integer`, `boolean`, `null`, `anyOf`) into a deterministic pushdown/state machine (`SchemaMask`). Lazily caches `Uint32Array` valid-token bitmasks per grammar state over `tokenizer` byte pieces (handling multi-byte UTF-8 splits across BPE tokens) and masks disallowed logits to `-Infinity` before `Sampler` in `LearnProvider` (`src/core/providers/LearnProvider.ts`). Refuses unsatisfiable schemas upfront with `LearnError` `'ARGUMENT'`. | Zero external deps (`@orkestrel/contract` already declared). `< 5 ms` one-time schema compile; `< 0.25 ms`/token cached mask apply on 248K vocab. | **Core Step 4 (`W4.1`)** — also enforces 100% valid structured JSON/verdict outputs on 135M–0.8B! |
| **Streaming `mergeGGUF` `Q8_0` Re-Quantization** | `train` item 14 (`../train/ROADMAP.md:105-108`) | Extend `mergeGGUF` (`../train/src/core/helpers.ts`) with `format?: 'F32' \| 'BF16' \| 'Q8_0'`. When `'Q8_0'` is chosen (default when base tensor is `'Q8_0'`), merge `W_base + factor * (B @ A)` (or `Section` row) in `Float32` one row strip at a time and encode each 32-float block to `[f16_scale (2 B), int8[32] (32 B)]` (`34 B`) matching `GGUF_BLOCKS.Q8_0` (`roundHalf(amax / 127)` + `roundAway`). | Reuses `@orkestrel/learn` `roundHalf`/`roundAway` math (`src/core/helpers.ts:9162-9188`). Keeps merged `Qwen3.5-0.8B` at **`812 MiB`** instead of widening adapted tensors to `2.1+ GiB` `F32`! | **Core Step 4 (`W4.3`)** — keeps browser IndexedDB & Ollama merged files compact! |
| **GPU Multi-Slot `save`/`load`, `prefill`/`verify` (`Drafter`) & `chooseDevice` Adapter Diagnostics** | `learn` item 23 (`ROADMAP.md:115-119`) | Add slot-region `copyBufferToBuffer` in `GraphicsForward` (`save`, `load`, `shift`) plus `prefill` and `verify` (unlocking speculative MTP `Drafter` on WebGPU!). Enrich `DeviceReading` & `chooseDevice` (`src/core/helpers.ts:20173-20199`) with `vendor`, `architecture`, `tier: 'discrete' \| 'integrated' \| 'software' \| 'unknown'` (from `GPUAdapter.info`), `subgroups`, and `f16` flags. | Depends on `BatchScheduler` paged/slot layout (`W4.2`). Multi-slot GPU memory bounded by `chooseDevice` against `2 GiB` `maxBufferSize`. | **Core Step 4 (`W4.2`)** for `save`/`load`/`prefill`/`verify` + `chooseDevice`; WGSL vision `Encoder` scoped as optional `W4.5b` parity unit so core Step 4 release is never blocked (`ROADMAP.md:115`). |

---

## 5. Pillar 3: Verification, Benchmark Bars, Falsifiable Claims, Matrices & Disjoint Build Plan

### 5.1 Paired Before/After Benchmark Bars (`interleave.ts --solo`)

All speed claims run through `node node_modules/@orkestrel/scaffold/dist/agents/skills/orkestrel-harden/scripts/interleave.js` inside `--solo` `lane.js` tickets on the reference host (**Intel Core i7-10700 8C/16T + NVIDIA GTX 1660 SUPER 6 GiB, Node 22.23.5, Playwright Chromium 159**), calibrating `FIRST_BAND` on identical arms first and recording host CPU busy share and free RAM (`guides/learn.md:915-1075`):

| Workload & Model (`q8_0`) | Measured Step 2/3 Baseline (`guides/learn.md`) | Step 4 Settled Measurement (`i7-10700` + `GTX 1660 SUPER`, `--solo`) | Primary Accelerators Tested |
| --- | --- | --- | --- |
| `SmolLM2-135M` Node CPU decode (`M = 1`, fast) | `50.57 tok/s` (`15` workers) | **`50.05–56.84 tok/s`** (`cal 1.076`; `interleave.js` `8` vs `15` tie `+0.12%`) | Adaptive `15`-worker pool with `8`-worker `M = 1` cap, fused WASM `normalize`/`rotate`/`add`, zero-alloc slabs |
| `SmolLM2-135M` Node CPU 1,024-tok prefill | `3,459.6 ms` (`296 tok/s`) | **`2,290.2–3,124.6 ms`** (`327.7–447.1 tok/s`; `interleave.js` `15` wins `1.40x` over `8`) | `4x4` quantized WASM GEMM + Relaxed `i8 * u7` dot (`Q5_0`/`Q4_K`/`Q6_K`) + fused WASM ops |
| `Qwen3.5-0.8B` Node CPU decode (`M = 1`, fast) | `20.11 tok/s` (`15` workers) | **`20.63–22.12 tok/s`** (`cal 0.992–0.994`) | Adaptive `M = 1` half-cap, fused WASM `normalize`/`unit`/`decay`/`add`, worker top-k |
| `Qwen3.5-0.8B` Node CPU depth-12 judge (`128` tok) | `548.5–593.7 ms` p50 | **`401.8–513.8 ms` p50 (`389.4–447.3 ms` fastest)** (clears `450 ms` item 9 bar on CPU!) | `4x4` tiled quantized WASM GEMM + fused WASM elementwise ops (`ROADMAP.md:42-47`) |
| `Qwen3.5-0.8B` Chromium WebGPU decode (`M = 1`) | `~25.2 tok/s` | **`31.07–32.06 tok/s`** (`cal 1.001–1.008`, `0` steady `createBuffer`, `maxBuffer 763.9 MiB`) | Persistent ping-pong staging, GPU `select` (`8 B` vs `993 KiB`), `subgroups`, cached bind groups |
| `Qwen3.5-0.8B` Chromium WebGPU 512-tok prefill | `~635 ms` (`~806 tok/s`) | **`615.2–618.8 ms`** (`827.4–832.3 tok/s`, `cal 1.001–1.002`) | Coalesced `64x64` `tileQ8_0` WGSL GEMM + register-cached multi-token `recur` + `subgroups` + `shader-f16` |
| `BatchScheduler.step` `B = 8` concurrent decode (`SmolLM2-135M` CPU / `Qwen3.5-0.8B` WebGPU) | `49.99 tok/s` / `16.14 tok/s` (isolated `Backbone`, `1x` weight copy) | **`143.09 tok/s` CPU (`2.82x`, `prefixHits 24`, `tokensMatch: true`) / `24.66 tok/s` WebGPU (`1.38x–1.53x`, `prefixHits 8`, `tokensMatch: true`, `maxBuffer 763.8 MiB`)** | Single-encoder ragged coalescing + paged KV + prefix cache across `KernelForward`, `GraphicsForward`, and `WorkerForward` |
| `traceHead` 128-token attribution (`SmolLM2` CPU) | `~10,672 ms` (`128` embeds) | **`136.3–177.0 ms`** (`60.3x–68.9x` `Backbone.prefixes`, `maxDiff 3.81e-6`; `51.81x–61.2x` `traceHead`) | Single-pass `Backbone.prefixes` (`O(L^2) -> O(L)`) |
| `Finetuner` rank-8 LoRA step (`L = 256`, `K = 64`, `Qwen3.5-0.8B` WebGPU / CPU) | N/A (added in Step 4) | **`9.33–9.38 s/step` WebGPU (`maxBuffer 763.8 MiB`, `peakLiveGPU 1,051.8 MiB < 1.6 GiB`), `54.9–59.1 s/step` CPU (`822.6 MiB` WASM linear memory `< 1.6 GiB`; peak Node process RSS `2,365.7 MiB`, delta `1,276.6 MiB`)** | 64-tok checkpointing + strip-mined loss + quantized transpose GEMM + on-device AdamW |

Wave 4E settled measurements (2026-12-01, Intel Core i7-10700 + NVIDIA GeForce GTX 1660 SUPER, `--solo`): WebGPU `GraphicsForward.batch` and `WorkerForward.batch` pass all 413 browser tests and achieve `1.38x–1.53x` (`24.66` vs `16.14 tok/s`, `prefixHits 8`, `tokensMatch: true`) on `Qwen3.5-0.8B` `B = 8`; paired `interleave.js` settles adaptive `15`-worker sizing (`1.40x` prefill win, `+0.12%` `M = 1` tie); live `LearnProvider` `options.schema` passes on both `SmolLM2-135M` (`300.5 ms`) and `Qwen3.5-0.8B` `248K` vocab (`822.1 ms`).

### 5.2 Numbered Falsifiable Claims (`S4-C1`–`S4-C18`)

| # | Claim | Settling Call & Pass Threshold | Planted Negative Control (`mutate.ts`) |
| --- | --- | --- | --- |
| `S4-C1` | Teacher-forced `Backbone.score` & untied `output.weight` exactness | `backbone.score(tokens, { prompt })` matches step-by-step `predict` log-softmax in `Float64` (`<= 1e-5` max diff) on tied & untied `llama` and `qwen35`; `prompt` tokens excluded from `loss` | Shift target index by `1` or include `t < prompt` in `loss` -> parity assertion fails |
| `S4-C2` | `llama` backward central finite differences (`Tier 1` F64 + `Tier 2` F32 WASM/WGSL) | Every `RMSNorm`, interleaved `RoPE`, `GQA`, `SwiGLU`, LoRA `down`/`up`, section matrix, and tied/untied readout gradient within `<= 1e-7` (F64) and `<= 2e-3` / `cos >= 0.99995` (F32) | Negate `sin` in `RoPE` transpose or omit `GQA` group reduction -> finite-diff check fails |
| `S4-C3` | `qwen35` Gated DeltaNet & gated-attention backward central finite differences | Every `attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha`, `ssm_conv1d`, `ssm_dt`, `ssm_a`, `ssm_norm`, `ssm_out`, L2 `unit`, partial `RoPE`, `attn_q_norm`/`k_norm`, and post-attn gate gradient passes F64 (`<= 1e-7`) & F32 (`<= 2e-3`) across `Gk = Gv`, `Gk != Gv`, `z > 20`, and multi-segment boundaries | Drop `-beta * (dS * k) * k^T` term in `dS'`, zero cross-segment `dS_prev`, or flip `z > 20` derivative -> finite-diff fails |
| `S4-C4` | 64-token segment checkpointing bit-exactness & memory ceiling | `K = 64` segmented gradients match unsegmented `K = L` gradients to `<= 1e-6` (`strict` bit-equal on F64 reference); peak WASM `< 4 GiB` and every WebGPU buffer `<= 801 MiB` (`< 2 GiB`) on `Qwen3.5-0.8B` at `L = 512` | Perturb saved boundary `window` or `S` snapshot -> multi-segment parity fails; exceed `limits.buffer` -> `planPasses` throws `'DEVICE'` |
| `S4-C5` | Cross-host `Finetuner` parity (`Node` WASM SIMD vs `Chromium` WebGPU) | 20 AdamW steps from identical seed on `tiny-llama` & `tiny-qwen35` decrease loss monotonically (`final < 0.6 * initial`) and match step-by-step loss within `<= 1e-4` and parameter cosine `>= 0.9999` across Node and Chromium | Corrupt WGSL `adamw` bias correction `(1 - beta1^t)` or skip gradient clip -> cross-host parity fails |
| `S4-C6` | Resumable GGUF v3 checkpoint bit-exact continuation (`FileCheckpointStore` & `IndexedDBCheckpointStore`) | 10 uninterrupted steps equal `5 steps -> save -> restore -> 5 steps` **bit-for-bit** (`0` ULP diff on same host) in both `mode: 'adapter'` and `mode: 'section'`; wrong `base`/`dataset` throws `'BINDING'` | Omit `rng` advance or skip LISA active-block state in checkpoint -> resume diverges at step 6 |
| `S4-C7` | Surgical & LISA `mode: 'section'` working-set cap & base immutability | Rotating `blocks = 1` across `Qwen3.5-0.8B` keeps active AdamW state `<= 350 MiB` (`< 0.5 GiB` working set), leaves base GGUF file SHA-256 unchanged, and `backbone.section(patch)` matches `mergeGGUF` logits (`<= 1e-5`) | Mutate base `context.memory` weight bytes or leak outgoing block `adam.m`/`adam.v` -> immutability / budget guard fails |
| `S4-C8` | `O(L)` `Backbone.prefixes` & `traceHead` attribution + `Head` refit | `backbone.prefixes(tokens, { depth })` matches $L$ separate `backbone.embed(tokens.slice(0, t+1), depth)` calls (`<= 1e-6`), speeds `traceHead` by `>= 30x` at `L = 128`, and `refitTracedHead` fixes targeted `lease` errors | Drop `1 / (t + 1)` prefix divisor or swap `depth` -> `traceHead` logit sum identity fails |
| `S4-C9` | Held-fold `calibrateAdapter` & full-vs-compressed `countChanges` | `calibrateAdapter` sweeps `adapter.scaled(scale)` with `0` weight copies, respects `group` folds (`0` leaks), rejects scales causing negative flips when a zero-flip scale exists, and `countChanges` records `BF16` vs `Q8_0` vs `Q4_K_M` shifts | Inject leaked group across folds or force negative-flip scale -> `checkFolds` / calibration gate fails |
| `S4-C10` | Sealed `studies/records/` quality gain & `permit` `countFlips` bound | Full `40/40` `shipment` verdicts & rewords and `160` `permit` rows evaluated against identical untrained splits (`baseSlice`/`baseShip`/`basePermit`; Wave 4D iteration disclosure noted with `seal.json` SHA-256 `a6d4e09c...` and all `*.jsonl` untouched byte-for-byte): `SmolLM2-135M` `adapter` `0.500/0.670` (`+72/-0`, `16/16`) & `section` (`BF16`) `0.500/0.603` (`+60/-0`, `13/16`) beat base `0.000/0.269`; `Qwen3.5-0.8B` `adapter` `0.975/0.816` (`+78/-0`, `15/16`) & `section` (`Q8_0`, 7 blocks) `0.975/0.752` (`+66/-0`, `14/16`) beat base `0.525/0.501` (`slice` `0.950/0.824` & `0.850/0.811` vs base `0.500/0.700`) | Train on hosted-model provenance row -> `checkRowProvenance` throws `'ARGUMENT'`; plant 4 keep-set flips -> `bound <= 0.01875` assertion fails |
| `S4-C11` | Four-runtime interop (`learn`, `llama-server.exe --lora`, `ollama.exe 0.40.19`, PEFT) | Trained `SmolLM2` & `Qwen3.5` adapters load in `learn`, `llama-server.exe --lora` (`20/20` on both: `Qwen3.5-0.8B` `meanDiff=0.0082`, `maxDiff=0.0374`; `SmolLM2-135M` `meanDiff=0.0292`, `maxDiff=0.0778` below its unadapted 30-layer `Q8_0` CPU base floor `baseMaxDiff=0.1788`, `baseMeanDiff=0.0374`, `meanAdapterDeltaDiff=0.0082`, `maxAdapterExcessDiff=0`, BF16 LoRA control `20/20` `maxDiff=0.0282 <= 5e-2`), `ollama.exe 0.40.19` (`mergeGGUF` `Q8_0` & section cosine `1.000`/`0.9999`), and round-trip `ggufToPEFT` <-> `peftToGGUF` bit-for-bit | Corrupt 4B/0.8B DeltaNet target mapping or `Q8_0` block alignment -> `llama-server.exe` / `ollama.exe` parity fails |
| `S4-C12` | `BatchScheduler.step` continuous batching, prefix cache & KV quantization (CPU + WebGPU) | `B = 8` concurrent mixed-length requests (with chunked prefill + prefix cache hits) produce **bit-identical** greedy tokens under `cache: 'F32'` (and verified `'F16'`/`'Q8_0'` KV pages across `KernelForward`, `GraphicsForward`, and `WorkerForward`) to isolated single-request `Backbone`, settled on CPU at **`2.82x`** (`143.09` vs `49.99 tok/s`, `prefixHits 24`, `tokensMatch: true`) and on Chromium WebGPU `Qwen3.5-0.8B` at **`1.38x–1.53x`** (`24.66` vs `16.14 tok/s`, `prefixHits 8`, `tokensMatch: true`, `maxBuffer 763.8 MiB`); aborting 1 slot leaves siblings uncorrupted | Share mutable `DeltaState` slot across two requests or skip copy-on-write on partial KV page -> cross-slot corruption test fails |
| `S4-C13` | WASM SIMD `2x4`/`4x4` tiling, Relaxed `i8 * u7` dot (`Q5_0`/`Q4_K`/`Q6_K`), adaptive worker sizing & fused ops (`PARITY_DIGEST`) | `strict` mode with WASM `normalize`/`rotate`/`unit`/`decay`/`add` matches `PARITY_DIGEST` bit-for-bit across Node and Chromium; `fast` mode uses `2x4` `F32`/`BF16` tiling (avoiding 16-XMM spills), `4x4` quantized tiling, Relaxed `i8 * u7` dot on unsigned-weight formats (signed `Q8_0` retains `i32x4.dot_i16x8_s`), and adaptive `15`-worker sizing (`interleave.js`: `1.40x` prefill win over `8`, `+0.12%` `M = 1` tie) | Reorder strict `f64` square sum in WASM `normalize` (`tests/src/core/kernels/Kernel.test.ts`) -> bit-equality and `PARITY_DIGEST` checks fail |
| `S4-C14` | WebGPU `subgroups`, ping-pong staging, GPU `argmax`/`topK` & `WorkerForward` | Zero per-token `createBuffer` calls during steady decode; GPU `argmax`/`topK` matches CPU `Sampler` token draws (`100%` greedy agreement); `WorkerForward` executes decode and `batch` with zero main-thread WebGPU calls; fallback without `subgroups`/`shader-f16` passes all tests | Force `subgroups: false` against `subgroups: true` on identical weights -> outputs agree within `1e-4`; invert lowest-id tie order in GPU `topK` -> tie test fails |
| `S4-C15` | `LearnProvider` `options.schema` constrained decoding (`SchemaMask`) | `100%` of completions parse under `@orkestrel/contract` schema across nested objects, enums, numbers, backslash sequences, and multi-byte UTF-8 tokens on live `SmolLM2-135M` (`300.5 ms` compile, `904` UTF-8 tokens) and `Qwen3.5-0.8B` `248K` vocab (`822.1 ms` compile, `120,253` UTF-8 tokens) in `tests/services/ollama/step4.test.ts`; unsatisfiable schema throws `'ARGUMENT'` | Admit EOS at unclosed `{`, skip partial-UTF-8 token continuation, or run unmasked control -> invalid JSON / split-UTF-8 control fails |
| `S4-C16` | Streaming `mergeGGUF` `Q8_0` re-quantization accuracy & footprint | Merged `Q8_0` GGUF stays within `1.02x` of base GGUF byte size (`<= 825 MiB` on `0.8B`), peak RSS `< 250 MiB`, cosine similarity `>= 0.999` vs dynamic `F32` LoRA logits, and loads in `learn` + `ollama.exe 0.40.19` | Corrupt `f16` block scale rounding in `Q8_0` encoder -> logit cosine and `ollama.exe` output check fail |
| `S4-C17` | `@orkestrel/worker` background queue lifecycle (`createTrainQueue`) | Enqueued fine-tune, calibration, and `mergeGGUF` jobs honor `concurrency`, `pause`/`resume`, per-job `AbortSignal` cancellation (releasing pooled resources in `finally`), and idempotent `destroy()` barrier | Ignore `context.signal` inside handler -> cancellation latency / pool release test fails |
| `S4-C18` | Paired `interleave.ts` benchmarks, `orkestrel-matrix` suites, guides & `scaffold surface` | Paired `interleave.js` + `FIRST_BAND`-calibrated `--solo` benchmarks in § 5.1 settled; `trainer.md`, `batchScheduler.md`, and `schemaMask.md` matrices achieve `100%` cell coverage; `guides/learn.md` stale contradictions resolved; `0` Step 4 `sweep.js --report` ignored-path hits; `format:check`, `lint:check`, `check`, `build`, `test`, `test:guides`, `distribution`, `scaffold audit --offline`, and `scaffold surface` (`0` collisions) pass | Introduce colliding export name or uncovered matrix row -> `scaffold surface` / `scanMatrix` fails |

### 5.3 `orkestrel-matrix` Specifications (`../scaffold/.agents/skills/orkestrel-matrix/SKILL.md`)

Author three explicit Markdown decision and state-transition matrices evaluated by `@orkestrel/test` (`parseMatrix`, `evaluateMatrix`, `createStateScenario`, `scanMatrixCoverage`):

1. **`../train/tests/fixtures/matrices/trainer.md` (`Finetuner` Lifecycle & Mode Matrix):**
   - **Axes:** `mode` (`'adapter' | 'section'`), `rotation` (`'static' | 'lisa'`), `host` (`'cpu' | 'webgpu'`), `resume` (`'fresh' | 'matching' | 'mismatchedBase' | 'mismatchedDataset'`), `provenance` (`'clean' | 'hostedMarker'`), `calibration` (`'zeroFlipExists' | 'allScalesFlip'`), `signal` (`'none' | 'abortedMidSegment' | 'destroyed'`).
   - **Verified outcomes & impossible states:** Hosted provenance throws `'ARGUMENT'` before step `1`; mismatched checkpoint `base`/`dataset` throws `'BINDING'`; `mode === 'adapter'` with `section` settings throws `'ARGUMENT'`; `abortedMidSegment` rejects with `'ABORT'` leaving checkpoint store free of `.part` orphans; `matching` resume equals uninterrupted run bit-for-bit.
2. **`tests/fixtures/matrices/batchScheduler.md` (`BatchScheduler` State & Slot Matrix):**
   - **States:** `idle` -> `prefilling` -> `decoding` -> `settled` | `aborted` | `evicted` | `destroyed`.
   - **Axes:** `mixer` (`'attention' | 'hybrid'`), `prefix` (`'miss' | 'exact' | 'partial'`), `cache` (`'float' | 'half' | 'quantized'`), `pressure` (`'available' | 'queued'`), `event` (`'step' | 'adapt' | 'abort' | 'destroy'`).
   - **Invariants:** Reference count on shared KV pages never drops under `0`; `partial` copy-on-write tail hit allocates a fresh tail page without mutating cached prefix bytes; `adapt()` drains or fences prior adapter epoch and clears prefix cache on digest change; `abort` frees its KV pages and `DeltaState` slot on the next `step` without perturbing sibling slots.
3. **`tests/fixtures/matrices/schemaMask.md` (`SchemaMask` Automaton Matrix):**
   - **Axes:** `construct` (`'object' | 'enum' | 'array' | 'number' | 'string' | 'union' | 'unsatisfiable'`), `split` (`'whole' | 'mid' | 'multibyte'`), `step` (`'opening' | 'interior' | 'closing'`).
   - **Invariants:** Unsatisfiable schema (`{ type: 'string', enum: [] }` or contradictory `required`) throws `'ARGUMENT'` at compile time; non-accepting states mask all `tokenizer.ends` IDs to `-Infinity`; accepting root completion admits `tokenizer.ends`; every sampled trajectory parses cleanly through `parseJSON` and validates against the source `@orkestrel/contract` schema.

### 5.4 Disjoint Parallel Wave Plan & Realistic Hour Estimates

Grounded in Step 2 and Step 3 commit velocities (`.orkestrel/learn/designs/prepare-finetuning.md:226-238`) and `.orkestrel/learn/tenets.md:38` ("Works well first, limits later"), work splits into five dependency waves with **strictly disjoint file ownership** inside every wave:

| Wave & Unit | Repo | Role | Disjoint Owned Surface | Depends On | Est. Lane Hours |
| --- | --- | --- | --- | --- | --- |
| **`W4.1a` `s4-learn-core-math`** | `learn` | `builder` | `WeightLayout.output` (`Backbone.#admit` untied lift), `Backbone.score` & `Backbone.prefixes`, `Section` (`src/core/sections/Section.ts`), WASM `4x4`/`4x8` + `multiplyTranspose*` + Relaxed `i8` dot + fused WASM `normalize`/`rotate`/`unit`/`decay`/`add` (`src/core/{types,constants,helpers}.ts`), `NodeThreadHost` physical-core sizing | Step 3 closed (`f85c7438`) | `4.5–5.5` |
| **`W4.1b` `s4-learn-schema-mask`** | `learn` | `builder` | `src/core/compilers.ts` (`compileSchemaGrammar`), `src/core/masks/SchemaMask.ts`, `src/core/providers/LearnProvider.ts` (`options.schema`), `tests/fixtures/matrices/schemaMask.md`, `tests/src/core/masks/**` | Step 3 closed (`f85c7438`) | `2.5–3.5` |
| **`W4.2a` `s4-learn-backward-cpu`** | `learn` | `builder` | `src/core/backwards/KernelBackward.ts`, `src/server/backwards/ThreadBackward.ts`, `llama` + `qwen35` DeltaNet exact backward helpers & 64-tok checkpointing, Tier 1 F64 + Tier 2 CPU finite-diff suites (`tests/src/core/backwards/**`) | `W4.1a` | `5.0–6.5` |
| **`W4.2b` `s4-learn-webgpu-perf-bwd`** | `learn` | `builder` | `PASS_PROGRAMS` WGSL (`subgroups`, `shader-f16`, `32x32` tiled GEMM, `selectTopK`, backward & `adamw` shaders), `src/browser/forwards/{GraphicsForward,WorkerForward}.ts`, `src/browser/backwards/GraphicsBackward.ts`, GPU `save`/`load`/`prefill`/`verify` + `chooseDevice` diagnostics, Chromium tests | `W4.1a`, `W4.2a` (shared `BackwardInterface` contract locked in `W4.1a`) | `5.0–6.5` |
| **`W4.2c` `s4-learn-batch-scheduler`** | `learn` | `builder` | `src/core/schedulers/BatchScheduler.ts`, paged KV + `DeltaState` pool + prefix cache + `'F16' \| 'Q8_0'` KV cache, `tests/fixtures/matrices/batchScheduler.md`, `tests/src/core/schedulers/**` | `W4.1a` | `4.0–5.0` |
| **`W4.3a` `s4-train-finetuner-lisa`** | `../train` | `builder` | `package.json` (`@orkestrel/worker` + fresh `learn` tarball through `swap.ts`), `src/core/finetuners/Finetuner.ts` (`mode: 'adapter' \| 'section'`, LISA rotation, `createTrainQueue`), `buildSectionGGUF`/`readSectionGGUF`, `mergeGGUF` `Q8_0` re-quantization & section support, `tests/fixtures/matrices/trainer.md`, Node + Chromium resume/parity tests | `W4.2a`, `W4.2b` | `5.0–6.0` |
| **`W4.3b` `s4-train-attribution-cal`** | `../train` | `builder` | `traceHead` `O(L)` `prefixes` rewire, `refitTracedHead`, `calibrateAdapter` held-fold `Adapter.scaled` search, `BF16` vs `Q8_0` vs `Q4_K_M` `countChanges` helpers & tests (`tests/src/core/calibration.test.ts`) | `W4.1a`, `W4.1b` | `2.5–3.0` |
| **`W4.4` `s4-studies-sealed-eval`** | `../train` | `builder` | Live `SmolLM2-135M` & `Qwen3.5-0.8B` LoRA + LISA/surgical fits on `berth`+`loan`+`lease`, held-fold calibration, sealed `shipment` + `permit` (`N = 160`, `bound <= 0.01875`) + `prompts.jsonl` evaluation, 4-runtime interop (`learn`, `llama-server.exe --lora`, `ollama.exe 0.40.19`, PEFT) (`tests/studies/step4.test.ts`) | `W4.2c`, `W4.3a`, `W4.3b` | `3.5–4.5` |
| **`W4.5` `s4-bench-audit-guides`** | `learn` + `../train` | `verifier` + `opus`/`astra` | Paired `--solo` `interleave.ts` benchmark runs (§ 5.1), `guides/{learn,train}.md` surface & measured numbers update, `scaffold surface` (`0` collisions), tree-wide gates, independent `orkestrel-falsify` audit over `S4-C1..S4-C18` (optional `W4.5b` WGSL vision `Encoder` parity if budget permits) | `W4.4` | `3.5–4.5` |

- **Total writer/verifier lane effort:** `35.5 to 45.0` lane hours across parallel disjoint waves.
- **Critical-path wall time (`W4.1a` -> `W4.2a`/`W4.2b` -> `W4.3a` -> `W4.4` -> `W4.5`):** **`21.5 to 27.0` hours** before Step 5 (`orkestrel-publish` wave across `template`, `interpret`, `scaffold`, `brief`, `learn`, and `train`).
