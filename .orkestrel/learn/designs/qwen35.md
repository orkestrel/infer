# Design: item 4's first chunk (Qwen3.5-0.8B, `q8_0`)

A read-only consultation's, accepted on 2026-11-25 on the arithmetic probe's agreement (§ 9 says what changes if it doesn't agree). The model's facts are `research/qwen.md`.

## What the consultation corrected

- **"Frozen SmolLM2 heads get 4 to 39"** holds only for the arms trained on existing rows: `A0` reads 4 and `A1` reads 39 (`narrate.md:26`, `:34`). Other frozen-feature arms read from 0 (`K0`, `:33`) to 44 (`B2`, `:36`).
- **"On 15 workers the matrices take tens of milliseconds a token"** has no reading behind it. The only measured rate is SmolLM2's judge call: 128 tokens × 18 blocks × 3,538,944 multiply-adds in 122.7 ms (`guides/learn.md:684`), about 66 billion a second. Treat the figure as an estimate until the oracle's cost step or the first real run.
- **"`attend` takes its output stride and head width from the architecture"** misses that the export already takes them as arguments (`helpers.ts:6952-6967`). Only `buildAttendArguments` derives them Llama's way (`helpers.ts:7553-7569`), so the kernel body needs no edit.
- **"Embed clears it"** names one of two lines that break the state. `embed` keeps the shared prefix (`Backbone.ts:280`), and `predict` keeps `tokens.slice(0, past)` across an abort (`Backbone.ts:294`). Both are wrong for a hybrid base.
- **"Strict mode gives the same bits on every host"** already rests on the host's `Math.cos`, `Math.sin`, and `Math.pow` for the rotary table (`helpers.ts:8287-8292`, `Backbone.ts:58-60`). This matters for softplus in § 4.
- **The counts checked hold:**
  - 27 helpers, 4 classes, 806 call sites, and 7 fixture rows.
  - 12 argument slots (`constants.ts:1305-1313`).
  - 751,894,528 matrix multiply-adds a token, 254,279,680 of them the output projection.
  - 18,874,368 multiply-adds a token in the delta update.
  - 800,881,920 weight bytes and 20,201,472 state bytes.

## 1. The chunk

- **Closes in this chunk:**
  - 0.8B `q8_0` loads from Ollama's blob and agrees with Ollama on a freshly sealed set, in Node.
  - A tiny hybrid base gives the same strict bits in Node and Chromium.
  - Generation runs through `createAgent`.
  - One head reading and one latency reading are recorded.
- **Moves to a second chunk of item 4:**
  - 2B and 4B, with the 4-bit K formats on every matrix kind.
  - The formal-record read against `tev1`.
  - `BF16` resident.
  - (The Hugging Face import moved to after learn's completion, § 10.)
  - SmolLM2-360M's compressed files.
- **The roadmap's close needs no change.** Item 4 stays open after this chunk, so the user's word is needed only to drop something the item names (§ 10).

## 2. The shape

### 2.1 Architecture: one record, a family, and no per-layer list

Two forms are refused:

- **A per-layer fact list** stores the same facts once per block and a length that duplicates `layers`. `AGENTS.md` § Design laws ("Derive state") forbids that.
- **A union per family** puts a family test in every helper.

Instead, the record carries what the file states, and a frozen table carries what only the family name implies.

```ts
// constants.ts
export const ARCHITECTURE_FAMILIES = Object.freeze({
	llama: Object.freeze({ interleaved: true, normed: false, gated: false }),
	qwen35: Object.freeze({ interleaved: false, normed: true, gated: true }),
} as const)

// types.ts
export type ArchitectureFamily = keyof typeof ARCHITECTURE_FAMILIES
export type BlockMixer = 'attention' | 'delta'

export interface DeltaBlock {
	readonly interval: number // mirrors full_attention_interval
	readonly keys: number     // mirrors ssm.group_count
	readonly values: number   // mirrors ssm.time_step_rank
	readonly head: number     // mirrors ssm.state_size
	readonly taps: number     // mirrors ssm.conv_kernel
}

export interface Architecture {
	readonly family: ArchitectureFamily // mirrors general.architecture
	readonly dimension: number
	readonly layers: number
	readonly queries: number
	readonly groups: number
	readonly head: number     // mirrors attention.key_length; llama: dimension / queries
	readonly rotary: number   // mirrors rope.dimension_count; llama: head
	readonly width: number
	readonly vocabulary: number
	readonly theta: number
	readonly epsilon: number
	readonly delta?: DeltaBlock
}
```

- **Names:**
  - `mixer` is the named axis; the law bans `kind` and `type`.
  - The type is `DeltaBlock`, because `names.md` reserves the `*Shape` suffix for contract shapes.
  - `computeHead` goes, since it would be a rename-only getter over `architecture.head`.
- **Layer pattern:** `computeMixers(architecture)` derives it. Block `i` is attention when `delta` is absent or `(i + 1) % interval === 0`.
- **`readArchitecture`:**
  - It refuses a `recurrent_layers` array that disagrees with the interval pattern.
  - It reads `layers` as `block_count − nextn_predict_layers`, so the `bf16` file's head is skipped at the reader.
  - For `llama` it keeps today's checks and sets `head = dimension / queries` and `rotary = head`.
- **What could move:**
  - No sealed digest moves.
  - Every `Architecture` literal in `tests/setup.ts` stops compiling until it gains the added fields.
  - `helpers.test.ts:3166-3167` loses `computeHead`.
  - `computeRotaryTable` must keep the expression `position / Math.pow(theta, (2 * pair) / rotary)`, or `PARITY_DIGEST` and every SmolLM2 feature digest move.

### 2.2 The forward: two mixer classes, one instance each

```ts
export interface MixerInterface {
	/** Reads the residual rows and writes the rows the residual adds into the normed rows. */
	mix(layer: number, count: number, past: number): void
	/** Resets a block's cache so a cold forward starts from nothing. */
	clear(layer: number): void
}
export interface MixerOptions {
	readonly context: ExecutorContext
	readonly executor: ExecutorInterface
	readonly weights: WeightLayout
}
```

- **Classes:** `AttentionMixer` and `DeltaMixer` sit in `src/core/mixers/`, exported, each built once by `Backbone` and held in a `ReadonlyMap<BlockMixer, MixerInterface>`.
- **`Backbone` keeps** the queue, the cached list, `#feed`, `#add`, `#pool`, `#project`, `embed`, `predict`, and `generate`. Its loop calls `mixers.get(block.mixer)`, with no family test.
- **Why one instance per mixer:** a mixer per layer would build one rotary table per attention block.
- **Shared leaves:** `Backbone.#multiply` becomes the pure helper `buildRunCommands`, and the RMS row norm becomes an exported helper, since both mixers and `Backbone` need them.
- **What could move:** `PARITY_DIGEST`, `COMPRESSED_DIGESTS`, and the sealed feature digests guard the move of Llama's attention path. A moved digest stops the unit.

### 2.3 Layouts

```ts
export interface AttentionCache { readonly mixer: 'attention'; readonly keys: number; readonly values: number }
export interface DeltaCache { readonly mixer: 'delta'; readonly window: number; readonly matrix: number }
export type BlockCache = AttentionCache | DeltaCache

export interface MemoryLayout {
	readonly cache: number
	readonly blocks: readonly BlockCache[] // replaces keys and values
	readonly activations: number
	readonly projected: number
	readonly attended: number
	readonly residual: number
	readonly normed: number
	readonly gated: number
	readonly product: number
	readonly logits: number
	readonly gates: number // after logits; no rows where the family has no query gate
	readonly quantized: number
	readonly weights: number
}

export interface AttentionLayout {
	readonly mixer: 'attention'
	readonly attention: number
	readonly projection: readonly MatrixLayout[]
	readonly query?: number // attn_q_norm gain
	readonly key?: number   // attn_k_norm gain
	readonly output: MatrixLayout
	readonly feedforward: number
	readonly gate: readonly MatrixLayout[]
	readonly down: MatrixLayout
}
export interface DeltaLayout {
	readonly mixer: 'delta'
	readonly delta: number  // attn_norm gain
	readonly projection: readonly MatrixLayout[] // attn_qkv, attn_gate, ssm_beta, ssm_alpha
	readonly taps: number   // ssm_conv1d, F32
	readonly bias: number   // ssm_dt.bias
	readonly decay: number  // ssm_a
	readonly norm: number   // ssm_norm gain
	readonly output: MatrixLayout // ssm_out
	readonly feedforward: number
	readonly gate: readonly MatrixLayout[]
	readonly down: MatrixLayout
}
export type BlockLayout = AttentionLayout | DeltaLayout
```

- **Cache order:** each block's regions sit in layer order, so Llama's offsets stay byte for byte what they are. That is a claim with a test: `computeActivationOffset(smollm, 128)` stays 1,474,560.
- **Row widths:**
  - `projected` rows take the widest fused row: 8,224 elements at 0.8B for a delta block and 5,120 for an attention block.
  - `attended` rows take `queries × head`.
- **A refusal:** `checkContext` refuses a delta shape whose `values × head` passes `width`, so the gate rows always hold the gated norm.
- **Memory at 0.8B, limit 128:**
  - Cache: 23,347,200 bytes, of which 20,201,472 is recurrent.
  - Activations: 13,854,720 bytes.
  - Quantized region: 1,835,008 bytes.
  - Weights: 800,881,920 bytes plus alignment.
  - Total: about 840 MB, under 2³¹, so the address test doesn't gate this chunk.

### 2.4 Kernels and the executor's commands

```ts
export interface ConvolveCommand { readonly layer: number; readonly weight: number; readonly count: number }
export interface RecurCommand { readonly layer: number; readonly count: number }
// ExecutorInterface gains convolve(command) and recur(command); THREAD_OPCODES gains convolve and recur.
```

- **`attend` and `gate` keep their bodies.**
  - The attention mixer moves each head's gate values into the `gates` rows as `sigmoid(gate)` and compacts the queries, so the export reads them where it does today.
  - The delta mixer reuses `gate` for the gated norm: it lays `z` beside the normalized output and runs `silu(z) × output`.
- **`convolve` is worth an export.** It carries 110,592 exponentials a token (6,144 channels × 18 blocks), which would otherwise sit on the calling thread.
- **`recur` is the delta update** (§ 5).
- **Method name:** `recur` was chosen over `delta`, because `names.md` requires verbs and the file calls these layers recurrent. `update` is vague.
- **Order of work:** the unit that writes the forward adds both verbs with TypeScript references only, and `Kernel` falls back to them. The kernel unit then adds the exports and proves them equal to those references.

### 2.5 Weights

Adopt "fuse where the formats agree". It is today's run mechanism (`helpers.ts:8211-8229`) with other name tables per family and mixer. On the `q8_0` file each fused matrix is one run. `computeWeightLayout` refuses a convolution tensor that isn't `F32`.

### 2.6 Tokenizer

Adopt the `qwen35` entry in `TOKENIZER_PATTERNS`, in llama.cpp's expanded-contraction form with the `gu` flags. It lands in the first unit, because the seal's draw needs Qwen's tokenizer.

### 2.7 Chat

Rule the provider option, with one shipped template and no table:

- `LearnProviderOptions.template?: string` holds a source in the admitted subset, rendered in place of the file's.
- One template definition ships in `src/core/templates.ts`: the three fixed lines, with thinking off.
- A table keyed by pre-tokenizer name would choose a thinking default for the consumer, which is policy.
- A refusal until item 7 leaves the item's generation half unproved.

### 2.8 Proofs

Adopt, with three rulings:

- **Tiny fixtures hold `Q8_0` matrices.** The block multiplies are bit-equal to their references and the `F32` multiply is only within 1e-4.
- **Chromium runs the tiny hybrid base.** The real file in a page waits for item 5's harness, as item 3's did.
- **The agreement reading runs on the thread executor in strict mode.** The share-split proofs already show that a split leaves the bits unchanged, and the serial executor won't fit the day.

## 3. The state rule

**The invariant:** a non-empty `#cached` means every block's cache holds exactly those tokens: the attention rows, and each delta block's window and matrix. An empty list claims nothing.

- **`predict` on a hybrid base** continues only from a pure extension: `past = cached.length` when the cached list is a proper prefix of the sequence, and 0 otherwise. A Llama base keeps today's rule unchanged.
- **Before any hybrid forward,** `#cached` becomes empty. It becomes the sequence after `predict`'s last block. An abort, a thread fault, or a timeout therefore leaves the next call cold.
- **A cold forward** calls `clear(layer)` on each block it runs, before running it.
- **`embed`** is always cold and leaves `#cached` empty on a hybrid base.
- **`generate`** needs no rule: each step is a pure extension.
- **Cost accepted:** a `predict` on the cached sequence itself, or on a shorter prefix, reruns cold. A snapshot would avoid that, and is left out.

**The test** runs on the tiny hybrid base, strict, each case bit-equal to a fresh backbone's `predict`:

- An extension after a shorter `predict`.
- A diverging sequence after a longer `predict`, and one that diverges inside the cached sequence while longer than it, so the proper-prefix comparison decides (the falsify round's F3).
- A `predict` after an `embed` that shares its opening tokens.
- A `predict` after an abort that landed between blocks.
- The same sequence twice.

Three mutation probes close it: on the line that empties the list, on the extension condition, and on the `clear` call.

## 4. Numerics

- **In `f64`, stored as `f32`, summed in index order:**
  - Every calling-thread step: the RMS and L2 norms, the rotary, the sigmoid, the softplus, and the decay's exponential.
  - `attend` and `gate`, unchanged.
  - `convolve`: taps oldest first, then SiLU through `exponentiate` in strict mode.
- **In `f32`: `recur` alone.**
  - Each product and sum is rounded once, with no fused multiply-add.
  - The TypeScript reference rounds with `Math.fround` after each operation, which equals a WebAssembly `f32` operation exactly.
  - Dot products sum in four lanes by `k mod 4`, ascending, reduced as `computeLaneSum` does.
- **Strict on threads:** each value head runs whole on one thread, tokens in order, so a share split can't change bits.
- **One form for both modes:** `recur` is emitted without relaxed instructions for strict and fast alike, as the block multiplies are. A relaxed variant waits for item 5's speed bar.
- **Softplus** uses the host's `Math.log1p`, under the same precedent as the rotary table's `Math.cos` and `Math.sin`. Node 22.23.5 and Playwright Chromium return doubles one unit apart on a share of inputs (the falsify round's F1, 2026-11-26), while every committed digest and the hybrid memory digest read equal on both. Arithmetic `log1p`, `cos`, and `sin` come in when a committed digest or the memory digest reads different across hosts, when a host whose engine is not V8 is admitted, or with item 5's unit that moves work between a page and the server.

## 5. The delta kernel

- **Sharing:** the unit is one value head, since each owns its matrix and only reads a key head. At 0.8B there are 16 heads on 15 workers, so one worker holds two.
- **Per token or per block:** the kernel loops every token of the forward inside one dispatch per layer. No 64-token chunking.
- **Two passes per matrix row, not four:**
  - The first pass decays the row and takes the key dot.
  - The second pass adds the correction and takes the query dot.
  - Each element sees the same operations in the same order.
- **Arguments, 9 of 12 slots:**
  - Three addresses: the projected rows, the layer's matrix, and the output rows.
  - Six values: `count`, `keys`, `values`, `head`, the row stride, and the output stride.
  - The calling thread writes each head's beta and decay over the `b` and `a` slots of the projected row first.
- **`convolve` takes 6 slots,** shares by channel, and runs in place, channel by channel, carrying three values, so it needs no scratch region.
- **Dispatches per token at 0.8B `q8_0`:** 8 per delta block and 6 per attention block, plus the logits: 181, the same number SmolLM2-135M issues today.

## 6. Chat and generation

Generation through `createAgent` is in this chunk, as a proof that it runs, with no quality claim:

- **On the tiny hybrid chat base:** `createAgent(createLearnProvider(backbone, { template }))` with default options, in Node and Chromium.
- **On the real file:** one live reading in Node.

The provider still refuses `think: true`. The claim covers system and user turns only. Ollama's rendering of an earlier assistant turn was not read.

## 7. Train works on the hybrid base

The consultation's decision read over existing rows is out (§ 10). What stays is the proof that `@orkestrel/train` trains, calibrates, saves, loads, and judges on this base, with rows no hosted model wrote or labelled:

- **On the tiny hybrid base, in Node and Chromium:** features at two depths, one ending on an attention block and one on a delta block; `Trainer.execute` with its folds and calibration; the head file written, read back, and bound; and `createLearnJudge` answering from it. The existing train proofs run the same on the Llama base, unchanged.
- **On the real 0.8B file, once:** rows `reason` labels over generated subjects in its own definitions, worded by interpret's lexicon and glossaries, sealed by digest before any feature exists, with one whole domain held out of every fit. The head must beat its shuffled-label control on that domain. It claims that training works, and no quality against any other model.
- **The reading of `tev1`, `A1`, and SmolLM2's heads** waits for clean rows (§ 10). The latency reading runs over this head.

## 8. Claims, bar, stops, and units

### Claims

1. A hybrid base's `predict` equals a cold `predict`, bit for bit, in the five cases of § 3.
2. `recur` and `convolve` equal their references bit for bit, serially and across share splits, and a planted fault in each disagrees.
3. The tiny hybrid base's strict digest is equal in Node and Chromium.
4. No sealed SmolLM2 digest moved, and Llama's memory offsets are unchanged.
5. Learn agrees with Ollama at 99.5% or more of decisive positions in each stratum that reaches 384, on a set sealed first, and the planted bit flip is caught.
6. Learn's token count equals Ollama's `prompt_eval_count` on every sealed prompt.
7. The provider answers one user turn through `createAgent` on both hosts.
8. Train's every gate is green at its re-pin, a head trains, saves, loads, and judges on the hybrid base on both hosts, and on the real file it beats its shuffled control on a held-out domain; the latency reading is recorded with its run.

**Release bar:** every claim confirmed by a lane that wrote none of it, the tree-wide gates green, and nothing published.

### Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Llama's arithmetic | A moved sealed digest stops the unit | None; the change is wrong |
| Forward | One repair round against the oracle's forward, then a design question | A decisive disagreement on the real file |
| Kernels | Two failed attempts at bit-equality ship the reference path and report its cost | Item 5's speed bar |
| Tokenizer | More than 1% of sealed prompts refused on count opens a design question | Any refused prompt is reported |
| Agreement window | Priced past 90 minutes, the `long` stratum reads unread | A defect only long prompts show |
| Train | Features priced past 45 minutes drop to the cheaper depth | The head does not beat its shuffled control |
| Latency | A reading only; no tuning | The user's ruling (§ 10) |

### Units

All hours are estimates. Item 3's briefs summed to 1,582 minutes against 951 observed, a ratio of 0.60, and its kernel unit took 154 minutes (`debrief.md:228`).

| Unit | Role | Owns | Hours | Runs beside |
| --- | --- | --- | --- | --- |
| `qwn-types`: the types, the family tables, the reader, both layouts, the tokenizer entry | `opus` | `types.ts`, `constants.ts`, `helpers.ts`, `factories.ts`, `tests/setup.ts` | 3.5 | none |
| `qwn-forward`: the mixers, the state rule, the two references, the tiny fixtures, the promoted oracle | `opus` | `src/core/mixers/`, `Backbone.ts`, `Kernel.ts`, both executors | 4 | `qwn-seal` |
| `qwn-kernels`: the two exports, their dispatch, the proofs on both hosts | `opus` | the kernel regions of `helpers.ts` and `constants.ts`, `ThreadExecutor.ts`, `compilers.test.ts` | 3.5 | `qwn-chat`, with named declarations |
| `qwn-chat`: the option, the template, the `createAgent` proofs | `builder` | `LearnProvider.ts`, `templates.ts`, `LearnProviderOptions` | 1.25 | `qwn-kernels` |
| `qwn-seal`: the profile, the draw, the seal, Ollama's recordings | `builder`, then `verifier` | `studies/generation/` | 2 | `qwn-forward` |
| `qwn-agree`: learn's forced reads, the score, the control | `verifier`, `checker` | results under `tmp/studies/` | 1.5 | the guide |
| `qwn-train`: train's re-pin, the tiny hybrid proofs on both hosts, the generated rows, the real reading | `opus` for the proofs, `verifier` for the reading | train's `src/` call sites, tests, and `tmp/probes/` | 2.5 | its writing beside `qwn-kernels` |
| `qwn-latency`: 101 judge calls at 128 tokens, and the live generation | `verifier` | `tests/service/` | 0.75 | none (a timing solo) |
| `qwn-guide`: the guide's narrative, `ROADMAP.md`, the plan | `opus` | `guides/learn.md` | 1 | the readings |
| `qwn-audit`: one falsify round, the tree-wide gates, one fix allowance | reviewers on an engine that wrote none of it, `verifier` | none | 2.5 | none |

That is 22 lane hours estimated, about 13 at item 3's ratio. The critical path is about 11 hours observed, so the chunk is a day or a little over.

## 9. What the probe read, and what it could have overturned

The probe agreed (`research/qwen.md` § 12): no type, operation, or state changes, the tiny files load, the runner is llama.cpp's graph, the pattern agrees with the runner's ids, and the whole run equals the token-by-token run. Two things it adds: the runner's cache is half precision for keys and values, which learn doesn't match, as it doesn't match its activations; and the delta kernel's shape has a measured start. What each disagreement would have changed:

- **Tiny files don't load in Ollama:** the tiny fixtures stand on the oracle's forward alone. No type changes.
- **Ollama runs its own runner, not llama.cpp's graph:** the tokenizer's reference becomes Ollama's splitter. Claim 6 already reads it. The Numerics stop may fire.
- **An operation in the absorb report is wrong:** `DeltaMixer` or `AttentionMixer` internals change. A type changes only if a block needs state beyond a window and a matrix.
- **A decisive disagreement on the real file:** `qwn-forward`'s real-file acceptance waits on a design question, named by the first diverging layer.
- **Whole-run and token-by-token logits differ:** claim 1 can't be bit-equal, and the state rule needs a new test.
- **The pattern disagrees with Ollama's ids:** the tokenizer entry becomes a design question before the seal.
- **The costs:** a single-thread WebAssembly delta update fast enough for one token would argue for dispatching `recur` only above a token count. Hold that until the latency reading shows it.

**Checks before a writer builds on this**, each on both arms:

- The compaction feeding the unchanged `attend` export.
- The in-place convolution against the column form.
- The two-pass update against the four-pass form, by bits.
- Llama's offsets before and after the layout change.

## What to leave out, each with its trigger

- Prefix snapshots: a consumer that replays a shorter prefix.
- The fast-mode relaxed `recur`: item 5's speed bar.
- Arithmetic `log1p`, `cos`, and `sin`: a committed or memory digest that differs across hosts, a host whose engine is not V8, or item 5's page-and-server unit (F1).
- Go's trim in `QWEN35_CHAT_TEMPLATE` (contents edged with U+001C to U+001F, which Jinja's `trim` strips and Ollama's `strings.TrimSpace` keeps): item 7's multi-turn template claim, which records Ollama's renders, or a recorded prompt mismatch traced to such a content.
- Depth 24: the head stop above.
- A multi-turn template claim: item 7.
- The Jinja subset for Qwen's own template: `ROADMAP.md` item 16.
- A presence penalty: item 7's sampled readings.
- The real file in Chromium: item 5's page harness.

## 10. The user's decisions

0. **The head reading:** skipped in this item (ruled 2026-11-25), because the provenance ruling covers the labels of every existing row. Train's own proof on the hybrid base stays, over rows `reason` labels (the user, the same day: "remember we still need to make sure train works as well, I hope you didn't confuse the request to get rid of anything important for building the train package").

1. **The importer:** ruled 2026-11-25, "I think we are good with Ollama for now, but in the future we should look at supporting huggingface". Item 4 reads Ollama's files alone.
2. **The latency bar:** due only if the reading misses 450 ms at 128 tokens: admit a smaller limit for this model, or carry the bar to item 5. The reading missed it (p50 605.6 ms at depth 12), and the user ruled on 2026-11-26 to carry the bar to item 5 and keep the 128-token limit: "Proceed as recommended so we can finish item 4 and then we stop there for now." The service gates report both depths with no bar.
