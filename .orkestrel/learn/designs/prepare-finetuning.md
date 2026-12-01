# Step 3 Reconciled Design: Prepare Fine-Tuning (`@orkestrel/template`, `@orkestrel/learn`, `@orkestrel/train`)

- **Scope:** Step 3 of `.orkestrel/learn/plan.md` § Sequence across `@orkestrel/template` (`../template`), `@orkestrel/learn` (`learn`), and `@orkestrel/train` (`../train`), reconciling the subjective and objective blind designs under `.orkestrel/learn/tenets.md`, `../scaffold/AGENTS.md`, and `../scaffold/.claude/rules/`.
- **Governing posture:** Single-mechanism host-independent `src/core` (`../scaffold/AGENTS.md:25`, `.orkestrel/learn/tenets.md:5-8`), TypeScript end to end without Python (`.orkestrel/learn/tenets.md:9-10`), strict provenance (`.orkestrel/learn/tenets.md:35`), side-package runtime isolation (`.orkestrel/learn/tenets.md:27`), immutable quantized base weights, and streaming merged-weight I/O bounded well under the 4 GiB memory ceiling.

---

## 1. Locked User Rulings (2026-11-30)

1. **`@orkestrel/template` Option A Dependency Boundary:**
   - `@orkestrel/template` (`../template/package.json`) declares direct runtime `dependencies` on `@orkestrel/html` (`^0.0.19`) and `@orkestrel/markdown` (`^0.0.24`) alongside `@orkestrel/contract` (`^0.0.27`) and `@orkestrel/emitter` (`^0.0.19`).
   - Import `MAX_DEPTH` (`64`) directly from `@orkestrel/html` and never redeclare or re-export it (`../scaffold/.claude/rules/architecture.md:280`).
   - Keep `../template` commits local on `main` (consumed by `learn` and `../train` through `swap.ts` tarballs); hold the four-package republish wave (`template`, `interpret`, `scaffold`, `brief`) until Step 5 (`../scaffold/.agents/skills/orkestrel-publish/references/release.md:11-26`).
2. **All 10 Qwen3.5 Jinja Features Implemented in `@orkestrel/template`:**
   - Implement the complete 10-feature delta required by Qwen3.5's embedded `tokenizer.chat_template` directly in `@orkestrel/template` (`namespace` with keyword arguments and attribute `set`, `macro`/`endmacro` with default arguments, 5 `is`/`is not` tests plus `false`, 4 filters `tojson`/`items`/`safe`/`string`, unary/binary `-` and negative indexing, `[start:stop:step]` slicing including `[::-1]`, 5 Python string methods, tuple unpacking in `for`, `loop.previtem`/`nextitem`, and rich chat context fields), proved differentially against bundled `llama-server.exe /apply-template` (C++ `minja`, zero Python).
   - Keep `Qwen35Format` and `Qwen35Parser` in `@orkestrel/learn` intact for Ollama Go-renderer parity.
3. **Ollama `0.40.19` LoRA Removal (`v0.34.1` PR `#14969`) & Streaming `mergeGGUF`:**
   - Measured probes confirmed `ollama.exe` `0.40.19` removed all runtime LoRA `ADAPTER` support (`400 {"error":"LoRA adapters are no longer supported"}` and exit `1` on `Modelfile ADAPTER`, while silently ignoring adapter files under `/api/create` `{ files }`), whereas bundled `llama-server.exe --lora` + `POST /lora-adapters` loads rank-4 `F32` GGUF LoRAs on both `llama` and `qwen35` (including DeltaNet `attn_qkv` and `ssm_out`) and `ollama.exe` `0.40.19` loads complete merged GGUF blobs cleanly on both families.
   - Step 3 therefore proves BOTH: (a) unmerged GGUF LoRA runtime interop against bundled `llama-server.exe --lora` + `POST /lora-adapters` on `llama` and `qwen35`, AND (b) streaming `mergeGGUF` (`< 150 MiB` RAM) shipped in `@orkestrel/train` so `ollama.exe` `0.40.19` loads and serves merged GGUF weights through `POST /api/create` `{ files }` on both families matching `learn`'s adapted logits.
4. **`@orkestrel/indexeddb` Checkpoint Persistence:**
   - Add `@orkestrel/indexeddb` (`^0.0.21`) to `../train/package.json` `dependencies` for `IndexedDBCheckpointStore` alongside `FileCheckpointStore` and browser `Blob`/`File` helpers (`.orkestrel/learn/tenets.md:26`).

---

## 2. `@orkestrel/template` Enrichment (`../template`)

### 2.1 Scaffold Baseline & Manifest (`../template/package.json`)

- Adopt `@orkestrel/scaffold` `^0.0.148` across `../template`, close all drifted scaffold paths with `scaffold repair --groups configs,tests,docs,orchestration`, and keep exports host-independent on `.` (`../template/src/core/` only; zero `node:*`, DOM, or WebGPU imports).
- Preserve 100% `0.0.17` backward compatibility on `Template`, `TemplateManager`, `createTemplate`, `createTemplateManager`, `fillTemplate`, `formatValue`, `resolveSafeField`, `UNSAFE_FIELD_SEGMENTS`, `FILL_PATTERN`, and `\{{` escapes, proved by a `git archive` `0.0.17` differential test over `@orkestrel/scaffold` and `@orkestrel/interpret` real templates (`0` differences).

### 2.2 AST Discriminants, Error Codes & Spans (`../template/src/core/types.ts`)

- **Discriminant axes (`../scaffold/AGENTS.md:62`):**
  - `syntax` on `TemplateNode` (distinct from `@orkestrel/html`'s `category` and `@orkestrel/markdown`'s `element`).
  - `term` on `TemplateExpression` (distinct from `@orkestrel/reason`'s `operator` and `@orkestrel/agent`'s `form`).
  - `scope` (`'local' | 'attribute'`) on `TemplateTarget`.
  - Prefix every exported AST/walker/compiler/renderer symbol with `Template*` so `scaffold surface` reports `0` collisions across the fleet.
- **`TemplateNode` union (`syntax` discriminant, all `readonly`):**
  - `TemplateDocument`: `{ readonly syntax: 'document'; readonly children: readonly TemplateNode[] }`
  - `TemplateTextNode`: `{ readonly syntax: 'text'; readonly value: string }`
  - `TemplatePlaceholderNode`: `{ readonly syntax: 'placeholder'; readonly name: string; readonly raw: string }` (models plain `{{name}}` placeholders so `Template#tree()` shares one AST and canonical round-trip)
  - `TemplateOutputNode`: `{ readonly syntax: 'output'; readonly value: TemplateExpression }`
  - `TemplateIfNode`: `{ readonly syntax: 'if'; readonly condition: TemplateExpression; readonly body: readonly TemplateNode[]; readonly alternate?: readonly TemplateNode[] }`
  - `TemplateForNode`: `{ readonly syntax: 'for'; readonly targets: readonly string[]; readonly sequence: TemplateExpression; readonly body: readonly TemplateNode[] }`
  - `TemplateSetNode`: `{ readonly syntax: 'set'; readonly target: TemplateTarget; readonly value: TemplateExpression }`
  - `TemplateMacroNode`: `{ readonly syntax: 'macro'; readonly name: string; readonly parameters: readonly TemplateParameter[]; readonly body: readonly TemplateNode[] }` where `TemplateParameter = { readonly name: string; readonly fallback?: TemplateExpression }`
  - `TemplateControlNode`: `{ readonly syntax: 'control'; readonly action: 'break' | 'continue' }`
  - `TemplateCommentNode`: `{ readonly syntax: 'comment'; readonly value: string }`
  - `TemplateHTMLNode`: `{ readonly syntax: 'html'; readonly document: HTMLDocument }`
  - `TemplateMarkdownNode`: `{ readonly syntax: 'markdown'; readonly document: MarkdownDocument }`
- **`TemplateExpression` union (`term` discriminant):**
  - `literal` (`string | number | boolean | null`), `name`, `member`, `slice` (`object`, `start?`, `stop?`, `step?`), `call` (`callee`, `values: readonly TemplateExpression[]`, `keywords: readonly TemplateKeyword[]`), `filter`, `test` (`name`, `value`, `negated`), `unary` (`operator: 'not' | '-' | '+'`, `value`), `binary` (`operator: TemplateOperator`, `left`, `right`), and `conditional`.
- **Spans & derivations beside the tree:**
  - `TemplateSpan`: `{ readonly start: number; readonly end: number }` (half-open UTF-16 offsets).
  - `TemplateParseResult`: `readonly [document: TemplateDocument, spans: ReadonlyMap<TemplateNode, TemplateSpan>]`.
  - `TemplateDerivation<T>`: `readonly [value: T, derivations: ReadonlyMap<TemplateNode, TemplateNode | undefined>]`.
- **Error codes (`TEMPLATE_ERROR_CODES` / `TemplateErrorCode`, `../template/src/core/errors.ts`):**
  - `'MISSING' | 'NOTFOUND' | 'INVALID' | 'CONFLICT' | 'FORMAT' | 'EVALUATION' | 'RAISE'`.
  - `'FORMAT'` reports malformed syntax, unadmitted constructs (`{ feature, line, column }`), or depth exceeding `MAX_DEPTH` (`64`).
  - `'EVALUATION'` reports runtime operation errors (type mismatch, undefined member access, private `__*` access, dot-set on non-`TemplateNamespace`, division/zero slice step, call recursion exceeding `MAX_DEPTH`).
  - `'RAISE'` reports template `raise_exception(message)` (`{ message }`).
  - Update `isTemplateError` to validate against frozen `TEMPLATE_ERROR_CODES`.

### 2.3 Handle, Compilers, Guards, Projections & 10-Feature Jinja Semantics

- **Kind-file placement (`../scaffold/.claude/rules/architecture.md:14-90`):**
  - `compilers.ts`: `compileTemplate(source)`, `compileTemplateProvenance(source): TemplateParseResult`, `compilePlainTemplate(source): TemplateParseResult` (no magic mode switch on `Template` or `fillTemplate`).
  - `parsers.ts`: total non-throwing `parseTemplate(source: unknown): TemplateDocument | undefined` using `@orkestrel/contract`'s `attempt`.
  - `validators.ts` (class-free, `Set`/`WeakSet` cycle-safe, `MAX_DEPTH`-capped): `isTemplateDocument`, `isTemplateNode`, `isTemplateExpression`, `isTemplateSpan`, `isTemplateNamespace`, `isTemplateErrorCode`.
  - `helpers.ts` (class-free, zero imports of `Template` or `TemplateTree`): preserves `0.0.17` helpers (`formatValue`, `resolveSafeField`, `resolveToken`, `fillTemplate`), adds tree ops (`walkTemplateNodes`, `findTemplateNode`, `filterTemplateNodes`, `mapTemplateDocument`, `reduceTemplateDocument`, `foldTemplateDocument`, `streamTemplateNodes`), canonical source renderer `renderTemplate`, `evaluateTemplate`, `evaluateTemplateParts`, `templateToMarkdown`, and `templateToHTML`. Inspect `../html/src/core/index.ts:1-8` first so HTML sanitization calls `@orkestrel/html`'s standalone sanitize helper (or sits in `shapers.ts` if sanitization constructs `HTML`).
  - `templates/TemplateTree.ts` + `createTemplateTree` in `factories.ts`: options-object constructor `new TemplateTree(options: TemplateTreeOptions)` (`{ readonly source: string } | { readonly document: TemplateDocument; readonly spans?: ReadonlyMap<TemplateNode, TemplateSpan> }`, obeying `../scaffold/.claude/rules/patterns.md:30`), implementing `TemplateTreeInterface` (`document`, `span`, `walk`, `find`, `filter`, `map`, `reduce`, `fold`, `stream`, `evaluate`, `render`). `Template` adds `tree(): TemplateTreeInterface` backed by `compilePlainTemplate(this.content)`.
- **Safe projections & tree-valued fill:**
  - `evaluateTemplateParts` normalizes `HTMLNode` leaves/values through `@orkestrel/html`'s sanitize floor and passes `MarkdownNode` leaves/values verbatim.
  - String evaluation renders embedded `HTMLNode` / `MarkdownNode` parts through `renderHTML` / `renderMarkdown` (never `'[object Object]'`).
  - `templateToHTML` converts plain string template text and interpolated scalar values into safe `TextNode`s (`{ category: 'text', value }` — never raw HTML markup, blocking XSS from fill strings), projects embedded `MarkdownNode`s through `markdownToHTML`, and passes embedded `HTMLNode`s through `@orkestrel/html`'s sanitize floor.
  - `templateToMarkdown` parses string parts through `parseMarkdown`, splices `MarkdownNode`s cleanly, and sanitizes `HTMLNode`s before converting through `htmlToMarkdown`.
  - `renderTemplate(doc)` preserves canonical Jinja syntax so `compileTemplate(renderTemplate(doc))` deeply equals `doc` on pure Jinja documents.
- **10 Qwen3.5 Jinja features (checked against C++ `minja`):**
  1. `namespace(**kwargs)` (`TemplateNamespace`) + attribute `{% set ns.prop = expr %}` surviving `for` and `macro` frames (dot-setting plain maps throws `EVALUATION`).
  2. `macro name(a, b=default)` / `endmacro` + lexical closure over globals and mutable namespaces + default argument evaluation + `MAX_DEPTH` cap.
  3. `is` / `is not` tests: `mapping`, `iterable`, `sequence`, `undefined`, `true` (strict boolean), and `false`.
  4. Filters: `tojson` (probe bundled `llama-server.exe /apply-template` on Qwen3.5 tool schemas first to confirm exact separator/key formatting before freezing), `items`, `safe`, and `string`.
  5. Binary `-`, unary `-`/`+`, and Python negative indexing `seq[-k]`.
  6. Sequence slicing `seq[start:stop:step]` (including `[::-1]`; step `0` throws `EVALUATION`).
  7. Python string methods `startswith`, `endswith`, `split`, `rstrip(chars?)`, and `lstrip(chars?)` (character-set stripping, composable with chaining and negative indices).
  8. Multi-target tuple unpacking `{% for k, v in expr %}` (`targets: readonly string[]`).
  9. `loop.previtem` and `loop.nextitem` (`undefined` at boundaries).
  10. Rich chat context variables (`tools`, `add_vision_id`, `enable_thinking`, multimodal `content`, `reasoning_content`, `tool_calls`, `role === 'tool'`).

---

## 3. `@orkestrel/learn` GGUF LoRA Runtime, Dynamic Forwards & Template Rewire

### 3.1 `Adapter` Contract, GGUF Format & Binding (`src/core`)

- **Public types (`src/core/types.ts`):**
  - `AdapterGroup = 'attention' | 'delta' | 'feedforward'`
  - `AdapterSlot = 'query' | 'key' | 'value' | 'output' | 'qkv' | 'gate' | 'beta' | 'alpha' | 'up' | 'down'`
  - `AdapterTarget = 'attn_q' | 'attn_k' | 'attn_v' | 'attn_output' | 'attn_qkv' | 'attn_gate' | 'ssm_beta' | 'ssm_alpha' | 'ssm_out' | 'ffn_gate' | 'ffn_up' | 'ffn_down'`
  - `AdapterPair`: `{ readonly name: string; readonly layer: number; readonly group: AdapterGroup; readonly slot: AdapterSlot; readonly target: AdapterTarget; readonly columns: number; readonly rows: number; readonly rank: number; readonly alpha: number; readonly down: Float32Array; readonly up: Float32Array }` (`down` stores `[rank, columns]` row-major; `up` stores `[rows, rank]` row-major).
  - `AdapterOptions`: `{ readonly digest: Digest; readonly family: ArchitectureFamily; readonly alpha: number; readonly pairs: readonly AdapterPair[]; readonly base?: Digest; readonly scale?: number }` (`scale` defaults to `1`; `0` disables application without removing binding checks).
  - `AdapterInterface`: `{ readonly digest: Digest; readonly family: ArchitectureFamily; readonly alpha: number; readonly base?: Digest; readonly scale: number; readonly pairs: readonly AdapterPair[]; scaled(scale: number): AdapterInterface }`.
  - `AdapterInput`: `{ readonly backbone?: BackboneInterface; readonly scale?: number; readonly signal?: AbortSignal }`.
  - `AdaptCommand`: `{ readonly adapter?: AdapterInterface; readonly scale?: number }`.
- **Implementation & pure leaves (`src/core/adapters/Adapter.ts`, `src/core/factories.ts`, `src/core/helpers.ts`, `src/core/validators.ts`, `src/core/index.ts`):**
  - `Adapter` class takes `new Adapter(options: AdapterOptions)` (`../scaffold/.claude/rules/patterns.md:30`), is exported from `src/core/index.ts`, validates `digest`, `family`, `alpha`, `scale`, and `pairs`, and implements `scaled(scale)` returning an immutable view sharing `down`/`up` typed arrays for zero-copy held-fold sweeps in Step 4.
  - `readAdapter(source, signal?)` and `createAdapter(source, input?)` read and SHA-256 digest GGUF v3 adapter files through `readGGUFFile`, refusing missing/invalid `general.type === 'adapter'`, `adapter.type === 'lora'`, unknown `general.architecture`, non-positive/non-finite `adapter.lora.alpha`, empty pair sets, unpaired `.lora_a`/`.lora_b`, non-2D tensors, rank mismatches, non-finite values, or unsupported tensor dtypes (admitting `'F32' | 'F16' | 'BF16'`, widened to `F32` on load) with `LearnError` `'FORMAT'`.
  - `checkAdapterBinding(adapter, architecture, digest)` refuses `adapter.family !== architecture.family`, defined `adapter.base !== digest`, out-of-range `layer`, mixer-group mismatch (`attention` vs `delta`), or exact `[columns, rows]` mismatch against base matrix dimensions with `LearnError` `'BINDING'`.

### 3.2 Immutable Base Weights, Fused-Projection Slice Map & All Three Forwards

- **Core invariant:** Quantized base weights (`Q8_0`, `Q4_K_M`, `Q6_K`, `Q5_0`, `BF16`, `F32`) in `context.memory` and GPU buffers never mutate. For every targeted linear projection with `factor = effectiveScale * (pair.alpha / pair.rank) !== 0`:

  $$h_{t,k} = \sum_{c=0}^{\text{columns}-1} \text{down}[k \cdot \text{columns} + c] \cdot x_{t,c}, \qquad y[t, \text{rowOffset} + o] \mathrel{+}= \text{factor} \sum_{k=0}^{r-1} \text{up}[o \cdot r + k] \cdot h_{t,k}$$

- When `adapter === undefined` or `factor === 0`, skip all LoRA computation so outputs are bit-for-bit identical to the unadapted base.
- **Exact Fused-Projection Slice Map (`src/core/mixers/AttentionMixer.ts`, `src/core/mixers/DeltaMixer.ts`, `src/core/forwards/KernelForward.ts`):**
  - `AttentionMixer.mix`: after base `block.projection` (`normed -> projected`), apply `attn_q` at `rowOffset = 0`, `attn_k` at `(gated ? 2 : 1) * Hq * dh`, `attn_v` at `(gated ? 2 : 1) * Hq * dh + Hkv * dh`; after `block.output` (`attended -> normed`), apply `attn_output` at `rowOffset = 0`.
  - `DeltaMixer.mix`: after base `block.projection` (`normed -> projected`), apply `attn_qkv` at `0`, `attn_gate` at `C = 2 * Gk * S + I`, `ssm_beta` at `C + I`, `ssm_alpha` at `C + I + Gv` — strictly **before** `if (keep) view.copyWithin(...)` so `verify`, `restore`, and `replay` retain adapted delta projections; after `block.output` (`product -> normed`), apply `ssm_out` at `0`.
  - `KernelForward.#feed`: after base `block.gate` (`normed -> gated`), apply `ffn_gate` at `0` and `ffn_up` at `width`; after `block.down` (`product -> normed`), apply `ffn_down` at `0`.
- **Host execution paths:**
  1. **`KernelForward` (`src/core`):** Pure leaf `applyAdapterPair(...)` in `src/core/helpers.ts` runs F64-accumulated `Math.fround` stores under `strict` mode (matching Node and Chromium bits) and F32 under `fast` mode.
  2. **`ThreadForward` & `ForwardWorker` (`src/server`):** Extend `ForwardSetup` and add `'adapt'` to `ForwardCommand` / `ForwardInputMap` (`src/server/forwards/ThreadForward.ts`, `src/server/forwards/ForwardWorker.ts`). When `adapter.digest` matches the active worker adapter and only `scale` changes, send lightweight `{ digest, scale }` with zero weight bytes transferred.
  3. **`GraphicsForward` & `planPasses` (`src/core` + `src/browser`):** Keep GPU buffer `0` (`state`) and buffer `1` (`weights`) unchanged; add optional GPU buffer `2` (`adapter` weights + small `h` scratch), add `'lora'` (`loraProject` and `loraAccumulate`) to `PASS_PROGRAMS` (`src/core/constants.ts`), and emit LoRA passes inside existing block spans in `planPasses` so `computePassSubmissions` keeps every Windows WebGPU submission under the 2 s limit. Note (Option A resolution): `GraphicsForwardOptions` renames its pre-existing `adapter?: GPURequestAdapterOptions` member to `request?: GPURequestAdapterOptions` so `adapter?: AdapterInterface` stays uniform across `BackboneOptions`, `BackboneInput`, `ForwardOptions`, `AdaptCommand`, and `GraphicsForwardOptions`.
- **`Backbone` & `BackbonePool` cache coherence (`src/core/backbones/Backbone.ts`, `src/core/pools/BackbonePool.ts`):**
  - `BackboneOptions`, `BackboneInput`, `ForwardOptions`, and `GraphicsForwardOptions` accept optional `adapter?: AdapterInterface` (while `GraphicsForwardOptions.request` carries `GPURequestAdapterOptions`).
  - `Backbone.adapt(adapter?, options?)` serializes behind `#forwards`, checks binding and finite `scale`, sends `adapt`, and clears `#cached`, `#state`, and `#parked` whenever `(adapter?.digest, scale)` changes so prior KV or DeltaNet states never mix across adapter weights or scales.
  - `BackbonePool.#make()` verifies matching `(adapter?.digest, adapter?.scale)` across pooled members, refusing mismatch with `'BINDING'`.

### 3.3 `ChatTemplate` Rewire & Duplication Removal

- Pin `@orkestrel/template` tarball (`swap.ts`) in `package.json`.
- Reimplement `ChatTemplate` (`src/core/chats/ChatTemplate.ts`) over `TemplateTree` from `@orkestrel/template`, translating `TemplateError` `'FORMAT'` -> `LearnError` `'FORMAT'` and `'EVALUATION' | 'RAISE'` -> `LearnError` `'ARGUMENT'` while passing `tools`, `enable_thinking`, `add_vision_id`, multimodal `content`, `reasoning_content`, and `tool_calls`.
- Delete all duplicated Jinja code from `learn` in the same unit (`../scaffold/AGENTS.md:69`): all `JINJA_*` constants (`src/core/constants.ts`), all `compileJinja*` functions (`src/core/compilers.ts`), all `*Jinja*` helpers (`src/core/helpers.ts`), `isJinjaComparison` (`src/core/validators.ts`), and internal `ChatTemplate*` AST/evaluator types (`src/core/types.ts`). Keep `Qwen35Format` and `Qwen35Parser` for Ollama Go parity.

---

## 4. `@orkestrel/train` Formats, Merged Serving, Checkpoints, Attribution & Sealed Baseline

### 4.1 Bidirectional PEFT Safetensors <-> GGUF LoRA Bijection (`../train/src/core`)

- Import `AdapterOptions`, `AdapterPair`, `AdapterTarget`, `Architecture`, `ArchitectureFamily`, `readAdapter`, `readSafetensors`, `buildGGUF`, `alignOffset`, `GGUF_ALIGNMENT`, and `joinBytes` from `@orkestrel/learn`.
- **Canonical module bijection:**
  - **`llama` (`base_model.model.model.layers.<N>.`):** `self_attn.{q_proj, k_proj, v_proj, o_proj}` <-> `blk.<N>.{attn_q, attn_k, attn_v, attn_output}.weight`; `mlp.{gate_proj, up_proj, down_proj}` <-> `blk.<N>.{ffn_gate, ffn_up, ffn_down}.weight` (7 targets).
  - **`qwen35` (canonical `base_model.model.model.language_model.layers.<N>.`; also admit `base_model.model.model.layers.<N>.` on import):** full-attention blocks reuse the 7 attention + MLP targets; Gated DeltaNet blocks map `linear_attn.{in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj}` <-> `blk.<N>.{attn_qkv, attn_gate, ssm_alpha, ssm_beta, ssm_out}.weight` plus the 3 MLP targets (12 distinct target types total; verified at `.orkestrel/learn/research/qwen.md:168-186`).
  - **Invertible 4B value-head permutation (`Gk = 16, Gv = 32`):** when `architecture.delta.values !== architecture.delta.keys`, permute `lora_b` output rows on the `attn_qkv` value slice, `attn_gate`, `ssm_alpha`, `ssm_beta`, and `lora_a` input columns on `ssm_out` between HF grouped order and GGUF tiled order (`0.8B` / `2B` are identity).
- **Axis & scaling invariants:**
  - Flat row-major `F32` storage is identical across GGUF `[columns, rank]` / `[rank, rows]` and PEFT `[rank, columns]` / `[rows, rank]`; only the 2-element shape tuple reverses.
  - Refuse `use_rslora: true`, `use_dora: true`, `bias !== 'none'`, or `peft_type !== 'LORA'` loudly with `LearnError` `'UNSUPPORTED'` / `'FORMAT'` (`../scaffold/.claude/rules/patterns.md:142`).
  - Exports: `PEFTConfig`, `AdapterPEFT` / `PEFTBundle`, `buildSafetensors`, `buildAdapterGGUF`, `buildAdapterPEFT`, `readAdapterPEFT`, `ggufToPEFT`, and `peftToGGUF`.

### 4.2 Streaming `mergeSafetensors` & `mergeGGUF` (`< 4 GiB` Ceiling)

- Define host-free `ByteSinkInterface` (`write(chunk)`, `close()`, `abort?(reason)`) alongside streaming async generators in `../train/src/core/helpers.ts`:
  - **`mergeSafetensors` (`< 250 MiB` peak RSS on 0.8B):** reads only base header, computes output JSON header upfront, copies untargeted matching-dtype tensors in fixed slices, widens + merges targeted tensors one tensor or row strip at a time (`BF16` / `F32` / `F16`), checks `AbortSignal` between slices, and yields chunks.
  - **`mergeGGUF` (`< 150 MiB` peak RSS on 0.8B):** copies base GGUF metadata verbatim, streams untargeted quantized tensors (`Q8_0`, `Q4_K`, `Q6_K`, etc.) byte-for-byte unchanged, widens and merges targeted tensors into `BF16` or `F32` aligned to `GGUF_ALIGNMENT`, and writes valid GGUF v3 headers.
- Host adapters: `../train/src/server` (`writeMergedSafetensorsFile`, `writeMergedGGUFFile` writing `<path>.<uuid>.part` with `flag: 'wx'` and atomic `rename`, unlinking `.part` on error) and `../train/src/browser` (`streamMergedSafetensors`, `streamMergedGGUF`, `buildMergedSafetensorsFile`).
- **Dual runtime verification:**
  1. Unmerged rank-4 GGUF LoRAs match `learn`'s dynamic forward and bundled `llama-server.exe --lora` + `POST /lora-adapters` across `smollm2:135m-instruct-q8_0` and `qwen3.5:0.8b` (`q8_0`).
  2. `ollama.exe` `0.40.19` loads and serves `mergeGGUF` output through `POST /api/create` `{ files: { 'model.gguf': sha256 } }` on both `llama` and `qwen35`, matching `learn`'s adapted logits.

### 4.3 Resumable GGUF v3 Checkpoint Contract & Stores

- **Single self-describing GGUF v3 file (`general.type = "checkpoint"`, `orkestrel.checkpoint.version = 1`):**
  - Metadata fields: `mode: 'adapter' | 'section'` (serving both Step 4 LoRA fits and Step 4 surgical/LISA section retraining), `base`, `dataset`, `step`, `epoch`, `cursor`, `seed`, `rng`, optional `fold` (**omit `fold` when absent — never encode a `-1` sentinel**, honoring `../scaffold/AGENTS.md:59`), canonicalized `hyperparameters` / `config`, and ordered `targets`.
  - `F32` tensor triples per trainable target `<k>`: `param.<k>`, `adam.m.<k>`, and `adam.v.<k>`.
  - `readCheckpoint` refuses malformed headers, missing/mismatched triples, or non-finite values with `'FORMAT'`, and refuses mismatched `base` or `dataset` digest on resume with `'BINDING'`.
- **`CheckpointStoreInterface` (`../train/src/core/types.ts`):**
  - `../train/src/server/stores/FileCheckpointStore.ts`: id validation (`CHECKPOINT_ID_PATTERN`), atomic `.part` + `rename` writes.
  - `../train/src/browser/stores/IndexedDBCheckpointStore.ts`: backed by `@orkestrel/indexeddb` (`^0.0.21`), plus `buildCheckpointFile` / `readCheckpointStream` (`Blob`/`File`) helpers in `../train/src/browser/helpers.ts`.

### 4.4 `traceHead`, `countFlips` & `countChanges`

- **`traceHead` (`../train/src/core/helpers.ts`, zero `@orkestrel/learn` engine edits):**
  - Tokenizes `state` (`1 <= L <= backbone.limit`), fetches prefix embeddings `e_{t+1} = await backbone.embed(tokens.slice(0, t + 1), record.depth, signal)`, reconstructs each token's normalized vector in **`Float64`** ($u_0 = e_1$, $u_t = (t+1)e_{t+1} - t e_t$), and projects onto standardized head weights (`HeadWeights`):

    $$s_{t,k} = \frac{1}{L} \sum_{c=0}^{D-1} \frac{\text{matrix}[k \cdot D + c]}{\text{scale}[c]} (u_t[c] - \text{mean}[c])$$

  - Exact identities: $\text{bias}[k] + \sum_{t=0}^{L-1} s_{t,k} = z_k(e_L)$, calibrated probabilities match `Head.predict(e_L)`, and paired `reason` records differing first at token $k$ produce strict bit-identical $u_t$ on every prefix $t < k$.
- **`countFlips` & `countChanges` (`../train/src/core/helpers.ts`):**
  - `countFlips({ expected, before, after })` refuses empty or mismatched-length arrays with `LearnError` `'ARGUMENT'` (`../scaffold/.claude/rules/quality.md:52`), partitions `(kept, negative, positive, wrong, changed)` with exact indices, and computes the 95% one-sided upper bound ($\min(1, 3 / N)$ when `negative === 0`, Wilson 95% upper bound when `negative > 0`).
  - `countChanges({ before, after })` tracks label-free decision shifts for Step 4 full-vs-compressed reads.

### 4.5 Row `group` Folds, `collectConversationRows` & Sealed `studies/records/`

- **Row `group` folds (`../train/src/core/types.ts:23-28`, `../train/src/core/validators.ts:22-30`, `../train/src/core/helpers.ts:363-415, 1505-1509`):**
  - `TrainerRow` adds optional `readonly group?: string` (non-empty string when present; `''`, non-string, or unknown keys refused by `isTrainerRow`).
  - `computeDatasetDigest` encodes `[state, label]` when `group` is absent (100% bit-equal on all existing committed head digests) and `[state, label, group]` when `group` is present.
  - `assignFolds` preserves identical assignments when `groups` is absent/undefined, and otherwise places all rows sharing a `group` into one fold while stratifying across labels and refusing `distinctGroups < folds` (`'ARGUMENT'`); `checkFolds` rejects any multi-fold `group` leak (`'ARGUMENT'`). `Trainer.execute` passes row groups automatically.
- **`collectConversationRows` (`../train/src/core/helpers.ts`):**
  - Validates `@orkestrel/agent` `ConversationSnapshot` inputs (`isConversationSnapshot`), renders turns through `@orkestrel/template` (`TemplateTreeInterface` / `ChatTemplateInterface`), groups rows by `snapshot.id`, and enforces `.orkestrel/learn/tenets.md:35` through `checkRowProvenance` (refusing missing provenance fields or hosted-model markers `anthropic`, `openai`, `google`, `xai`, `claude`, `gpt-`, `gemini`, `grok`, `chatgpt` with `LearnError` `'ARGUMENT'`).
- **Sealed baseline (`../train/studies/records/`):**
  - Declare `@orkestrel/reason` (`^0.0.22`) and `@orkestrel/interpret` (`^0.0.28`) strictly in `../train/package.json` **`devDependencies`**, never `dependencies`, with zero `src/` imports.
  - Deterministically generate and seal BEFORE any model answer runs (`../scaffold/.claude/rules/quality.md:54-58`): 3 training domains (`berth`, `loan`, `lease`), 1 held-out test domain (`shipment`), 1 keep domain (`permit`, $N \ge 160$ so $0$ flips yields $3/N \le 1.875\%$ 95% upper bound) plus fixed base-capability prompt logprobs, and `seal.json` SHA-256 digests covering both verdict-determination and faithful-rewording tasks.
  - Record untrained strict greedy headroom (`headroom.json`) on `smollm2:135m-instruct-q8_0` and `qwen3.5:0.8b` (`q8_0`).

---

## 5. Falsifiable Claims (C1–C15)

| # | Claim | Pass Threshold | Planted Negative Control |
| --- | --- | --- | --- |
| `C1` | `@orkestrel/template` `0.0.17` backward compatibility | `0` diffs vs `git archive` `0.0.17` across all `@orkestrel/scaffold` and `@orkestrel/interpret` templates and `Template` / `TemplateManager` | Remove `{`/`}` check in `FILL_PATTERN` or break `\{{` escape -> differential fails |
| `C2` | Option A AST, `MAX_DEPTH` import, round-trip, and XSS-safe projections | `compileTemplate(renderTemplate(doc))` deep-equal; `<script>` / `javascript:` stripped/escaped to `TextNode`; depth `65` throws | Skip HTML sanitization or raise depth cap to `66` -> security / depth control fails |
| `C3` | All 10 Qwen3.5 Jinja features match C++ `minja` | 100% character equality vs bundled `llama-server.exe /apply-template` on `smollm2`, `qwen3.5:0.8b`, and synthetic 10-feature GGUFs | Mutate `rstrip('\n')` or `[::-1]` -> `llama-server.exe` differential fails |
| `C4` | `learn` `ChatTemplate` rewire with zero Jinja duplication | `0` `JINJA_*`/`compileJinja*`/`*Jinja*` declarations in `learn/src/`; all `ChatTemplate` and Qwen3.5 cases green | Feed unsupported Jinja feature -> `ChatTemplate` throws `LearnError` `'FORMAT'` |
| `C5` | `createAdapter` / `readAdapter` admits valid GGUF LoRAs and fails closed | Valid `F32`/`F16`/`BF16` adapters load; corrupt metadata, orphan pairs, rank/shape mismatches, `NaN`, or wrong `family`/`base` throw `'FORMAT'`/`'BINDING'` | Skip output-dimension check in `checkAdapterBinding` -> shape mismatch control fails |
| `C6` | Dynamic LoRA across `KernelForward`, `ThreadForward`, `GraphicsForward`, and `llama-server.exe --lora` | `scale=0` bit-equal to base; `ThreadForward` strict bit-equal to `KernelForward`; `GraphicsForward` within tolerance; `KernelForward` matches `llama-server.exe --lora` on `smollm2` and `qwen35` (including DeltaNet); `adapt()` clears `#cached`/`#state`/`#parked`; `verify`/`restore` preserves delta state | Zero scale propagation or skip `#cached` clear -> shifted logprob or stale-state control fails |
| `C7` | Bidirectional PEFT <-> GGUF LoRA bijection (`llama` & `qwen35`, including 4B `Gk!=Gv`) | Rectangular rank-4 `peftToGGUF(ggufToPEFT(g))` and inverse preserve `F32` tensor bytes bit-for-bit; refuses `use_rslora`/`use_dora`/`bias!=='none'` | Swap shape reversal or skip 4B permutation -> bijection and `llama-server.exe` load fail |
| `C8` | Streaming `mergeSafetensors` & `mergeGGUF` (`< 4 GiB` RAM) + `ollama.exe` `0.40.19` serving | Peak RSS `< 512 MiB` on `0.8B`; merged `learn` forward matches dynamic `Backbone + Adapter`; `ollama.exe` `0.40.19` `/api/create` `{ files }` serves adapted `smollm2` & `qwen3.5:0.8b` | Merge with `scale=0` matches base; drop `B @ A` delta -> Ollama adapted shift fails |
| `C9` | Resumable GGUF v3 checkpoints (`FileCheckpointStore` + `IndexedDBCheckpointStore`) | `K` uninterrupted Adam steps equal checkpoint/reload/`K-K1` bit-for-bit (`mode: 'adapter' | 'section'`, omitted `fold`); corrupt/wrong `base` throws `'FORMAT'`/`'BINDING'`; atomic `.part` + `rename` | Skip `rng` restore or drop moment tensor -> resume parity / format control fails |
| `C10` | `traceHead` attribution identity in `Float64` | `bias + sum(shares)` equals `Head` logits (`<= 1e-4`), calibrated probabilities match, causal prefix `t < k` strict bit-equal on paired records | Swap prefix step or corrupt embedding -> reconstruction error assertion fails |
| `C11` | `countFlips` & `countChanges` exact counts and bounds | Partition invariants hold; `N=160, negative=0` reports `bound = 0.01875`; empty or mismatched arrays throw `'ARGUMENT'` | Plant one `right -> wrong` flip -> `negative` count and `bound` shift |
| `C12` | `TrainerRow.group`, digest compatibility, and group-preserving folds | Ungrouped `computeDatasetDigest` & folds bit-equal to Step 2; `0` cross-fold group leaks; leaked manual assignment throws `'ARGUMENT'` | Place one `group` across two folds -> `checkFolds` refuses |
| `C13` | `collectConversationRows` provenance & `@orkestrel/template` rendering | Multi-turn `ConversationSnapshot` emits `(prompt, completion, group)` rows; any hosted-model provenance throws `'ARGUMENT'` | Supply hosted-model `generator` or `source` -> throws `'ARGUMENT'` before emitting |
| `C14` | Sealed `studies/records/` baseline & side-package isolation | `../train/package.json` `dependencies` free of `@orkestrel/reason` / `@orkestrel/interpret`; `seal.json` SHA-256 matches generator; untrained headroom recorded on `smollm2` and `qwen35` | Alter 1 byte in sealed JSONL -> seal check fails; import side package in `src/` -> policy fails |
| `C15` | Guide parity, `scaffold surface`, and tree-wide gates across all 3 repos | `format:check`, `lint:check`, `check`, `build`, `test`, `test:guides`, `distribution`, `scaffold audit --offline`, and `scaffold surface` (`0` collisions) pass | Add colliding export or drop guide row -> `scaffold surface` / `test:guides` fails |

---

## 6. Disjoint Build Units, Schedule & Risk Register

- **Repo & pin discipline:** `../template` commits locally on `main` (packed through `swap.ts` into `learn` and `../train`); `../train` keeps `swap.ts` tarball pins uncommitted until Step 5 republishes. Wave 2 launches `learn` and `../train` units after Step 2's `s2-audit-fix` clears `learn` `main`.

| Unit | Repo | Role | Owned Surface (Disjoint) | Depends On | Est. Hours |
| --- | --- | --- | --- | --- | --- |
| `s3-template` *(active)* | `../template` | `builder` | `package.json`, `src/core/**`, `tests/**`, `guides/template.md` | — | `4.0–4.5` |
| `s3-learn-adapter-core` | `learn` | `builder` | `src/core/adapters/Adapter.ts`, LoRA types/helpers/validators/factories/index, `AttentionMixer.ts`, `DeltaMixer.ts`, `KernelForward.ts`, `Backbone.ts`, `BackbonePool.ts`, `tests/src/core/**` | `s2-audit-fix` | `3.0–3.5` |
| `s3-learn-adapter-hosts` | `learn` | `builder` | `src/server/{types,validators,helpers}.ts`, `ThreadForward.ts`, `ForwardWorker.ts`, `PASS_PROGRAMS` / `planPasses` LoRA slices, `GraphicsForward.ts`, `tests/src/{server,browser}/**`, `tests/services/llamacpp/lora.test.ts` | `s3-learn-adapter-core` | `2.5–3.5` |
| `s3-learn-template` | `learn` | `builder` | `package.json` (`@orkestrel/template` tarball), `src/core/chats/ChatTemplate.ts`, Jinja removals in `src/core/*`, `tests/src/core/chats/**`, `tests/services/llamacpp/template.test.ts`, `guides/learn.md` | `s3-template`, `s2-audit-fix` | `1.5–2.0` |
| `s3-train-formats` | `../train` | `builder` | `package.json` (`@orkestrel/indexeddb` + tarball pins), `src/core/*` (`PEFT`, `mergeSafetensors`, `mergeGGUF`, `Checkpoint`), `FileCheckpointStore`, `IndexedDBCheckpointStore`, host merged writers, `tests/services/ollama/merged.test.ts` | `s3-learn-adapter-core`, `s3-learn-template` | `3.5–4.5` |
| `s3-train-analytics` | `../train` | `builder` | Disjoint regions in `src/core/{types,validators,helpers,trainers/Trainer}.ts` (`group` folds, `traceHead`, `countFlips`, `countChanges`, `collectConversationRows`), unit tests | `s3-learn-template` | `2.0–2.5` |
| `s3-train-studies` | `../train` | `builder` | `package.json` (`devDependencies`: `@orkestrel/reason`, `@orkestrel/interpret`), `studies/records/*`, `tests/studies/records.test.ts`, untrained `headroom.json` | `s3-train-formats`, `s3-train-analytics` | `2.0–2.5` |
| `s3-guides-verify` | all 3 | `verifier` + `builder` | `guides/{template,learn,train}.md` reconciliation, `scaffold surface`, tree-wide gates | every prior unit | `1.5–2.0` |

- **Critical path (`s3-template` / `s3-learn-adapter-core` -> `s3-learn-template` / `s3-learn-adapter-hosts` -> `s3-train-formats` -> `s3-train-studies` -> `s3-guides-verify`):** `11.5 to 14.5` critical-path hours (`20.0 to 25.0` total writer lane hours, accommodating the user-approved 10-feature Qwen3.5 Jinja delta, streaming `mergeGGUF`, and `@orkestrel/indexeddb` checkpoints).

### Risk Register

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| `llama-server.exe --lora-init-without-apply` starts at `scale: 1.0` | Confirmed | Medium | Always post explicit `POST /lora-adapters` scales before completions; assert `scale = 0` matches base first |
| `ollama.exe` `0.40.19` rejects mixed `Q8_0` + `BF16` merged GGUF | Low | Medium | Probe `F32` vs `BF16` adapted tensors in `mergeGGUF` at start of `s3-train-formats` (`F32` already proven in `qwen3.5:0.8b-q8_0`) |
| `tojson` spacing (`", "` vs `","`) mismatch against `minja` | Medium | Medium | Probe bundled `llama-server.exe /apply-template` on Qwen3.5 tool schemas before writing `applyTemplateFilter('tojson')` |
| WebGPU `GraphicsForward` buffer `2` alignment or 2 s submission limit | Low | Medium | Align adapter matrices and scratch to `limits.alignment`, keep LoRA dispatches inside block spans, test on NVIDIA + Intel Chromium |
| `traceHead` float cancellation on long prefixes | Medium | Low | Accumulate `(t + 1)e_{t+1} - t e_t` in `Float64` and assert max logit reconstruction error `<= 1e-4` against `Head.predict` |
| `scaffold surface` collision across 3 repos | Medium | Low | Prefix template exports with `Template*`, import `MAX_DEPTH` from `@orkestrel/html`, gate each unit with `scaffold surface` |

---

## 7. Matrix Proofs (`orkestrel-matrix` / `@orkestrel/test@0.0.46`)

Adopt `@orkestrel/scaffold` `^0.0.149` and `@orkestrel/test` `^0.0.46` ahead of Step 3 Wave 2, adding multi-axis state/decision matrices under `tests/fixtures/matrices/` for composite components (leaving low-level binary parsers and math kernels on existing targeted unit tests):

- **`@orkestrel/template` (`../template/tests/fixtures/matrices/`):**
  - `template.md`: `Template` missing policies, `TemplateManager` lifecycle, `TemplateErrorCode`, and `templateToHTML` / `templateToMarkdown` projection safety (`TextNode` escaping and HTML sanitization).
- **`@orkestrel/learn` (`tests/fixtures/matrices/`):**
  - `backbone.md`: `Backbone`, `BackbonePool`, and `Adapter` binding plus multi-slot `save`/`load` and cache clearing on `adapt()`.
  - `provider.md`: `LearnProvider` option and capability admission (`schema`, `tools`, `stream`, `abort`, slot keying).
  - `qwen35Parser.md`: `Qwen35Parser` streaming state machine across `<think>`, `<tool_call>`, plain text, and truncated splits.
  - `browserRouting.md`: `chooseDevice` and `CachedSource` routing plus IndexedDB cache lifecycle (`abort`, byte corruption, and clear).
- **`@orkestrel/train` (`../train/tests/fixtures/matrices/`):**
  - `checkpoint.md`: GGUF v3 checkpoint store lifecycle across `FileCheckpointStore` and `IndexedDBCheckpointStore` (`mode: 'adapter' | 'section'`, omitted `fold`, `BINDING` refusal, atomic write).
  - `adapterFormat.md`: PEFT <-> GGUF bijection and streaming `mergeSafetensors` / `mergeGGUF` family compatibility (`llama`, `qwen35` 0.8B vs 4B head permutation, unsupported options).
  - `provenance.md`: `.orkestrel/learn/tenets.md:35` provenance and `group`-fold admission cross-checked against `@orkestrel/reason` using `scanMatrixReason` (plus `trainer.md` added in Step 4).
