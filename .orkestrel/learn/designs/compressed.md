# Compressed GGUF files: the units

`ROADMAP.md` item 3's units, with each one's owned files and declarations, its dependencies, and its acceptance criteria. `plan.md` § Design holds the decisions and rulings, § Claims the claims (K1–K15), and § Sequence the order and estimates. Every unit's brief starts from scaffold's brief template, names only declarations listed here in a shared kind file, and puts no exported name in two briefs. A shared export list (`tests/src/core/index.test.ts`) and the guide's Surface tables are report-only for units that run in parallel; each returns an exact patch that `patch.ts` applies.

`cmp-census` and `cmp-viability` are closed; `plan.md` § State holds their results.

## The pilot recording (`verifier`)

- **Writes:** its recordings under the checkout's scratch.
- **Work:** through the promoted agreement instrument, on the dedicated CPU daemon: Ollama alone on the six files, over the 116 members `plan.md` § Design's pilot rule names (16 main members of each of six strata, and `supplement-2`'s 20 for non-ASCII). Then the control rehearsal on the first 4 members of each stratum's draw: the exponent flip at both extents on all six files, the nibble swap on the two `q4_K_M` files, and the `Q6_K` fault on the two `q6_K` files, each in a file copy.
- **Accept:** a stratum-by-file table of decisive positions a prompt (mean, standard deviation, and n), with each stratum's fresh-set size N by § Design's formula; the daemon's CPU-only check; each served blob's digest equal to the census's; each faulted copy's scale asserted finite and its decoded block changed; and each control's catch count per stratum and file, with the extent the rule selects.

## `cmp-types` (`opus`)

- **Owns:** in `src/core/types.ts`, `GGUFFormat`, `GGUFTensor`, `BlockLayout`, `MemoryLayout`, the weight layout's new types, the activation-format type, `MultiplyCommand`, and `ExecutorInterface.multiply`'s documentation. In `src/core/constants.ts`, `GGUF_FORMATS`, `GGUF_ELEMENT_BYTES` (replaced by a block-geometry table), a new ggml type-name table, a new safetensors data-type list, a frozen table from weight format to activation format, and `THREAD_OPCODES`. Also `tests/src/core/index.test.ts`.
- **Work:** the contract for `plan.md` § Design. It rules and records five questions: one multiply opcode per format or one with a format argument (`names.md` on literals that select an action); the memory order, and whether workers still derive every activation and cache offset from the architecture and limit alone; whether the BF16-resident comparison is a bar or a stop's trigger; the quantized-activation region's place in the memory order, counted in bytes and sized from the architecture and limit alone, and whether the calling thread or a worker command quantizes; and the activation format, derived from the weight format by the frozen table, never a second command field, with where Q8_K sits beside `GGUFFormat`. Its brief cites `research/compressed.md` § The quantizers Ollama 0.40.16 runs on this host for the quantizers' rounding.
- **Commits** (`plan.md` § Practices, Landing): in a worktree, the reading contract (`GGUFFormat`, `GGUFTensor`, `BlockLayout`, `GGUF_FORMATS`, the block-geometry table, the ggml type-name table, and the safetensors data-type list), then the execution contract (`MemoryLayout`, the weight layout's types, the activation-format type and its table, `MultiplyCommand`, `THREAD_OPCODES`, and `ExecutorInterface.multiply`'s documentation), as separate commits.
- **Accept:** the type check over every scope (`npm run check`, which runs the root project and `check:src:core`, `check:src:browser`, and `check:src:server`), read at each commit. At the reading contract's commit it fails only in functions `cmp-read` owns; at the execution contract's commit it adds failures only in files `cmp-kernels` and `cmp-layout` own. Each failing consumer is listed under the unit that owns it, none fixed here; a failure in a declaration no later unit owns stops and reports. Each type claim proved and its closing line quoted. Before the first edit, the type check exits 0 on the untouched base.

## `cmp-read` (`builder`)

- **Owns:** in `src/core/helpers.ts`, `findGGUFFormat`, `readGGUFTensorRecord`, `computeTensorBytes`, `checkGGUFTensors`, `widenTensor` and one decoding leaf per format, the block-scale check, `readGGUFTensor`, `readSafetensorsEntry`, and `matchesTensor`. In `tests/setup.ts`, the fixture block encoders and the compressed fixture builder. Their describes in `tests/src/core/helpers.test.ts` and cases in `tests/setup.test.ts`. The guide sentence its change makes false ("Its tensors are F32, F16, or BF16").
- **Accept:** K1, and K2 with its three planted mutations, each failing a named test through `mutate.ts`; decoding at odd offsets equal; BF16 decoding equal to today's widening bits; a safetensors `Q8_0` data type refused; the type check exits 0 over every scope on its commit; and a compressed fixture loads and generates through `createBackbone` and today's kernel, its weights widened on load. If that load needs an edit in a function `cmp-layout` owns (`importTensors`, `writeWeights`, `readNamedTensor`), the unit stops and reports, and the Orchestrator moves that declaration to it.
- **`importTensors` moves here** (the Orchestrator's ruling of 2026-11-22, on `cmp-types`' report): `CheckpointTensor.format` is typed `GGUFFormat`, so the reading contract's wider `GGUFFormat` breaks `importTensors` whatever the contract does. `cmp-read` owns it through the reading fold; `cmp-layout` owns it again on the execution branch, cut after that fold.

## The first fidelity reading (`verifier`)

- **Writes:** its readings under the checkout's scratch.
- **Work:** learn decodes each of the six files to F32 on load and reads the pilot's recordings through today's kernel, then reads the one-position shift and one faulted file copy from the pilot as its planted controls.
- **Accept:** the largest disagreement margin per file, with the positions read, against `plan.md` § Design's 0.5-nat stop, a margin from 0.35 nat flagged; each control's margin above the stop. `cmp-kernels`' brief follows it. Developmental: never reported as agreement evidence.

## `cmp-kernels` (`opus`, taking `astra`'s unit)

- **Owns:** in `src/core/helpers.ts`, `emitMultiply` and the emitters it calls, one new emitter per format, the activation quantizers (Q8_0 and Q8_K), `buildKernel`, `multiplyRows`, `buildMultiplyArguments`, and the per-format references. In `src/core/constants.ts`, `KERNEL_PROGRAM`, `MULTIPLY_LOCALS`, and additions to `WASM_OPCODES` and `WASM_SIMD`. Also `src/core/kernels/Kernel.ts`, `src/core/executors/SerialExecutor.ts`, `src/core/executors/ThreadExecutor.ts`, and their tests, with `tests/src/core/compilers.test.ts`.
- **Byte offsets:** its range checks compare offsets as unsigned, since a byte offset at or above 2³¹ wraps in the control buffer (`cmp-types`' report).
- **Accept:** K7; threaded rows equal serial rows bit for bit; a module-byte scan finding no relaxed opcode in a strict or compressed body, with a planted relaxed opcode failing it; `WebAssembly.validate` accepting both builds; the viability probe's 29 cases carried into its tests.
- **Its measured bar** (`quality.md` § Performance), run by a `verifier`, interleaved after an identical-sides calibration, at the full-size shape on 15 workers, for all four formats at 1 and 64 tokens:
  - `Q8_0` and `Q4_K` no slower than the viability probe's kernels by more than the spread;
  - every format at 1 token no slower than today's kernel on widened weights;
  - each 64-token ratio to today's kernel reported, with a stop and report above 1.5, about where the rejected F32 arm read;
  - the cache-resident readings reported, since `Q5_0`'s matrices are that size.

## The second fidelity reading (`verifier`)

- **Writes:** its readings under the checkout's scratch.
- **Work:** after `cmp-layout`, beside `cmp-identity` and before the seal's recording: learn replays the pilot's recordings through the built kernels.
- **Accept:** the largest disagreement margin per file, with the positions read, against `plan.md` § Design's 0.5-nat stop for the adopted arm. Developmental: never reported as agreement evidence.

## `cmp-layout` (`opus`)

- **Owns:** in `src/core/helpers.ts`, `computeMemoryLayout`, the new weight-layout function, `computeMemoryLength`, `computeWeightLength`, `computeCacheOffset`, `computeActivationOffset`, `writeWeights`, `readNamedTensor`, `importTensors`, and an embedding-row decoder. Also `src/core/factories.ts` (`createBackbone`), `src/core/backbones/Backbone.ts`, their tests, the guide sentences its change makes false, and `executeForward` in `tests/setup.ts`, which still compiles under the execution contract but computes wrong once weights sit last at byte offsets (`cmp-types`' report).
- **Accept:** K4; K5 in Node (`PARITY_DIGEST` and `GENERATION_DIGEST` unchanged with BF16 resident); K8; a shape past 4 GiB refused before anything is built, counted in bytes; the type check exits 0 over every scope on its commit.

## `cmp-identity` (`builder`)

- **Owns:** in `tests/setup.ts`, the compressed tiny-base builder's plans and the new digest constants; new describes in `tests/src/core/integration.test.ts`, `tests/src/server/integration.test.ts`, and `tests/src/browser/integration.test.ts`.
- **Work:** fixtures in each format and one of mixed formats, at a dimension and width that are multiples of 256.
- **Accept:** K6, each digest equal on the serial executor, Node workers, and Chromium Web Workers, with a flipped block bit changing it; K5 in Chromium.

## `cmp-files` (`builder`)

- **Owns:** `tests/service/compressed.test.ts`, the helpers it needs in `tests/setupServer.ts` (named in its brief), and a probe for K3's bound, deleted once the test holds it.
- **Accept:** K3, with its bound set from the probe's spread and a planted nibble swap failing it; K9 on Node and in Chromium through the page harness; K11; K12 from the census's table; K4's per-file byte reading. Then a real consumer: `createAgent(createLearnProvider({ backbone }))` streams a reply on the 360M `q4_K_M` file with default options and no Ledger logic, its output quoted.

## `cmp-speed` (`builder` writes, `verifier` runs)

- **Owns:** the new rows of `tests/service/generation.test.ts`, the speed shapes for the new files in `tests/setup.ts` (named in its brief), and an interleave plan under the checkout's scratch.
- **Accept:** K13; each bar failing a planted reading through `scanSlowMeasures`; the host's other load reported; the Ollama ratios reported with their spread.

## The agreement reading (`builder` seals; `verifier` records and reads; `checker` compares)

- **Work:** item 15's equality probe, then fresh sets per model sized from the pilot plus a sealed reserve, the pass, fail, and control conditions and the control subset rule committed, then the seal on a commit the default branch keeps, tagged. Then the recording, learn's answers on all six files committed by digest, and the score.
- **Accept:** K14; K10 with every control below the bar and paired with its clean subset; the margin distribution of every disagreement.

## The guide unit (`opus`)

- **Owns:** in `guides/learn.md`, § The model files, § The thread seam, § Costs and limits, § Agreement with Ollama, § Deferred and limits, and the Surface rows; the fences in `tests/guides.test.ts` the change made false; and the TSDoc of every declaration the units touched.
- **Accept:** the guide check exits 0. It lands before the release chain, the completion audit, the falsify round, and the gates.
