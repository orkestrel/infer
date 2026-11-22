# Compressed GGUF files: the units

`ROADMAP.md` item 3's units, with each one's owned files and declarations, its dependencies, and its acceptance criteria. `plan.md` § Design holds the decisions and rulings, § Claims the claims (K1–K15), and § Sequence the order and estimates. Every unit's brief starts from scaffold's brief template, names only declarations listed here in a shared kind file, and puts no exported name in two briefs. A shared export list (`tests/src/core/index.test.ts`) and the guide's Surface tables are report-only for units that run in parallel; each returns an exact patch that `patch.ts` applies.

## `cmp-census` (`builder`)

- **Owns:** its probe folder and its download folder under the checkout's scratch, and its report.
- **Work:** the six SmolLM2 Instruct blobs (`135m` and `360m`, each `q8_0`, `q6_K`, and `q4_K_M`) fetched from `registry.ollama.ai`, each checked against its `sha256` name, with a planted wrong digest refused; the two local Qwen3.5 `q4_K_M` model blobs read from disk. Per file: every tensor's name, extents, and format; `general.file_type`; any `output.weight`; the count of non-finite block scales. Per SmolLM2 file: the tokenizer and template fields against learn's import of the same model, with the template compiled through `createChatTemplate`. Per Qwen3.5 file: the resident byte total by format.
- **Accept:** all eight files' format tables, the field comparison, and the digest checks, with the control's refusal.

## `cmp-viability` (`opus`, taking `astra`'s unit)

- **Owns:** its probe folder and its report.
- **Work:** single-threaded and 15-worker WebAssembly SIMD multiplies for the F32 arm and the quantized arm, on `Q8_0` and `Q4_K`, and today's F32 kernel on widened weights. The shapes are the cache-resident ones (rows of 576 into 1,536 for `Q8_0`; 1,536 into 576 for `Q4_K`) and the full-size logits matrix. Counts are 1 and 64 tokens. Each arm gets a TypeScript reference.
- **Accept:** each arm bit-equal to its reference on 1,000 random blocks at counts 1, 4, 5, and 64, with a planted one-ulp control failing; no relaxed opcode in any module, by a byte scan; the timings interleaved after an identical-sides calibration, each a median with its spread and the host's other load; and `plan.md` § Design's rule applied as written, with its third outcome.

## The pilot recording (`verifier`)

- **Writes:** its recordings under the checkout's scratch.
- **Work:** through the promoted agreement instrument, on the dedicated CPU daemon: Ollama alone on the six files, over item 2's sealed sets sub-sampled by a rule fixed before the run (the non-ASCII stratum from members built under the final clean-prefix rule). It also rehearses each planted control's extent.
- **Accept:** a stratum-by-file yield table, the daemon's CPU-only check, each served blob's digest equal to the census's, and the control values per stratum.

## `cmp-types` (`opus`)

- **Owns:** in `src/core/types.ts`, `GGUFFormat`, `GGUFTensor`, `BlockLayout`, `MemoryLayout`, the weight layout's new types, `MultiplyCommand`, and `ExecutorInterface.multiply`'s documentation. In `src/core/constants.ts`, `GGUF_FORMATS`, `GGUF_ELEMENT_BYTES` (replaced by a block-geometry table), a new ggml type-name table, a new safetensors data-type list, and `THREAD_OPCODES`. Also `tests/src/core/index.test.ts`.
- **Work:** the contract for `plan.md` § Design. It rules and records three questions: one multiply opcode per format or one with a format argument (`names.md` on literals that select an action); the memory order, and whether workers still derive every activation and cache offset from the architecture and limit alone; and whether the BF16-resident comparison is a bar or a stop's trigger.
- **Accept:** `npm run check` on the core scope; each type claim proved and its closing line quoted; every consumer's errors listed for the units that follow, none fixed here.

## `cmp-read` (`builder`)

- **Owns:** in `src/core/helpers.ts`, `findGGUFFormat`, `readGGUFTensorRecord`, `computeTensorBytes`, `checkGGUFTensors`, `widenTensor` and one decoding leaf per format, the block-scale check, `readGGUFTensor`, `readSafetensorsEntry`, and `matchesTensor`. In `tests/setup.ts`, the fixture block encoders and the compressed fixture builder. Their describes in `tests/src/core/helpers.test.ts` and cases in `tests/setup.test.ts`. The guide sentence its change makes false ("Its tensors are F32, F16, or BF16").
- **Accept:** K1, and K2 with its three planted mutations, each failing a named test through `mutate.ts`; decoding at odd offsets equal; BF16 decoding equal to today's widening bits; a safetensors `Q8_0` data type refused.

## The fidelity reading (`verifier`)

- **Writes:** its readings under the checkout's scratch.
- **Work:** learn decodes each of the six files to F32 on load and reads the pilot's recordings through today's kernel.
- **Accept:** the largest disagreement margin per file, with the positions read, against `plan.md` § Design's 0.5-nat stop. `cmp-kernels`' brief follows it.

## `cmp-kernels` (`opus`, taking `astra`'s unit)

- **Owns:** in `src/core/helpers.ts`, `emitMultiply` and the emitters it calls, one new emitter per format (and the quantizers, if the quantized arm is chosen), `buildKernel`, `multiplyRows`, `buildMultiplyArguments`, and the per-format references. In `src/core/constants.ts`, `KERNEL_PROGRAM`, `MULTIPLY_LOCALS`, and additions to `WASM_OPCODES` and `WASM_SIMD`. Also `src/core/kernels/Kernel.ts`, `src/core/executors/SerialExecutor.ts`, `src/core/executors/ThreadExecutor.ts`, and their tests, with `tests/src/core/compilers.test.ts`.
- **Accept:** K7; threaded rows equal serial rows bit for bit; a module-byte scan finding no relaxed opcode in a strict or compressed body, with a planted relaxed opcode failing it; `WebAssembly.validate` accepting both builds.

## `cmp-layout` (`opus`)

- **Owns:** in `src/core/helpers.ts`, `computeMemoryLayout`, the new weight-layout function, `computeMemoryLength`, `computeWeightLength`, `computeCacheOffset`, `computeActivationOffset`, `writeWeights`, `readNamedTensor`, `importTensors`, and an embedding-row decoder. Also `src/core/factories.ts` (`createBackbone`), `src/core/backbones/Backbone.ts`, their tests, and the guide sentences its change makes false.
- **Accept:** K4; K5 in Node (`PARITY_DIGEST` and `GENERATION_DIGEST` unchanged with BF16 resident); K8; a shape past 4 GiB refused before anything is built, counted in bytes.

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
