# learn: compressed GGUF files (`ROADMAP.md` item 3)

## Goal

`@orkestrel/learn` reads compressed GGUF files, `Q8_0` and the 4-bit formats Ollama ships for the fleet's `qwen3.5:*-q4` tags, in `src/core`, on any host.

## Exit criterion

Learn loads Ollama's own files and agrees with Ollama on them, as `guides/learn.md` § Agreement with Ollama reads agreement: a dedicated CPU daemon, never port 11434, on a set sealed before learn answers it.

## Repositories

- **`@orkestrel/learn`:** this repository, with no remote.
- **`@orkestrel/train`:** its own repository beside this one, with no remote. It follows learn by tarball pin.
- **`@orkestrel/agent`** (`https://github.com/orkestrel/agent`): the in-process consumer, coordinated with the agent session.
- **`@orkestrel/scaffold`** (`https://github.com/orkestrel/scaffold`): the canon.

## Governing skills

- `orkestrel-scout` governs the absorb round and each unit before its brief.
- `orkestrel-harden` governs each package unit.
- `orkestrel-dispatch` and `orkestrel-parallel` govern the lanes.
- `orkestrel-falsify` governs the audit.
- `orkestrel-debrief` governs the close.

## Design

Reconciled on 2026-11-22 from the design round's two blind lanes, which both returned `DONE`: the subjective lane (`planner`) and the objective lane (`planner` holding `analyst`'s arguments). A read-only consultation (`planner`, 2026-11-22) then tested the reconciliation, and its eleven changes are folded in here. Where the lanes agree, the plan adopts the shared choice; each divergence is ruled with its reason. The facts behind it are in `research/compressed.md`, and the units' owned files and acceptance criteria are in `designs/compressed.md`.

**Shared, adopted:**
- **Storage.** Each two-dimensional weight matrix stays in kernel memory in its file's format, and the multiply decodes it: `Q8_0`, `Q4_K`, and `Q6_K` as the file's block bytes, unrepacked, and `BF16` as 16-bit values. `F16` matrices still widen to F32; one-dimensional tensors (the norm gains) load as F32. The embedding row a token reads is decoded on the calling thread. Widened to F32, item 4's Qwen3.5-2B and 4B can't fit one 4 GiB memory, and decoding is memory-bandwidth bound.
- **BF16 resident, taken into item 3** from § Deferred's row, whose trigger names item 3. Decoding BF16 is exact, so with today's reduction order the committed `PARITY_DIGEST` and `GENERATION_DIGEST` must stay unchanged: a free control on the whole layout change.
- **Byte-counted weight regions**, beside element-counted activation and cache regions. A multiply command names its weight format and an output row width (a stride), so a fused query, key, and value (or gate and up) matrix whose parts differ in format splits into one multiply per part, each writing its own columns. Parts that share a format stay fused.
- **Learn reads Ollama's blob directly**, through `FileSource` or `HTTPSource`; `backbone.digest` equals the blob's `sha256-<digest>` name. `general.file_type` is ignored, since each tensor names its own format. Learn reads the metadata keys it reads today.
- **Refusals.** A format learn doesn't read refuses by its ggml name and code, from a frozen table over every ggml type; so do a quantized tensor whose innermost extent isn't a multiple of its block, and a block whose f16 scale is infinite or NaN. Safetensors keeps its own data-type list, so widening the GGUF formats admits no compressed safetensors type.
- **Strict mode** stays bit-identical across hosts, executors, and placements, with no relaxed SIMD instruction in a strict or compressed body. A module-byte scan proves it.
- **The agreement reading:** SmolLM2-135M-Instruct and 360M-Instruct, each in `q8_0`, `q6_K`, and `q4_K_M`, from Ollama's library, on the dedicated CPU daemon; item 2's prompt-forced method through the promoted instrument; and item 2's bar, unchanged: in each stratum of each file, at least 99.5% of at least 384 decisive positions agree, a decisive position separating Ollama's top two by at least 1.0 nat.
- **Fresh sealed sets,** one per model, read on its three files, sealed by `@orkestrel/study`'s digest after an equality probe (item 15). Item 2's sets are developmental: learn answered them and the instrument was repaired on them.
- **A yield pilot before the seal** (debrief D30), on Ollama alone, sizes each stratum. The non-ASCII stratum reaches its floor by its piloted size, with no per-token reference.
- **Hosts:** tiny fixtures in each format, and one of mixed formats, with committed strict digests equal on the serial executor, Node workers, and Chromium Web Workers, each with a flipped-bit control; one real compressed model generating the same greedy and seeded tokens on Node and in Chromium through the promoted page harness.
- **Speed:** the existing gates are re-based after BF16 goes resident; each compressed file gets a gate at 0.8 of the slowest of three solo Node medians; a compressed file is read against the same model's BF16-resident base, interleaved; and the direct benchmark against Ollama on the six files is reported as ratios, which item 5's bar takes as its first reading.

**Rulings on divergences:**
- **The multiply's numerics: the F32 arm by default, with fidelity read first and speed deciding.** The subjective lane quantizes the activations as llama.cpp's CPU does (Q8_0 for `Q8_0`, Q8_K for the K formats) and takes integer dot products. The objective lane multiplies F32 activations by weights decoded exactly in F32. Both keep strict identity. Item 2 passed at 100% of decisive positions while Ollama rounded its activations to BF16 and learn kept F32 (`ggml-cpu.c`, the `GGML_TYPE_BF16` entry), but the F32 arm's agreement on compressed files is an estimate (about 0.35 nat at most, from the objective lane), not a reading.
  - **The price of each arm:** the F32 arm's kernels are about 6 lane hours; the quantized arm adds a quantized-activation region, two activation formats, and a quantizer per format, about 3 lane hours more (estimates).
  - **Fidelity, read before the kernels.** Once `cmp-read` lands, learn decodes a compressed file to F32 on load and runs today's kernel: the F32 arm's numerics with no new code. It reads the pilot recording on all six files before `cmp-kernels`' brief is written. The margin at a position where learn and Ollama disagree is Ollama's top-1 log-probability minus its log-probability of learn's top-1 token; the report states how many positions were read. **Stop:** a largest margin of 0.5 nat or more opens a design question.
  - **Speed, the viability probe.** It times both arms per weight, interleaved after an identical-sides calibration, at the cache-resident shapes on one thread and at the full-size logits matrix (the vocabulary by the embedding width) with all 15 workers busy, and states the coverage beside the result. **Rule:** the quantized arm is adopted if, on both `Q8_0` and `Q4_K` at the full-size shape, its time at 64 tokens is at most 0.75 of the F32 arm's by more than the calibration spread, and at 1 token no slower than the F32 arm's by more than the spread. Otherwise the F32 arm stands. **Why 0.75:** the quantized arm's extra mechanism earns its place only if it cuts prefill by at least a quarter, the share item 5's bar against Ollama needs from it. Decode, limited by memory bandwidth, is expected to tie.
  - **A third outcome:** if the chosen arm is slower at 1 token than today's F32 kernel on widened weights at the full-size shape, a design question opens before `cmp-types`.
- **`Q5_0` is in scope if the census finds it,** the Orchestrator's call, reported to the user. The design chose SmolLM2's files for the agreement reading because learn runs no Qwen model until item 4; the exit criterion names no SmolLM2 file. llama.cpp falls back from `Q4_K` to `Q5_0` when a row's width isn't a multiple of 256 (`llama-quant.cpp`, `tensor_type_fallback`), and SmolLM2's widths are 576 and 960, so admitting the format those files force keeps the exit criterion where it is. It is a 32-weight block beside `Q8_0`. **Any other format** outside the list, and **any non-finite block scale** (which § Design's refusal would otherwise refuse in a file Ollama runs), opens a ruling before `cmp-types`.
- **Coverage.** If the census confirms the inference, the 4-bit K formats reach the agreement reading only through the feed-forward down matrices; their other matrix kinds are proven by fixtures in item 3 and against Ollama in item 4 (§ Deferred).
- **The census fetches from Ollama's registry,** with no daemon, and checks each blob's SHA-256 against its name; § Practices keeps daemons for the agreement reading.
- **The compressed kernels take one form in both modes,** with no relaxed instruction. Today's F32 fast kernel keeps its `relaxed_madd`.
- **The planted controls,** each planted in a copy of the file, never in learn's source:
  - a flipped exponent bit in the block scales of `blk.0.attn_q.weight`, its extent (one block or every block) fixed by rehearsing it on the pilot before the seal;
  - the one-position shift;
  - swapped nibbles in each `Q4_K` byte of each `q4_K_M` file, which a correct decoder reads as a nibble-swapping decoder would read the original;
  - the matching fault for `Q6_K` on each `q6_K` file.

  Each must fall below the bar in every stratum it reads, and its value is reported. The control subset's rule is committed with the seal, and each control is paired with the clean reading on the same subset.
- **The pilot** reads item 2's sealed sets, which are developmental, sub-sampled by a rule fixed before the run; the non-ASCII stratum uses only members built under item 2's final clean-prefix rule. It records Ollama alone, for each stratum's yield, and learn's margin read (above) is a separate reading on the same recordings.
- **The seal across six files:** learn's answers on all six files are committed by digest before any score is read, and a sealed reserve is held back for the one repair round the agreement stop allows.
- **The TypeScript references** match the chosen arm: bit-exact with `Math.fround` at each step for the quantized arm, or exact decoded weights summed in double precision as today, with a stated tolerance, for the F32 arm.
- **llama.cpp's command line isn't needed for item 3.** The per-token reference and the benchmark's llama.cpp half wait for item 5, where the question goes to the user.

## Claims

- **K1, reading:** the reader admits `Q8_0`, `Q4_K`, and `Q6_K` (and `Q5_0` if admitted) beside `F32`, `F16`, and `BF16`, sizes each tensor by its block geometry, and refuses every other format, a partial block, a truncated tensor, and a non-finite block scale by name with `FORMAT`.
- **K2, decoding:** each format decodes to the values its dequantizer's arithmetic gives, proven on hand-built blocks at even and odd offsets, with three planted mutations (swapped nibbles, `get_scale_min_k4`'s high branch replaced, a `Q6_K` high-bit shift moved) each failing a named test.
- **K3, real-file cross-check:** each quantized tensor of the six files lies within one quantization step of the same model's reference weights, with the bound set from a probe's spread before the test, and a planted nibble swap failing it.
- **K4, residency:** memory holds each matrix in its file's format, its byte count the stored bytes plus alignment.
- **K5, unchanged digests:** with BF16 resident, `PARITY_DIGEST` and `GENERATION_DIGEST` are unchanged in Node and Chromium.
- **K6, strict identity:** each compressed fixture's digests are equal on every host and executor, and a flipped block bit changes them.
- **K7, kernel against reference:** each format's multiply agrees with its TypeScript reference to the chosen arm's standard; threaded rows equal serial rows bit for bit.
- **K8, fused against split:** a uniform-format fused multiply equals the same parts split, bit for bit.
- **K9, real files on both hosts:** all six files load, and the real generations write the same tokens on both hosts and executors.
- **K10, agreement:** every stratum of every file meets the bar on the fresh sealed sets, and each planted control fails it.
- **K11, custody:** `backbone.digest` equals the blob the daemon ran, for each file.
- **K12, metadata:** each Ollama file's tokenizer and template fields equal learn's import of the same model, or each difference is listed and ruled.
- **K13, speed:** the bars of § Design, and the recorded benchmark.
- **K14, the Study digest:** the seal's digest comes from `@orkestrel/study` after the equality probe.
- **K15, no output parameter:** no kernel writes an array its caller passed in (item 10 isn't raised).

**Release bar.** A finding outside the claims blocks only if it shows:
- a wrong next token at a decisive position on an admitted file;
- a strict-mode bit difference across hosts, executors, or thread counts;
- a change to a committed digest of an existing base;
- a malformed block, extent, or scale that loads silently, or a trap or overrun where a refusal is owed;
- a relaxed instruction in a strict or compressed body;
- a speed gate regression on an existing base.

## Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Template | The admitted feature list (`guides/learn.md` § Chat templates) | The census finds a refused feature in an adopted file |
| Agreement | One repair round, then a design question | A planted control passes, or a stratum falls short of its decisive floor |
| Numerics | The F32 arm, unless the viability rule adopts the quantized arm; held through the pilot and the sealed reading | A fidelity-reading margin of 0.5 nat or more, a decisive disagreement the TypeScript reference reproduces, or the chosen arm slower than today's kernel (§ Design's third outcome) |
| Decoding (K1–K3) | One repair round, then a design question | An element outside K3's bound, or a planted mutation that survives |
| Kernel identity (K5–K8) | One repair round, then a design question | A digest differs across hosts or executors, or K5's digests move |
| Kernel speed | In-register decoding, unrepacked | A compressed file decodes slower than its model's BF16-resident base |
| Memory and load | The whole file read, then copied | A fleet file whose bytes and memory together pass what a host allows at load (item 4's larger files) |
| Solo windows | A window past 3 hours stops and reports | A rehearsal prices the window under its booking |

## Deferred

Each item is owned by learn unless named.

| Item | Trigger |
| --- | --- |
| Every other ggml format (`Q4_0`, `Q4_1`, `Q5_1`, `Q2_K`, `Q3_K`, `Q5_K`, IQ, TQ, MXFP4, FP8; `Q5_0` unless the census finds it) | A file the fleet adopts holds it |
| The quantized-activation arm, if the viability rule chooses the F32 arm | The numerics stop fires, or item 5's prefill bar needs it |
| `F16` matrices held resident | A fleet file whose F16 matrices pass the memory widened, or a speed reading on one |
| Repacked or tiled decoding | The kernel-speed stop fires, or item 5's bar |
| Writing compressed files, a quantizer in the importer (owner: train) | A consumer imports to a compressed file, or train writes one |
| A byte source reading straight into memory, and a streamed load | The memory-and-load stop fires (item 4); it raises `ROADMAP.md` item 10 to the user |
| llama.cpp's command line: the per-token reference and the benchmark's llama.cpp half (owner: the user) | Item 5's benchmark |
| The 4-bit K formats against Ollama on every matrix kind, if the SmolLM2 files hold them only in the feed-forward down matrices | Item 4's agreement reading on Qwen3.5's files |

`guides/learn.md` § Deferred and limits holds item 2's deferrals, each with its trigger.

## Carried units

From item 2's debrief (`.orkestrel/debrief.md`):
1. **The agreement instrument** (debrief D39): item 2's scratch tools into the tracked Study bundle under `studies/generation/` and cases under `tests/studies/` (the forced reader, the seal and supplement builders, the merged-entry rule, the daemon preparation and run cases, and the two Modelfiles), the profiles' Ollama `store` out of scratch, and the daemon's CPU-only setting in tracked code (`GGML_VK_VISIBLE_DEVICES=-1` beside `CUDA_VISIBLE_DEVICES=-1`, checked by `/api/ps` reading `size_vram` 0). It runs now, on `@orkestrel/study` 0.0.29, because the pilot needs it; learn's re-pin to the Study re-release waits for it to return.
2. **The isolated-page harness** into `tests/setupServer.ts`, through `createLoopback` and the declared Vite (debrief D27).
3. **The missing seams** (debrief D23): the speed bar's comparison as a function a planted reading drives, and a positive control for the worker-leak instrument. The per-token reference waits for item 5 (§ Deferred).
4. **`HTTPSource` into `src/core`** (debrief D29): done (`d6b875b`).

## Practices

Learn's practices from item 2's debrief, under the user's ranking of the agent session's lane runs first, until scaffold carries them:
- **Briefs:** every brief starts from scaffold's brief template, carries its role charter's Do, Refuse, and Return lines, and passes `brief.ts --check` before it launches.
- **Writes:** a unit writes a file only through the harness's file-edit tool or a command its brief names, never through a shell redirection, heredoc, `sed -i`, or inline interpreter; no `python`, `python3`, or `py`.
- **Solo tickets:** while any session's solo ticket holds the lane, start no test, build, check, or model work; file reads and edits, read-only `git`, and the lane's status may run.
- **Beside a non-solo heavy ticket,** owned-file format, lint, and type checks run directly, outside the lane's queue (`orkestrel-parallel` § Bound the host; the user's direction of 2026-11-22, "Formatting shouldn't take so long, run it"); tests still queue. Read the lane's status first.
- **Waiting:** run a lane ticket as a background command with a timeout that covers its queue and its cap, and wait for its notice; never sleep or poll.
- **Isolation:** a unit that runs the browser project or a Study runs in the shared checkout, never in a worktree with a linked `node_modules`.
- **Folds:** tag every commit a record cites before a worktree's branch goes.

## `ROADMAP.md` items item 3 meets

- **Item 15:** the agreement reading is the next sealed read, so its set takes `@orkestrel/study`'s digest after an equality probe on item 2's sealed set; its three Study defects wait for the next Study pass.
- **Item 10:** not raised. Weights load as a byte copy, and the decoders return fresh arrays. A writer that meets such a need stops and reports, and it goes to the user.
- **Item 8:** not met; no unit edits `FileSource.read`.

## Sequence

Every figure is an estimate in lane hours, with the unit's stop cost after the slash. Each brief carries its charter's lines, passes `brief.ts --check`, states both figures, and names the carried unit it depends on. `designs/compressed.md` holds each unit's owned files, declarations, and acceptance criteria.
1. **Now, in parallel:** `cmp-census` (`builder`; 0.75 / 1.5), which writes only under scratch; and the agreement instrument (carried unit 1), the checkout's one writer, which the pilot needs. Learn's re-pin of `@orkestrel/study` and `@orkestrel/ollama` waits for that unit to return.
2. **`cmp-viability`** (`opus`, taking `astra`'s unit; 2 / 3, with a 25-minute solo window): both arms, after § Design's rule is committed.
3. **The pilot recording** (`verifier`; a solo window of about 40 minutes, priced first by a full-scale rehearsal with the model taken out), once the instrument and the census are in: Ollama alone on the six files, for each stratum's yield, the daemon's CPU-only setting, custody, and the control extents.
4. **`cmp-types`** (`opus`; 2 / 4), after the census, the viability rule, and any ruling the census opens. It rules, with its reasons: one multiply opcode per format, or one with a format argument; the memory order, and whether workers still derive every offset from the architecture and limit alone; and whether reading a compressed file against its model's BF16-resident base is a bar or only a stop's trigger.
5. **`cmp-read`** (`builder`; 3 / 6): the reader, the refusals, the decoders, and the fixture encoders (K1, K2).
6. **The fidelity reading** (`verifier`; heavy, not solo): learn decodes each of the six files to F32 and reads the pilot's recordings through today's kernel, for § Design's margin stop. `cmp-kernels`' brief is written after it.
7. **`cmp-kernels`** (`opus`, taking `astra`'s unit; 6 / 10): the multiply per resident format, its dispatch, and its references (K7).
8. **`cmp-layout`** (`opus`; 4 / 8): the layout, the load, and the forward, with BF16 resident (K4, K5, K8). The page harness (carried unit 2) lands before it.
9. **`cmp-identity`** (`builder`; 2 / 4), beside `cmp-layout`, committed after it, through the page harness: the fixtures' digests on every host (K6).
10. **`cmp-files`** (`builder`; 3 / 6), through the page harness: the real files on both hosts, custody, metadata, and the cross-check (K3, K9, K11, K12), and a real consumer streaming a reply through `createAgent` on the 360M `q4_K_M` file.
11. **`cmp-speed`** (`builder` writes, `verifier` runs; 3 / 5, with solo windows), through the seams unit's `scanSlowMeasures`: K13.
12. **The agreement reading:** the seal (`builder`, with K14), the recording (`verifier`; a solo window of 40 to 90 minutes, priced by a rehearsal), learn's answers on all six files committed by digest, then the score (`verifier` and `checker`), for K10.
13. **The guide unit** (`opus`; 2 / 4), then the release chain in a fresh clone as the baseline, then the completion audit with `discovery.ts` (`orkestrel-harden` § Run the round), then one `orkestrel-falsify` round on K1–K15, then the `verifier`'s tree-wide gates by the manifest's script names.

**Spend:** about 40 lane hours, an estimate, with a ceiling of 55. Solo windows stay outside 19:00–21:30 on 2026-11-22, the agent session's run.

## State

- **2026-11-21.**
  - `ROADMAP.md` item 2 closed (`02a6fd9`, `ef0d1fc`, and `e670dcd`); train followed with no source change.
  - Item 2's debrief is `.orkestrel/debrief.md`. It stays open until the scaffold session lands its scaffold rows, on the user's word; the scaffold session was told on 2026-11-21 and holds until then.
- **2026-11-22.**
  - **The user ruled, through the agent session:** learn resumes and starts item 3, re-pinning to `@orkestrel/agent` 0.0.49 when the registry serves it. The scaffold rows aren't landed yet, so § Practices binds learn's units meanwhile.
  - **Re-pins:** `@orkestrel/agent` to `^0.0.49` in learn and train, queued ahead of the agent session's solo window; `@orkestrel/ollama` and `@orkestrel/study` after their re-releases, on the agent session's second message. Learn uses no Ledger API, so 0.0.49's Ledger changes don't reach it.
  - **Absorb:** `research/compressed.md` (`3bc7e94`).
  - **`HTTPSource` moved into `src/core`** (`d6b875b`), with an independent review that passed all seven claims.
  - **The design round** reconciled into § Design (`c3f4bd4`), then a consultation's eleven changes folded in.
  - **`@orkestrel/agent` 0.0.49 adopted** (learn `d38c424`, train `f71c49a`).
  - **The seams unit** (carried unit 3) landed (`2cdd0a6`): `scanSlowMeasures` with planted readings, and the aborted-start leak case with its positive control.
  - **The lane:** the agent session's full run moved to 19:00–21:30 at the user's direction; the day is learn's, apart from its release visits and one announced solo ticket.
  - **The census** (`cmp-census`), read 2026-11-22:
    - **Downloads and identity:** the six SmolLM2 Instruct files came from Ollama's registry with no daemon, each matching its `sha256` name, and a planted wrong digest was refused.
    - **`Q5_0` is in scope,** by § Design's ruling. Both `q4_K_M` files hold it (166 tensors in 135M, 176 in 360M): every `attn_q`, `attn_k`, `attn_output`, `ffn_gate`, and `ffn_up`, and half of `attn_v`.
    - **Format by file:** in every file, `token_embd` is `Q8_0`. `Q4_K` and `Q6_K` appear only in `ffn_down` (`q6_K`: `Q6_K` throughout; `q4_K_M`: mixed), so § Deferred's coverage row stands. The `q8_0` files are `Q8_0` and F32 only.
    - **Nothing else to rule:** no other format outside the list, and no non-finite block scale, in any of the eight files read. No file has an `output.weight`.
    - **Tokenizer and template:** every field equals learn's import of the same model (`gpt2`, `smollm`, 49,152 tokens, 48,900 merges, the special ids, `add_bos_token`, and the template, which compiles and renders the same).
    - **Item 4 fits resident:** `qwen3.5:2b-q4_K_M` 1,933,333,760 bytes (662 MB of it the F16 vision tower), `qwen3.5:4b-q4_K_M` 2,637,625,344 bytes.
  - **The viability probe** (`cmp-viability`), read 2026-11-22 from its rerun solo ticket `cmp-viability-timing-2`. The first ticket's calibration overlapped other load, so its result was withdrawn. The rerun's round filter was fixed in `tmp/probes/cmp-viability/driver.ts` at 09:28, before the rerun began at 09:57.
    - **The quantized arm is adopted on both formats.** At the full-size shape on 15 workers, its time over the F32 arm's is 0.621 at 64 tokens and 0.795 at 1 for `Q8_0`, and 0.426 and 0.456 for `Q4_K`, against bars of 0.707 and 1.043 (calibration spread 0.043).
    - **The filter didn't decide it.** The Orchestrator re-read every round unfiltered: the spread is 0.100, the bars 0.650 and 1.100, and the ratios 0.625 and 0.851 for `Q8_0`, and 0.426 and 0.462 for `Q4_K`. Every one still passes.
    - **The third outcome stays closed.** At 1 token, the quantized arm's time over today's F32 kernel on widened weights is 0.231 for `Q8_0` and 0.170 for `Q4_K`.
    - **Coverage, outside the rule:** at 64 tokens, the probe's quantized `Q4_K` kernel is 1.106 times today's F32 kernel on widened weights, and its `Q8_0` kernel 0.970. The probe's kernels are untuned (one row by four tokens), and `cmp-kernels` may tile further.
    - **Proofs:** 29 cases passed. Each arm is bit-equal to its TypeScript reference on about 1,000 random blocks per format at 1, 4, 5, and 64 tokens; a one-ulp control fails in all 16 cells; the activation quantizers equal llama.cpp's reference functions byte for byte; and the opcode scan finds no relaxed instruction in any probe module.
- **Next action:** the agreement instrument's fix round is running; a consultation on what the quantized arm changes downstream, and on the pilot's sub-sampling rule; then the pilot recording and `cmp-types`.
