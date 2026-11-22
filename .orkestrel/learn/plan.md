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

Reconciled on 2026-11-22 from the design round's two blind lanes, which both returned `DONE`: the subjective lane (`planner`) and the objective lane (`planner` holding `analyst`'s arguments). A read-only consultation (`planner`, 2026-11-22) then tested the reconciliation, and its eleven changes are folded in here. After the viability probe adopted the quantized arm, a second consultation (`planner` on Claude Fable 5.2, 2026-11-22) recommended fifteen changes for what that ruling reaches and for the pilot's rule, all folded in. Where the lanes agree, the plan adopts the shared choice; each divergence is ruled with its reason. The facts behind it are in `research/compressed.md`, and the units' owned files and acceptance criteria are in `designs/compressed.md`.

**Shared, adopted:**
- **Storage.** Each two-dimensional weight matrix stays in kernel memory in its file's format, and the multiply reads it as stored: `Q8_0`, `Q4_K`, and `Q6_K` as the file's block bytes, unrepacked, and `BF16` as 16-bit values. `F16` matrices still widen to F32; one-dimensional tensors (the norm gains) load as F32. The embedding row a token reads is decoded on the calling thread. Widened to F32, item 4's Qwen3.5-2B and 4B can't fit one 4 GiB memory, and decoding is memory-bandwidth bound.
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
- **The multiply's numerics: the quantized arm, adopted by the viability rule** (recorded in `15f8739`). The multiply quantizes its activations as llama.cpp's CPU does: Q8_0 activations for `Q8_0` and `Q5_0` weights, and Q8_K for `Q4_K` and `Q6_K`. It then takes integer dot products on the stored bytes. F32 and `BF16` weights keep F32 activations. The viability probe timed `Q8_0` and `Q4_K`; `Q5_0` and `Q6_K` are adopted by their pairing, untimed, and `cmp-kernels`' bar reads them. The design round's other arm, F32 activations against weights decoded exactly in F32, is § Deferred's fallback. Item 2 passed at 100% of decisive positions while Ollama rounded its activations to BF16 and learn kept F32 (`ggml-cpu.c`, the `GGML_TYPE_BF16` entry).
  - **The price:** the F32 arm's kernels were about 6 lane hours; the quantized arm adds a quantized-activation region, two activation formats, and a quantizer per format, about 3 lane hours more (estimates).
  - **"Equal to llama.cpp" means its reference functions.** The probe's quantizers equal `quantize_row_q8_0_ref` and `quantize_row_q8_K_ref` byte for byte. The build Ollama 0.40.16 runs on this host (llama.cpp `b12177`) differs for Q8_0 only: its AVX2 quantizer rounds ties to even and scales by 127 over the maximum. Its Q8_K paths keep the reference's arithmetic (`research/compressed.md` § The quantizers Ollama 0.40.16 runs on this host). `cmp-types` rules which one learn's quantizers follow.
  - **Fidelity, read twice.**
    - **Before the kernels:** once `cmp-read` lands, learn decodes each file to F32 on load and reads the pilot's recordings through today's kernel, before `cmp-kernels`' brief is written. This reads the decoders and the file pipeline end to end against Ollama, and the size of the activation-quantization effect, which is the F32 arm's margin. A quantized arm paired wrongly would differ from Ollama by about the same noise, roughly 1.4 times at worst (the consultation's argument, unread), so a small F32 margin bounds it. Its planted controls are the one-position shift and one faulted file copy from the pilot; each must exceed the stop.
    - **After the layout:** once `cmp-layout` lands, beside `cmp-identity` and before the seal's recording, learn replays the same pilot recordings through the built kernels. This reading carries the stop for the adopted arm.
    - **The margin** at a position where learn and Ollama disagree is Ollama's top-1 log-probability minus its log-probability of learn's top-1 token; each report states how many positions were read. A margin between 0.35 and 0.5 nat is reported for a look, though no stop fires.
    - **Stop:** a largest margin of 0.5 nat or more opens a design question. Before the kernels, it checks the decoders first (K2, K3), then builds a thin end-to-end prototype of the quantized arm on the worst file (3 to 5 lane hours, an estimate) before `cmp-kernels`' brief.
    - Both readings are developmental: they cost no sealed member and no repair round, and are never reported as agreement evidence.
  - **Speed, the viability probe.** It times both arms per weight, interleaved after an identical-sides calibration, at the cache-resident shapes on one thread and at the full-size logits matrix (the vocabulary by the embedding width) with all 15 workers busy, and states the coverage beside the result. **Rule:** the quantized arm is adopted if, on both `Q8_0` and `Q4_K` at the full-size shape, its time at 64 tokens is at most 0.75 of the F32 arm's by more than the calibration spread, and at 1 token no slower than the F32 arm's by more than the spread. Otherwise the F32 arm stands. **Why 0.75:** the quantized arm's extra mechanism earns its place only if it cuts prefill by at least a quarter, the share item 5's bar against Ollama needs from it. Decode, limited by memory bandwidth, is expected to tie.
  - **A third outcome:** if the chosen arm is slower at 1 token than today's F32 kernel on widened weights at the full-size shape, a design question opens before `cmp-types`.
  - **Accepted on the rerun read unfiltered,** since the rule names no filter; the filtered figures are the probe report's. Two limits stand beside it: both arms were timed at one row by four tokens, and only on Node. The unfiltered `Q8_0` margin at 64 tokens is thin (0.625 against 0.650).
- **`Q5_0` is in scope if the census finds it,** the Orchestrator's call, reported to the user. The design chose SmolLM2's files for the agreement reading because learn runs no Qwen model until item 4; the exit criterion names no SmolLM2 file. llama.cpp falls back from `Q4_K` to `Q5_0` when a row's width isn't a multiple of 256 (`llama-quant.cpp`, `tensor_type_fallback`), and SmolLM2's widths are 576 and 960, so admitting the format those files force keeps the exit criterion where it is. It is a 32-weight block beside `Q8_0`. **Any other format** outside the list, and **any non-finite block scale** (which § Design's refusal would otherwise refuse in a file Ollama runs), opens a ruling before `cmp-types`.
- **Coverage.** If the census confirms the inference, the 4-bit K formats reach the agreement reading only through the feed-forward down matrices; their other matrix kinds are proven by fixtures in item 3 and against Ollama in item 4 (§ Deferred).
- **The census fetches from Ollama's registry,** with no daemon, and checks each blob's SHA-256 against its name; § Practices keeps daemons for the agreement reading.
- **The compressed kernels take one form in both modes,** with no relaxed instruction. Today's F32 fast kernel keeps its `relaxed_madd`.
- **The planted controls,** each planted in a copy of the file, never in learn's source:
  - a flipped exponent bit in the block scales of `blk.0.attn_q.weight`, its extent (one block or every block) fixed by rehearsing it on the pilot before the seal, with the block and the bit fixed in the pilot's brief, and asserted to leave the scale finite and the decoded block changed;
  - the one-position shift;
  - swapped nibbles in each `Q4_K` byte of each `q4_K_M` file, which a correct decoder reads as a nibble-swapping decoder would read the original;
  - the matching fault for `Q6_K` on each `q6_K` file.

  Each must fall below the bar in every stratum it reads, and its value is reported. The control subset's rule is committed with the seal, and each control is paired with the clean reading on the same subset.
- **The pilot** reads item 2's sealed sets, which are developmental, sub-sampled by a rule fixed before the run; the non-ASCII stratum uses only members built under item 2's final clean-prefix rule. It records Ollama alone, for each stratum's yield, and learn's margin readings (above) are separate readings on the same recordings.
  - **The rule, fixed 2026-11-22.** No random draw; membership and order come from the sealed rubrics.
    - **Prose, code, digits, chat, whitespace, and long:** the 16 main members of each, from `studies/agreement/`.
    - **Non-ASCII:** all 20 members of `studies/supplement-2/`, and none of the stratum's main, reserve, or first supplement. That supplement alone was sealed after the clean-prefix rule landed (`250f7b2` at 22:32 on 2026-11-20; `43fd2a8` at 23:49). The rule is a reading rule, and both supplements were authored by the stratum's own construction rule, so "built under" selects by time.
    - **Not drawn:** the reserves, `studies/supplement/`, and `studies/supplement-prose/`.
    - **In all,** 116 prompts on each of the six files, with yield counted as item 2 counts it: decisive positions before Ollama's first merged entry.
  - **Sizing the fresh sets.** For each stratum and file, take the mean m and the standard deviation s of decisive positions a prompt over the n piloted prompts. A stratum's size is the smallest N with N × m − 2 × s × √(N × (1 + N / n)) ≥ 384, the largest over the model's three files. Its main is 384 / m, rounded up; the rest of N is the reserve, drawn in sealed order while the stratum is short. The repair round's reserve is a second draw of N, since it must reach the floor alone. If the non-ASCII size passes what its builder can supply, reporting that stratum short would change K10, and that goes to the user.
  - **The control rehearsal, in the same window.** The clean runs first, then 16 faulted runs on a control subset, the first 4 members of each stratum's draw (28 prompts): the exponent flip at both extents on all six files, the nibble swap on the two `q4_K_M` files, and the `Q6_K` fault on the two `q6_K` files. A prompt is caught when the faulted continuation first differs from the clean one at a decisive position. One block is taken if every stratum of every file catches at least 3 of 4; else every block, on the same test; else the control returns for a ruling. The rehearsal reads Ollama free-running, not learn forced, so the sealed reading still reports each control's value.
  - **Its price:** about 1,144 requests and 22 minutes, an estimate from item 2's speeds with 360M taken as 2.5 times slower; no measurement of this command exists. If it prices over its window, the rehearsal moves to a second ticket rather than shrinking the sample.
- **The seal across six files:** learn's answers on all six files are committed by digest before any score is read, and a sealed reserve is held back for the one repair round the agreement stop allows.
- **The TypeScript references** match the adopted arm: bit-exact with `Math.fround` at each step, for each multiply and each activation quantizer. `BF16` keeps today's reference, exact decoded weights summed in double precision with a stated tolerance.
- **llama.cpp's command line isn't needed for item 3.** The per-token reference and the benchmark's llama.cpp half wait for item 5, where the question goes to the user.

## Claims

- **K1, reading:** the reader admits `Q8_0`, `Q4_K`, and `Q6_K` (and `Q5_0` if admitted) beside `F32`, `F16`, and `BF16`, sizes each tensor by its block geometry, and refuses every other format, a partial block, a truncated tensor, and a non-finite block scale by name with `FORMAT`.
- **K2, decoding:** each format decodes to the values its dequantizer's arithmetic gives, proven on hand-built blocks at even and odd offsets, with three planted mutations (swapped nibbles, `get_scale_min_k4`'s high branch replaced, a `Q6_K` high-bit shift moved) each failing a named test.
- **K3, real-file cross-check:** each quantized tensor of the six files lies within one quantization step of the same model's reference weights, with the bound set from a probe's spread before the test, and a planted nibble swap failing it.
- **K4, residency:** memory holds each matrix in its file's format, its byte count the stored bytes plus alignment.
- **K5, unchanged digests:** with BF16 resident, `PARITY_DIGEST` and `GENERATION_DIGEST` are unchanged in Node and Chromium.
- **K6, strict identity:** each compressed fixture's digests are equal on every host and executor, and a flipped block bit changes them.
- **K7, kernel against reference:** each resident format's multiply (`Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`) and each activation quantizer equals its TypeScript reference bit for bit, a one-ulp change planted in each reference failing; `BF16` keeps today's standard; threaded rows equal serial rows bit for bit.
- **K8, fused against split:** a uniform-format fused multiply equals the same parts split, bit for bit.
- **K9, real files on both hosts:** all six files load, and the real generations write the same tokens on both hosts and executors.
- **K10, agreement:** every stratum of every file meets the bar on the fresh sealed sets, and each planted control fails it.
- **K11, custody:** `backbone.digest` equals the blob the daemon ran, for each file.
- **K12, metadata:** each Ollama file's tokenizer and template fields equal learn's import of the same model, or each difference is listed and ruled.
- **K13, speed:** the bars of § Design, and the recorded benchmark.
- **K14, the Study digest:** the seal's digests come from `@orkestrel/study` (its fixtures and rubric digests), with learn's `computeStudySetDigest` kept beside them. Reworded 2026-11-22: the equality probe found the recipes differ by construction, Study's fixtures digest of item 2's set being `424626bb…` and its rubric digest `b3548f36…` against learn's `3dff45cb…`, and each of Study's digests moves under a one-byte change.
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
| Numerics | The quantized arm, adopted by the viability rule and kept by the ruling on the agreement reading's margins (§ State) | A decisive disagreement, a decisive disagreement the TypeScript reference reproduces, or a built kernel slower than today's kernel at 1 token (that reading is deferred with `cmp-kernels`' bar, § Deferred) |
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
| The F32 arm, as a fallback: F32 activations against weights decoded exactly. At 64 tokens it read 1.575 (`Q8_0`) and 2.604 (`Q4_K`) times today's kernel on widened weights | The Numerics stop fires and its design question rules for it; struck if the first fidelity reading reads 0.5 nat or more |
| `F16` matrices held resident | A fleet file whose F16 matrices pass the memory widened, or a speed reading on one |
| Repacked or tiled decoding. At 64 tokens the probe's quantized kernels read 0.970 (`Q8_0`) and 1.106 (`Q4_K`) times today's kernel on widened weights: at prefill the quantized arm matches today's kernel, so item 5's prefill gap is untouched | The kernel-speed stop fires, or item 5's bar |
| Writing compressed files, a quantizer in the importer (owner: train) | A consumer imports to a compressed file, or train writes one |
| A byte source reading straight into memory, and a streamed load | The memory-and-load stop fires (item 4); it raises `ROADMAP.md` item 10 to the user |
| llama.cpp's command line: the per-token reference and the benchmark's llama.cpp half (owner: the user) | Item 5's benchmark |
| The 4-bit K formats against Ollama on every matrix kind, if the SmolLM2 files hold them only in the feed-forward down matrices | Item 4's agreement reading on Qwen3.5's files |
| SmolLM2-360M-Instruct's three files against Ollama (cut 2026-11-22, the user's deadline) | Item 4's agreement reading, or a defect only a wider row shows |
| `BF16` held resident (cut 2026-11-22). The contract already names it (`THREAD_OPCODES.multiplyBF16`, `ACTIVATION_FORMATS.BF16`, `WeightFormat`'s `BF16`), unreachable today: both executors refuse a `BF16` command (lane B's F3) | Item 4, whose 2B and 4B files need the memory |
| `cmp-kernels`' measured bar: each built kernel at 1 and 64 tokens against today's kernel on widened weights; `Q5_0` and `Q6_K` untimed (cut 2026-11-22; lane A's claim 15) | Item 5's speed bar, or a compressed file decoding slower than its widened base |
| `orkestrel-harden`'s release chain in a fresh clone and its `discovery.ts` completion audit, which § Sequence step 12 named and § Today's plan dropped (cut 2026-11-22; debrief D45) | Learn's next release visit, or the first item that publishes |
| A sealed second draw for the agreement's repair round (cut 2026-11-22; lane A's A2) | A stratum falls short or below the bar, when a repair round would draw fresh |
| Matching Ollama's AVX2 `Q8_0` activation rounding, and the agreement reader's byte match of zero-byte special tokens (the Numerics ruling) | A decisive disagreement, or item 4's files show the same pattern |
| A real compressed file generating in Chromium through the page harness (cut 2026-11-22) | Item 5's browser work |
| K13's speed gates per compressed file, the BF16-resident comparison, and the benchmark against Ollama (cut 2026-11-22) | Item 5's speed bar, which takes the first reading |
| K3's real-file cross-check against the reference weights (cut 2026-11-22) | A decisive disagreement the agreement reading can't explain |
| The yield pilot and both fidelity readings (cut 2026-11-22; the Numerics stop fired and was answered without them) | A decisive disagreement, or a later reading with no recorded yield to size from |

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
- **Folds:** the Orchestrator tags every commit a record cites before a worktree's branch goes.
- **Landing:** `main` takes a contract change only with every consumer it breaks (`AGENTS.md` § Design laws, "Update every consumer in the same change"). A unit whose change leaves a consumer failing commits on a worktree's branch. The branch folds when its format check, lint, type check, and touched projects' tests pass there, and a `verifier` reruns them on the fold in the shared checkout before the commit.

## `ROADMAP.md` items item 3 meets

- **Item 15:** the agreement reading is the next sealed read, so its set takes `@orkestrel/study`'s digest after an equality probe on item 2's sealed set; its three Study defects wait for the next Study pass.
- **Item 10:** not raised. Weights load as a byte copy, and the decoders return fresh arrays. A writer that meets such a need stops and reports, and it goes to the user.
- **Item 8:** not met; no unit edits `FileSource.read`.

## Today's plan (supersedes § Sequence below)

**The user, 2026-11-22, about 11:40:** "That is wildly too long, we need to have this complete by today, I thought we would have before the agent run. Audit your plans, see where we're wasting time, especially that 7 hour one, sounds like you're over doing it, I'm sure of it, we should be working with small models, not full production large models." The Orchestrator's audit cut the plan to what the exit criterion needs, on the smallest model and tiny fixtures:
- **The agreement reading runs on SmolLM2-135M-Instruct's three files only** (`q8_0`, `q6_K`, `q4_K_M`), which hold every admitted format (`Q8_0`, `Q6_K`, `Q4_K`, `Q5_0`). The 360M files go to § Deferred.
- **No pilot run and no fidelity readings.** The fresh set is sized by § Design's formula from item 2's recorded yields on the same model (Ollama's own replies). The formula gave non-ASCII N = 342 (m 4.5, s 7.338, n 20); the stratum is capped at 146 members (86 main, 60 reserve) for the deadline, and reads unread on a file where it stays short of 384 decisive positions, as item 2's did. Every member is recorded at once, one trial per scenario. The planted exponent flip takes every block of `blk.0.attn_q.weight`. The agreement reading reports every disagreement's margin, and the Numerics stop reads it.
- **`cmp-kernels` and `cmp-layout` become one `opus` unit**, `cmp-core`, which promotes the viability probe's bit-exact `Q8_0` and `Q4_K` kernels and their 29 proofs, adds `Q5_0` and `Q6_K`, and lays the weights out resident. It runs beside `cmp-read`, in its own worktree, and merges `cmp-read`'s fold before the embedding-row decoder. No separate measured bar: the probe read the quantized arm at 0.17 to 0.23 of today's kernel at 1 token.
- **BF16 stays widened** (§ Deferred, for item 4's memory); K5 holds by construction.
- **Hosts:** tiny compressed fixtures' strict digests on the serial executor, Node workers, and Chromium workers, through the existing `src:browser` project (K6). The real file in Chromium goes to item 5 with the page harness.
- **Speed (K13), the real-file cross-check (K3):** to § Deferred. The existing gates' code paths are unchanged.
- **Engines:** Sonnet for closed-shape units, Opus for `cmp-core` alone; consultations only for a blocking decision.

**The order, today:**
1. **Now, in parallel:** the agreement instrument's last round, then its commit and the re-pins (main checkout); `cmp-read` (worktree); `cmp-core` (worktree); the contract review (read-only).
2. **After the instrument commits:** `cmp-seal` (`builder`, main checkout): the fresh 135M set drawn and sized, item 15's equality probe, the seal committed and tagged, then Ollama's recording on the three files (a short solo ticket, before 19:00).
3. **The folds:** `cmp-read`'s, then `cmp-core`'s, each gated by a `verifier` in the main checkout.
4. **`cmp-agree`** (`builder` writes, `verifier` runs): learn's answers on the three files on 15 workers, the planted controls (flipped copy, one-position shift, nibble swap on `q4_K_M`, `Q6_K` fault on `q6_K`), custody (K11), K9 on Node, and a consumer reply through `createAgent` on the `q4_K_M` file; then the score (K10, K14).
5. **The close:** the guide pass, one `orkestrel-falsify` round on the kept claims, and the `verifier`'s gates. Lane tickets wait out 19:00–21:30.

## Sequence

Every figure is an estimate in lane hours, with the unit's stop cost after the slash. Each brief carries its charter's lines, passes `brief.ts --check`, states both figures, and names the carried unit it depends on. `designs/compressed.md` holds each unit's owned files, declarations, and acceptance criteria.
1. **Now:** the agreement instrument (carried unit 1), the checkout's one writer, through its re-audit and commit; then learn's re-pin of `@orkestrel/study` and `@orkestrel/ollama`. Beside it, read-only, the pilot's three pricing checks: item 2's recorded request durations summed over the pilot's 116 members, the promoted supplement builder read for whether a fresh non-ASCII draw matches `supplement-2`'s, and each stratum's pool checked for two draws of N.
2. **The pilot recording** (`verifier`; a solo window of about 40 minutes, priced first by a full-scale rehearsal with the model taken out), once the instrument lands: Ollama alone on the six files, by § Design's rule, for each stratum's yield, the daemon's CPU-only setting, custody, and the control rehearsal.
3. **`cmp-types`** (`opus`; 2.75 / 5), after the census and the viability rule, citing the quantizer reading in `research/compressed.md`. It rules, with its reasons: one multiply opcode per format, or one with a format argument; the memory order, and whether workers still derive every offset from the architecture and limit alone; whether reading a compressed file against its model's BF16-resident base is a bar or only a stop's trigger; the quantized-activation region's place in the memory order, counted in bytes and sized from the architecture and limit alone, and whether the calling thread or a worker command quantizes; and the activation format, derived from the weight format by a frozen table, never a second command field, with where Q8_K sits beside `GGUFFormat`. In a worktree cut from `main`, beside the agreement instrument (§ Practices, Landing). It commits the reading contract (`GGUFFormat`, `GGUFTensor`, `BlockLayout`, `GGUF_FORMATS`, the block-geometry table, the ggml type-name table, and the safetensors data-type list), then the execution contract (the rest of its declarations), as separate commits; neither lands on `main` alone. One contract review reads both commits before `cmp-read` launches; a finding lands as a further commit, re-audited on the repaired claim only.
4. **`cmp-read`** (`builder`; 3 / 6): the reader, the refusals, the decoders, and the fixture encoders (K1, K2). On the reading contract's commit, in a worktree. **The reading fold:** the reading contract and `cmp-read` fold into `main` as one change after the instrument's commit and the re-pin, while no writer holds the shared checkout. The execution contract stays a tagged commit, unapplied.
5. **The first fidelity reading** (`verifier`; about 1.5, heavy, not solo): learn decodes each of the six files to F32 and reads the pilot's recordings through today's kernel, with its planted controls, for § Design's margin stop. In the shared checkout, after the reading fold. If its stop fires, the design question's ruling revises the execution contract's commit before `cmp-kernels`. `cmp-kernels`' brief is written after it.
6. **`cmp-kernels`** (`opus`, taking `astra`'s unit; 7 / 11): the multiply per resident format, the activation quantizers, their dispatch, and their references (K7), with its measured bar. The viability probe's 29 cases carry into its tests, and the probe folder stays until then. In a worktree cut from `main` after the first fidelity reading, starting from the execution contract's commit.
7. **`cmp-layout`** (`opus`; 4 / 8): the layout, the load, and the forward, with BF16 resident (K4, K5, K8). The page harness (carried unit 2) lands before it. It follows `cmp-kernels` in the same worktree. **The execution fold:** the execution contract, `cmp-kernels`, and `cmp-layout` fold into `main` as one change, before `cmp-identity`.
8. **`cmp-identity`** (`builder`; 2 / 4), beside `cmp-layout`, committed after it, through the page harness: the fixtures' digests on every host (K6). Beside it, after `cmp-layout`, **the second fidelity reading** (`verifier`; about 1): the pilot's recordings through the built kernels, before the seal's recording.
9. **`cmp-files`** (`builder`; 3 / 6), through the page harness: the real files on both hosts, custody, metadata, and the cross-check (K3, K9, K11, K12), and a real consumer streaming a reply through `createAgent` on the 360M `q4_K_M` file.
10. **`cmp-speed`** (`builder` writes, `verifier` runs; 3 / 5, with solo windows), through the seams unit's `scanSlowMeasures`: K13.
11. **The agreement reading:** the seal (`builder`, with K14), the recording (`verifier`; a solo window of 40 to 90 minutes, priced by a rehearsal), learn's answers on all six files committed by digest, then the score (`verifier` and `checker`), for K10.
12. **The guide unit** (`opus`; 2 / 4), then the release chain in a fresh clone as the baseline, then the completion audit with `discovery.ts` (`orkestrel-harden` § Run the round), then one `orkestrel-falsify` round on K1–K15, then the `verifier`'s tree-wide gates by the manifest's script names.

**Spend:** about 46 lane hours, an estimate: the plan's first 40, about 3 for the quantized arm, and about 3 for the two fidelity readings' additions, `cmp-types`' two rulings, and `cmp-kernels`' bar. The ceiling of 55 holds, the prototype included if the first fidelity reading's stop fires. Solo windows stay outside 19:00–21:30 on 2026-11-22, the agent session's run.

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
  - **The viability probe** (`cmp-viability`), read 2026-11-22 from its rerun solo ticket `cmp-viability-timing-2`. The first ticket's calibration overlapped other load, so its result was withdrawn. The probe fixed its round filter at 09:28, before the rerun began at 09:57; the rerun's command is in the session's roster. The probe sent the rerun's announcement to a substitute session ("Dependents release prep"), because the agent session it was briefed to reach wasn't listed at that moment; the message arrived before the ticket took the lane.
    - **The quantized arm is adopted on both formats.** At the full-size shape on 15 workers, its time over the F32 arm's is 0.621 at 64 tokens and 0.795 at 1 for `Q8_0`, and 0.426 and 0.456 for `Q4_K`, against bars of 0.707 and 1.043 (calibration spread 0.043).
    - **The filter didn't decide it.** The Orchestrator re-read every round unfiltered: the spread is 0.100, the bars 0.650 and 1.100, and the ratios 0.625 and 0.851 for `Q8_0`, and 0.426 and 0.462 for `Q4_K`. Every one still passes.
    - **The third outcome stays closed.** At 1 token, the quantized arm's time over today's F32 kernel on widened weights is 0.231 for `Q8_0` and 0.170 for `Q4_K`.
    - **Coverage, outside the rule:** at 64 tokens, the probe's quantized `Q4_K` kernel is 1.106 times today's F32 kernel on widened weights, and its `Q8_0` kernel 0.970. The probe's kernels are untuned (one row by four tokens), and `cmp-kernels` may tile further.
    - **Proofs:** 29 cases passed. Each arm is bit-equal to its TypeScript reference on about 1,000 random blocks per format at 1, 4, 5, and 64 tokens; a one-ulp control fails in all 16 cells; the activation quantizers equal llama.cpp's reference functions byte for byte; and the opcode scan finds no relaxed instruction in any probe module.
  - **The consultation on what the quantized arm reaches** (`planner` on Claude Fable 5.2): no user decision; fifteen changes, folded into § Design, § Claims (K7), § Stops, § Deferred, § Sequence, and `designs/compressed.md`. The pilot's rule is fixed in § Design before its brief.
  - **The agreement instrument** committed (`c9cccac`) after a re-audit and a closure check; its proof over item 2's recordings reads a committed replay. **Re-pin** to `@orkestrel/ollama` 0.0.46 and `@orkestrel/study` 0.0.30 (`d18eb14`).
  - **The cut plan** (§ Today's plan, the user's direction): the seal `5236d2d` (tagged `cmp-seal-135m`), the reading fold `549dd99` (`cmp-read-fold`), the core fold `edeb608` (`cmp-core-fold`), the agreement reading `ea7b511` and its guide pass `dcb9953`.
  - **K10, agreement:** 100% at every decisive position in all 21 file-and-stratum cells (388 to 663 decisive positions each; non-ASCII 608 to 663, none unread); every planted control below the bar (the one-position shift at most 5.61%, the exponent flip at most 98.20%, the `Q4_K` nibble swap 0.00%, the `Q6_K` fault at most 31.96%); K9, K11, and a `createAgent` reply on the `q4_K_M` file.
  - **K12** stands on the census's reading above (every tokenizer and template field equal); no unit re-read it (lane A's A1).
  - **The Numerics ruling.** The agreement reading's two non-decisive margins past 0.5 nat (0.516 on `q6_K`, 0.523 on `q4_K_M`) fired the stop. A diagnostic (`cmp-numerics`) read the 15 flagged positions on both arms: at 4, both margins among them, an F32 copy of the same weights picks Ollama's top token where the quantized arm doesn't, each at a position learn rates within 0.294 nat; at 9, both arms pick the same token outside Ollama's five, 6 of them tokens ending inside a UTF-8 character (which Ollama merges into its next entry and so can't list), 2 `<|im_end|>` against a zero-byte entry, and 1 whole token (` ne`, `q8_0` `sealed-055`@0; the fix round's re-audit, R2). The design question is answered: the quantized arm stays. The F32 arm would remove the near-tie flips and keep 9 of the 15 differences, at 1.6 to 2.6 times the prefill time; no position is decisive. The follow-ups are in § Deferred.
  - **The falsify round:** lane A (Claude Opus 5.5) confirmed claims 1, 2, 9, 10, 11, and 12, and broke 15 (a cut with no deferral row, now recorded); lane B (Claude Sonnet 5.5) confirmed 3, 4, 5, 7, 8, 13, and 14, and broke 6 (the `Q8_0` activation quantizer against its reference at finite extremes past 8.33e6 and below 3.7e-37). Rulings: K7 reads over finite activations, since a NaN or infinite activation means the forward has already failed; K15 reads as `ROADMAP.md` item 10 does, a function filling an array its caller passed, since kernels write their own WebAssembly memory as they always have. Lane B's F4, the TypeScript-reference forward differing from the compiled one in `attend` and the F32 multiply, predates item 3 and is recorded only. The fix round (`cmp-fix`) repairs K7's finite extremes, the alignment proof (F1), the resident-scale proof, and the aborted-signal leak (F2), and corrects the guide's deferral rows.
  - **The fix round** (`4622b14`) passed its re-audit (`cmp-fix-reaudit`, Claude Opus 5.5: all six repaired claims confirmed under mutation, 46 integration digests fresh in Node and Chromium). Its three findings below the bar were fixed in the close commit: the aborted-signal case now asserts a delayed marker the stopped child never writes, failing under the re-audit's mutation; the shared picks' count reads 6, 2, and 1; the pilot and fidelity row carries its trigger.
  - **The closing gates** at `4622b14`, a `verifier`: format, lint, `npm run check`, build, `npm test` (src 1,020, policy 178, config 586, setup 124, guides 32), and studies (102), each exit 0. The close commit's own checks (format, lint, check, studies, guides) exit 0.
  - **Train followed** with no source change: pinned to a tarball of learn's tree (uncommitted in train, as before), its check, `test:src` (197), and guide check exit 0.
- **2026-11-22, the close.** `ROADMAP.md` item 3 closed: learn reads Ollama's compressed GGUF files and agrees with Ollama on them, at 100% of every decisive position in every stratum of SmolLM2-135M-Instruct's `q8_0`, `q6_K`, and `q4_K_M` files, with every planted control below the bar. Its deferrals sit in `guides/learn.md` § Deferred and limits and on `ROADMAP.md` items 4 and 5.
- **Next action:** item 3's debrief, then this folder re-aimed at item 4 (`tenets.md`), on the user's word.
