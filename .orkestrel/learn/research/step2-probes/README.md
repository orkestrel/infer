# Step 2's probes: outcomes fixed before each run

Each probe of `designs/both-hosts.md` § 4 writes its outcomes before any of its tickets runs
(`tmp/units/s2-probes-protocol.md`), and the Orchestrator commits them here first, so each outcome
is fixed before a result exists. A probe's readings are recorded here when it returns `PROBE-READ`.

| Probe | Outcomes | SHA-256 of the drafted file | Committed before |
| --- | --- | --- | --- |
| `s2-adapter` | `s2-adapter-outcomes.md` | `f9fbe7739a54bd49d9ce0f97410342c1f02b519593b28a24afb647339d78fb9b` | its first ticket |
| `s2-relay` | `s2-relay-outcomes.md` | `ccefd47d877421fd8f19dfbd0b6263d352b00cf0e7a254ae9fcdaa58026dc0fc` | its first ticket |
| `s2-yield` | `s2-yield-outcomes.md` | `ac0e8dfd6c33c3a0edba4d6f4c39ba6bb3383e2558bbdb3f78d011717f0b5fd2` | its first ticket; its ticket 3 runs as an ordinary ticket, since a price claims nothing |
| `s2-seam` | `s2-seam-outcomes.md` | `00b573f7f759c478ee6ea9a7b23942bc071860d7cd3f5cac1bc21a431039a037` | its first ticket; its timing ticket runs as an ordinary ticket, its timings read under shared load; risk 3's timing sits in `s2-unpack`, as the briefs place it |
| `s2-baseline` | `s2-baseline-outcomes.md` | `136d650d1e149570821a656985c63974e992185b5c88ad06d7cd18bd6097124c` | its first ticket; its daemon store's model copies in its folder admitted by the Orchestrator, removed after its last ticket; ticket 6 runs `--solo` with the peer sessions told first |
| `s2-tile` | `s2-tile-outcomes.md`, its two home paths redacted to `<home>/` | `a6cb5f4584ecdf46f2c0fd32214b4daac7728f256feb9116b2f51a521616e314` (as drafted) | its first ticket; its tickets run as ordinary heavy tickets, which share the host with light tickets alone, its interleaved arms and identical side reading the spread |
| `s2-unpack` | `s2-unpack-outcomes.md` | `7176ecc473b78489a455d0e0a6a7e6acca0da2a10335b1d4268dc2021683fe1d` (as drafted) | its first ticket; its timing ticket runs as an ordinary heavy ticket, on a hardware adapter only |
| `s2-encoder` (a build unit, its readings fixed as a probe's) | `s2-encoder-outcomes.md`, its home paths redacted to `<home>/` | `bc58a17b0e81188e0d9792398a12b66d28584575ac2d4e7d91b655378a86ed00` (as drafted) | its first ticket; its factor tickets run as ordinary heavy tickets, interleaved, an identical side reading the spread |
| `s2-thread` (a build unit, its readings fixed as a probe's) | `s2-thread-outcomes.md`, its home path redacted to `<home>/` | `b3d46f3dd50cfd8df368efb5ccd494de783856a095bbaaa82c8d8dbe803ee9c1` (as drafted) | its first reading's ticket; the throughput row `--solo` with the peers told, its control reading a loss |
| `s2-context` (a build unit, its readings fixed as a probe's) | `s2-context-outcomes.md` | `1f5c38e37d563804c9dbbd1ace1f8139df216c15fb9760cab0c93343d538cdc0` (as drafted) | its first reading's ticket; ruled before any reading: with `chunk` on, chunked prefill's gate is the caches' digest, the committed `HYBRID_MEMORY_DIGEST` staying the unchunked forward's gate |
| `s2-harness` (a build unit, its readings fixed as a probe's) | `s2-harness-outcomes.md` | `96ec391fb4417304ff15a56bc254ba5119c8b9febe09cba79bb4e5d6224f4e03` | its H1 ticket, the first that reads a row; its design ruled after Fable's review (`s2-harness-review`, ten changes); FT `--solo` with the peers told. Amended 2026-11-30 before the load row ran: a cached second load counts range requests for the file's bytes, every range but `createHTTPSource`'s one-byte size probe |
| `s2-read-cases` (the pass's missing instruments) | `s2-read-cases-outcomes.md` | `e040c99752880c1c8a1f4a487c86463ec126ed394e803e0aaa1aa2a12e98820c` | its first timing ticket; the floors' three runs per file `--solo` with the peers told |
| `s2-read` (step 2's one pass) | `s2-read-outcomes.md`, drafted by the `planner` consultation `s2-read-plan` | (drafted in the consultation's report, committed whole) | its ticket 1; 25 tickets, 10 ordinary and 15 in one solo window; tickets 21 to 25 read the cases `s2-read-cases` adds, their titles amended in before the pass |
| `s2-submit` (a build unit, its readings fixed as a probe's) | `s2-submit-outcomes.md`, its home paths redacted to `<home>/` | `b49fe1678f28650f07ae4925f5691b6afe0a14c91fc4a641405fa194657db0ae` (as drafted) | its first reading's ticket; P9 and its control `--solo` with the peers told; P7 and P8 in the harness's page move to `s2-harness`'s H1 re-read after the fold |
| `s2-harness` H1d (an investigation after H1's stop) | `s2-harness-h1d-outcomes.md` | `a2fecff66bf03c17d4ae4ede99a54096079fd101c5529eded41c3ab0691d2651` | its one ticket; H1 stays read as a stop; no arm is a timing claim |
| `s2-draft-trim` (a build unit, its readings fixed as a probe's) | `s2-draft-trim-outcomes.md`, its home path redacted to `<home>/` | `d368c9ef83010ba1242d2355bec89b9d42917dd9a35e9c0f2565f831ffb35180` (as drafted) | its first reading's ticket; ruled before any reading: candidate 4 (lazy verify rows) dropped, since it needs a seam operation the brief refuses and the measured head prices it as a loss at the moon prompt's acceptance; candidate 2 dropped, no trim inside the owned files; claim 6's two solo tickets `--solo` with the peers told. Amended 2026-11-30: the base build moves to `20171cb` before any reading, and, after `-14r` refused itself before any part was read, the copy-read count takes block 0's round check |
| `s2-thread-probe` | `s2-thread-probe-outcomes.md`, its home paths redacted to `<home>/` | `8badb19ecb9edb7270b20a1770cdcf9d93a9e8877a257b020198c8452c0435c2` (as drafted) | its first ticket; the timing `--solo` with the peers told; it runs on the main checkout's source, the files it drives unchanged at `s2-pool`'s `703f475`; a post-result amendment (2026-11-29, after ticket 2's control failed in round 0 on the process's first-load cost): one untimed warm-up backbone load before round 0, no threshold or control changed |
| `s2-pool` (a build unit, its readings fixed as a probe's) | `s2-pool-outcomes.md`, its home path redacted to `<home>/` | `b90fc1c95b97d01580c6c0c00d4932087a01b65b354145f8c8727aaf588219a1` (as drafted) | its first reading's ticket; row 3, calling threads, not drafted and its reading unfixed until the follow-on unit's own outcomes |
| `s2-draft-parts` | `s2-draft-parts-outcomes.md`, its home paths redacted to `<home>/` | `1512ea39b745c1a236aa3001a05bb7dec8c3d12f39dc099785f904a81b82b9f0` (as drafted) | its first ticket; one change of command form ruled before any run, no threshold moving: its tickets run Vitest by its JavaScript entry, `node node_modules/vitest/vitest.mjs run`, in place of `npx vitest run`, since the lane starts commands with no shell; the reading is `--solo` with the peers told |
| `s2-encoder`, brief 3 (its one tuning step) | `s2-encoder-outcomes-2.md` | `a7708f31383ef05b4312501fe66f2d0120b28963a13f4b4cd111a2c111034497` (as drafted) | its ticket 22; the bar stays 2.13, ticket 10's 1.86 recorded as read |
| `s2-cache` (a build unit, its readings fixed as a probe's) | `s2-cache-outcomes.md` | `0aaea93b32b7f24204cf7b81a5b45b5e7d76451570dc23e2961d7592c20d9f2a` (as drafted) | its first reading's ticket (its 9th); the cache stop halts the unit on any partial or corrupt read |
| `s2-rounding` (a build unit, its readings fixed as a probe's) | `s2-rounding-outcomes.md` | `01c31ad0a2d8b8cae1e90b87f9ae058c3eda4c442ce5e82c535718b9fb2934e9` (as drafted) | its first reading's ticket (its 7th); its row tickets run as ordinary heavy tickets, one per file, arm, and part, joined by scenario id |
| `s2-unpack`, brief 2 | `s2-unpack-outcomes-2.md` | (not recorded) | its brief was sent |
| `s2-unpack`, brief 4 | `s2-unpack-outcomes-4.md` | (not recorded) | its run |
| `s2-gpu`, ticket 11 (the placeholder block's timing) | `s2-gpu-11-outcomes.md` | (not recorded) | its ticket |

## `s2-adapter`, read (2026-11-29)

Both routes, Playwright's Chromium 159 and the system Edge 158, headless with no launch flag, give
WebGPU a hardware adapter: the integrated Intel UHD Graphics 630 (`intel`, `gen-9`), not the host's
NVIDIA GeForce GTX 1660 SUPER, and a `high-performance` request returns the same Intel adapter.
`maxBufferSize` 2,147,483,648, `maxStorageBufferBindingSize` 2,147,483,644, `shader-f16` present,
`subgroups` absent. The 270,172,160-byte buffer matches whole and split at WebGPU's default binding
limit. IndexedDB and the Cache API each hold 811,843,520 bytes with equal digests (quota about
10.7 GB). All three controls fail as they must. Journals `tmp/units/s2-adapter-1` and `-2`.

**Brief 2's outcomes, fixed before it was sent** (`tmp/units/s2-adapter-brief-2.md`): on
Playwright's Chromium, a bare launch (the control, which must return Intel), then
`--force_high_performance_gpu`, then `--use-webgpu-power-preference=force-high-performance`, then
`--use-angle=d3d11` with the first, stopping at the first that returns the NVIDIA card.
- **A setting returns the NVIDIA card:** claim 4 can read on the discrete card through the
  probe-local config; the harness needs that setting in its own config, which may be a scaffold
  change, since `configs/browsers.ts` is scaffold-owned.
- **No setting does:** claim 4 reads on the Intel adapter here, and which card a consumer's browser
  picks is outside learn.

**Brief 2, read** (2026-11-29, journal `tmp/units/s2-adapter-4`): **a setting returns the NVIDIA
card.** On Playwright's Chromium, `--force_high_performance_gpu`, set in the probe's own config
alone, gives a hardware `nvidia` `turing` adapter for both a plain and a `high-performance` request,
with brief 1's limits and three more features (`subgroups`, `subgroup-size-control`,
`atomic-vec2u-min-max`). The bare control returns Intel again. The other two settings weren't
launched, by the brief's stop-at-first rule. So claim 4 reads on the discrete card, and the
harness's browser config must carry the switch; `s2-harness` rules where it lives, since
`configs/browsers.ts` is scaffold-owned. Every later graphics probe runs with the switch.

## `s2-seam`, read (2026-11-29, journals `tmp/units/s2-seam-1` and `-2`)

**Chains with one readback**, on the NVIDIA card. A 64 × 256 F32 multiply over 4 rows, a residual
add, and an RMS norm ran as three compute passes in one submission, read back once, each within its
bound fixed from the CPU chain's values before any device value existed: the largest ratio of gap to
bound was 0.0046 for the multiply and 0.0019 for the normed rows end to end. The split arm, a
readback between passes, matched element for element. The control, the weight transposed, landed
the multiply at ratio 9,721 and the normed rows at 6,324, with the add and norm alone inside their
bounds. Timings from an ordinary heavy ticket: an empty submission's median 0.170 ms, an empty
4-byte readback's 3.065 ms, the whole chain's 3.44 ms. So the forward seam of R1 is buildable: one
call encodes the forward, submits once, and reads back once. A stray copy of the reading the probe
wrote at learn's root, untracked and byte-equal to its folder's copy, was removed by the
Orchestrator.

## `s2-unpack`, read (2026-11-29, journals `tmp/units/s2-unpack-1` and `-2`)

**Every format decodes bit for bit on both cards.** BF16 (512 elements), `Q8_0` (512), `Q5_0`
(512), `Q4_K` (2,048), and `Q6_K` (2,048) decoded in WGSL equal `widenTensor`'s decode on the NVIDIA
card and the Intel one, scales subnormal, zero, negative zero, negative, and largest finite
included; WGSL reads bytes out of 32-bit words, and `unpack2x16float` matched the integer half
widening on all 63,490 non-NaN half patterns. Both controls failed in their own block alone: the
`Q4_K` nibble swap at its 240 predicted elements, the `Q8_0` scale flip at its 32. No fallback
adapter exists on either route, so claim 2's second hardware family here is the Intel card.

**The timing reads behind at both row counts,** on the NVIDIA card, a placeholder `Q8_0` matrix of
248,320 × 1,024 in one binding against learn's WebAssembly kernel on 15 workers in the same page,
interleaved, both arms' products within their bounds: at 1 row 18.68 ms against 9.81 ms, at 64 rows
838.66 ms against 170.60 ms. The probe's first kernel reads one byte at a time and synchronizes its
workgroup six times per 8 rows: about 14 GB/s at 1 row, readback included. By the committed table,
this opens a kernel question before claim 4 reads; brief 2 reads it in a probe first.

**Brief 2's outcomes, fixed before it was sent** (`tmp/units/s2-unpack-brief-2.md`): the 1-row
time split into the multiply alone (`timestamp-query`) and the readback alone, then one faster
`Q8_0` kernel against brief 1's kernel and the WebAssembly arm, interleaved, at 1 and 64 rows.
- **Ahead at 1 row:** claim 4 stays readable; `s2-wgsl` promotes this kernel.
- **Ahead at 64 rows only:** prefill can beat the workers and decode can't yet; claim 4's decode
  half is at risk, and `s2-wgsl` carries the 1-row question.
- **Behind at both, the multiply alone ahead:** the readback costs the time; the one-readback seam
  answers it, and the next check is a whole forward's readback.
- **Behind at both, the multiply alone behind:** a design question for `s2-wgsl` before it builds.
- **Control:** the faster kernel with one block's scale flipped fails the product bound in that row
  alone.

**Brief 2, read** (2026-11-29, journal `tmp/units/s2-unpack-3`, bound per brief 3 at each entry's
own depth): **ahead at 64 rows only.** Medians on the NVIDIA card, readback included:

| Rows | Brief 1's kernel | Faster kernel | Its multiply alone | Readback alone | WebAssembly, 15 workers |
| --- | --- | --- | --- | --- | --- |
| 1 | 18.47 ms | 16.47 ms | 13.76 ms | 3.77 ms | 10.84 ms |
| 64 | 853.39 ms | 62.77 ms | 24.31 ms | 38.74 ms | 174.72 ms |

At 1 row the multiply itself costs the time: the vector entry reads the 270 MB matrix at about
20 GB/s, against a memory rate the probe recalls as 336 GB/s (unverified). At 64 rows the tiled
entry is 33 times brief 1's kernel and 2.8 times ahead of the workers, and its 63.6 MB readback
outweighs its multiply. Products within each entry's own bound on all 248,320 rows (largest ratios
0.0266 and 0.0213; 0.0286 and 0.0335 against `γ(40) × M`); the control failed in row 124,161 alone
at both counts; calibration held. So prefill can beat the workers and decode can't yet, and claim
4's decode half is at risk until a 1-row kernel does better; brief 4 reads one in the probe first.

**Brief 4's outcomes, fixed before it was sent** (`tmp/units/s2-unpack-brief-4.md`): one `Q8_0`
kernel shaped for a matrix-vector product (contiguous loads per workgroup, a `subgroups` reduction
where present, a repack of the device copy at upload admitted), read on the NVIDIA card against
brief 2's vector entry and the WebAssembly arm, interleaved, at 1 row.
- **Ahead at 1 row:** claim 4's decode half stays readable; `s2-wgsl` promotes this kernel for rows
  below 8.
- **Its multiply alone ahead, its whole run not:** the readback decides 1 row; the one-readback seam
  answers it, and the next check is a whole forward's time.
- **Behind:** claim 4's decode half becomes a design question for `s2-wgsl`; prefill stays on the
  tiled entry.
- **Control:** one block's scale bit toggled in the device's copy fails the full check in that row
  alone.

**Brief 4, read** (2026-11-29, journal `tmp/units/s2-unpack-4`): **its multiply alone ahead, its
whole run not.** The decode kernel (the matrix repacked once at upload into aligned code and scale
arrays, 8 rows a workgroup and 32 lanes a row reading 512 contiguous bytes per load, registers only,
a two-stage workgroup reduction) at 1 row: multiply alone 7.01 ms, about 38.5 GB/s, against brief
2's vector entry's 13.57; whole run 10.05 ms against the WebAssembly arm's 9.78, level; readback
alone 3.54 ms. At 4 rows its multiply grows to 25.56 ms, so per-row work sets its time, and it trails
the workers there. Products within `γ(19) × M` on all 248,320 rows (largest ratio 0.0325); the
control failed in row 124,161 alone at both counts; calibration held; the repack took 323 ms on the
host and 291 ms to upload, once at load. By the committed outcome, the readback decides 1 row, the
one-readback seam answers it, and the next check is a whole forward's time. `s2-wgsl` takes this
kernel's shape for decode and brief 2's tiled entry for prefill, and carries rows 2 to 7 and the
memory rate (about a tenth of the card's, as the probe recalls it): the probe's lead is each lane
rereading its activations from storage, which staging them in workgroup memory would test.

## `s2-tile`, read (2026-11-29, journals `tmp/units/s2-tile-1` and `-2`)

**Bit-equal and faster, over the 1.2 bar.** Learn's strict vision attention with its queries tiled
16 at a time, each key and value row read once per tile, in learn's own kernel module with only the
attention body swapped and run by learn's own executor: 0 differing elements at 1,020, 4,080 (six
passes), and 8,160 patches (four); learn's own repeats equal the reference too. The control, the
window one row short, differed in 3,133,343 of 3,133,440 elements. Interleaved medians, ordinary
heavy tickets: 7,725 ms against 3,623 ms at 4,080 (factor 2.13, per round 1.87 to 2.36 against the
identical side's largest ratio of 1.53), and 32,635 ms against 13,711 ms at 8,160 (2.38). The
tiled copy used about half the processor time. Claim 8's factor is fixed at **2.13**, read as a ratio
against learn's own pass under one load; the 16,320-patch block prices at about 51 s against 108.4
s, and a large encode at roughly 15.5 minutes against about 27. The promoted pass dispatches one
tile at a time, so it should only do better.

## `s2-baseline`, tickets 1 to 5, read (2026-11-29, journals `tmp/units/s2-baseline-1` to `-5`)

- **The rehearsal:** every request well formed with no daemon, every planted fault refused.
- **The forward's profile** (Qwen3.5-0.8B `q8_0`, 48 tokens, 15 workers, 20.9 tokens a second under
  the profiler): the kernel threads spend 89.0% of their self time in `multiplyQ8_0`, then `recur`
  2.4%; the calling thread waits on kernels 79.8% of its time, `computeTopK` 5.4%. The planted
  function read in its place (a post-result rewrite of its body, the control's rule unchanged).
- **The judge's profile** (20 calls, depth 12): median 734 ms under the profiler; `multiplyQ8_0`
  85.1% of kernel time; the calling thread's `writeNormedRows` 4.5%, `quantizeQ8_0` 3.6%.
- **The draft's prompt:** `verify` costs 2.29 times one `predict` on a 19-token prompt and 2.88 on 256
  tokens, the identical arms' spread containing 1, so the draft's prompt in one forward is a ranked
  tuning candidate.
- **The pool** (four requests, 108 tokens): one backbone on 15 workers 17.9 and 18.2 tokens a
  second; two backbones (8 and 7 workers) on one calling thread 16.8 and 19.2, unread by the fixed
  outcomes; two backbones on two calling threads 21.1 and 24.5, 1.18 and 1.35 times one. Resident
  growth about 1.94 GB for one 0.8B backbone and 3.68 GB for two. The control, two requests forced
  onto one backbone, read 5.74 and 4.53 times as long. So a pool gains throughput only when each
  backbone runs on its own calling thread.

## `s2-baseline`, ticket 6, the solo first reading (2026-11-29, journal `tmp/units/s2-baseline-6-2`)

**The first reading, fixed before any tuning (claims 5 to 7):** learn against a dedicated CPU-only
Ollama daemon (port 11449, `size_vram` 0 in all six readings), interleaved, 5 paired rounds, the
median ratio of learn's time to Ollama's with its range:

| Reading | Qwen3.5-0.8B `q8_0` | SmolLM2-135M-Instruct `q8_0` |
| --- | --- | --- |
| Prefill, 256 tokens | 2.20 (1.86 to 2.67) | 2.67 (2.28 to 3.35) |
| Decode, three sealed draft prompts | 1.45, 1.51, 1.54 | 3.50, 3.23, 3.46 (two unheld) |
| Decode with the draft, learn's | 1.64, 1.33, 1.35 | not run |
| Median rates, learn against Ollama | prefill 114 against 249, decode 21 to 22 against 32 to 34 tokens a second | prefill 396 against 1,043, decode 50 to 53 against 173 to 175 |

- **Calibration:** learn against itself held on every Qwen3.5 measure and on SmolLM2's prefill, but
  not on SmolLM2's moon and 12×12 decode (0.91 to 0.98) or its moon first token, so those ratios are
  approximate. The planted difference, one worker against 15, read 1.36 to 1.43 times slower on
  decode, above the calibration's spread: 15 workers buy SmolLM2-135M little.
- **The bar (about 3 times):** Qwen3.5-0.8B meets it on decode and prefill; SmolLM2-135M meets it on
  prefill and misses it on decode, about 3.2 to 3.5.
- **The draft (claim 6):** learn's drafted generation took 1.27, 1.04, and 1.59 times the plain one,
  tokens equal in every round; the 12×12 prompt was slowest though all 8 proposals were accepted.
- **The judge (claim 7):** depth 12, three repeats, medians 565, 691, and 618 ms; the reading is the
  slowest, **691 ms**, against 450 ms.
- **First-token time:** SmolLM2 70 to 90 ms against Ollama's 29 to 33; Qwen3.5's Ollama side
  reloaded when the draft setting changed, so its ratio isn't read.
- Post-result change: the first run failed at Ollama listing an untagged name as `:latest`; the
  probe tagged the names and reran once, no outcome or control changed.

So the tuning unit (`s2-cpu-speed`) aims at the `Q8_0` multiply, the draft's prompt in one forward,
and SmolLM2-135M's per-token overhead, and claim 7 needs about 35% off the judge call.

## `s2-relay`, read (2026-11-29, journals `tmp/units/s2-relay-1` and `-2`)

**Every row as declared.** On the tiny chat base, in Node through the page end's `fetch` with no
socket, `createRelay` over learn's provider and `createRelayProvider` gave the direct reply exactly,
seeded, for one turn (21 prompt tokens, 12 generated) and for three with no thinking (49 and 12).
The control, a page system message without `accept`, failed the hop with `422` naming `messages[0]`
and no upstream call; admitted, it gave the direct reply. Page tools got `422`; a body of 1,048,576
bytes got `413` with an empty body, one byte fewer `200`; learn's `LearnError` reached the page only
as `relay provider failed`, after a `200`. The comparison's control read different prompts and
seeds as different; an unseeded pair differed. For the harness: keep the seed; the page can't see
learn's refusal code across the hop, and a `413` carries no reason, so the page checks what it can
before sending and knows the cap; learn's provider with no chat format refuses tools, and base64
images spend the cap fast, so the server sets `limit`.

## `s2-yield`, read (2026-11-29, journals `tmp/units/s2-yield-1` to `-5`)

**The yield:** about a third of each file's positions are close, Ollama's top two under 1 nat
apart, from committed rows alone: SmolLM2-135M `q8_0` 1,744 of 4,891, `q6_K` 1,647 of 4,712,
`q4_K_M` 1,530 of 4,700, Qwen3.5-0.8B `q8_0` 1,757 of 5,776, Qwen3.5-4B `q4_K_M` 275 of 916; every
replay digest and stratum count matched its pin.

**The arms:** the AVX2 copy (ties to even, scale `127 / max`) and learn's reference quantizer give
the hand-built ties as written beforehand, and on one real prompt per file the AVX2 rounding changes
activation codes on all four files run forward: 30, 27, 50, and 27 codes, across 25, 22, 40, and 26
rows. `q6_K` and `q4_K_M` reach it through their `Q8_0` and `Q5_0` matrices, so no file is ruled
out, against the probe's own phase A guess. Each choice alone changes codes. The control arm, both
choices off, equalled learn, and learn equalled the compiled kernel's bytes. Whether any logit or
pick moves is unread. The source copied is llama.cpp `b12177`, Ollama 0.40.16's build; whether the
function differs at `b12734` is unread.

**The price:** about 49 minutes for `s2-rounding`'s full reading (three F32, three quantized, and
three AVX2 arms), extrapolated from two scenarios per file in an ordinary heavy ticket; no arm fits
one 290 s ticket, so each splits by stratum. Reading the AVX2 verdict on the scenarios that hold the
13 picks and the two margins alone should cost far less, unpriced. A post-result change: ticket 1's
one case took a 60 s timeout after it passed the 5 s default, its counts already printed.

## `s2-encoder`, read (2026-11-29 and 2026-11-30, journals `tmp/units/s2-encoder-1` to `-10`, `-11` to `-21`, and `-32` to `-40`)

Claim 8 was read against its outcomes file. Tickets 1 to 10 ran on 2026-11-29 on the merged tree:
the format, lint, and type checks, `policy` 188, `src:core` 1,654 short only the barrel's 8 names,
`src:server` 96, `setup` 178, and `service:ollama` `images.test.ts` 25. Ticket 10, the strict factor
at 4,080 patches, read 1.86 against the 2.13 bar (learn's own pass 6,112 ms median, the tiled pass
3,280 ms, per round 1.71 to 2.11, the identical side's spread 1.12), every bit held and the control
differing in 783,355 of 783,360 elements: outcome 4, below the bar, a stop. The Orchestrator ruled one
tuning step (the brief 3 section covers it).

On 2026-11-30, after the user's ruling on the second miss, brief 4 restored the 15-worker candidate
(`76776c0`). Tickets 22 to 29 passed again, and ticket 31 read the strict factor at 4,080 patches at
3.52 (7,701 ms over 2,189 ms), every per-round ratio 2.93 to 4.08 against the bar's 2.13 and past the
identical sides' spread of 1.40 (journal `tmp/units/s2-encoder-40`). Tickets 11 to 21 then read:
claim 8 met. Strict speedup over learn's own pass: 3.52 at 4,080 patches and 3.38 at 8,160; fast
3.45 and 3.27, every round past the identical sides' spread (1.40 strict, 1.46 fast). Every pass was
bit-equal in both modes at 1,020, 4,080, and 8,160 patches, and all 33 real images were bit-equal in
both modes. The window control differed in 783,355 of 783,360 elements, the planted one-bit control
read 1, and the mutation (the window one row short) failed 10 cases and passed restored. A
16,320-patch block prices at about 32.1 s strict (from 108.4) and 32.9 s fast (from 107.4).

Receipts: outcomes committed before the first ticket (`6454fb9`), the folded unit `4903ec7`, its gate
`tmp/units/s2-encoder-gate-1` to `-15`, and the probe folder `tmp/probes/s2-encoder/`. No amendment to
the outcomes file.

## `s2-thread`, read (2026-11-30)

Claim 13's third row read **`gain`**. Row 6, `--solo` with the peers told (147.1 s, exit 0): two
pooled backbones over `ThreadForward` (8 and 7 kernel workers) served `s2-baseline`'s pool workload at
21.57 and 24.15 tokens a second, against one backbone on 15 workers at 18.83 and 17.96, then 20.11 and
19.88. The ratios were 1.17 and 1.21, past `1 + spread` (1.048 and 1.011) in both rounds, every arm's
tokens equal. The control, two requests forced onto one backbone, read 0.19 in both rounds, against
at most 0.5. Rows 1 to 5 held on both tiny bases, and each control failed at its own assertion and
passed restored (22 of 22). Observations: a thread backbone starts in about 6 s, and the stop's latency
is 83 ms.

Receipts: outcomes committed before any reading (`e9cc399`), the folded unit `3c73a20`, its gate
`tmp/units/s2-thread-gate-1` to `-16`, and `tmp/probes/s2-thread-build/out/throughput.json`. No
amendment to the outcomes file.

## `s2-context`, read (2026-11-29)

All four rows hold. Row 1, off by default: every committed strict digest unchanged (`src:core` 1,672,
`src:server` 96), and a generation without a shift ends with `context` at the limit. Row 2, chunked
prefill: chunks of 1, 5, and 7 rows give one pass's cache, states, and logits bit for bit on both tiny
bases, `HYBRID_MEMORY_DIGEST` unchanged unchunked and the caches' digest held chunked, as ruled. Row 3,
Llama's shift against Ollama 0.40.19 on a dedicated daemon (`size_vram` 0): the counting prompt with
`num_keep` 4 matched all 290 tokens, 64 past the shift (with `num_keep` 1 too); the fruits prompt was
refused and the story prompt void. Row 4, Qwen3.5's cut to 14 kept tokens: a cold backbone's tokens
and the first step's logits bit for bit. Controls: row 2's chunk fault after its one fix failed at
`readings`; row 4's failed at the tokens; row 3's passed mutated on the `num_keep` 4 candidate, as the
rehearsal predicted, and after the fix named before the rerun (the `num_keep` 1 candidate deciding)
failed 51 tokens past the shift at an Ollama margin of 7.38 nats; each passed restored. Observations:
Qwen3.5's re-prefill of 131 kept rows took 1,204 ms against 44 to 47 ms a normal step, and a pass's
activations are 236.1 MB at 2,048 rows and 15.7 MB at 128 on the 0.8B shape.

Receipts: outcomes committed before any reading (`fbe0723`), the folded unit `1a79830`, and its gate
`tmp/units/s2-context-gate-1` to `-15`. Ruled before any reading, as the table's row states: with
`chunk` on, chunked prefill's gate is the caches' digest. No dated amendment in the outcomes file.

## `s2-harness`, read (2026-11-30, journals `tmp/units/s2-harness-1` to `-84`)

**H1** (`s2-harness-10b`, exit 1) first read as a **stop**: in the page `openHarnessPage` launches, the
0.8B control-subset read's first forward was refused at its readback. The H1d section and the
diagnostics it names follow from that stop, and the defect was the graphics forward's single
submission (the `s2-submit` section). **H1's re-read** after `s2-submit`'s fold (`-55`, 119 s)
**holds**: the switched page reads NVIDIA Turing and the unswitched Intel Gen 9, neither a fallback;
both are isolated with 15 workers; the 35 s evaluation returned at 35.0 s; load 39.4 s and read
37.7 s, 0.92 and 1.01 of `s2-gpu`'s. Ruling 1 stands with no scaffold file.

**Claim 14 on tiny files** holds, 7 of 7 rows through the main-checkout probe config (`-48`): load,
relay, system, tools, cap, error, and hand-off. M2 (the unseeded provider), M3 (the byte count), and M4
(the flipped hand-off) each failed their row at its own assertion and passed restored, and M1 (the
cache) failed the byte count and passed restored. **The rehearsal** runs: the selection control listed
exactly the four rehearsal cases, agreement over 197 scenarios in 18.5 s, speed over 5 rounds in
2.0 s, judge over 123 calls in 0.6 s, and the CPU arm 234 rows in 2.4 s. **FT** (`-52`, `--solo`) read
the **5-run band inside** (0.870 to 1.086 at 5 paired runs, 0.808 to 1.139 at 15), so 5 runs are kept
and `FIRST_FLOOR` is 0.85. Every arm ran whole on the real file (`-61` to `-70`), the full pass priced
at about 41 minutes. The CPU judge at depth 12 read 553.5 ms in an ordinary ticket, and SmolLM2-135M's
one prefill ratio read 3.10 against 3, one round with no claim.

Receipts: outcomes committed before H1 (`35fc561`), the folded unit `0de2ae8`, and the gates
`tmp/units/s2-harness-gate-4`, `-4b`, and `tmp/units/s2-harness-gate-2-1` to `-7`. The first gate's
`npm run build` crashed twice with a Windows access violation (exit 3221225477) on a value import of
`@orkestrel/agent` in `configs/commands.ts`; the fix moved the import inside the relay command, and the
second gate passed with the build.

Amendment, **2026-11-30, after a result** (ticket 3, journal `tmp/units/s2-harness-22`, landed on the
committed outcomes in `20171cb`): `createHTTPSource`'s one-byte size probe comes with every source, so
the load row's cached second load counts range requests for the file's bytes alone. The load row had
not run.

## `s2-read-cases`, read (2026-11-30, journals `tmp/units/s2-read-cases-1` to `-15b`)

The smoke outcomes passed (`-1` to `-9`): claim 6's timing, 18 runs with tokens equal, one round
reading 0.970, 0.856, and 0.883; claim 8's first-token row, the daemon stopped and its port free, the
model on the CPU, the 640 × 480 grid, and each round's three prompt counts 329, 2 rounds in 126.4 s;
claim 18, three files at 256 tokens a run, one run reading 53.4, 50.8, and 50.2 tokens a second. One
image round, a warning and no reading, read learn's first token at 24.5 s against Ollama's 2.0 s.

The floors came from three solo runs per file (`-10` to `-12`, the peers told, the host 44 to 56%
busy): `q8_0` 45, `q6_K` 51, and `q4_K_M` 40 tokens a second, each the slowest ticket's lowest run
rounded down. Every band was usable, `q4_K_M` narrowly (40.86 against 0.8 × 50.42). The floors are
committed in `COMPRESSED_FLOORS`.

Receipts: outcomes committed before the first timing ticket (`f2c4941`), the folded unit `9e946c9`, and
its gate `tmp/units/s2-read-cases-gate-1` to `-7`. No amendment to this outcomes file; the cap
amendment of 2026-11-30 for ticket 22 (450 s, `8a78532`) is on `s2-read`'s.

## `s2-read`, read (2026-11-30, journals `tmp/units/s2-read-1` to `-25`, `-12b`, `-12c`, `-13b`, and `s2-read-greedy-6`)

Step 2's one pass, by claim. The unit's report is copied at `s2-read-report.md` in this folder. Tree:
tickets 1 to 7b ran at `dd98b73`, tickets 8 to 10 at `848238a`, and the solo window at `3ed7c93`, clean
throughout. The resident `ollama` processes, the user's desktop app, were left alone, and no
`llama-server` was resident.

- **Claim 14, tiny files** (ticket 1): **pass**, 7 of 7.
- **Claim 3** (tickets 2b, 3, 4b, 5b, 6b, 7b, 7c): **pass**. The control subset read 100% in every
  stratum with its one-position shift under the bar, the planted exponent flip read under the bar, both
  halves of the sealed set read (99 and 98 scenarios), and over both halves every stratum read 100%.
  Ticket 7b's greedy reply **missed** and is recorded as read; the repaired instrument's ticket 7c
  (70.7 s, NVIDIA Turing, not a fallback) **passed**, the graphics reply equal to the CPU's before
  each prompt's first non-decisive position (3, 0, and 16 positions).
- **Claim 4** (ticket 19, solo): **miss inside the spread** on decode 2. Prefill read 2.304 against a
  highest identical side of 1.489, decode 0 read 1.253 against 1.118, and decode 1 read 1.199 against
  1.121, each a pass; decode 2 read 1.2312 against 1.2349. To the Orchestrator for its tuning unit.
- **Claim 5** (tickets 11, 12, 12b, 12c, and 13b): **unread** as written. Qwen3.5-0.8B **passed**
  (ticket 11: prefill 2.357; decodes 1.506, 1.548, and 1.465; drafted 1.308, 1.434, and 1.390;
  identical sides 1.005, 0.993, and 1.000). SmolLM2-135M-Instruct's prefill row reads **unread**:
  ticket 12 and its same-settings re-read 12c were both refused on an identical-sides band that
  excludes 1 (ticket 12's third band 0.922 to 0.965, 12c's third 0.824 to 0.993; the void prefill
  medians 2.49 and 2.831). **After its repair** (`0074f49`, the identical sides read on prefill, the
  measure the bar holds, by the amendment on `s2-read-rule`), ticket `12d` (85.8 s, solo) **passed**:
  prefill 2.404 (1.911 to 4.165) against 3; the prefill identical sides 1.018 (0.991 to 1.032); the
  one-worker prefill control 5.624 (3.838 to 5.796), every round apart; the decodes 3.379, 3.368, and
  3.096, recorded with no bar, their identical sides holding 1 (0.858 to 1.066, 0.953 to 1.050, 0.955
  to 1.030) and their one-worker controls apart; host busy 0.336. So claim 5 passes on both models. The first-token case (13b) **passed**: 46.68 tokens a second against 35.7,
  prefill 3,459.6 ms against 3,826, and first token 136.4 ms against 133.1.
- **Claim 6** (tickets 9 and 21): **pass**. `Drafter` 8 of 8 with its controls; drafted over plain
  0.960, 0.863, and 0.927, tokens equal.
- **Claim 7** (tickets 14 to 18): **pass** on the page. Ticket 18's depth-12 p50s were 160.8, 158.7,
  and 159.9 ms against 450, and depth 24 (316.8, 316.1, and 317.6 ms) held the control. Calibration
  (14) read 83.7 ms and a p50 of 131.3 ms at the limit. The CPU (15 to 17) is recorded at 548.5, 558.0,
  and 593.7 ms, with no bar.
- **Claim 8** (tickets 10 and 22): the image path **passed** 30 of 30; the first-token row **missed
  outside the spread**: median 11.703 (11.555 to 12.034), identical sides 0.990 (0.961 to 1.002),
  learn's median 24,661 ms against Ollama's about 2,122 ms, prompt counts 329. To the user, who ruled
  that performance at a reasonable time settles; after the one exact fix (`s2-gelu`, `fcf9d27`), ticket
  `22b` (154.3 s, solo) read **11.70 down to 4.251** (3.359 to 4.523, every round over 3, so a miss
  outside the spread by the row's names), learn's median 9,329.8 ms (8,963.4 to 9,738.6) against
  Ollama's 1,981.8 to 2,899.5 ms by round, the identical sides 1.004 (0.975 to 1.076), prompt counts
  329 and 330, host busy 0.509. **Settled as read** by the user's ruling, with no further tuning.
- **Claim 18** (tickets 8, 20, and 23 to 25): the compressed page **passed**, each SmolLM2 file's CPU
  tokens equal to Node's strict tokens. The kernel row **read**, every row present, while the case's own
  ordering assertion failed on the graphics F32 (3.895 ms at 64 tokens against 4.060 at 1) and
  `Q5_0` rows (4.010 against 4.035). The file gates **passed**: 50.57 against 45, 52.61 against 51,
  and 50.50 against 40 tokens a second.

**Brief slips** (the Orchestrator's): the brief's selections joined suite titles with a space and
collected nothing, so tickets 2 and 4 to 7 reran on the case title (`-2b`, `-4b` to `-7b`),
ticket 13 reran as 13b on a pattern that matches the ` > ` separator, and tickets 18 and 19 took their
case titles alone before they ran; ticket 12b's selection, taken from a journal that records no command line,
collected nothing and reran as 12c on the case title. None of those empty collections counts.

Receipts: outcomes committed before any reading (`52f7273`) and the amendments below; commits
`26b0c6f` (the greedy repair), `848238a`, `d688a5f`, `aabc470`, `3ed7c93`, and `0027bcc`.
Amendments: **2026-11-30, before any reading**, ticket 22's cap is 450 s; **2026-11-30, after a result**
(ticket 7b), the greedy reply reads both halves through the same fixed-length `predict` loop, re-read
as 7c; **2026-11-30, after a result** (ticket 12), a refused reading stops its ticket, not the solo
window, and is read once more at the window's end.

## `s2-submit`, read (2026-11-30, journals `tmp/units/s2-submit-1` to `-17`, `-P9c`, `-P9d`, `-T1` to `-T16`)

The split graphics forward. **P2 to P6 and the loss case held** on both routes, P3's row passes within
bound and unequal in bits (largest gap 2.6e-5), recorded, and mutations 1 to 4 each failed their own
rows and passed restored. At `chunk` 128, **P7a** returned `qwen-016`'s 1,713-row `predict` on
the NVIDIA card in 14 passes of 289.5 to 630.9 ms, its `chunk` 512 control reading passes of 1,303 to
2,116 ms, and **P8a** returned on the Intel card in passes of 2.0 to 4.7 s: outcome 1, `FORWARD_CHUNK`
128 stands. **P9** (ticket 17, `--solo`) **missed** its bar: the 303-row prefill read 817.3 ms split
against 762.8 whole, +7.1% against 5%, the identical sides 0.1 ms apart; the one-row step held, and
ticket 18, the control, did not run.

**P9c** (`--solo`) read outcome 2: one pass of rows in 24 one-block submissions differed by −9.9 ms,
so the cost rides on passes of rows, and nothing was built. **P9d** read outcome 1: +22.3 ms (2.9%)
under the 38 ms bar, so the `taper` rule was built (`chunk` 320, `taper` 1280). The `taper`
build's mutations 1, 2, and 5 each failed their predicted set and passed restored. At the defaults
**P7a** read 1,713 rows in 9 passes, the worst 795.2 ms under the 1 s bar, its `chunk` 512 control
reading five passes of 1 s or more; **P8a** returned on the Intel card in 9 passes of 5.7 to 6.5 s, so
the defaults stand; **P9** (T15, `--solo`) **held** at −1.0% against the 5% bar and the one-row step
held, its `chunk` 8 control (T16) reading +440%.

Receipts: outcomes committed before any reading (`c7440dd`), the folded unit `4f5c0ac`, its review
(`tmp/units/s2-submit-review-pass.md`: claim 9 broken, repaired in `f84565a`, journals
`tmp/units/s2-submit-R0` to `-R11`), and the gates `tmp/units/s2-submit-gate-1` to `-15` and
`tmp/units/s2-submit-repair-gate-1` to `-9b`. Amendments: **2026-11-30, after a result** (P9),
P9c's confirming ticket and the `budget` build, on Fable's ruling; **2026-11-30, after a result**
(P9c outcome 2), the `budget` build lapses and P9d decides the `taper` rule. No bar moved.

## `s2-harness` H1d, read (2026-11-30, journals `tmp/units/s2-harness-11` and `-11b`)

**Outcome 3, B fails too** (`-11b`, 124.6 s; `-11` was the light lane's exit 69): every page, under
either launcher, was isolated, `nvidia` `turing`, not a fallback adapter, with 15 workers. Arm A, the
tiny bases, read all 4 cases within bound (largest ratio 0.0028). Arm B, the real file in a Playwright
page, and arm C, the reference, were both refused at the readback after about 51.5 s. So the failure
follows the file, the page document, or the code, not the launcher.

The diagnostics after it, each with outcomes fixed first in the ledger: **H1e** (`s2-harness-12`)
outcome 1, `s2-gpu`'s own read passes, so the harness's page side fails; **H1f** (`-13b`) outcome 2,
both fresh harness-page arms fail; **H1g** (`-14b`) named the fault, a lost device
(`DXGI_ERROR_DEVICE_HUNG`); **H1h** (`-15` and `-16b`) outcome 1: `qwen-016`'s 1,713-row
`predict` took 6,000.4 ms in `s2-gpu`'s page and never returned in the harness page, a defect in
`GraphicsForward`'s one submission per forward, repaired by `s2-submit`.

Receipts: outcomes committed before the run (`d67b2f0`). No amendment. H1 stays read as a stop, and no
arm is a timing claim.

## `s2-draft-trim`, read (2026-11-30, journals `tmp/units/s2-draft-trim-1` to `-18`)

The checks passed (`-1` to `-13`), and M1, M2, and M3 each failed their own case alone and passed
restored. `-14r` **refused** its own reading on the copy-read count, before any part was read. The
parts (`-14b` fast, `-15` strict): **both candidates kept**. Candidate 1, the round's delta-state
copy, fell from 4.9–6.2 ms to 2.2–2.6 ms a steady round; candidate 3, the drafter's bookkeeping, fell
from 1.2–1.8 ms to 0.02–0.05 ms, and at length from 6.8–7.4 ms to under 0.09 ms. Neither moved up, the
controls held, and tokens were equal. **Claim 6** (`-17`, fast, `--solo`): drafted over plain,
unsalted, moon 0.955, week 0.864, and 12 × 12 0.864, each a **pass** with tokens equal. Salted, beside
the verdict: week 0.848 and 12 × 12 0.892 passes, moon 1.0024 a miss outside the spread. Strict
(`-18`, `--solo`): unsalted 0.977, 0.895, and 0.927 passes; salted week 0.902 and 12 × 12 0.928
passes and moon 1.047, a miss inside the spread.

Receipts: outcomes committed before any reading (`a9ac7ca`), the folded unit `b004cb8`, its gate
`tmp/units/s2-draft-trim-gate-1` to `-12`, and `tmp/probes/s2-draft-trim/`. Amendments:
**2026-11-30, before any reading**, the base build moves to `20171cb`; **2026-11-30, after a result**
(`-14r`), the copy-read count takes block 0's round check, and the fast reading reran under a new
suffix.

## `s2-thread-probe`, read (2026-11-29, journals `tmp/units/s2-thread-probe-1`, `-2`, and `-2b`)

Ticket 1: **viable** (7,601 ms). Every forward's strict `predict` through the worker equals the serial
backbone's bits, the process's threads rise 8 more for the 9-worker forward than the 1-worker one and
fall by those 8 at `terminate()`, and every control held. Ticket 2: **unread**, its control failing in
round 0 (the pair run in turn reading 1.20). Ticket 2b, on the amended instrument: **unread** again, the
control failing in round 1 (1.04) where round 0's held (0.90); the ratios 1.28 and 1.32 with tokens
equal. The Orchestrator ruled on the evidence to build `s2-thread`; the probe's timing stays unread by
its committed rule.

Receipts: outcomes committed before the first ticket (`dc6620c`), `tmp/probes/s2-thread/out/`.
Amendment, **2026-11-29, after ticket 2's control failed in round 0**: one untimed warm-up backbone load
before round 0, no threshold or control changed.

## `s2-pool`, read (2026-11-29)

**Rows 1 and 2 hold.** Row 1, leases: concurrent strict generations each draw a lone backbone's tokens,
no double lease, an abort releases, and a `THREAD` backbone is destroyed and replaced. Row 2, slots: a
conversation's next turn forwards only the rows past its slot on both families, tokens equal to a cold
backbone's, and the least-recently-used policy, the one-slot default, and the refusals pass. The five
controls each failed mutated and passed restored; the wrong slot failed earlier than its outcomes line
names, at the forward-call list, and the Orchestrator ruled that the control holds. **Row 3**, calling
threads, was not drafted here; `s2-thread` reads it.

Receipts: outcomes committed before any reading (`d5da6bc`), the folded unit `e863529`, and its gate,
whose first `test:guides` run failed one case for a missing guide fence and passed after the fix. No
amendment.

## `s2-draft-parts`, read (2026-11-29)

The solo reading (`-2`, `--solo`, 252.7 s, every control passing): **A, no cost defect, does not
hold** (the drafter under 0.71 T everywhere, the fast verify pass 1.78 to 1.90 T against Ollama's 1.64
to 1.75); **B, trims alone can meet the claim, holds** (19.7 to 19.8% of a fast round outside kernel
commands, 28.7 to 29.5% strict); **C, the compact head has room, does not hold** (14.7 to 16.1%);
**D, read the lazy rows on both arms, holds**, narrowly in fast (the 3-row head 1.36 times the
1-row). c is about equal on both engines, and drafted over plain read 1.05, 0.90, and 0.79 in learn's
fast mode against Ollama's 1.01, 0.89, and 0.79.

Rehearsals: `-1b` failed its cut control on three plain steps ending a run, an instrument fault;
`-1c` failed four planted-delay controls on a host slowdown; `-1d` passed every control.

Receipts: outcomes committed before the first run (`f5c96f3`), `tmp/probes/s2-draft-parts/`.
Amendments, **2026-11-29**, recorded in the probe's `amendments.md`: the `draw` ends at the
generation's end mark, and each delay is planted in every other round of its run and compared with that
run's unplanted rounds.

## `s2-encoder`, brief 3, read (2026-11-29)

The one tuning step, candidate 1 (all 15 workers, one dispatch for the whole pass). Tickets 22 to 28
passed (`src:core` 1,678 with only the barrel's 8 names short). Ticket 29, the bit check: bit-equal in
both modes at 1,020 and 4,080 patches, the control differing. Ticket 30: **outcome 3, not kept**. The
candidate read 1.58 over the one-tile pass at the median, per round 1.26 to 1.79, against a spread of
1.32, so round 4 fell inside it, and the source was rewritten back (`ff53105`); candidate over learn's
own pass 3.02 at the median, recorded. Ticket 31 and brief 1's tickets 11 to 21 did not run:
`FACTOR-MISSED`, the decision going to the user. Candidate 2 is untried. The user ruled to restore the
candidate and read claim 8's final bar, with ticket 30's keep check alone waived (the `s2-encoder`
section records that reading).

Receipts: outcomes committed before ticket 22 (`99fabd8`), the miss recorded in `1f9580f`, and
`tmp/probes/s2-encoder/tune-strict-4080.json`. No amendment to the outcomes file.

## `s2-cache`, read (2026-11-29)

**Claim 11 holds on every row** in Chromium, 33 cases: a second load sends 0 of the first load's 9
requests with equal digests; a planted abort before the 4th request leaves 3 pieces and no entry, and
the next load fetches 9 and digests equal; a corrupted byte is refused with `SOURCE` naming piece 4
with no upstream request; cleared stores fetch again. **Claim 12 holds**: 12 load events over the tiny
base, never decreasing, the size once and last, a token event before each yield with and without a
drafter, and throwing listeners reaching `error`; its control failed at `loads.calls` and passed
restored. **The 0.8B round trip** read 13 requests then 0, both digests `889ea3b9…`.

A defect found and fixed in ticket 9: `@orkestrel/indexeddb`'s `get` and `remove` read an array
argument as a list of keys. Every failure before it was a refusal, so the cache stop didn't apply, and
the missing-piece control, which had passed by removing nothing, plants its removal.

Receipts: outcomes committed before any reading (`56f2f9c`), the folded unit `0e2b2e1`, and its gate.
No amendment.

## `s2-rounding`, read (2026-11-30, journals `tmp/units/s2-rounding-1` to `-38`)

**Read so far.** Block 1 (tickets 1 to 10, worktree head `aa1b379`). **Claim 17:** the controls held
(by bytes the outside picks are item 3's 13, the margins 0.516 and 0.523), and **the 13 outside picks
become 9**, four matching Ollama's lone zero-byte alternative (two `<|im_end|>` and two lone bytes),
which corrects the guide's line that tokens ending inside a character can't be listed. **Claim 16:**
under the AVX2 rounding, applied by mutation and restored with the digest proven, **9 of the 15 flagged
positions move**. The block's report reads both margins and 6 outside picks on `q4_K_M` moving onto
Ollama's top token, and one `q8_0` pick changing to another token still outside; the ledger's row reads
all 9 as moving onto Ollama's top token, and names the margins and the 6 picks. Across 362 positions 24
picks change, 17 toward Ollama's token, 6 away, 1 between two tokens that don't match (the block's
report), and none decisive. By the outcomes this was a design question, and Fable's review
ruled learn's rounding stays sealed, the choice remaining the user's. **The amendment's 4B check**
(`-4b-2`, 137.0 s): under the AVX2 arm `qwen4b-012` position 2 holds its pick, so the Deferred row on
matching Ollama's AVX2 rounding closes on both triggers.

**Claim 15's rows** are read in tickets 11 to 27, each journal showing its one selected case passing
(journals `tmp/units/s2-rounding-11` to `-27`, with the passing run of tickets 15 to 18 and 23 to 26 in
the `-2` journal): the quantized and decoded arms of `q8_0` and `q6_K` (parts `short`, `long1`, `long2`,
and `flipped`) and the quantized arm of `q4_K_M`, part `short`. No score from them is read: the
figures case reads the rows after their digests are committed.

**The 4B check's numbers** (the probe's `fourb-learn.json` and `fourb-avx2.json`, 192 rows each, not
committed as fixtures, so recorded here): at `qwen4b-012` position 2, Ollama picks a newline at
-0.834 with a space and backquote third at -1.967; learn picks the space and backquote at -0.045 with
the newline at -4.002, and under the AVX2 arm at -0.028 with the newline third at -4.881. Positions
0, 1, and 3 agree in both arms. The AVX2 arm's tally reads 1 position at learn's original pick and 0
at its own; learn's reads 0 and 2.

**Claim 15, read** (tickets 28 to 38, worktree head `59d75bd`): every scenario of every row ticket read
with no harness fault; tickets 31 to 34 each ran on their second try after the lane ended a first run
as light (exit 69). The join (35) and figures (36) read the committed rows, and the tracked test
`tests/services/ollama/fidelity.test.ts` (37) reads them clean, 24 of 24.

| File | Arms differ at | Decoded agrees with Ollama there | Quantized agrees there | Neither | Decisive |
| --- | --- | --- | --- | --- | --- |
| `q8_0` | 120 | 69 | 49 | 2 | 0 |
| `q6_K` | 156 | 81 | 68 | 7 | 0 |
| `q4_K_M` | 145 | 72 | 56 | 17 | 0 |

- **The outcome:** "activation quantization isn't needed for the bar": the decoded arm agrees at every
  decisive position in every stratum of all three files, as the quantized arm does, and no difference
  sits at a decisive position. The two margins past 0.5 nat (`q6_K` `sealed-157` at 4 and `q4_K_M`
  `sealed-135` at 19) are among the positions where the decoded arm agrees with Ollama.
- **The controls:** each joined quantized arm's digest equals item 3's pin, so no sealed digest moved;
  both clean arms read every scenario; the planted exponent flip reads below the bar on the decoded arm
  in every stratum (76.32% to 98.99%) and below its clean reading.
- **Time per token, an observation under shared load:** the quantized arm 5.1 to 7.0 ms; the decoded arm
  8.1 to 8.6 ms on the `short` parts and 5.1 to 7.1 ms on the others.
- **Claims 16 and 17 from committed data:** the tracked test re-derives the recount (13 outside picks
  become 9) and the AVX2 counts (9 of the 15 flagged positions move, none decisive) from the committed
  fixtures `rounding{Q8,Q6K,Q4KM}.json`.

Receipts: outcomes committed before any reading (`edfca88`), `tmp/units/s2-rounding-block1.md`, the
worktree's commits `2eb4bc5`, `c644536`, `6503810`, `c3c6ee1` (the nine fixtures and their pins, before
any score), `59d75bd` (the figure pins), and `e7d9e70` (its merge of `main` at `6766b8b`), folded into
`main` as one commit. Amendment, **2026-11-30, before its ticket**: the 4B miss under the AVX2 arm.

## `s2-gpu`, ticket 11, read (2026-11-29, journal `tmp/units/s2-gpu-11`)

**Fits:** the clean arm's forced-read price is 27.2 s, at most the 150 s bar, on the NVIDIA card
(`tmp/probes/s2-gpu/price-nvidia-turing.json`; the faulted arm 21.1 s, the control subset 44.0 s, and
the full sealed set 253.6 s, the scaled load 21.9 s). The ledger's `s2-gpu` row reads the unit's
ordinary ticket's forced read at 37.2 s, 1.37 times that price. No amendment.

## `s2-image-stages`, read (2026-11-30, journal `tmp/units/s2-image-stages-1`)

An investigation after claim 8's first-token row missed outside its spread, so it claims nothing and
had no outcomes to fix. Its probe, `tmp/probes/s2-image-stages/stages.test.ts`, loads Qwen3.5-0.8B
`q8_0` and its projector as `readLoadedImageArm` does (the fast mode, 15 Node workers each), takes the
sealed `images-004` request, and times each stage of the path apart on an emptied cache, one warm
round and 3 timed rounds, with a text-only control of the same row count. One `--solo` ticket, exit 0,
123.5 s.

| Stage | Median of rounds 1 to 3 (ms) |
| --- | --- |
| The image's Base64 and pixel decode | 61.6 |
| Preparation to the 640 × 480 grid | 211.6 |
| **`encoder.encode`, 1,200 patches** | **21,836.5** |
| The image sequence's build | 0.4 |
| The first token over the image sequence, 329 rows | 2,525.0 |
| The first token over a text sequence, 329 rows (the control) | 2,777.2 |

So the encoder holds about 22 of the row's 24.7 s, and the first token over the image sequence costs no
more than over text of the same length. The encoder's tuning unit read only its attention, 2,189 ms at
4,080 synthetic patches in the strict mode (`s2-encoder`'s ticket 31), so most of the encode lies
outside what that unit timed, or the real path doesn't take its tuned pass; `s2-encoder-profile` reads
which.

## `s2-encoder-profile`, read (2026-11-30, journal `tmp/units/s2-encoder-profile-1`)

An investigation, claiming nothing: one warm encode of the sealed image, then two encodes under Node's
`--cpu-prof`, by `s2-baseline`'s method (`tmp/probes/s2-encoder-profile/`, its ranking in
`out/rank.json`). Marker functions bound the window to the two timed encodes, 47,526 ms; the planted
500 ms function read 500 ms outside it. One `--solo` ticket, exit 0, 80.5 s. The encodes read 23,684 and
23,839 ms under the profiler, 21,836 ms unprofiled.

- **The calling thread holds the time.** `roundHalf` 52.7% and `computeGELU` 22.4% of the window, with
  `#activate`'s own loop 4.5%: the GELU, one element at a time in TypeScript, takes about 19.2 s of each
  encode. Then `wait` on the workers 9.2%, `writeLayerNormRows` 4.6%, and `#shift`'s bias adds 2.1%.
- **The workers mostly wait:** 91.4% of their 712.9 thread-seconds in `serveThread`. Of the busy time,
  `attendTile` 44.7% (about 1.4 s of wall time an encode), the `F32` `multiply` 35.8%, and `wasm-to-js`
  19.4% (inferred to be the fast kernel's imported `Math.exp`, `src/core/kernels/Kernel.ts:273`).
- **The real path takes the tuned attention:** `Encoder.#encode` calls `executor.attend`
  (`src/core/encoders/Encoder.ts:189`), which dispatches `attendTile` in tiles of up to 16 patches
  (`src/core/executors/ThreadExecutor.ts:152-162`), as `s2-encoder`'s fold `4903ec7` built it.
- **The projector:** 12 blocks, width 768, 12 heads, MLP width 3,072, merge 2, projection 1,024. Its
  attention, MLP, and merger weights are `BF16`, widened to `F32` at load
  (`src/core/helpers.ts:11068-11071`), so every projection runs the `F32` multiply on the workers.
- **Why the GELU costs so much:** `computeGELU` (`src/core/helpers.ts:11466`) reproduces the entry of
  ggml's `ggml_table_gelu_f16`, a function of the input's half-precision value alone between
  `-GELU_LIMIT` and `GELU_LIMIT`, and `roundHalf` (`:7744`) finds that value through `Math.log2` and
  powers of two. A 1,200-patch encode evaluates it 44.2 million times (1,200 × 3,072 × 12).

## `s2-gelu`, read (2026-11-30, journals `tmp/units/s2-gelu-1` to `-19`, gates `s2-gelu-gate-1` to `-11`)

Claim 8's one exact fix, by the user's ruling. The encoder's `#activate` reads its GELU from a table of
every half-precision input: `narrowHalf` turns a single-precision value's bits into its half-precision
bits, ties to even; `buildGELUTable` fills 65,536 entries from `computeGELU` itself, one table per
encoder (about 27 ms to build); `computeTableGELU` keeps `computeGELU`'s two limit branches and reads the
table. Folded as `fcf9d27`.

- **A premise corrected by its test:** the brief's entry `computeGELU(widenHalf(h))` fails at exactly
  ±10, where an input just inside the limit rounds to ±10 and the tanh form gives -0 while
  `computeGELU(-10)` takes its limit branch and gives +0. The first test run caught it (1 case, 3
  inputs); the ±10 entries come from a value inside the limit that rounds to ±10.
- **Equality:** the table path and `narrowHalf` equal `computeGELU` and `roundHalf(Math.fround(·))` by
  `Object.is` on 256,036 inputs (every half-precision value, every midpoint and its two single-precision
  neighbours in both signs, ±10 and their neighbours, both zeros, NaN with payloads, subnormals, the
  largest single-precision values). A mutation of the tie rule to ties away from zero failed 2 cases,
  one with 31,744 mismatches; restored, all passed.
- **The encoder's bytes unchanged:** 34 encodes (the sealed `images-004` image and 33 real images) in
  each mode read the same digests before and after (`tmp/probes/s2-gelu/digests-{before,after}-{strict,fast}.json`).
- **Speed, the stages probe solo:** the 1,200-patch encode 6,042.1 ms against 21,836.5 before; decode
  62.3, preparation 212.0, the sequence's build 0.4, the first token over the image sequence 3,044.8 ms
  and over the text control 3,042.5 ms (both about 265 ms above the earlier reading, so a host
  difference, not the change). The strict digest ticket dropped from 176.1 s to 53.3 s.
