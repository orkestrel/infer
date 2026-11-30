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
