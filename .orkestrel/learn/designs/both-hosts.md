# Step 2: both hosts at full strength, one harness (`ROADMAP.md` item 5, train item 1)

The design for `plan.md` § Sequence step 2. Step 2 is a large change, so its design ran as one
round of two lanes on one brief, in clean contexts, blind to each other (scaffold
`.agents/orchestration.md` § Size gate), on 2026-11-29:
- **Lane S,** the subjective lane: `planner` on Claude Fable 5.2 (`s2-design`).
- **Lane O,** the objective lane: `planner` holding `analyst`'s design arguments on Claude Opus 5.5
  (`s2-design-analyst`), since the Astra route was dark.

The Orchestrator reconciled them. Each ruling is marked `R1` to `R13` in § 7. The step 1 designs
(`designs/qwen35.md`, `designs/qwen35-finish.md`) stand, and this one moves none of their sealed
digests.

Terms:
- **WebGPU and WGSL:** the browser's graphics-processor interface and its shader language.
- **Adapter:** the graphics device WebGPU reports. A *hardware* adapter is a real graphics
  processor. A *fallback* adapter runs WGSL on the CPU, so it can prove correctness but not speed.
- **Forward seam:** one asynchronous interface that runs a whole forward pass (every block, the
  final norm, the logits) and saves or restores the delta blocks' state. The CPU implements it with
  today's mixers and executor, and the graphics path with one command submission and one readback.
- **Ticket:** one command run through the shared execution lane. An ordinary ticket is capped at
  five minutes; a *solo* ticket runs alone because it reads a timing (`plan.md` § Practices).
- **Interleaved:** two arms alternated in one run under one host load (scaffold
  `.claude/rules/quality.md` § Performance).
- **Harness:** the one instrument that runs a model on the server, in a page, or both, and takes
  every number in one pass (`ROADMAP.md` item 5).
- **Relay:** `@orkestrel/agent`'s `createRelay` and `createRelayProvider`, the hop that lets a page
  drive a provider that runs on a server.
- **Decisive position:** a position where Ollama's top choice leads by at least 1 nat.

## 1. What step 2 claims

Each claim names its failing control and reads on tiny files unless it names a real one. No
committed strict digest moves (`plan.md` § Stops).

1. **The forward seam keeps the CPU's bits** (O). With the forward behind the seam, these read
   unchanged in Node and Chromium, on the serial and thread executors: `PARITY_DIGEST` and
   `HYBRID_MEMORY_DIGEST` (`tests/setup.ts`), every tiny compressed fixture's strict digest, and the
   encoder's strict digest (`tests/src/core/encoders/Encoder.test.ts`).
   - **Control:** a mutation that reorders one residual add moves `PARITY_DIGEST`.
2. **The WGSL kernels sit within their bound on every format, on both families** (S, O). For F32,
   BF16, `Q8_0`, `Q5_0`, `Q4_K`, and `Q6_K`, each tiny matrix's product on the device, and one real
   row per format, stays within the kernel arm's bound (`plan.md` § State, `s1-decode-read`),
   against the double-precision product over `widenTensor`'s decode. Norm, rotary, attention, gate,
   `convolve`, and `recur` sit within a bound of the strict CPU path on the tiny Llama and hybrid
   bases, read from the spread before the candidate runs. A matrix split across bindings equals the
   same matrix unsplit.
   - **Control:** the four planted decoder faults each fail in their own row, and a nibble swap in
     one format's unpack lands past the bound.
3. **The graphics forward agrees** (S, O).
   - On the tiny bases, its logits sit within a bound of the strict CPU path's.
   - In a page, on Qwen3.5-0.8B's `q8_0` file, its forced next token equals Ollama's at 99.5% or
     more of at least 384 decisive positions of sealed rows, the control subset first (R11). Its
     greedy reply equals the page's CPU reply up to the first non-decisive position.
   - **Controls:** the set's planted fault and its one-position shift fail, and the exponent flip in
     `blk.0.ssm_beta.weight` moves decisive positions on the control subset.
4. **In the page, the graphics path is faster than the CPU path** (S, O). On a hardware adapter,
   the 0.8B file's greedy decode rate (readback included) and its prefill rate each beat the
   WebAssembly path on 15 Web Workers, interleaved, outside their spread (`ROADMAP.md` item 5).
   - **Control:** a calibration with identical sides reads inside the spread.
   - On a fallback adapter alone the verdict is refused and recorded as a limit naming the host it
     needs (scaffold `portability.md`); the correctness claims still read.
5. **The CPU is within about 3 times Ollama, with the draft block on** (S, O).
   - Learn's decode rate and prefill rate on Qwen3.5-0.8B's `q8_0` file (fast mode, 15 Node
     workers, the draft at 2 proposals) and on SmolLM2-135M-Instruct's `q8_0` file are each within
     3 times Ollama's on a dedicated CPU daemon (never port 11434, `size_vram` 0), interleaved, the
     host's load recorded.
   - The exact factors are fixed from `s2-baseline`'s first reading and committed before any tuning.
     First-token time is reported apart, as a responsiveness reading.
   - **Controls:** the identical-sides calibration reads a ratio of 1; one worker in place of 15
     misses the bar.
6. **The draft is no slower** (O). On the three sealed draft prompts, generation with the draft
   takes no longer than without it, outside the spread, with equal tokens. It read 1.184, 0.994, and
   1.350 times as long (`plan.md` § State, `research/draft-time/`).
   - **Control:** step 1's wrong-`eh_proj` row keeps the tokens and drops the accepted count.
7. **One judge call takes 450 ms** (S, O). Qwen3.5-0.8B `q8_0`, 128 tokens, depth 12, 15 Node
   workers: the p50 is at or under 450 ms in each of three solo runs, and the slowest run's p50 is
   the reading. Only that model is loaded, and the host's load is recorded (`ROADMAP.md` item 5).
   - **Control:** depth 24 reads past the bar (1,020.6 ms in the guide). **Calibration:** the same
     harness on SmolLM2-135M reads its recorded p50 within its spread.
8. **The vision encoder beats its baseline, its strict bits unchanged** (S, O).
   - The encoder's strict digest passes bit for bit.
   - One block at 16,320 patches runs under its 108.4 s strict and 107.4 s fast baselines
     (`research/attend/regenerate.md`), by a factor fixed from `s2-tile`'s probe before the change.
   - The 640 × 480 image prompt's time to first token is within about 3 times Ollama's.
   - The embedding stays within `B_real` on the 33 real images.
   - **Control:** a window one row short fails the digest, and the window fault lands past `B_real`.
9. **BF16 stays resident** (S, O). A BF16 base keeps its matrices as 16-bit values on the CPU
   (the unused `multiplyBF16` opcode) and on the graphics path, and those matrices' bytes halve. The
   strict digests stay bit-equal, since widening BF16 is exact.
   - **Control:** a truncating widen, or a decode with the wrong shift, moves the digest.
10. **The server serves model files by byte range** (S, O). Learn's `src/server` handler, through
    `@orkestrel/server`'s `parseRange`, answers `206` with the exact bytes, `416` when unsatisfiable,
    and `200` with no `Range`. `HTTPSource` over it, on a listening socket, reads the bytes
    `FileSource` reads at the first, last, and piece-boundary ranges and at an offset past 2^32 on a
    sparse file, and a cross-origin isolated page reads it too.
    - **Control:** a handler that answers the whole body to a ranged request fails `HTTPSource`'s
      `Content-Range` check.
11. **The page caches the file through `@orkestrel/indexeddb`** (S, O).
    - A second load sends no range request for the file's bytes, counted through
      `HTTPSourceOptions.fetch`, and its digest equals the first load's.
    - A store aborted partway leaves no entry a later load reads.
    - **Controls:** one stored byte corrupted is refused on the entry's digest; after the store is
      cleared, the next load fetches again.
12. **Progress comes through `@orkestrel/emitter`** (O, S). Load events report bytes that never
    decrease and end at the file's size exactly once; generation emits one event per token; a
    throwing listener is isolated through the `error` hook.
    - **Control:** a mutation that drops the final event fails.
13. **A pool of backbones answers concurrent requests** (S, O). Concurrent strict generations over
    `@orkestrel/pool` each return a lone backbone's tokens. No backbone holds two leases at once; an
    abort releases its lease; a backbone that threw `THREAD` is destroyed, never released.
    Responsiveness and throughput are read as separate claims.
    - **Control:** a release moved ahead of the generation's end records overlapping forwards, and
      a release skipped on abort makes the next `acquire` miss its timed wait.
14. **Page and server work together, both ways** (S, O).
    - A page loads the file from learn's server by range, caches it, and generates the strict tokens
      Node generates, its strict digest on the tiny base equal to Node's.
    - A page whose device reading refuses the run hands the conversation to the server through the
      relay (R2), and its reply equals the server's direct reply.
    - **Controls:** an admitting device reading shows no relay request, and a refusing one shows no
      model range request; a reply checked against another prompt's tokens fails.
15. **The yield pilot and the fidelity reading are read** (S, O; R4).
    - **Yield pilot:** from committed rows alone, count per file the positions where the top two
      tokens sit within 1 nat: the positions any rounding change can turn. The count sizes the
      readings that follow.
    - **Fidelity reading:** SmolLM2-135M-Instruct's three compressed files, decoded and run through
      the F32 kernel, against the sealed tokens beside the quantized arm: where the two arms pick
      differently, and the F32 arm's agreement with Ollama.
    - Outcomes are fixed before each run. **Control:** the planted fault.
16. **Ollama's AVX2 `Q8_0` rounding is read** (S, O). A probe transcription of llama.cpp `b12734`'s
    AVX2 quantizer matches it on hand-built ties. The reading asks whether, applied by temporary
    mutation to both arms, it moves any of the 13 picks or the two margins past 0.5 nat.
    - No movement closes the row as read. Movement opens a design question, because strict's
      digests are sealed.
    - **Control:** the probe first shows that its changed rounding reaches real activation values.
17. **Zero-byte special tokens are matched** (S, O). The agreement reader matches learn's
    `<|im_end|>` pick to Ollama's zero-byte entry, and the 13 picks outside Ollama's alternatives
    are read again.
    - **Control:** a zero-byte entry that stands for another special token doesn't match.
18. **Item 3's speed deferrals and item 5's four candidates are decided** (S, O). The compressed
    kernels are timed against F32 at 1 and 64 tokens, `Q5_0` and `Q6_K` included; each of
    SmolLM2-135M's three compressed files gets a speed gate set outside its spread; a real
    compressed file generates in Chromium. Each candidate gets a recorded verdict (§ 6). Each piece
    reads one committed result in Node and in Chromium on tiny files.
19. **Train passes its gates against learn's step 2 commit** (O), which closes train item 1.

## 2. The shape

**The graphics path sits behind one forward seam, under the one `Backbone` class** (R1).
- Executor calls are synchronous over one WebAssembly memory (`src/core/types.ts`,
  `ExecutorInterface`), and the backbone and mixers normalize, rotate, and add the residual on the
  calling thread between them (`src/core/backbones/Backbone.ts`, `AttentionMixer.ts`,
  `DeltaMixer.ts`).
- WebGPU hands results back only through `mapAsync`'s `Promise` (the installed TypeScript
  `lib.dom.d.ts`). A graphics executor would read back after every step.
- So the whole forward runs on the device and reads back once, behind an asynchronous forward seam
  that the CPU implements with today's code. `predict`, `embed`, and `generate` are already
  asynchronous.
- **Refused:** an asynchronous executor, which still reads back per step and rewrites the strict
  CPU loop every sealed digest rests on; and a separate graphics backbone, which would repeat the
  accept loop, prefix reuse, `verify`, and the sampler (scaffold `architecture.md`: "Centralize any
  pattern repeated twice"; each backend answers every part of an operation its engine performs
  natively).

**Placement, by the environment law** (`tenets.md`).
- `src/core`: the seam, the shader texts as data (as `KERNEL_PROGRAM` is), the pass planner, the
  pool option, the progress events, and the device-reading chooser.
- `src/browser`: the adapter over `navigator.gpu`, the graphics half of the seam, and the cached
  source over IndexedDB.
- `src/server`: the range handler.

**The fleet provides five pieces** (R2, R7).
- `@orkestrel/pool` leases backbones in arrival order.
- `@orkestrel/agent`'s relay is the page-to-server hand-off, so learn writes no wire.
- `@orkestrel/server`'s `parseRange` parses the range header.
- `@orkestrel/emitter` carries the events.
- `@orkestrel/indexeddb` holds the cached file (browser face only).
- Learn declares none of pool, emitter, indexeddb, or server today; they arrive through other
  packages. `tenets.md` admits any `@orkestrel` package a unit needs, so `s2-types` declares them
  and the Orchestrator installs them after a `verifier` registry reading.
- The installed TypeScript library carries WebGPU's types, so no types package is added.

**Graphics numerics.** The shaders decode each block and multiply by unrounded activations, the arm
the fidelity reading prices on the CPU first. WGSL has no double precision, and fused multiply-add
and subnormal handling vary by implementation, so no graphics claim is a bit claim.

## 3. Risks, ranked, each with its smallest proof

| # | Risk | Smallest ordinary-ticket proof |
| --- | --- | --- |
| 1 | No hardware adapter in Playwright's Chromium, or one only behind a launch flag. `configs/browsers.ts` is scaffold-owned, so a flag there is a scaffold change; `PLAYWRIGHT_CHANNEL` selects the system browser with no config edit. | `s2-adapter`: request an adapter on both routes; read `isFallbackAdapter`, `maxBufferSize`, `maxStorageBufferBindingSize`, and the WGSL language features. Control: a forced fallback request reads as fallback. |
| 2 | Chaining passes on the device with one readback. | `s2-seam`: one F32 multiply, one norm, and one add on hand data, read back once, against `multiplyRows` and `writeNormedRows`; an empty pass timed. Control: a transposed weight lands past the bound. |
| 3 | Dispatch and readback at one decode row lose to 15 workers. | In `s2-seam`, on a hardware adapter: the 0.8B logits matrix (248,320 × 1,024 `Q8_0`, 270,172,160 bytes) at 1 and 64 rows, readback included, against the WebAssembly kernel in the same page. |
| 4 | Device limits against the largest tensor. | In `s2-adapter`: one placeholder buffer of the logits matrix's byte length, whole and split by row runs. |
| 5 | Unpacking 4-, 5-, 6-, and 8-bit blocks in WGSL. | `s2-unpack`: one tiny tensor of each format decoded on the device against `widenTensor`'s decode. Controls: a nibble swap and a `Q8_0` scale flip fail. |
| 6 | Moving the CPU behind the seam moves a sealed digest. | `s2-forward` moves it with no reordering; the committed digest cases are its gate. |
| 7 | The CPU gap is wider than one tuning unit closes: SmolLM2-135M read about 100 tokens a second in Ollama against learn's 36, and a prefill 5 to 7 times behind. The judge sits 10 to 25% over its bar. The draft's cost may be the prompt run through `verify` 3 rows at a time. | `s2-baseline`: a profile of a 0.8B forward and of 20 judge calls (worker profiles read), the prompt through `verify` against one `predict`, then one solo interleaved first reading against Ollama, with and without the draft. |
| 8 | The encoder's tiled pass breaks its bits. | `s2-tile`: query tiling on a copy, bit-equal at a mid patch count, and timed. |
| 9 | IndexedDB can't hold 811,843,520 bytes in the test browser. | `s2-store`: that many placeholder bytes written and read in pieces, the quota read; the Cache API measured beside it. |
| 10 | The cache's publish protocol and the pool's lease ending are protocols. | Tiny files with planted aborts, inside `s2-cache` and `s2-pool`, each on `opus`. |
| 11 | A real-file forced reading on a fallback adapter is too slow. | In `s2-gpu`: one block at the file's widths over placeholder weights, timed. Outcomes fixed first: it fits a ticket, runs as a long ticket, or reads a floor-sized subset. |

The graphics speed expectations are unverified; the probes decide.

## 4. Units, hardest and smallest first

Hours follow the measured pace (`plan.md` § Sequence) and step 1's overrun of about a third. No
graphics unit has been timed in this fleet, so the estimate is read again after the probes. Probes
run under `tmp/probes/` and promote, never rebuild. Astra is dark, so `opus` takes `astra`'s units.
Every brief restates the lane rules: one heavy ticket queued per session at a time, solo tickets for
timings, a five-minute cap inside a 1,800,000 ms wait.

**Probes** (R3). Each is one to three ordinary tickets; their writing runs in parallel and their
tickets queue one at a time, after step 1's closing gate leaves the lane.

| Unit | Role | Holds | Hours | Closes |
| --- | --- | --- | --- | --- |
| `s2-adapter` | `builder` | risks 1 and 4 | 0.3 | where claim 4 reads |
| `s2-seam` | `opus` | risks 2 and 3, outcomes fixed first: build, design question, speed verdict refused, or stop | 1 | the seam |
| `s2-unpack` | `opus` | risk 5 | 1 | the formats |
| `s2-baseline` | `builder` | risk 7: the request rehearsal with no daemon, the profiles, the `verify` timing, then the solo first reading | 1.5 | fixes claims 5 to 7's factors |
| `s2-tile` | `opus` | risk 8 | 1 | fixes claim 8's factor |
| `s2-store` | `builder` | risk 9 and the Cache API measurement | 0.5 | claim 11 in part |
| `s2-yield` | `builder` | the yield pilot and the AVX2 probe on both arms | 1 | claims 15 and 16 in part |

**Builds.**

| Unit | Role | Holds | Hours | After | Closes |
| --- | --- | --- | --- | --- | --- |
| `s2-types` | `opus` | the seam's types; the device, served, cached, progress, and pool types; the name table; the four declared packages | 2 | `s2-adapter`, `s2-seam`, `s2-unpack` | none |
| `s2-forward` | `opus` | `Backbone.ts` and the mixers behind the seam, as the CPU half; sole writer of `Backbone.ts` until it lands | 2 | `s2-types` | 1 |
| `s2-wgsl` | `opus` | the shader texts and pass planner: each kernel alone on a hand tensor, then the Llama blocks, then the delta blocks; the binding split | 3 to 4 | `s2-types` | 2 |
| `s2-bf16` | `builder` | BF16 resident on the CPU | 1 | `s2-types` | 9 (CPU) |
| `s2-encoder` | `opus` | `s2-tile`'s pass promoted into the encoder | 1.5 | `s2-types`, `s2-tile` | 8 |
| `s2-serve` | `builder` | the range handler | 1 | `s2-types` | 10 |
| `s2-cache` | `opus` | the cached source and the progress events | 2 | `s2-types`, `s2-store` | 11, 12 |
| `s2-pool` | `opus` | the pool of backbones on provider and judge | 1.5 | `s2-types`, decision 1 | 13 |
| `s2-rounding` | `opus` | the fidelity reading as a tracked test, the AVX2 verdict, the zero-byte reader | 1.5 | `s2-yield` | 15 to 17 |
| `s2-gpu` | `opus` | the graphics half of the seam; tiny files, then 0.8B on the control subset | 2.5 | `s2-forward`, `s2-wgsl` | 3, 9 (graphics) |
| `s2-cpu-speed` | `opus` | the one tuning unit: the draft's prompt in one forward, and only the candidates `s2-baseline` ranks, each confirmed by a probe on both arms | 2 to 3 | `s2-forward`, `s2-baseline` | 5 to 7 |
| `s2-harness` | `opus` | the harness: each arm selectable, the relay hand-off, proven on a tiny file in an ordinary ticket, then rehearsed whole with the models taken out | 2 | `s2-serve`, `s2-cache`, `s2-pool`, `s2-gpu` | 14, 18 (Chromium) |
| `s2-read` | `verifier` | the one pass: a solo long ticket, peers notified, outcomes fixed first | 2 | every build | 3 to 8, 18 |
| `s2-train` | `builder` | train's re-pin and gates | 0.5 | `s2-read` | 19 |
| `s2-guide` | `opus` | the guide, `ROADMAP.md`, and the plan | 1 | `s2-read` | none |

- **Parallel writers:** the seven probes; then `s2-forward`, `s2-wgsl`, `s2-bf16`, `s2-encoder`,
  `s2-serve`, `s2-cache`, `s2-pool`, and `s2-rounding`. `s2-forward`, `s2-gpu`, and `s2-cpu-speed`
  each write the backbone side, so they run in that order.
- **Critical path:** the probes, `s2-types`, `s2-wgsl`, `s2-gpu`, `s2-harness`, `s2-read`, and
  `s2-guide`: about **13 to 15 hours** if nothing repairs, about **16** with one repair round on
  graphics numerics or one tuning round (R8). Writer hours are about 30.
- **Then:** step 2's independent audit, one `orkestrel-falsify` round, runs beside step 3, and
  `verifier` runs the tree-wide gates once.

## 5. Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Sealed digests | A moved strict digest, including through a change to strict's `Q8_0` rounding | None; the change is wrong |
| Adapter | Neither route gives a hardware adapter: claim 4's verdict is refused and recorded as a limit; correctness continues on the fallback adapter | Decision 2 |
| Seam | `s2-seam` can't chain passes with one readback | A design question, before `s2-types` |
| Graphics gap | At one row, the multiply with readback is slower than the workers | A whole-forward reading in one submission, as a design question |
| Graphics numerics | A miss on a bound at a decisive position | One repair round, then a design question |
| CPU bars | A missed bar after the one tuning unit | The user (`ROADMAP.md` item 5) |
| Encoder | A tiled pass that isn't bit-equal | A design question admitting a bound |
| Cache | A load reads a partial or corrupt entry | A design question on the protocol |
| Device memory | A tensor past the limits after the row-run split | The hand-off serves that device, and the limit is recorded |
| Rounding | The AVX2 arm turns a decisive position toward Ollama | A design question; adoption moves sealed digests |
| Long runs | The harness's full pass | Each piece passing in ordinary tickets first (`plan.md` § Practices) |
| Scaffold | A needed launch flag lives in `configs/browsers.ts` | The scaffold session's release |
| Estimate | The critical path passes 16 hours | Re-estimate, then cut, defer, or extend |

## 6. Candidates, deferrals, and the user's decisions

**Item 5's four candidates.**
- **Compressing served bytes:** refused for range reads, since `HTTPSource` admits only exact file
  offsets and the saving is 3 to 5% on compressed files (`research/delivery.md`). Trigger: a BF16
  base served whole over a slow link.
- **A compressed key-value cache:** deferred. The cache takes about 70 MB at 2,048 tokens. Trigger:
  cache memory at a needed context passes 4 GiB.
- **The Cache API against IndexedDB:** settled by `s2-store`'s measurement.
- **A per-device choice among compressed files:** settled by `s2-read`'s per-format graphics
  reading; the consumer's policy stays outside learn.

**Deferred, each with its trigger.**

| Item | Trigger |
| --- | --- |
| The vision encoder on the graphics path | Claim 8 misses after the CPU pass, or a consumer reads images in a page |
| The draft block on the graphics path | Claim 6 holds and a page consumer passes a drafter |
| The 4B file on the graphics path | A defect only the 4B file shows |
| Bit equality on the graphics path | A consumer claims it |
| Shared weights across pooled backbones | Pooled memory passes the host's |
| A judge relay | `@orkestrel/agent` ships one |
| Arithmetic `log1p`, `cos`, and `sin` | Their other two triggers (R5) |
| Train's backward kernels | Train item 3's design (step 4) |
| TypeGPU, and WebGPU in Node | The user's word (`ROADMAP.md`) |

**The user's decisions.**
1. **Several cache slots, chunked prefill, and context shift** (needed before `s2-pool`'s brief).
   The guide promises them "with item 5's pool of backbones" (`guides/learn.md` § Deferred and
   limits, "One sequence per backbone"). Both lanes would not build them now. Lane O's
   recommendation: the pool's backbones are the cache slots; chunked prefill comes in when a
   prompt's activations don't fit the memory; context shift is deferred for Llama, since learn
   mirrors llama.cpp's server, whose default is off, and refused for Qwen3.5, since a delta block's
   state can't drop old rows. Building chunked prefill and Llama's context shift in step 2 instead
   adds about 2 to 3 hours.
2. **Only if `s2-adapter` finds a fallback adapter alone:** read claim 4 on another host, or record
   it as unread before publication.
3. **Only if a CPU bar still misses after the tuning unit:** the user's ruling (`ROADMAP.md`).
4. **Only if the AVX2 reading favors adoption:** adopting it moves sealed digests.

## 7. The Orchestrator's reconciliation

- **R1, the seam.** Lane O's forward seam under the one `Backbone`, not lane S's graphics path
  behind `BackboneInterface` as its own backbone. Lane S's shape repeats the accept loop, prefix
  reuse, `verify`, and the sampler, which `architecture.md` forbids. Both lanes agree the executor
  can't carry it.
- **R2, the hand-off.** Lane S's relay, not lane O's subset of Ollama's `/api/chat` served by
  learn. The fleet ships the hop (the installed agent guide, § The relay), and learn's provider is a
  `ProviderInterface`, so learn writes no wire. Lane S found no judge relay; it is deferred.
- **R3, the probes.** The union: lane S's six, lane O's tiling probe, lane O's graphics timing at 1
  and 64 rows inside `s2-seam`, and lane O's CPU-gap reading inside `s2-baseline`.
- **R4, the yield pilot.** Lane S's sense, which matches the debrief's (D30: read a yield of
  countable positions before sizing): the positions any rounding change can turn, counted from
  committed rows. Lane O's comparison of the F32 and quantized arms is the fidelity reading.
- **R5, the arithmetic functions.** Both lanes read the hand-off trigger as unmet: a request-level
  hand-off moves a conversation and no state. Ruled unmet. Claim 14's equal strict digest between
  page and Node reads the first trigger, a committed digest read different across hosts, so a
  differing digest brings them in at once. `s2-guide` words the trigger as a hand-off that carries
  cache or state.
- **R6, the harness's home.** Lane S's: shared helpers in a `tests/setup*.ts` module that
  `s2-harness`'s brief names against scaffold `tests.md`, and one file in the `service` project,
  promoted from its probe. Lane O's Vitest browser commands are the page arm's mechanism.
- **R7, the dependencies.** `tenets.md` admits any `@orkestrel` package a unit needs, so declaring
  pool, emitter, indexeddb, and server needs no user word. No other npm package is added.
- **R8, the hours.** Lane O's larger figure, since lane S priced no unit for moving the CPU behind
  the seam: about 13 to 15 hours, 16 with one repair or tuning round, against the plan's 8 to 10.
- **R9, the pool's promised features.** The user's decision 1. Lane S deferred them with a trigger;
  lane O named them the user's. Since the user rules what is deferred past publication, lane O
  stands.
- **R10, the draft.** Lane O's claim 6 stands apart from claim 5, since step 1's draft reading comes
  due here as its own claim.
- **R11, the graphics agreement read.** The control subset first, then the full sealed rows, priced
  from `s2-gpu`.
- **R12, a 4B arm on claim 5.** Not in step 2's bar; priced from `s2-baseline`'s reading before it
  is ruled in.
- **R13, names.** The seam's name and every new name are fixed in `s2-types`' name table.
