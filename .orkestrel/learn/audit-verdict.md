# Audit verdict: the Llama baseline of `@orkestrel/learn` and `@orkestrel/train`

This was one `orkestrel-falsify` round, run on 2026-11-19 and 2026-11-20, over learn at `3987228` and train at `3da2c28`, pinned to learn `3987228`. The claims are in `tmp/units/audit-claims.md`, which is machine-local.

## Lanes

| Lane | Role | Engine | Verdict |
| --- | --- | --- | --- |
| Objective | `reviewer`, assigned the objective lane | Claude Sonnet 5.5, high | `FAIL L1 L6 L7 L9 X1; outside the claims: O1` |
| Subjective | `reviewer`, the subjective lane | Claude Sonnet 5.5, high | `FAIL L7, L8, X1; outside the claims: O1` (that O1 is L7's crash) |

Every unit under audit was written by Claude Opus 5.5. The Codex bench was dark: `bench.ts --codex` read `live: false`. So both lanes ran on an engine that wrote none of the work, in clean contexts, blind to each other.

The Orchestrator reproduced L7, L9, and the objective lane's O1 through `tmp/probes/audit-repro`. X1 was confirmed by search, and L1 by reading.

## Rulings by claim

- **L1, kernel exactness: CONFIRMED, with the claim reworded.**
  - Within 1e-4 of an oracle written from the math: the worst read is 1.07e-7 in the kernel sweep and 3.5e-7 through `embed`.
  - Bit-equal across the serial executor and 1, 3, and 7 workers.
  - The claims file overstated plan claim 1 as also bit-equal to `multiplyRows` and `attendRows`. Those accumulate in f64; the kernel accumulates in f32 lanes. Plan claim 1 says "within 1e-4", so no code changes.
- **L2, core needs no host:** CONFIRMED by both lanes.
- **L3, strict parity:** CONFIRMED by both. It's scoped to the weights the forward reads; an unread embedding row can't move a feature digest.
- **L4, the judge contract:** CONFIRMED by both, including agent's `requireJudgeResult`.
- **L5, head binding and signatures:** CONFIRMED by both.
- **L6, the base import:** CONFIRMED, except the per-layer allocation shared with L7, which is ruled there.
- **L7, untrusted model bytes: BROKEN** (reproduced; release bar: crashes the host).
  - A hostile `llama.block_count` or `num_hidden_layers` builds per-layer arrays before any refusal.
  - A 46,656-byte file declaring 3,000,000 layers grew the heap by 1,040 MB before `FORMAT`. At 50,000,000 or 4,000,000,000 layers, the process ran out of memory.
  - The sites: `computeMemoryLayout` (`src/core/helpers.ts`), run from `createBackbone` and `importTensors`, then `listLlamaTensors` and `writeWeights`.
  - Truncated, misaligned, oversized-count, and out-of-range-offset bytes held: they're bounded by file size and refuse with `FORMAT`.
- **L8, the tokenizer: CONFIRMED** on the objective lane's evidence:
  - 3,000 fuzzed round trips with no difference;
  - a missing byte refused with `ARGUMENT`;
  - special tokens recognized only as their declared types.

  The subjective lane didn't probe it.
- **L9, the thread seam: BROKEN** (reproduced).
  - `wrapThreadError` returns a `LearnError` reason unchanged before it tests `signal.aborted`, so a start aborted with `LearnError(FORMAT)` rejects with `FORMAT`, not `ABORT`.
  - Every other refusal held, and every late-fault path surfaced `THREAD` naming the worker in 0 to 60 ms.
  - A code-0 exit recorded nothing.
- **L10, backbone ordering and lifecycle:** CONFIRMED by both.
- **L11, the learn guide is true: CONFIRMED.** The figures the objective lane couldn't locate are recorded in the `c6ed6f2` commit message.
- **T1 to T7: CONFIRMED by both:** folds and refusals, calibration isolation, thread invariance, worker-program equality, row reading, the head round trip, and judgments as rows.
- **T8, the train guide is true: CONFIRMED.** The figures are in `train/tmp/probes/claim5/out/claim5.json` and the `5a1b5a0` commit message.
- **X1, Python and dependencies: BROKEN.**
  - There's no Python anywhere.
  - Train declares `@orkestrel/abort` and `@orkestrel/codec` as runtime dependencies, but its `src` and `dist` import neither.

## Findings outside the claims

- **O1, the tokenizer hangs the host: BROKEN** (reproduced; release bar).
  - BPE's `mergeSymbols` rescans every pair after each merge, so encoding is quadratic: one run of `a` read 59, 199, 754, and 2,503 ms at 1,000, 2,000, 4,000, and 8,000 characters. `'ab'`×16,000 read 48 s.
  - It runs synchronously, before the state's token count is compared to the backbone's limit, in `LearnJudge` and in train's `encodeStates`.
- **Below the bar, carried to the deferrals:**
  - **A misleading message:** a non-finite feature gives `Head.predict`'s `ARGUMENT` message, which reads as if the width were wrong. Only a base whose forward overflows triggers it.
  - **A reused word:** `TrainerResult.labels` holds per-label readings, while every other `labels` holds names.
- **Advisories:**
  - **A late worker death:** a worker killed without running its hook still waits out the 60 s per-dispatch bound.
  - **Stale and unscoped guide figures:** the cost figures should name their depth and mode, and be refreshed to the latest reading. P1's 130 and 727 ms predate U10.
  - **Repeated forwards:** the judge recomputes the forward once per distinct head depth.
  - **Grammar:** "has 1 rows".

## Fix units

Each remedy is a correction: a refusal or an equivalent algorithm, adding no mechanism. Each closes with a mutation probe on its load-bearing line, under `scripts/mutate.ts`.

### learn

**L7: refuse a declared layer count the file can't hold, before any per-layer allocation.** Check the GGUF header's tensor count against what the declared layers need, and the derived weight length against one memory. Do the same in `importTensors` against the checkpoint's tensors.
- **What isn't broken:** every legitimate base, at any real layer count.
- **What over-correcting would break:** refusing a base whose layer count is real but large, within memory.

**L9: test the signal before passing a `LearnError` through,** so an aborted start always rejects with `ABORT` and the caller's reason as its cause.
- **What isn't broken:** a worker's own `THREAD` failure with no abort.
- **What over-correcting would break:** a `THREAD` failure that lands before an abort, reported as `ABORT`. Only a signal that's already aborted wins.

**O1: bound encoding before it runs, and make the merge fast.**
- **The bound:** refuse a state whose UTF-8 length exceeds the limit times the longest token's byte length, which no state within the limit can exceed, with `QUESTION` in the judge, before encoding.
- **The merge:** make `mergeSymbols` linearithmic, for example with a heap over ranked pairs and linked symbols. It must stay byte-identical to the current merge order, ties included, under a differential test.
- **The helper:** expose the bound as a helper train can reuse.
- **What isn't broken:** encoding results.
- **What over-correcting would break:** refusing a state that would fit within the limit.

### train

**X1: drop `@orkestrel/abort` and `@orkestrel/codec`** from `dependencies` and `optimizeDeps`.

**O1:** after learn's fix lands and the pin moves, bound `encodeStates` with learn's helper before encoding.

### The re-audit

The repaired claims alone (L7, L9, O1, and X1) get one fresh lane, then a closure check.

**The repairs:** learn U16 (`1191865`: L7, L9, O1), train `7127f21` (X1) and `01fdc3b` (train's O1 bound).

**The lane:** `reviewer`, on Claude Sonnet 5.5 at high effort, in a fresh context, run as a T3 child task (`tmp/units/reaudit-brief.md`). Its verdict: `FAIL R2 R5; outside the claims: none`.

| Claim | Ruling | Evidence |
| --- | --- | --- |
| R1, L7: a hostile layer count refuses before allocation | CONFIRMED | Counts from 4 to 2^32 − 1 in the GGUF header refuse `FORMAT` in 1.5 to 5.1 ms, with 1.6 MB or less of heap. A uint64 count up to 2^64 − 1 refuses too, and so does a checkpoint count from 4 to 1e300. Real bases of 3 to 4,096 layers load. |
| R2, L9: every wrap under an aborted signal rejects `ABORT` | BROKEN, then repaired | `FileSource`'s three `buildSourceError` calls (`createFileSource`'s stat, `read`'s open, and `read`'s read) passed no signal. A short read, a failed open, or a failed stat with the signal aborted in flight rejected `SOURCE`. The thread hosts, `MemorySource`, and `HTTPSource` held. |
| R3, O1: identical encoding, sound bounds, fast long inputs | CONFIRMED | 42,000 differential words and 616 real texts (42,308 tokens) against the pre-repair tokenizer are identical, and three mutants of the merge disagree on thousands of words. The judge's and train's bounds are byte-exact at, one under, and one over. One run of `a` at 32,000 characters encodes in 36.5 ms, 1.2 to 2.5 times per doubling. |
| R4, X1: train declares exactly what it imports | CONFIRMED | Train declares `agent`, `contract`, `learn`, and `ndjson`, and `src` and both `dist` builds import exactly those four. |
| R5: no repair dropped a requirement or added a defect | BROKEN, then repaired | Its finding is R2's dropped requirement, together with the test gap that hid it: no test reached the source sites. Nothing else held: `mergeSymbols` had no consumer, `span`'s one other implementer carries it, no refusal widened, and the guide claims are true. |

**The Orchestrator's reproduction** (`tmp/probes/reaudit-repro`): with a `LearnError` reason aborting in flight, the short read, the failed open, and the failed stat each rejected `SOURCE`, and so did the live-signal controls. R2 is upheld.

**The repair:** pass `signal` at the three calls. It adds no mechanism. Two tests reach the sites: a failed open and a short read in `FileSource`, and a failed stat in `createFileSource`. Each is aborted in flight with a `LearnError` reason and expects `ABORT` with that reason as the cause. A live-signal control keeps `SOURCE`.
- **Mutation probe** (`tmp/units/r2-mutate-filesource.md`): dropping the three arguments turns both abort cases red while the control stays green. Restored, 15 of 15 pass.

## Status

Learn's gates are green with the R2 repair, through the host lane on Node 22.23.5: `test:src` 436 passed, policy 178, config 586, setup 56, guides 30, and service 23, with the judge at a 94.2 ms median. Train, re-pinned to learn `d625452` with 0 drift, is green: `test:src` 197, policy 178, config 586, setup 33, and guides 26.

**The audit is closed.** Every claim is CONFIRMED or repaired, and each repair is proved by a mutation probe. The re-audit found nothing outside the claims.
