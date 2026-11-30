# `s2-thread`: outcomes fixed before any ticket reads a row

Claim 13's third row (`.orkestrel/learn/designs/both-hosts.md`), under the user's option C ruling,
to Fable's design (`s2-pool-thread-review`). Rows 1 to 5 run on the tiny bases
(`buildForwardBases` in `tests/setupServer.ts`: `buildTinyBase`, 3 attention blocks, limit 16, and
`buildTinyHybridBase`, 3 delta blocks and 1 attention block, limit `TINY_HYBRID_LIMIT`) in the
strict mode, in the `src:server` project, on the worktree's source. A thread backbone is
`loadThreadBackbone`: a thread executor of one idle kernel worker (its memory shared) and
`createThreadForward` at the fixture entry `tests/fixtures/forward.ts` with a kernel host of one
worker, unless a case names another. "A lone serial backbone" is a fresh `createBackbone` over the
same bytes on `createSerialExecutor()`, strict, same limit: every comparison is a bit claim through
`matchesBits`, or tokens equal.

Each control runs through
`node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-falsify/scripts/mutate.ts --edits <file> -- <command>`
over the edit file named, from the worktree's root, or is the test double the row names. A
control reads as failing only when the mutated log shows the named case failing at its own
assertion and the restored run passes; a mutation that leaves the file uncollected, or fails
another case only, is no reading.

## Row 1: bits

- **Question.** Does a strict backbone over `ThreadForward`, alone and through a pool of two,
  return a lone serial backbone's `embed`, `predict`, and `verify` bits and generation tokens, on
  both tiny bases; and do the worker's `prefill`, `verify`, and `restore` return the serial CPU
  half's bits?
- **Instrument.** `tests/src/server/forwards/ThreadForward.test.ts`: the three `it.for(BASES)`
  cases ("embeds, predicts, verifies, and generates on %s …", "… through a pool of two thread
  backbones …", "prefills, verifies a round, and predicts after it on %s …") and "restores a round
  of the tiny Qwen3.5 base …". `embed` at depth 2 of `[72, 101, 108]`, `predict` of `[263, 0, 5]`,
  `verify` of `[72, 101, 108, 9]` over its last 2 rows, a 4-token greedy generation; the pool runs
  all five at once.
- **Threshold.** Every bit and token comparison equal, on both bases, both cases.
- **Outcomes.** All equal: row 1 holds. Any mismatch: a pooled backbone over `ThreadForward` does
  not return a lone backbone's bits, a stop under the deviation contract, reported with the
  failing comparison.
- **Control.** `s2-thread-mutate-1.md`: `ThreadForward.embed` sends `depth - 1`. Must fail: the
  first case's `embed` comparison reads `false` on both bases.

## Row 2: its own thread

- **Question.** Does a thread forward's `predict`, posted before the calling thread blocks
  synchronously, write its logits into the shared memory while that thread never returns to its
  event loop?
- **Instrument.** "writes a predict's logits into the shared memory while the calling thread
  blocks": the forward's `predict` is called (it posts before its first suspension), then
  `readWrittenWhileBlocked` blocks in `Atomics.wait` for at most 2,000 ms, reading the logits row
  (`computeMemoryLayout(...).activations + logits`, `vocabulary` elements) once a millisecond;
  after the block, the row must equal the returned logits' bits.
- **Threshold.** The row changes from 0 within 2,000 ms, and equals the result.
- **Outcomes.** True: the forward runs on its own thread. False: it does not, and the build's
  premise fails; report.
- **Control (a test double).** "never writes the logits of a predict on the default CPU half while
  the calling thread blocks": the same backbone shape over `createKernelForward` on a thread
  executor reads `false` over the same 2,000 ms block. It must read `false`; reading `true` means
  the instrument reads something other than a second thread's write.

## Row 3: the per-block stop

- **Question.** Does a full forward call its `check` once per block plus one; does a `check` that
  throws at a block reject the call with that very error once the worker's reply arrives; and does
  the next forward then return cold bits?
- **Instrument.** "calls a full forward's check once per block plus one on %s" (a recorder as the
  check, `predict` of `[263, 0, 5]` from row 0) and "rejects with the error a check throws at a
  block on %s, and predicts cold bits after it" (the check throws a `LearnError` at its second
  call, the first block reply; the next `predict` of `[263, 0, 5]` from row 0 against a lone serial
  backbone's).
- **Thresholds.** Calls equal `layers + 1`: 4 on the Llama base, 5 on the Qwen3.5 base. The
  rejection is the thrown object itself (`toBe`). The cold bits equal.
- **Outcomes.** All hold: row 3 holds. Another count: the protocol checks elsewhere than the CPU
  half's seam states; repair. Another error: the call does not carry the caller's own error;
  repair.
- **Control.** `s2-thread-mutate-3.md`: the calling thread drops every `block` reply. Must fail:
  the count case reads 2 on both bases.

## Row 4: slots

- **Question.** Do `save` then `load` round-trip a slot through the worker, the caller's copy
  keeping its arrays, and does a predict that continues the loaded rows return a cold backbone's
  bits?
- **Instrument.** "saves and loads a slot through the worker on %s, the caller's copy keeping its
  arrays": predict `[263, 0, 5]`, save 3 rows, predict `[72, 101, 108]` cold, load the copy, read
  every array's length of the copy, save again and compare bits, then predict `[263, 0, 5, 9]` from
  row 3 against a lone serial backbone's cold predict.
- **Thresholds.** Lengths unchanged and nonzero; every array of the second save equal to the
  first's; the continued predict equal.
- **Outcomes.** All hold: row 4 holds. A length of 0: `load` transferred the caller's arrays;
  repair. A bit mismatch: the slot does not round-trip; repair.
- **Control.** `s2-thread-mutate-4.md`: `load`'s post transfers the copy's key and value buffers.
  Must fail: the lengths comparison reads zeros.

## Row 5: faults and destroy

- **Question.** Does a worker that exits reject the call in flight with `THREAD` and every later
  call with that error; does a start that never answers reject with `THREAD` at its bound; does a
  pool over an exiting entry destroy that backbone and create another that predicts a lone
  backbone's bits; and does every call after `destroy` reject with `DESTROYED`?
- **Instrument.** `ThreadForward.test.ts`: "rejects with THREAD when its worker exits, and every
  later command with that error" (`FORWARD_EXITING_ENTRY`, which exits with code 3 at its first
  request; the later predict read through `waitForCondition` with a 2,000 ms budget), "rejects
  with THREAD on a reply outside the protocol …" (`FORWARD_LOOSE_ENTRY`), "destroys a pooled
  backbone whose worker exits …" (a pool of size 1 whose `create` takes `FORWARD_EXITING_ENTRY`,
  then `FORWARD_ENTRY`), "rejects every command after destroy with DESTROYED …";
  `tests/src/server/factories.test.ts`: "rejects a worker that never answers its setup with THREAD
  at its start bound" (`FORWARD_SILENT_ENTRY`, `timeout: 500`), with the refusals beside it.
- **Thresholds.** `THREAD` with `context.exit` 3 now, and the same error object within 2,000 ms
  later; `THREAD` with `context.timeout` 500; the pool's second predict equal and its `create`
  called with the two addresses in order; `DESTROYED` on `predict`, `save`, and the backbone's
  `predict`, and a second `destroy` resolving.
- **Outcomes.** All hold: row 5 holds. A later call that never settles: the latch is missing;
  repair. Any other code: repair.
- **Control.** `s2-thread-mutate-5.md`: the failure latch removed from `#send`. Must fail: the
  exiting case's timed wait misses ("the predict after the exit settles" times out).
- **Refusals, each a tested row.** A context over a memory that is not shared: `ARGUMENT` before a
  worker starts. A `timeout` of 0: `ARGUMENT`. An aborted signal: `ABORT`. A module with no
  `createForwardWorker`: `THREAD`, the message naming the `address` option. The worker side
  (`ForwardWorker.test.ts`): a malformed setup answers `{ error }` and later requests `THREAD`; a
  request outside the protocol answers `ARGUMENT` with its id; a message with no id is dropped; a
  forward whose id the stop slot holds answers `ABORT` after one block reply; a request after a
  destroy answers `DESTROYED`.

## Row 6: throughput

- **Question.** On Qwen3.5-0.8B (the main checkout's `tmp/ref/qwen35/model.gguf`, fast mode,
  limit 256), do two pooled backbones over `ThreadForward` (8 and 7 kernel workers, a thread
  executor of one kernel worker each) serve s2-baseline's pool workload (its four requests, up to
  32 greedy tokens each) at a higher rate than one backbone on 15 kernel workers over the default
  forward, by more than the single arm's spread?
- **Instrument.** `tmp/probes/s2-thread-build/throughput.test.ts` (main checkout), one `--solo`
  ticket with the peers told, run with
  `node node_modules/vitest/vitest.mjs run --config tmp/probes/s2-thread-build/vitest.config.ts`
  from the main checkout's root, its `@src` aliased to the worktree's source. One untimed warm-up
  single arm first; then two rounds, the second in reverse order. Each round: the single arm twice
  (load, one warm request, the four requests in turn, timed), the pair (a pool of two, both warmed
  with one request at once, then the four requests at once, timed), and the control. The ratio is
  the pair's tokens per second over the mean of the two single arms'; the spread is
  `|rate₁ / rate₂ − 1|` of the two single arms in that round.
- **Threshold, the bar.** In both rounds the ratio exceeds `1 + spread`, with every arm's tokens
  equal to the round's first single arm's.
- **The control, which can only read a loss.** On one backbone on 15 kernel workers, the first two
  requests run in turn, then the same two forced onto it at once, 16 tokens each, as s2-baseline's
  forced arm ran them (it read 4.5 to 5.7 times as long). Its ratio, in-turn time over forced
  time, must read at most 0.5 in both rounds, with the forced tokens equal to the in-turn tokens.
- **Outcomes.** Every arm sound (tokens equal, counts positive, the control at or below 0.5 and
  tokens equal, every ratio finite): `gain` when both rounds clear the bar, `loss` when both ratios
  are at or below 1, `unproven` otherwise. Any arm unsound: `unread`, and the test fails. A control
  above 0.5: the instrument cannot read a loss, a stop under the deviation contract. `gain`
  closes acceptance criterion 2, the ratios recorded for `s2-read`. `unproven` or `loss`: report
  with the readings; no rerun without the Orchestrator's ruling.
- **Observations, not criteria.** Each thread backbone's start time (`pair.startMs`), the host's
  load per round, and the stop's latency: on one thread backbone of 15 kernel workers, a cold
  256-token predict whole, then the same predict whose check throws at its first block reply, the
  time from the throw to the rejection.

## Every committed digest

The build moves no arithmetic. `src:core`, `src:server`, and `setup` run with every committed
digest assertion in them; any digest that moves is a stop under the deviation contract.
