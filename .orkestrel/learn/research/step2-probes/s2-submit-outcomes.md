# `s2-submit`: outcomes fixed before any ticket reads a row

Fable's split (`tmp/units/s2-submit-review.md`) as the brief rules it (`tmp/units/s2-submit-brief.md`),
on the worktree
`<home>/scoop/persist/t3code/user/worktrees/learn/t3-b058f2d2-4d1b291e322e1d71` from
`main` at 8038c6a. Every command runs from that worktree's root through
`node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-parallel/scripts/lane.ts --label s2-submit --journal <home>/WebstormProjects/learn/tmp/units/s2-submit-<n>.jsonl --errors <home>/WebstormProjects/learn/tmp/units/s2-submit-<n>.err --cap 290 -- <command>`,
one background command each, rerun on exit 69. `VITEST` below is
`node node_modules/vitest/vitest.mjs run`, `BROWSER` is
`--config <home>/WebstormProjects/learn/tmp/probes/s2-submit/vitest.config.ts --reporter=verbose`
(the worktree's `tests/src/browser/forwards/GraphicsForward.test.ts`, the `src:browser` setup
files, both routes unless `S2_SUBMIT_ROUTES` names one), and `REAL` is
`--config <home>/WebstormProjects/learn/tmp/probes/s2-submit/real.config.ts --reporter=verbose`
(a copy of `s2-harness-gpu`'s config aimed at the worktree, collecting
`tmp/probes/s2-submit/<S2_GPU_SPECS>.spec.ts`; `S2_GPU_SERVE=clean` serves the 0.8B `q8_0` file).
`nvidia` is Chromium with `--force_high_performance_gpu` (the GeForce GTX 1660 SUPER); `intel` is
Chromium with no switch (the UHD Graphics 630).

The tiny cases' rows: `ROWS` in the test file is `PASS_BLOCK_TOKENS` then its first 5 tokens, 12 rows,
the tiny Llama base's limit (3 attention blocks; the tiny hybrid base has 4 blocks, limit 24). The
review's "12 rows" are these rows: `PASS_BLOCK_TOKENS` itself holds 7, every pass of which is under
`PASS_DECODE` (8) rows, so it reaches no `tile` entry. One pass of `ROWS` takes the multiply's
`tile` entry; passes of 4 rows and of 5, 5, and 2 take its `decode` entry.

A control reads as failing only when the mutated log shows the named case failing at its own
assertion, the restored run passes, and the restored log's case count equals the mutated log's. A
mutation that leaves the file uncollected, or fails only other cases, is no reading. Each control
runs
`node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-falsify/scripts/mutate.ts --edits <home>/WebstormProjects/learn/tmp/units/s2-submit-mutate-<k>.md -- <command>`
inside its lane ticket.

## P1: the grouping and the spans (Node)

- **Question.** Does `computePassSubmissions(spans, count, chunk)` put `max(1, floor(chunk / count))`
  consecutive blocks in each submission, the embedding rows' passes in the first, summing to the
  passes; and does `planPasses` return `spans` of the embedding rows and then each block?
- **Instrument.** `tests/src/core/helpers.test.ts`, `describe('planPasses')` (2 cases, the `.for`
  over both tiny bases and the depth-0 case) and `describe('computePassSubmissions')` (8 cases):
  literal tables (one row at 128 gives `[61]`; 128 and 2,048 rows at 128 give one block each; 47
  rows at 128 give `[41, 20]`; 5 rows at 12 give `[36, 34]`), the sum over 10 counts by 6 chunks, a
  frozen result, and the refusals. The spans case reads the plan's program names, a second mechanism:
  each span ends at a block's `add`.
- **Threshold.** Every case passes in the `src:core` run.
- **Outcomes.** All pass: P1 holds. Any failure: a defect in the helper or the planner, repaired
  before any browser ticket.
- **Control.** `s2-submit-mutate-3.md` (`floor` becomes `ceil`) over
  `VITEST --config vite.config.ts --project src:core tests/src/core/helpers.test.ts`: must fail
  "submits floor(chunk / count) blocks at a time, …" and pass restored.

## P2: regrouping moves no bit (both routes)

- **Question.** On one adapter, with the row passes unchanged, does a forward that submits one block
  at a time return the bits of one that submits every block at once?
- **Instrument.** "returns the same bits from %s whether one block or every block rides in each
  submission": `chunk` 12 (one pass of `ROWS`, one block a submission) against `chunk` 12 × blocks
  (one submission), `predict` from row 0 and `embed` at depth 2, `matchesBits`, on both tiny bases.
- **Threshold.** `matchesBits` true for both results, both bases, both routes.
- **Outcomes.** True everywhere: P2 holds. False anywhere: the split's output differs from the
  unsplit one at the same row passes, a stop under the deviation contract.
- **Control.** The shifted-token rows stay and show the bound instrument failing; `matchesBits` is
  the setup module's bit comparison, which reads `false` on unequal bits by construction (it
  compares the `Uint32Array` views). No mutation can split a submission's bits, so P2 carries no
  control of its own; recorded as a limit.

## P3: passes of rows sit within the bound (both routes)

- **Question.** Do passes of 4 rows and of 5, 5, and 2 rows keep `predict` within the block bound of
  the strict CPU forward, cold from row 0 and warm from row 5?
- **Instrument.** "predicts the logits of %s within their bound in passes of 4 rows and of 5, 5, and
  2, cold and warm": `buildPredictForwardCase` over `ROWS` (split 12, past 0; and split 5, past 5),
  `checkPassOutput`, both tiny bases, chunks 4 and 5.
- **Threshold.** `refusal` undefined and `ratio` at most 1 for every chunk, base, and route.
- **Outcomes.** All within bound: P3 holds. Any ratio past 1: a pass of rows breaks continuity, a
  defect to diagnose before the fold.
- **Control.** The shifted-token rows: the same bound instrument reads past 1 on shifted tokens.

### P3's row-chunk bit observation

- **Question.** On each route, are the logits of `ROWS` from row 0 at chunks 4 and 5 bit-equal to one
  pass at the default chunk?
- **Instrument.** `tmp/probes/s2-submit/bits.spec.ts` through
  `S2_GPU_SPECS=bits VITEST REAL`: one line per base and chunk, `equal` or `unequal`, the differing
  logits, and the largest gap.
- **Outcomes, fixed first.** Equal on an adapter: recorded as read, "row passes keep the bits on
  <adapter>". Unequal: recorded with its count and largest gap; within bound (P3) stays the claim,
  and no bit claim is made. Either reading is an observation, not a criterion.

## P4: one check per pass of rows, plus one

- **Question.** Does a command call `check` once before each pass of rows and once after its
  readback?
- **Instrument.** "calls its check before its one pass of rows and once after the readback at the
  default chunk, for each command" (`embed` then `predict` of `ROWS`: 2, then 4) and "calls its
  check before each pass of a 12-row prompt at chunk %s …" (chunk 4: 4; chunk 5: 4; chunk 12: 2),
  through `createRecorder`.
- **Threshold.** Each count equal, on both routes.
- **Outcomes.** Equal: P4 holds. Any other count: checks are skipped or doubled, a defect.
- **Control.** `s2-submit-mutate-2.md` (the wait and the check before each later pass never run)
  under `S2_SUBMIT_ROUTES=nvidia VITEST BROWSER`: must fail the chunk-4 and chunk-5 rows (2 against
  4), and pass restored. The same mutation also fails, as it must, P6's two abort cases (the abort
  lands after the readback, or never on the backbone) and leaves the other cases passing.

## P5: literal submissions per command

- **Question.** Does each command reach the device in the submissions the grouping gives?
- **Instrument.** "submits at chunk %s a 12-row prompt in %s submissions, a one-row step in %s, and
  an embed in %s": the tiny Llama base on a device from `openPassDevice`, `new GraphicsForward`, a
  pass-through recorder as an own `submit` property of the device's queue that records and then calls
  the real `submit`. Rows: `FORWARD_CHUNK` 1, 1, 1; 12: 3, 1, 3; 5: 8, 1, 3; 4: 9, 1, 3.
- **Ruling on the recorder (tension 1).** Scaffold `tests.md` § Test contract bans mocks, behavioral
  fakes, module replacement, and framework spies for project-owned or integrated behavior, and
  prescribes recorders for calls. `GPUQueue.submit` is the platform's, the recorder replaces no
  behavior (every call reaches the real `submit` with its own arguments), and the device belongs to
  the case alone, so no runner global changes. It is a recorder over a real implementation, admitted.
- **Threshold.** Every count equal, on both routes.
- **Outcomes.** Equal: P5 holds. Any other count: submissions merge or split, a defect.
- **Control.** `s2-submit-mutate-1.md` (one submission per pass of rows) under
  `S2_SUBMIT_ROUTES=nvidia VITEST BROWSER`: must fail the chunk 12, 5, and 4 rows (3 against 1, 8
  against 3, 9 against 3), and pass restored. It also fails P6's forward case (its first pass reads 1
  submission, not the blocks), as it must.

## P6: the abort between passes

- **Question.** Does a check that throws at its second call reject with `ABORT` after the first pass's
  submissions alone, leaving the forward able to predict within bound from row 0; and does a backbone
  over the graphics forward claim no row an aborted pass wrote?
- **`Backbone.ts`, read and not written.** `#predict` calls `#rewind` before the forward: on a base of
  attention blocks alone `#rewind` sets the cached list to the shared prefix before `past`, and on a
  base with delta blocks to the empty list; `#predict` sets the list to the sequence only after the
  forward resolves. A rejected forward therefore leaves only rows the forward never wrote claimed.
- **Instrument.** "rejects %s at the check before its second pass of rows with ABORT, …" (chunk 4,
  both tiny bases: the submit recorder reads the base's block count, then `predict` from row 0 sits
  within the cold bound) and "leaves a backbone over %s claiming no row an aborted pass wrote, …"
  (chunk 4: `predict` of `ROWS`' first 4 rows, then `ROWS` under a signal that a pass-through over
  the queue's `onSubmittedWorkDone` aborts at the first wait between passes, then `ROWS` again within
  the cold bound). A backbone that kept `ROWS` as its cached list would run from row 11 over cache
  rows 8 to 10 that no pass wrote (Llama), or from row 4 over delta state past row 8 (hybrid).
- **Threshold.** `ABORT`, the block count, and a ratio at most 1, on both bases and routes.
- **Outcomes.** All hold: P6 holds. A submission after the abort, or a ratio past 1: a defect.
- **Control.** Mutations 1 and 2 fail the forward case. The backbone case has no mutation control,
  because `Backbone.ts` is held by `s2-draft-trim` and a mutation writes it; recorded as a limit.

## The loss named in the refusal (the Orchestrator's addition)

- **Question.** When a readback cannot be mapped because the device was lost, does the `DEVICE`
  refusal name the loss from `device.lost`?
- **Instrument.** "names the device loss in the DEVICE refusal of a readback its destroyed device
  cannot map": the first `check` destroys the forward's device; the refusal's message holds "the
  device was lost with the reason 'destroyed'" and its `context.lost.reason` is `'destroyed'`.
- **Threshold.** Both, on both routes.
- **Outcomes.** Both hold: the case holds. The message without the loss: the loss read races the
  refusal, a defect to diagnose.
- **Control.** `s2-submit-mutate-4.md` (the loss read returns nothing) under
  `S2_SUBMIT_ROUTES=nvidia VITEST BROWSER`: must fail this case and pass restored.

## P7a and P8a: the real file in s2-gpu's page

- **Question.** Does `qwen-016`'s first `predict` (1,713 rows from row 0) on the 0.8B `q8_0` file
  return on each route at the default chunk, and how long is each interval between checks?
- **Instrument.** `tmp/probes/s2-submit/hang.spec.ts` through
  `S2_GPU_SERVE=clean S2_GPU_SPECS=hang S2_GPU_ROUTES=<route> VITEST REAL`: the backbone's graphics
  forward driven directly, its `check` printing each interval as it lands, then a summary line.
  Interval 0 runs from the call to the first check (pipeline creation, no submission); each later
  interval bounds every submission of one pass of rows, the last one also the readout and readback.
  At 1,713 rows and chunk 128 there are 14 passes, 15 checks, and intervals 1 to 14.
- **Threshold.** NVIDIA: the call returns and every interval from 1 on is under 1,000 ms. Intel: the
  call returns; its intervals are printed.
- **Outcomes, fixed first.**
  1. Both return, NVIDIA's intervals under 1 s: the default stands.
  2. NVIDIA returns and Intel loses its device: Intel runs again at `S2_SUBMIT_CHUNK=32`, and a
     return lowers the default to 32 after P9 is read again at 32.
  3. NVIDIA loses its device: stop, as a design question.
  An NVIDIA return with an interval of 1 s or more, and no loss, is none of the three: stop and
  report it, since the brief's bar is unmet while no outcome rules it.
- **Control.** The same spec on NVIDIA at `S2_SUBMIT_CHUNK=512` (passes of 512, 512, 512, and 177
  rows, each submission one block): by H1h's cost fit (`t(n) = 2.446 n + 0.000617 n²` ms) a 512-row
  pass runs about 1.4 s, so an interval of at least 1 s must print, while each submission stays one
  block of 512 rows, far under the device's 2 s limit. An interval of 1 s or more must read; none
  reads as an instrument that cannot fail. The unsplit forward's loss in the harness's page is the
  recorded control Fable names (ledger.md:120); a whole-forward run here would hold one submission of
  about 6 s, so it is not rerun.

## P9: the cost (`--solo`, NVIDIA)

- **Question.** Does the split cost the one-row step nothing outside the identical sides' spread, and
  `qwen-017`'s 303-row prefill at most 5%?
- **Instrument.** `tmp/probes/s2-submit/cost.spec.ts` through
  `S2_GPU_SERVE=clean S2_GPU_SPECS=cost S2_GPU_ROUTES=nvidia VITEST REAL` as a `--solo` ticket after
  the Orchestrator's message that the peers are told. Three forwards over one loaded context:
  `whole` and `twin` at a chunk of the limit times the blocks (one pass and one submission per
  command, the unsplit forward), `split` at the default. 10 rounds after one untimed warm round, the
  three sides in an order rotating by round; each sample is the 303-row prefill from row 0, then a
  one-row step from row 303, each timed alone with `performance.now()`. The summary gives each
  side's median and median absolute deviation, `identical` (twin minus whole), `difference` and
  `relative` (split against whole), and `spread`, the largest of the identical sides' absolute median
  difference and the two identical sides' deviations.
- **Threshold, fixed before the run.** Prefill: `relative` at most 0.05. Step: the absolute
  `difference` at most `spread`. The fit predicts a prefill cost of about 2%; a step at one row is
  one submission on both sides.
- **Outcomes.** Both hold: criterion 3 holds. The prefill past 5%: stop and report with the summary,
  a cost question for the Orchestrator. The step outside the spread: report it with the summary,
  since one row is one submission on both sides and a difference then reads the host, and rerun once
  after the host's other load is read.
- **Control.** The same `--solo` spec at `S2_SUBMIT_CHUNK=8` (38 passes of 8 rows, each with its
  wait): its prefill `relative` must read past 0.05, or the instrument cannot read the slowdown the
  bar names. The identical sides calibrate the spread in every run.

## Not read here

- The 4,103-row image prompt: the graphics half refuses images with `ARGUMENT`.
- A long `embed` on a slow card keeps long dispatches; recorded as a limit, not read.
- Whether Windows times a submission or a dispatch; the split bounds both.

## Amendments

**2026-11-30, after a result (P9, ticket 17: the prefill +7.1% against the 5% bar), admitted by the Orchestrator on Fable's ruling (`tmp/units/s2-submit-budget.md`).** No bar moves; the subject read changes.

- **First, a confirming `--solo` ticket**, P9c: the existing cost probe at `S2_SUBMIT_CHUNK=303`, no code change, so the 303-row prefill runs as one pass of rows in 24 one-block submissions against one submission. It prints the 0.8B file's block count. Its outcomes:
  1. The split's `difference` at least 14 ms and above `spread`: the cost is per submission; build the budget below.
  2. The `difference` under 14 ms: the cost is per pass of rows; build nothing, and the reading returns to the planner.
- **On outcome 1, the build:** `GraphicsForwardOptions.budget` with `FORWARD_BUDGET` 384; a pass of `count` rows puts `max(1, floor(budget / count))` blocks in each submission; `chunk` means rows alone; `ARGUMENT` for a `budget` that is no positive integer.
- **The rows that change:**
  - P1 adds literal rows at 384.
  - P2, P5, and P6 pass `budget` equal to `chunk`, so their counts hold. P5 adds `chunk` 4 with `budget` 8 (6, 1, 3) and `chunk` 12 with `budget` 24 (2, 1, 2), and mutation 1 must also fail the first of them.
  - P3, P4, and the loss case are unchanged.
- **Read again:**
  - **P9**, `--solo`, under a new suffix: `whole` and `twin` at a `chunk` of the limit and a `budget` of the limit times the blocks, `split` at the defaults, the same 5% bar and step bar, the control at `S2_SUBMIT_CHUNK=8`.
  - **P7a**, as one ticket, its threshold unchanged.
  - **P8a**, its outcomes: (1) it returns, so 384 stands; (2) the device is lost, so rerun at `budget` 256, a return making 256 the default after P9 is read again at 256; (3) lost at 256 too: stop, as a design question.

**2026-11-30, after a result (P9c read outcome 2: one pass in 24 one-block submissions read −9.9 ms, so the cost rides on passes of rows), admitted by the Orchestrator on Fable's second ruling (`tmp/units/s2-submit-pass.md`).** The `budget` build lapses. No bar moves; the subject read changes.

- **First, a confirming `--solo` ticket**, P9d: the existing cost probe at `S2_SUBMIT_CHUNK=302`, no code change, so the 303-row prefill runs as passes of 302 rows and 1 row with one wait, the remedy's worst shape. Its outcomes:
  1. The split's `difference` at most 38 ms (5% of the whole side's 762 ms): build the rule below.
  2. Above 38 ms: build nothing, and the reading returns to the planner.
- **On outcome 1, the build:**
  - `computeRowPasses(from, to, chunk?, taper?)`: with a `taper`, a pass from cached row `start` runs `max(1, round(chunk × taper / (taper + start)))` rows; with none, as today, so the CPU half and every committed digest are untouched.
  - `GraphicsForwardOptions.taper` with `FORWARD_TAPER` 1280, and `FORWARD_CHUNK` 320; `ARGUMENT` for a `taper` that is no positive integer.
  - `computePassSubmissions` and `embed` unchanged.
- **The rows that change:**
  - Node: `computeRowPasses` with a `taper` (the 1,713-row list 320, 256, 221, 197, 180, 167, 156, 147, 69; `(0, 303, 320, 1280)` one pass; `(0, 12, 6, 6)` 6, 3, 2, 1; refusals at 0 and 1.5).
  - Check counts: `chunk` 6, `taper` 6 on 12 rows, 5 checks.
  - Submission counts: `chunk` 6, `taper` 6 on the tiny Llama base, 7, 1, 3.
  - Within bound: `chunk` 6, `taper` 6, cold and warm from row 5.
  - A `taper` refusal.
  - Every existing row unchanged.
  - A new mutation 5 (no `taper` passed) must fail the new check-count row (3 against 5) and submission row (6 against 7). Mutations 1 and 2 rerun.
- **Read again, thresholds unchanged:**
  - **P7a:** every NVIDIA interval under 1 s, nine passes expected; its `chunk` 512 control stands.
  - **P8a,** its outcomes:
    1. It returns, so the defaults stand.
    2. The device is lost, so group submissions by the pass's weight (its rows × (`taper` + `start`) / `taper`) and read again.
    3. Lost again: stop, as a design question.
  - **P9,** `--solo`, new suffix, at the defaults: the same 5% bar and step bar, its `chunk` 8 control as committed.
