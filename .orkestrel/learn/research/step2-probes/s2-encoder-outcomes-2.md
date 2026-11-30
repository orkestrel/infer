# s2-encoder, brief 3: the one tuning step's outcomes, fixed before its first ticket

Drafted 2026-11-29 in the s2-encoder worktree, on its commit after `7e3303e`, before any tuning
ticket ran. The Orchestrator commits this file before ticket 22 starts; nothing in it changes after
a reading exists, and a change before one is reported with its date and reason. The first outcomes
file (`research/step2-probes/s2-encoder-outcomes.md`) stands for every reading it fixed, and ticket
10's reading stays recorded as read: the strict factor at 4,080 patches 1.86, per round 2.11, 1.74,
1.95, 1.95, 1.71, and 1.80 against the identical side's spread of 1.12, with learn's own pass at
6,112 ms and the tiled pass at 3,280 ms (medians), every bit held, the control failing at 783,355 of
783,360 elements.

## The question

Does one bit-preserving speed change to the tiled pass lift claim 8's strict factor at 4,080 patches
to the unchanged bar of 2.13 (`designs/both-hosts.md` § 5, "A missed bar after the one tuning
unit"; `research/step2-probes/s2-tile-outcomes.md` outcome 1b)?

## The candidates

1. **All 15 workers, drafted.** At `7e3303e`, `ThreadExecutor.attend` sends one dispatch per tile
   over that tile's 12 heads, so 3 of the 15 workers sit idle in every dispatch, and a pass of
   4,080 patches makes 255 dispatches. The candidate sends one dispatch for the whole pass over
   every tile's heads, `Math.ceil(patches / ATTEND_TILE) * heads` items (3,060 at 4,080), split
   across all 15 workers by `computeShare`.
   - **The change, by file and function.** `src/core/helpers.ts`: `emitTileItem` reads an item as
     a tile times the heads plus a head, the tile's first patch into the `token` local and the
     run's patches from it into a new local `size`. `emitMember` guards each patch on `size`.
     `emitAttendTile` declares that local. `buildVisionTileArguments` builds a run of any length.
     `computeVisionTiles` becomes `computeVisionRuns`, which joins a share's whole patches into one
     run. `src/core/constants.ts`: `TILE_LOCALS.size` (68). `src/core/executors/ThreadExecutor.ts`:
     `attend`'s vision branch sends one dispatch. `src/core/kernels/Kernel.ts`: `attend` runs each
     run in one export call, so the serial executor's whole share is one call.
   - **Why the bits hold.** Each item still runs one head of one tile, and every output element's
     operations keep `emitItem`'s order. Only which worker runs an item, and when, changes. Bit
     equality is therefore the claim in both modes.
2. **Each score once, not drafted.** Keeping each position's score between the two passes needs
   memory for 16 scores a position for every item a worker runs: 64 bytes a patch per worker, about
   1 MB per worker at 16,320 patches. Two things stop it inside the unit's scope.
   - **No room for the scores.** The vision layout (`computeVisionLayout`) and the encoder's memory
     sizing hold no region for them. Both sit outside the owned regions. Growing an unshared memory
     from the executor would detach the encoder's views.
   - **No per-worker identity.** The thread protocol gives an export call only its share bounds, so
     the kernel can't name each worker's own area without a change to the protocol or the module's
     state.
   - **The ruling it needs.** It is reported to the Orchestrator for a ruling and reads nothing
     here. If candidate 1 alone misses the bar, the miss report names it as the untried candidate
     and states its price: a scratch region per worker in the vision layout, and a per-worker region
     in the protocol or in the module.

## Readings and their thresholds

- **The bit check (ticket 29),** in each mode, on the probe's synthetic rows and memory, as ticket
  10 read them:
  - The arms at 1,020 and 4,080 patches, each pass compared bit for bit with learn's own pass at
    the same count:
    - learn's own pass;
    - the candidate's executor;
    - the per-tile dispatcher, `startTileHost`, which is the tiled pass before the candidate: one
      dispatch per tile over 12 heads, over the candidate's module and worker program.
  - **Strict:** the candidate 0 differing elements at both counts; the per-tile dispatcher 0 at
    both, which shows the before arm reproduces the tiled pass ticket 10 read. **Fast:** both arms
    read; 0 is expected, because the order is kept.
  - **The control:** the export with its window one row short, one call over the whole run, against
    learn's 1,020-patch pass. It must differ in more than 0 elements, every element finite.
- **The candidate's factor (ticket 30),** strict, 4,080 patches. Eight interleaved rounds of four
  arms, each arm leading in two rounds: learn's pass, learn's pass again (the identical side), the
  per-tile dispatcher, and the candidate. Every pass is compared with learn's reference pass.
  - `S` is the largest of each round's ratio of learn's time to the identical side's time and its
    reciprocal.
  - **Kept** when all 32 passes read 0 differing elements, the candidate's factor over the pass
    before it (the per-tile median over the candidate's median) exceeds `S`, and every per-round
    ratio of the per-tile time to the candidate time exceeds `S`.
  - The candidate's factor over learn's own pass is recorded, as an observation.
- **The final strict factor (ticket 31),** read as ticket 10 read it: the same probe, six rounds
  of learn's pass, learn's pass again, and the tiled pass, one per order of the three, plus the
  warm-up bits and the control. It runs `factor.test.ts`'s row
  `reads the strict mode at 4080 patches-tuned`, which writes `factor-strict-4080-tuned.json`.
  - **Met** when the factor, learn's median over the tiled median, is at least **2.13**, and every
    per-round ratio exceeds that ticket's own `S`, with every bit held and the control failing.

## Outcomes and what each means

1. **Kept and met.** Candidate 1 is bit-equal and kept, and the final strict factor at 4,080 meets
   2.13 with every round past `S`. Brief 1's tickets 11 to 21 run as the first outcomes file
   states, with the kept candidate in place. The strict 4,080 factor the verdict reads, and the
   price it prices, is ticket 31's. Then `ENCODER-READY`.
2. **Kept and missed.** Candidate 1 is kept, but the final factor reads below 2.13 or a round
   falls inside `S`: `FACTOR-MISSED`. The unit stops and reports ticket 10's and ticket 31's
   readings with the absolute times, and candidate 2's blocker with its price. The Orchestrator
   takes claim 8's factor to the user.
3. **Not kept.** Candidate 1 reads bit-equal, but its factor over the pass before it, or a round,
   falls inside `S`. Its source is rewritten back to `7e3303e`'s text, so the tiled pass is ticket
   10's: `FACTOR-MISSED`, with no final ticket, reported as in outcome 2.
4. **Bits move.** A strict candidate pass differs in any element. Read the first differing element
   and the code path that wrote it. After one fix of a defect in the unit's own copy, reported as a
   post-result change, the bit check reruns in a reserve ticket. A second difference stops the
   unit, and the candidate is dropped, never loosened.

**The reading is refused, and no outcome reads,** when any of these happens; the ticket is fixed or
rerun in a reserve ticket:

- the control reads 0 differing elements, or leaves a non-finite element;
- the per-tile dispatcher's strict pass differs from learn's, which shows the before arm is broken;
- a pass of learn's own arm differs from the reference;
- any pass holds a non-finite element;
- a summary is empty or holds a non-finite number;
- the cap ends a ticket before its rounds complete;
- any check ticket from 22 to 28 fails, except ticket 26's `index.test.ts`. That file must fail at
  its one assertion with exactly the 8 added names as its whole difference (`ATTEND_TILE`,
  `TILE_LOCALS`, `buildVisionTileArguments`, `computeVisionRuns`, `emitAttendTile`, `emitMember`,
  `emitPositions`, `emitTileItem`), while every other case passes.

**Coverage.** The strict mode for the factor; both modes for the bits; the 0.8B projector's shape on
synthetic rows at 1,020 and 4,080 patches. The checks cover the tiny projectors on the serial
executor, whose runs now hold several tiles in one call, and the Node workers on 1, 2, and 3 workers
(`src:server`). Not covered: candidate 2.

## Tickets, in order

Each runs as brief 1's tickets do, through `lane.ts --label s2-encoder --cap 290`, with its journal
and errors at `tmp/units/s2-encoder-<n>.jsonl` and `.err`, one at a time, on the Orchestrator's
message. Exit 69 reruns it under the same number. `NPM` and `VITEST` are as in the first outcomes
file. The junctions are made from the worktree's root before ticket 22 and removed before the unit
stops. The estimates come from tickets 1 to 10's durations.

From the worktree's root:

22. The format write over the changed files, about 1 s:
    `node node_modules/oxfmt/bin/oxfmt --config .oxfmtrc.json --write src/core/constants.ts src/core/helpers.ts src/core/kernels/Kernel.ts src/core/executors/ThreadExecutor.ts tests/src/core/helpers.test.ts`
23. `NPM run format:check`, about 3 s.
24. `NPM run lint:check`, about 2 s.
25. `NPM run check`, about 4 s.
26. `VITEST --reporter=dot --project src:core`, about 20 s.
27. `VITEST --reporter=dot --project src:server`, about 12 s.
28. `VITEST --reporter=dot --project setup`, about 8 s.

From the main checkout's root, each with `--reporter=verbose --project probe`:

29. `tmp/probes/s2-encoder/bits.test.ts`, the bit check in both modes, about 40 to 70 s.
30. `tmp/probes/s2-encoder/tune.test.ts`, the candidate's factor, about 150 to 190 s.
31. `tmp/probes/s2-encoder/factor.test.ts -t "strict mode at 4080 patches-tuned"`, the final
    strict factor, about 90 to 120 s.

On outcome 1, brief 1's tickets 11 to 21 follow, under their own numbers and commands. Reserves are
`s2-encoder-32` on.

What the commands reach: brief 1's outcomes file's list for the checks and the synthetic tickets,
with a third host of 15 workers in tickets 29 and 30 for the per-tile dispatcher. No network, no
daemon, and no tracked file. The probe tickets write `bits-strict.json`, `bits-fast.json`,
`tune-strict-4080.json`, and `factor-strict-4080-tuned.json` in `tmp/probes/s2-encoder/`.
