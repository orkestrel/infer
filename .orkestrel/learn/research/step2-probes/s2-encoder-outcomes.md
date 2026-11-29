# s2-encoder: outcomes fixed before the first ticket

Drafted 2026-11-29 in the s2-encoder worktree on learn's `main` at `3f5972b`, before any ticket ran.
The Orchestrator commits this file before ticket 1 starts; nothing in it changes after a reading
exists, and a change before one is reported with its date and reason.

## The question

Does the promoted tiled vision attention keep learn's strict bits, keep the fast mode's bits or its
bound, and beat learn's own per-patch pass by claim 8's factor (`designs/both-hosts.md` claim 8,
§ 3 risk 8, § 5's encoder row; `research/step2-probes/s2-tile-outcomes.md`)?

## What changed, and the two arms

- **The export.** The kernel module gains `attendTile`, appended last to both builds' function
  lists, so `attend`'s bytes and `exponentiate`'s index are unchanged
  (`emitAttendTile`, `emitTileItem`, `emitMember`, `emitPositions`, `src/core/helpers.ts`). It
  takes `attend`'s 13 parameters with the seventh, `ratio`, holding the tile's patch count
  (`TILE_LOCALS`, `src/core/constants.ts`), so learn's own `emitDot` and `emitPosition` run in it
  unchanged. One item is one head of a tile of up to `ATTEND_TILE` (16) patches; the loop nest is
  position outermost, then the tile's patches, each patch's peak and mass kept in its own local
  (16 `f32` and 16 `f64` locals, no scratch memory). Per output element the order of every
  operation is `emitItem`'s: the peak over positions 0 to `past`, the row zeroed, each position's
  weight added to the mass and its weighted value row to the output row in position order, then
  the division by the mass. Bit equality is therefore the claim, in both modes, since the fast
  body keeps the fast pass's order too.
- **The dispatch.** `THREAD_OPCODES.attendTile` (12); the worker program maps it to the export by
  name. `ThreadExecutor.attend` dispatches one tile at a time over the tile's heads
  (`computeVisionTiles`, `buildVisionTileArguments`); `Kernel.attend`, and through it
  `SerialExecutor.attend`, runs a share of patch heads in the tiles `computeVisionTiles` splits it
  into, and keeps `attendRows` one patch at a time where the context carries no module.
- **Learn's own pass, the base arm.** The main checkout's `src`, which the probe project's `@src`
  resolves to: `ThreadExecutor` dispatching the `attend` export one patch at a time. The tiled arm
  is the worktree's `src/core`, imported by path. Both arms run in one process, each on its own
  executor and its own host of 15 workers; the synthetic tickets share one memory, so the two
  differ only in their `src/core`. The worktree merges `main` before the first ticket, so the two
  trees differ by this change alone.

## Fixed parameters

| Parameter | Value | Why |
| --- | --- | --- |
| Rows | `Math.sin(index * 0.7) / 2` over the fused rows, the 0.8B projector's shape, a layout for 4,080 tokens | `s2-tile`'s |
| Warm-up | 1,020 patches, each arm once, bits compared | 63 tiles and a partial tile of 12 |
| Counts | 4,080 and 8,160 patches | `s2-tile`'s |
| Rounds at 4,080 | 6: learn's pass, learn's pass again (the identical side), the tiled pass, one round per order of the three | the identical side reads the spread |
| Rounds at 8,160 | 4, the lead alternating; round 0's learn pass is the reference | fits the cap |
| Images | the 33 `arms.test.ts` encoded, by the first 12 hex digits of each file's SHA-256, collected from the `images` set and the `addenda` supplement, at a limit of 300 tokens, in three parts: `large` (2 at 300 tokens), `middle` (6, 192 to 88), `small` (25, 70 to 12) | each part fits a ticket |
| `B_real` | 4e-3, `compare.test.ts`'s relative L2 distance | `regenerate.md` |
| Statistics | median, median absolute deviation, minimum, maximum per arm; per-round ratio of learn's time to the tiled time | `s2-tile`'s |

## Readings and their thresholds

1. **Strict bits (claim 8, row 1).**
   - The synthetic strict passes: 0 differing elements at 1,020 (the warm-up), every tiled pass at
     4,080 (6) and 8,160 (4). Every pass of learn's own arm, the identical side included, 0
     against the reference: learn's pass is deterministic, or the comparison is broken.
   - The 33 images, strict: each image's tiled embedding 0 differing elements from learn's own.
   - The committed strict digest cases read unchanged on the serial and thread executors in Node:
     `tests/src/core/encoders/Encoder.test.ts`, the vision cases of `tests/src/core/executors/` and
     `tests/src/core/kernels/Kernel.test.ts`, and `tests/src/server/kernels/integration.test.ts`,
     through the `src:core` and `src:server` tickets, every one of their cases passing with no line
     of those cases changed. The browser project reads on `main` after the fold.
2. **Fast mode (row 2).** The fast body keeps the fast pass's order, so the reading expected is
   bit equality: every fast tiled pass at 1,020, 4,080, and 8,160, and each of the 33 images'
   fast embeddings, 0 differing elements from learn's own fast pass.
   - If any fast reading differs, the bound branch reads instead: each of the 33 images' fast
     embeddings within `B_real` of learn's own fast pass, and the window control past `B_real` on
     each image, read in the reserve tickets by `mutate.ts` with the edit of `window.md` applied to
     the worktree and the image tickets rerun on the mutated tiled arm.
3. **The factor (row 3).**
   - `S` is the spread at 4,080: the largest of each round's ratio of learn's time to the identical
     side's time and its reciprocal, read per mode.
   - The factor `F` at a count is learn's median over the tiled median.
   - **Strict:** `F(4,080) ≥ 2.13`, and every per-round ratio at 4,080 exceeds `S`; at 8,160,
     `F > S` and every per-round ratio exceeds `S` (the strict `S`).
   - **Fast:** at both counts, `F > S` and every per-round ratio exceeds the fast `S`; `F` is
     recorded, with no bar on its size.
   - **Prices**, each mode: the conservative factor `Fc = min(F(4,080), F(8,160))`; the
     16,320-patch block's price is 108.4 s strict and 107.4 s fast, each divided by its `Fc`.
4. **Control (row 4).** By `mutate.ts` with `window.md` (the tiled window one row short, in
   `emitTileItem`), the committed compiled strict case of `Encoder.test.ts` fails at its
   `.toBeLessThan(9e-4)` line; the tile case of `Kernel.test.ts` fails at its `toStrictEqual` line
   in each of its 8 rows, and the committed shares case at its `.toBeLessThan(1e-5)` line; the
   restored run passes every selected case.

## Outcomes and what each means

1. **Bit-equal and faster.** Rows 1, 2 (bit-equal), 3, and 4 hold: `ENCODER-READY`, claim 8's
   strict bits and factor read, the fast factor recorded, the prices reported.
2. **Fast within the bound.** Rows 1, 3, and 4 hold, and the fast mode reads within `B_real` with
   its window control past it on all 33 images: `ENCODER-READY`, the fast mode recorded as bound,
   not bit-equal, with the first differing element named.
3. **Strict bits move.** A strict tiled pass or image differs in any element, or a committed strict
   digest case fails: read the first differing element and the code path that wrote it. One fix of
   a defect in the unit's own copy, reported as a post-result change, then the reading reruns in a
   reserve ticket. A second difference stops the unit (brief 1's deviation contract; the design's
   encoder stop: a design question admitting a bound). The comparison is never loosened.
4. **Below the bar.** The strict `F(4,080) < 2.13`, or a round inside `S` at either count: the unit
   stops and reports; the bar is never loosened.
5. **Fast outside the bound.** A fast image past `B_real`, or the window control inside it: the
   unit stops and reports.

**The reading is refused, and no outcome reads,** when any of these happens; the ticket is fixed or
rerun in a reserve ticket:

- the synthetic control reads 0 differing elements, or leaves a non-finite element;
- the images' planted control, the lowest bit of the first element of each part's first tiled
  embedding flipped, reads other than 1 differing element;
- a pass of learn's own arm differs from the reference;
- any pass or embedding holds a non-finite element;
- a summary is empty or holds a non-finite number;
- the image collection misses any of the 33 ids or reads another token count for one;
- the cap ends a ticket before its rows complete.

## The controls, and how they must fail

- **The synthetic control**, in the strict and fast 4,080 tickets: the worktree's `attendTile`
  export, on the calling thread, one tile at a time over every head of 1,020 patches, its `past`
  argument one short, so every patch attends every patch but the last. Against learn's own
  1,020-patch pass it **must** differ in more than 0 elements (close to all 783,360, since the
  missing row changes every softmax), every element finite. It shows the comparison can fail on a
  window fault inside the tiled export.
- **The planted image control**, in each image ticket: one bit flipped must read exactly 1
  differing element, so the image comparison reads a one-bit difference.
- **The mutation**, row 4.

**Coverage.** Both modes; the 0.8B projector's shape, 768 wide, 12 heads of 64; synthetic rows at
1,020 (a partial tile), 4,080, and 8,160 patches; the 33 real images at up to 300 tokens (1,200
patches, a partial tile at the last); Node 22 on this host. Not covered: 16,320 patches (priced,
not run), the browser (read on `main` after the fold), and a hardware family other than this host's.

## Tickets, in order

Each runs as one background command with a 1,800,000 ms background timeout, through
`node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-parallel/scripts/lane.ts --label s2-encoder --journal <home>/WebstormProjects/learn/tmp/units/s2-encoder-<n>.jsonl --errors <home>/WebstormProjects/learn/tmp/units/s2-encoder-<n>.err --cap 290 -- <command>`,
after `export PATH="/c/Users/<user>/scoop/apps/nodejs22/current:$PATH"`, one at a time, on the
Orchestrator's message; exit 69 reruns under the same number. `NPM` stands for
`node <home>/scoop/apps/nodejs22/current/node_modules/npm/bin/npm-cli.js`, and `VITEST` for
`node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache`. No measurement of
these commands in this tree exists; the check estimates are guesses, the synthetic ones are scaled
from `s2-tile`'s readings (learn's pass 7,725 ms at 4,080 and 32,635 ms at 8,160), and the image
ones from `price.json`'s 27 s for a 300-token strict encode.

From the worktree's root:

1. `s2-encoder-1`, the one format write over the owned files, about 10 s:
   `node node_modules/oxfmt/bin/oxfmt --config .oxfmtrc.json --write src/core/constants.ts src/core/helpers.ts src/core/kernels/Kernel.ts src/core/executors/ThreadExecutor.ts tests/setup.ts tests/setup.test.ts tests/src/core/helpers.test.ts tests/src/core/kernels/Kernel.test.ts tests/src/core/compilers.test.ts`
2. `s2-encoder-2`, `NPM run format:check`, about 20 s.
3. `s2-encoder-3`, `NPM run lint:check`, about 30 s.
4. `s2-encoder-4`, `NPM run check`, about 60 to 150 s.
5. `s2-encoder-5`, `NPM run test:policy`, about 30 s.
6. `s2-encoder-6`, `VITEST --reporter=dot --project src:core`, about 60 to 180 s. Until the edit
   file folds, `tests/src/core/index.test.ts` must fail at its one assertion with exactly the 8 added
   names (`ATTEND_TILE`, `TILE_LOCALS`, `buildVisionTileArguments`, `computeVisionTiles`,
   `emitAttendTile`, `emitMember`, `emitPositions`, `emitTileItem`) as its whole difference, and
   every other case pass; any other failure is a defect.
7. `s2-encoder-7`, `VITEST --reporter=dot --project src:server`, about 60 to 150 s.
8. `s2-encoder-8`, `VITEST --reporter=dot --project setup`, about 30 to 90 s.
9. `s2-encoder-9`, with `STUDY_OLLAMA="<home>/scoop/apps/ollama-full/current/ollama.exe"`
   exported, `VITEST --reporter=dot --project service:ollama tests/services/ollama/images.test.ts`,
   about 30 to 60 s; it reads committed fixtures, starts no daemon, and never reaches port 11434.

From the main checkout's root, each with `--reporter=verbose --project probe`:

10. `s2-encoder-10`, `factor.test.ts -t "strict mode at 4080 patches"`, about 130 to 170 s.
11. `s2-encoder-11`, `factor.test.ts -t "strict mode at 8160 patches"`, about 190 to 240 s.
12. `s2-encoder-12`, `factor.test.ts -t "fast mode at 4080 patches"`, about 120 to 170 s.
13. `s2-encoder-13`, `factor.test.ts -t "fast mode at 8160 patches"`, about 180 to 240 s.
14. `s2-encoder-14`, `images.test.ts -t "strict mode's large images"`, about 100 to 130 s.
15. `s2-encoder-15`, `images.test.ts -t "strict mode's middle images"`, about 130 to 180 s.
16. `s2-encoder-16`, `images.test.ts -t "strict mode's small images"`, about 90 to 150 s.
17. `s2-encoder-17`, `images.test.ts -t "fast mode's large images"`, about 80 to 120 s.
18. `s2-encoder-18`, `images.test.ts -t "fast mode's middle images"`, about 110 to 160 s.
19. `s2-encoder-19`, `images.test.ts -t "fast mode's small images"`, about 80 to 140 s.
20. `s2-encoder-20`, `verdict.test.ts`, about 10 s; it times nothing.

From the worktree's root:

21. `s2-encoder-21`, the mutation, about 60 to 90 s:
    `node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-falsify/scripts/mutate.ts --edits <home>/WebstormProjects/learn/tmp/probes/s2-encoder/window.md -- VITEST --reporter=verbose --project src:core tests/src/core/encoders/Encoder.test.ts tests/src/core/kernels/Kernel.test.ts -t "through the compiled kernel"`

Reserves, `s2-encoder-22` on: a rerun of a ticket after a probe or source fix, with that ticket's
command; the fast bound branch's window-control image tickets, under `mutate.ts` with `window.md`.

What the commands reach:

- the worktree's and the main checkout's source and tests, read-only, and the main checkout's
  `node_modules` through the worktree's junction;
- the header and tensors of `tmp/ref/qwen35/projector.gguf`, read-only;
- the sealed `images` and `addenda` sets' scenario files under `studies/`, read-only;
- a shared WebAssembly memory of about 618 MB and two hosts of 15 workers in each synthetic
  ticket; two encoders at a limit of 300 tokens and two hosts of 15 workers in each image ticket;
- `tasklist`, twice per probe ticket;
- the Ollama executable's path, named for the service project's setup in ticket 9 only.

No network, no daemon, and no tracked file. The probe tickets write `factor-*.json`,
`images-*.json`, and `verdict.json` in `tmp/probes/s2-encoder/`; `mutate.ts` writes its scratch
under `tmp/probes/mutate/` and restores `src/core/helpers.ts`.
