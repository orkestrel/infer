# s2-tile: outcomes fixed before the first ticket

Drafted 2026-11-29 on learn's `main` at `d0c91ff`, before any ticket ran. The Orchestrator commits
this file before ticket 1 starts; a change after a result exists is reported as a post-result
change, with its date and reason.

## The question

Does tiling the queries of learn's strict vision attention keep its bits, and how much of the
108.4 s that one block takes at 16,320 patches does it remove (`designs/both-hosts.md` claim 8 and
§ 3, risk 8)?

Learn's pass (`ThreadExecutor.attend`, `src/core/executors/ThreadExecutor.ts:148`) dispatches one
patch at a time, each worker running one of the patch's 12 heads through the kernel's `attend`
export (`buildVisionAttendArguments`, `src/core/helpers.ts:11307`). For each head, the export reads
every patch's key row twice, once for the peak and once for the weights, and every value row once
(`emitItem`, `src/core/helpers.ts:5989`). Each read takes 256 bytes from a 9,216-byte fused row,
and every patch repeats it.

## The probe

`tile.ts` builds learn's own strict shared module (`buildKernel(true, true)`). It replaces only the
module's `attend` body, after checking that the body it replaces is byte-for-byte
`emitAttend(true)`. Learn's untouched `ThreadExecutor` runs both arms over one shared memory, so the
two arms differ only in that one function body.

- **The tiled body.** It reads the patch from its arguments. A patch that does not open a tile of
  16 returns at once. A patch that opens one runs the head for the tile's 16 queries, or fewer for
  the last tile. The loop nest is position outermost, then the tile's queries. Each step is learn's
  own `emitDot(true)` in the peak pass and learn's own `emitPosition(true)` in the weighted pass,
  unchanged. Each query's peak and mass are stored in a scratch page past learn's layout between
  steps, and an f32 or f64 store and load returns the same bits. Per output element, the order of
  every operation is learn's: the peak over positions 0 to the last, the row zeroed, each
  position's weight added to the mass and its weighted value row added to the output row in
  position order, then the division by the mass. Bit equality is therefore the claim. Each key
  and value row is fetched from memory once per tile instead of once per query, and the other 15
  queries read it from the cache.
- **Costs the copy carries and a promoted pass would not.** These make the reading conservative.
  15 of every 16 patch dispatches do no work but still pay one wake of every worker. The peak and
  mass make a scratch round trip at every step.
- **The rows.** `s1-attend`'s deterministic sequence `sin(index * 0.7) / 2` fills the fused rows,
  laid out for 4,080 tokens as `research/attend/price.test.ts` laid them out.
- **The bit comparison.** Before each pass, every output element is set to the NaN bits
  `0x7fc00001`. After the pass, the probe counts the elements whose 32 bits differ from learn's
  reference pass and names the first one that differs. It also checks that every output element
  is finite, which shows the pass wrote the whole region.

## Fixed parameters

| Parameter | Value | Why |
| --- | --- | --- |
| Mode | strict | the mode whose bits claim 8 seals |
| Tile | 16 queries | each head's 16 query rows and 16 output rows (8 KiB) sit in a 32 KiB L1 data cache beside one key row and one value row |
| Warm-up | 1,020 patches, each arm once, bits compared | the kernel's functions move to V8's optimizing tier before a timed pass; 1,020 = 63 tiles plus a partial tile of 12 |
| Fixed count | 4,080 patches, a quarter of 16,320 | from `price.json`, learn's pass should take 3.6 s (if the cost per position stays at its 1,200-patch value) to 6.8 s (if it reaches the 16,320-patch value) |
| Ticket 1 repeats | 6 rounds: learn's pass, learn's pass again (the identical side), the tiled copy, in each of the six orders of the three | each arm takes each position twice; the identical side measures the run's own spread |
| Scaling count | 8,160 patches, half of 16,320 | learn's pass should take 14.5 to 27 s, the tiled copy less, so 4 rounds fit a 290 s ticket |
| Ticket 2 repeats | 4 rounds, learn's pass and the tiled copy taking turns to lead | the alternating lead `interleave.ts` requires |
| Statistics | median, median absolute deviation, minimum, maximum per arm; the per-round ratio of learn's time to the tiled copy's | `interleave.ts`'s report |

**Why the interleave runs in one process, not through `interleave.ts`.** That script starts a
fresh process for every sample. Each sample here would have to rebuild the 618 MB memory, start 15
workers, and warm the kernel before its timed region. At 8,160 patches, an even-round comparison
done that way does not fit a 290 s ticket. The probe keeps the script's rules instead: every arm
leads in turn, an identical side calibrates the run, the report gives medians and median absolute
deviations, and the result is a ratio between arms, never an absolute time compared with a reading
from another moment.

## Readings and their thresholds, fixed first

- **Bit-equal.** Every tiled pass has 0 differing elements: the warm-up pass at 1,020 patches
  (measured against learn's warm-up pass), all 6 tiled passes at 4,080, and all 4 at 8,160.
- **Learn's pass is deterministic.** Every pass of learn's own module, the identical side included,
  has 0 differing elements against the reference. If this fails, the comparison is broken.
- **The spread `S`.** At 4,080, take each round's ratio of learn's time to the identical side's time,
  and each ratio's reciprocal. `S` is the largest of these.
- **Faster at a count.** The factor `F` is learn's median time divided by the tiled copy's median
  time. The tiled copy is faster at a count when `F > S` and the smallest per-round ratio of learn's
  time to the tiled copy's time also exceeds `S`. At 8,160 the run has no identical side, so `S`
  comes from 4,080. **Faster** means faster at every count read.
- **The price's scaling rule.**
  - The conservative factor is `Fc = min(F(4,080), F(8,160))`, or `F(4,080)` alone if ticket 2
    reads nothing.
  - The conservative price of the tiled 16,320-patch block is `108.4 s / Fc`. This applies the
    measured factor to learn's own measured block.
  - The quadratic price is the tiled copy's median time at 8,160 times 4, or its median time at
    4,080 times 16 if ticket 2 reads nothing. Attention work grows with the square of the patch
    count, and this price assumes the tiled copy's cost per position stops growing past the count
    read.
  - As a check on the rule, the probe also reports learn's own quadratic price, its median at
    8,160 times 4, beside its measured 108.4 s.
  - *Unverified:* the factor should not fall as the count grows. Learn's cost per position rises
    with the count: `price.json` read 313.4 ms at 1,200 patches and 109.8 s at 16,320, which is
    1.87 times quadratic growth, because its key and value rows stop fitting in the cache. The
    tiled copy fetches each row once per 16 queries, so its cost should rise less. The minimum in
    `Fc` covers the case where this argument is wrong.
- **Worth having.** `Fc ≥ 1.2`, meaning the block falls by at least 18 s of its 108.4 s. Below that,
  the gain is small beside the rest of a large encode. A large strict encode takes about 27
  minutes, mostly attention (`plan.md` § State), and the long-ticket bound is 19 minutes.
  - *Observation:* a large strict encode would take about 27 minutes minus
    `layers × (108.4 s − the conservative price)`, with `layers` read from the projector.

## Outcomes and what each means

1. **Bit-equal and faster, priced.** Every tiled pass is bit-equal, the tiled copy is faster, and the
   probe returns `Fc` with both prices.
   - **1a, `Fc ≥ 1.2`.** `s2-encoder` promotes the tiled body into learn's kernel. The promoted pass
     dispatches one tile at a time instead of returning from 15 of 16 patches. The strict digest
     holds by construction, and the encoder's digest case still gates it. Claim 8's factor is
     `Fc`, and `s2-encoder` reads it as a ratio against learn's own pass, interleaved under one
     host load, not against the 108.4 s figure from another moment. The fast mode builds from
     the same emitters, so its tiled body follows, and its `B_real` bound gates it instead of
     bits.
   - **1b, `1 < Fc < 1.2`.** Tiling works but gains little. Claim 8 can still be met at `Fc`. The
     Orchestrator rules whether `s2-encoder` promotes it alone or pairs it with another change,
     such as using all 15 workers instead of 12, or storing the scores to skip the second key
     pass.
2. **Bit-equal and not faster.** The bits hold, but `F ≤ S`, or a per-round ratio falls inside
   `S`, at some count. Query tiling alone does not make the encoder faster, so claim 8 has no
   factor from this lever. A design question goes ahead of `s2-encoder`: the cost is not the
   repeated key and value traffic. Candidates are the scalar strict exponential, the two key
   passes, the 3 idle workers, or the per-patch dispatch.
3. **Not bit-equal.** A tiled pass differs from learn's pass in at least one element. First, read
   the first differing element and the code path that wrote it. If the cause is a defect in the
   copy, fix it inside this folder, report the fix as a post-result change, and rerun in the
   reserve ticket. If tiling itself cannot keep the order, the design's stop applies
   (`designs/both-hosts.md` § 5, the encoder row: "A tiled pass that isn't bit-equal → A design
   question admitting a bound"). The comparison is never loosened.

**The reading is refused, and no outcome reads,** when any of these happens:

- the control reads 0 differing elements;
- a pass of learn's own module differs from the reference;
- any pass leaves a non-finite element;
- a summary is empty or holds a non-finite number;
- the cap ends ticket 1 before its rounds complete.

The probe is then fixed or rerun in the reserve ticket.

## The control, and how it must fail

The control is the tiled copy with its window one row short. Its last position is `past − 1`
instead of `past`, so every query attends every patch except the last, as `s1-attend`'s window
control did (`research/attend/window.md`). It goes through the same splice and the same comparison
against the same reference at 4,080 patches. **It must fail:** its differing count must be above
0, and it should be close to all 3,133,440 elements, because the missing row changes every
softmax. Every element must still be finite, which shows that the control wrote its whole region
and that the difference comes from the window fault. The control also shows that the spliced body
is the one that ran: if learn's original `attend` were still in the module, the control would read
bit-equal.

**Coverage.** The strict mode only. The 0.8B projector's shape: 768 wide, 12 heads of 64.
Deterministic synthetic rows. The counts 1,020 (which includes a partial tile), 4,080, and 8,160.
Not covered: the fast mode, real image rows, a run at 16,320 patches, and a dispatch of one tile at
a time.

## Tickets, in order

Each ticket runs from learn's root as one background command, its background timeout 1,800,000 ms.
Each one reads a timing, so each is `--solo` and runs only when the Orchestrator's message names it.

1. `s2-tile-1`, `--cap 290`, `--solo`, estimated 60 to 130 s:

   ```
   export PATH="/c/Users/mikes/scoop/apps/nodejs22/current:$PATH" && node C:/Users/mikes/WebstormProjects/scaffold/.agents/skills/orkestrel-parallel/scripts/lane.ts --label s2-tile --journal tmp/units/s2-tile-1.jsonl --errors tmp/units/s2-tile-1.err --cap 290 --solo -- node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s2-tile/tile.test.ts
   ```

2. `s2-tile-2`, `--cap 290`, `--solo`, estimated 75 to 220 s:

   ```
   export PATH="/c/Users/mikes/scoop/apps/nodejs22/current:$PATH" && node C:/Users/mikes/WebstormProjects/scaffold/.agents/skills/orkestrel-parallel/scripts/lane.ts --label s2-tile --journal tmp/units/s2-tile-2.jsonl --errors tmp/units/s2-tile-2.err --cap 290 --solo -- node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s2-tile/scale.test.ts
   ```

3. Reserve, `s2-tile-3`, `--cap 290`, `--solo`: a rerun of ticket 1 or 2 after a probe fix,
   with that ticket's command and `-3` in the journal and errors paths. The lane's exit 69
   triggers a rerun under the same ticket number and does not use this reserve.

What the commands reach:

- the probe project's setup file, `tests/setup.ts`;
- the header of `tmp/ref/qwen35/projector.gguf`, read-only;
- one shared WebAssembly memory of 9,436 pages (about 618 MB);
- two thread hosts of 15 workers each, plus a third, for the control alone, in ticket 1;
- `tasklist`, twice per ticket.

No network, no daemon, and no tracked file. The tickets write `tile.json` and `scale.json` in this
folder.
