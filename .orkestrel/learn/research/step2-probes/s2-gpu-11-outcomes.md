# s2-gpu ticket 11: the placeholder block's timing, outcomes fixed before it runs

Written 2026-11-29 before the ticket ran; nothing in it changes after a reading exists. Committed by
the Orchestrator before the ticket ran.

## Question

Does the 0.8B `q8_0` file's forced read of the control subset, on the graphics half, fit an
ordinary ticket (`--cap 290`)?

## Instrument

`tmp/probes/s2-gpu/block.spec.ts` with `global.ts`, on the NVIDIA card (`S2_GPU_ROUTES=nvidia`,
`S2_GPU_SPECS=block`, `S2_GPU_SERVE=1`), one ordinary heavy ticket.

- **Base:** a placeholder at Qwen3.5-0.8B's widths (`QWEN35_ARCHITECTURE`) with 4 blocks, three
  delta blocks and one attention block, the file's 3-to-1 mix, every matrix `Q8_0` and the 248,320
  by 1,024 embedding included, laid out by `computeWeightLayout` over `buildHybridTensors`' records
  in the file's order, its weights all zeros, under the `qwen` profile's limit of 2,048.
- **Timed, medians of 3 after one warm run each:** `createGraphicsForward`'s load (the weights' copy
  and upload); `embed` at depth 0 and at depth 4 over 1 row and over `P` rows; `predict` over `P`
  rows cold; and a 1-row `predict` after `P` rows. `P` is the median prompt of the control subset.
- **Derived:** one 4-block group's cost `g(n) = embed(4, n) − embed(0, n)`; the full 24-block
  forward `F(n) = predict(n) + 5 g(n)`, since 24 blocks are six such groups; decode `F(1)` and
  prefill `F(P)`. Each scenario costs `F(P) × prompt / P` for its prompt plus `F(1)` for each of
  its later positions, as `StudyAgreementReader.read` forwards the prompt once and one token per
  position after it. The arm's forced-read price sums its scenarios; the load is reported apart and
  scaled from the placeholder's bytes to the file's 811,843,520.
- **Arms priced:** the clean arm as `tests/service/qwen.test.ts` reads it (the `-subset` criteria,
  the `long` stratum cut to its first main scenario), the faulted arm (the subset less `long`), the
  whole control subset, and the full sealed set (every `-bar` criterion's selection).
- **Control:** the depth-4 `embed` must read slower than the depth-0 one at both row counts; a
  group cost of zero or below refuses the reading.

## Outcomes

- **Fits:** the clean arm's forced-read price is at most 150 s, leaving 140 s of the cap for the
  load. Ticket 12 runs as one ordinary ticket per arm, clean then faulted, each loading the file by
  range from `serveRange` on a loopback server.
- **Splits:** above 150 s and at most 600 s. Each arm splits into ordinary tickets by scenario
  ranges of at most 150 s each, its readings joined by id before scoring.
- **Stops:** above 600 s. The unit stops and reports to the Orchestrator for a long ticket or a
  floor-sized subset (design § 3, risk 11).

The full sealed read's price is reported in every outcome; `s2-read` reads it.
