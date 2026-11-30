# s2-harness: outcomes, fixed before any reading

The `opus` unit `s2-harness` wrote these rows on 2026-11-30, before any ticket ran. Each row gives its
question, instrument, threshold, outcomes, and control. A row that reads otherwise than its outcomes
fix stops the unit with a report; nothing is re-read on changed settings.

## H1: the page host's viability (ticket 1, ordinary)

- **Question:** does the page `openHarnessPage` serves carry the switch, hold cross-origin isolation, run
  15 Web Workers and long evaluations, and time a real read at `s2-gpu`'s level?
- **Instrument:** `tmp/probes/s2-harness/host.test.ts`, in the worktree's `probe` project.
- **Threshold:** the switched adapter is not a fallback adapter, and its architecture differs from the
  unswitched page's. The page is isolated with 15 workers started. A 35 s awaited evaluation returns
  35 after more than 30 s. The control subset's load and read each fall within 0.8 to 1.25 of
  `s2-gpu`'s 42.8 s and 37.2 s.
- **Outcomes:**
  - **holds:** ruling 1 stands, with no scaffold file;
  - **switch inert** (the same architecture both ways): stop, and report the scaffold change;
  - **isolation, workers, or evaluation fail:** stop, and report it as a design question;
  - **timing out of level:** record the ratio and continue, with the timing arms marked unpriced until
    one solo reading reads their level.
- **Control:** the unswitched page, which must read the integrated adapter.

## Claim 14 on tiny files (`src:browser`, `tests/src/browser/integration.test.ts`, `describe('page and server')`)

Each server reports in band through `GET /count`: `requests` for the requests it answered, and, for
the relay, `upstream` for the calls that reached its provider.

| Row | Question | Threshold | Control |
| --- | --- | --- | --- |
| load | Does the page, loading the tiny chat base from `serve` by range and caching it, write Node's generation digest? | The page's `computeGenerationParity` equals `parity`'s Node reading and `GENERATION_DIGEST`. The first load counts more than 0 requests; the second load adds 0 and its bytes are equal. | the second load's count |
| relay | Does the relayed reply, seeded at 7 with no earlier thinking, equal the server's direct reply? | The two replies are strictly equal. The relay counts exactly 1 request and 1 upstream call. | another prompt's direct reply differs |
| system | Is a page system message refused unless it is admitted? | `422` naming `messages[0]`, with 0 upstream calls. Under `system.accept`, the reply equals the direct reply, with 1 upstream call. | the admitted case |
| tools | Are page tools refused? | `422` naming `tools[0]`, with 0 upstream calls | none beyond the system row's admitted twin |
| cap | Is the 1,048,576-byte cap enforced? | At the cap, `413` with an empty body; one byte under, `200` with a result frame. | the byte under |
| error | Is a `LearnError` hidden behind the fixed message? | `PROVIDER`, `relay provider failed` | none; its direct `ARGUMENT` refusal is `s2-relay`'s committed row |
| handoff (after `s2-device` folds) | Does a page whose `chooseDevice` verdict refuses hand the conversation to the relay, and get the direct reply? | The refusing reading's reply equals the direct reply. | The refusing reading counts 0 model range requests; the admitting reading counts 0 relay requests. |

- **Outcomes:** every row holds, or the unit stops on the first row that misses.
- **Stop (design R5):** a page digest that differs from Node's on the tiny base stops the unit; it
  brings the arithmetic functions in.

**Amendment, 2026-11-30, after a result (ticket 3, journal `tmp/units/s2-harness-22`):**
- **The result:** `setup:browser`'s `readServedBytes` case read 3 requests where 2 were expected.
- **The cause, from the instrument's side alone:** `createHTTPSource` sends a one-byte size probe,
  `Range: bytes=0-0`, every time a source is created, so a second load always sends that 1 request.
- **What the load row now counts:** the threshold "the second load adds 0" counts the server's range
  requests for the file's bytes, every range but that probe, as design claim 11 words it ("no range
  request for the file's bytes"). `GET /count` reports them as `bytes`. The total `requests` count is
  recorded beside it, and must read exactly 1 more for the probe.
- **Unchanged:** no other threshold or control. The load row had not run when this changed.

## Mutations (each through `mutate.ts`, one ticket each, both exits read)

- **M1, the cache:** `readServedBytes` reads from the upstream source in place of the cached one. It
  must fail the load row at its count assertion.
- **M2, the seed:** `serveRelay`'s provider is unseeded. It must fail the relay row at its equality.
- **M3, the policy:** `serveRelay` admits system messages always. It must fail the system row at its
  `422`.
- **M4, the hand-off** (after `s2-device`): the page branches on an empty `refusals` the other way. It
  must fail the hand-off row at its relay count.

## The rehearsal: the models taken out (ordinary tickets)

- **Question:** does each arm run whole at full scale on tiny files, and what does the harness itself
  cost?
- **Instrument:** `harness.test.ts` `describe('harness rehearsal')` (agreement over all 197 scenarios
  fitted to the tiny base, speed over 5 rounds, judge over 3 repeats of 41 calls); `generation.test.ts`
  `describe('learn against the Ollama protocol fixture on a tiny base, rehearsed')`, its daemon
  `createStudyGenerationFixture` over a tiny base.
- **Threshold:** each case collects only its own cases by its selection, and reads its full row count.
- **Outcomes:**
  - **runs:** each arm's own cost is recorded;
  - **fails:** the arm is repaired before any real ticket;
  - **over its cap:** the arm splits before any real ticket.
- **Control:** each selection lists the cases it collects; a selection that collects another arm's case
  fails.

## FT: first-token time (ruling 2; `--solo`, the peers told)

- **Question:** does first-token time hold a floor fixed from its spread at 5 runs, or does it need 15?
- **Instrument:** SmolLM2-135M-Instruct in the strict mode on 15 Node workers, learn against itself,
  through `readGenerationSpeed`'s shape. One untimed warm run, then 5 paired runs, then 15 paired runs,
  the two sides alternating within each pair.
- **Threshold:** the band of identical-sides first-token ratios at each count, against 0.8 to 1.25.
- **Outcomes:**
  - **the 5-run band inside:** keep 5 runs, and set the floor just outside the band;
  - **only the 15-run band inside:** take 15 runs;
  - **neither band inside:** report first-token time with its band and hold no floor.
- **Home:** the floor lands in `tests/setupServer.ts` after `s2-thread` folds.
- **Control:** the identical sides themselves; a band that excludes 1 voids the reading.

## Prices

Each arm's rehearsal time is recorded beside its real-file price, read from the probes' measured
times. The rows hold no threshold and claim nothing.
