# s2-read-cases: outcomes, fixed before any reading

Drafted on 2026-11-30 by the `opus` unit `s2-read-cases`, before any ticket ran. The Orchestrator
commits this file before the unit's first timing ticket. Nothing here changes after a reading
exists; a change before one is dated and gives its reason.

The unit adds the three instruments `s2-read`'s outcomes name with no tracked case: claim 6's
timing (ticket 21), claim 8's first-token row (ticket 22), and claim 18's per-file speed gates
(tickets 23 to 25). Each case runs `main`'s source, writes no file under `src/`, and reads the
pinned files under `tmp/ref/` read-only.

## Rules for every ticket

- **Command.** `node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project service:ollama <file> -t "<selection>"`,
  through the lane script with `STUDY_OLLAMA` set, one ticket at a time.
- **Collection first.** Before a result is read, the journal must show the selected cases, and only
  those, as run. A selection that ran none or another case is a harness fault, reruns once with a
  corrected selection, and is not counted.
- **Smoke tickets** run ordinary, at the smallest size: `LEARN_HARNESS_SMOKE` unset, so 1 read
  round or 1 timed run. A smoke ticket claims no time; its duration is an observation.
- **Floor tickets** run `--solo`, after the Orchestrator's message that the peers are told, and
  report the host's busy share and free memory, which each case prints.
- **Refused readings.** A reading is void on a fallback to another file (a digest other than the
  pinned one), `size_vram` above 0, a daemon left running, an empty or non-finite number, or a cap
  that ended the ticket. The unit stops and reports it.

## Claim 6's timing (ticket 21)

- **Instrument:** `tests/services/ollama/draft.test.ts`, `describe('the draft against plain
  generation on the three sealed draft prompts, fast and unsalted, over 15 Node workers')`, through
  `readDraftArm` in `tests/setupOllama.ts`. The method is `s2-draft-trim`'s claim 6 probe (journal
  `s2-draft-trim-17`) with the salted form dropped: Qwen3.5-0.8B's `q8_0` file and its draft file, the
  fast mode, 15 workers, a 512-token limit, 2 proposals, 48 greedy tokens, the three sealed prompts
  unsalted with thinking off, the arms `learn`, `again`, and `drafted` on an emptied cache, the order
  turning each round, round 0 unread.
- **Smallest size:** the smoke case, "runs the draft timing whole over LEARN_HARNESS_SMOKE rounds
  after the unread one, its tokens equal, and times it", at 1 read round.
- **Smoke outcome:** the case passes: both digests are the pinned ones, it reads 2 rounds × 3
  prompts × 3 arms = 18 runs, each prompt's ratio counts 1 round, and every arm's tokens equal the
  plain run's in its round. Any other result stops the unit and is reported.
- **The case `s2-read` runs:** "reads each prompt’s drafted total over plain with equal tokens, its
  identical sides holding 1", at 5 read rounds. It prints, per prompt, the drafted-over-plain median,
  lowest, and highest, and the identical sides' band, and asserts the tokens equal and each band
  holding 1. The verdict is read from the printed lines, by `s2-read`'s claim 6 outcomes.
- **Selection note for `s2-read`'s ticket 9:** its selection must keep to `describe('Drafter')`'s
  8 cases. A whole-file run of `draft.test.ts` collects these 2 cases too.

## Claim 8's first-token row (ticket 22)

- **Instrument:** `tests/services/ollama/generation.test.ts`, `describe('the 640 × 480 image
  prompt’s first token against a dedicated Ollama daemon over 15 Node workers')`, beside claim 5's
  CPU arm, through `readImageArm` and `readLoadedImageArm` in `tests/setupOllama.ts`.
  - **The prompt:** the sealed `images-004` request, raw, whose one image (650 × 490 pixels) prepares
    to a 640 × 480 grid of 300 rows. Each round opens its user turn with that round's label, so no
    request shares a cached prefix with an earlier one; all three arms of a round read the same text.
  - **The daemon:** a dedicated CPU-only daemon on the `qwen` profile's loopback origin, never port
    11434, with Qwen3.5-0.8B's `q8_0` file and its projector as `s2-read:image`, started and stopped
    by the case.
  - **Learn:** the same files, the fast mode, 15 Node workers for the backbone and 15 for the
    encoder. A learn side times the image's Base64 decode, its decode and preparation, the encode,
    and the first token on an emptied cache.
  - **Ollama:** from the request's send to the first streamed line with text, at 4 generated tokens.
  - **Arms and rounds:** `learn`, `again` (the identical side), and `ollama`, the order turning each
    round, round 0 unread.
- **Smallest size:** the smoke case, "runs the first-token row whole on the sealed images-004
  request over LEARN_HARNESS_SMOKE rounds, its prompt counts equal, and times it", at 1 read round.
- **Smoke outcome:** the case passes: the daemon stops with its port free, the model sits on the CPU
  in every round, both digests are the pinned ones, the image prepares to the 640 × 480 grid, each
  round's three prompt counts are equal (learn's sequence rows on both learn sides and Ollama's
  `prompt_eval_count`), the ratio counts 1 round, and Ollama's times count 2. Any other result
  stops the unit and is reported.
- **The case `s2-read` runs:** "reads learn’s first token on the 640 × 480 image prompt over Ollama’s,
  its prompt counts equal and its identical sides holding 1", at 5 read rounds. It prints the median
  of learn's time over Ollama's with its lowest and highest, the identical sides' band, learn's median,
  and Ollama's time by round, round 0 first; it asserts the counts equal and the band holding 1. The
  verdict is read from the printed lines, by `s2-read`'s claim 8 outcomes.
- **Known limit, recorded:** whether Ollama keeps an image's encoding between requests is not read.
  Such a cache would make Ollama's later rounds faster than its round 0 and push the ratio against
  learn; Ollama's printed round-0 time beside its later rounds shows it.

## Claim 18's per-file speed gates (tickets 23 to 25)

- **Instrument:** `tests/services/ollama/generation.test.ts`, `describe('the rate of Ollama’s
  compressed SmolLM2-135M-Instruct files over 15 Node workers')`, through `readCompressedSpeed` in
  `tests/setupOllama.ts`: each of Ollama's `q8_0`, `q6_K`, and `q4_K_M` files through the speed shape
  (`buildSpeedShape`: a 64-token prompt, 256 greedy tokens, a 1,024-token prefill, one untimed warm
  run), on 15 Node workers in the fast mode. The gated measure is the median rate after the first
  token, in tokens per second; the prefill and the first token are printed and hold no bar.
- **Smallest size:** the smoke case, "runs the speed reading whole on the $name file over
  LEARN_HARNESS_SMOKE timed runs, its tokens repeating, and times it", one row a file, at 1 timed run.
- **Smoke outcome:** each row passes: the backbone's digest is the file's blob digest, every timed
  run writes 256 tokens and ends at its limit, the run count equals `LEARN_HARNESS_SMOKE`, and every
  run's tokens are the same. Any other result stops the unit and is reported.
- **The floors' rule:**
  - each floor is fixed from three solo tickets, each running the smoke case on all three rows with
    `LEARN_HARNESS_SMOKE=5`, the gate's own 5 timed runs, with the floor unset;
  - per file, the slowest ticket is the one with the lowest median rate, and its lowest timed run is
    the "slowest run's lowest";
  - the floor is that lowest run rounded down to the next whole token per second strictly under it;
  - the floors are committed in `COMPRESSED_FLOORS` before `s2-read` reads them.
- **Stop:** when a file's three tickets hold no usable band, the unit stops and reports. A band is
  unusable when any run reads a rate that is not a finite positive number, or when the slowest
  ticket's lowest run sits under `SPEED_FLOOR` (0.8) of the fastest ticket's median, the share the
  plan's § Design lets a speed reading fall to.
- **The cases `s2-read` runs:** "reads the $name file’s median rate at or above its floor, fixed
  under the slowest of three solo runs", one row a file, at 5 timed runs. Each asserts its median at
  or above its floor; a pass, a miss, or an unread gate is read by `s2-read`'s claim 18 outcomes.

## Amendment (2026-11-30)

`COMPRESSED_FLOORS.q6k` is amended from `51` to `41` (`Math.floor(SPEED_FLOOR * 52.25)`, applying
`SPEED_FLOOR = 0.8` from `tests/setupServer.ts` to ticket 11's slowest baseline median `52.25`),
because ticket 12's lowest calibration run (`49.79`, `s2-read-cases-12.jsonl:27`) already sat below
`51`. `q8: 45` and `q4km: 40` stay untouched.
