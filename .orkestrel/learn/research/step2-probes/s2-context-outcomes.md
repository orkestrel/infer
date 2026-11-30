# `s2-context`: outcomes fixed before any ticket reads a row

Decision 1 of `.orkestrel/learn/designs/both-hosts.md` § 6, as the brief fixes its rows: chunked
prefill and context shift, both off by default. Rows 1, 2, and 4 read on the tiny bases
(`buildTinyBase`, the 3-block Llama decoder at a limit of 16, and `buildTinyHybridBase`, the
4-block Qwen3.5 base with 3 delta blocks and 1 attention block at `TINY_HYBRID_LIMIT`, 24), in the
strict mode on a serial executor. Row 3 reads on learn's import of SmolLM2-135M-Instruct, the file
the agreement reading serves, in the strict mode over 15 Node workers, against a dedicated Ollama
daemon. "Bit for bit" is `matchesBits` on each array, or `matchesCacheBits` and `matchesForwardRun`
(`tests/setup.ts`, proved in `tests/setup.test.ts`) over a whole reading.

## The shapes the rows read

- **Chunked prefill:** `KernelForwardOptions.chunk`, the most rows one pass through the blocks
  runs. `KernelForward.predict`, `prefill`, and the rows `verify` runs before its checked ones run
  in passes of at most `chunk` rows, each through every block before the next pass, reusing the
  activation rows from row 0. `embed` and a round's checked rows run in one pass.
- **Context shift:** `GenerationOptions.shift`, a `ShiftOptions` of `keep` (llama.cpp's `n_keep`
  after its begin-token addition, default 0, capped at `limit` − 4) and `discard` (`n_discard`,
  default half the rows after the kept ones, clamped to one fewer than them). It runs when the
  sequence fills `limit`, so the cache holds `limit` − 1 rows, as `pre_decode` in
  `tools/server/server-context.cpp` runs at `n_tokens() + 1 >= n_ctx`. On a base of attention blocks
  alone whose cached list holds the sequence but its last token, the seam's new `shift` operation
  (`ShiftCommand`: `keep`, `discard`, `rows`) moves each attention block's key and value rows down
  and turns each moved key back by `discard` positions; otherwise the backbone cuts the sequence,
  and the next forward runs what the cut sequence does not share with the cached list.

## Row 1: off by default

- **Question.** With neither option set, do the committed strict digests read unchanged, does the
  guide's limit stand as the default, and does a generation still end with `context` at `limit`?
- **Instrument.** The committed digest suites as they stand: `tests/src/core/integration.test.ts`
  (`PARITY_DIGEST`, `HYBRID_DIGEST`, `HYBRID_MEMORY_DIGEST`, `GENERATION_DIGEST`), the `src:core`,
  `src:server`, and `setup` projects whole, and the `service:ollama` files `backbone` and
  `generation`. Beside them, `Backbone > shift > ends with context at the limit without a shift, and
  sends the forward no shift`.
- **Thresholds.** Every committed digest equal, character for character; the new case reads 11
  tokens, `context`, and no `shift` command.
- **Outcomes.** All pass: row 1 holds. A committed digest that moves: a stop under the deviation
  contract, reported with the digest, its suite, and the diff, and no repair before the Orchestrator
  rules. The new case failing alone: a defect in the off path; repair.

## Row 2: chunked prefill

- **Question.** Does a prompt run in chunks give the unchunked forward's logits, cache, and states,
  bit for bit, on both tiny bases, at chunk sizes that split the rows unevenly; does
  `HYBRID_MEMORY_DIGEST` read unchanged; and does the memory a pass's activations take fall with the
  chunk size?
- **Instrument.** `tests/src/core/forwards/KernelForward.test.ts` § `chunk`:
  - the bits case: `readForwardRun` over 12 tokens (a cold `predict`, its `save`, a `predict` that
    continues it by 3, a cold `prefill`, and a cold `verify` of the last 2 rows) on a forward with
    `chunk` 1, 5, and 7 (12 rows as 12 passes, as 5, 5, and 2, and as 7 and 5), against the same on
    a forward with no `chunk`, through `matchesForwardRun`, on both bases;
  - the digest case: `computeHybridRegions` (`tests/setup.ts`), which reads `computeHybridMemory`'s
    region and the blocks' caches alone over a forward with a given `chunk`, with no chunk, with
    `chunk` 24 (every sequence in one pass), and with `chunk` 1, 5, and 7;
  - the check case and the refusal case beside them;
  - the memory reading: `computeActivationBytes` (`tests/setup.ts`) on the tiny shapes, and the
    probe `tmp/probes/s2-context/cost.spec.ts` on the Qwen3.5-0.8B and SmolLM2-135M shapes at 2048,
    512, 128, and 32 rows.
- **Thresholds.** The bits case: all six readings `true`. The digest case: no chunk reads
  `HYBRID_MEMORY_DIGEST`; `chunk` 24 reads both digests unchanged; `chunk` 1, 5, and 7 read the
  caches' digest equal to the unchunked one. The memory reading: bytes strictly falling with the
  rows a pass runs, printed per shape.
- **Outcomes.**
  - Bits all `true`: chunked prefill keeps the unchunked bits; row 2 holds on that half. A `false`:
    the deviation contract's stop, "chunked prefill can't keep the unchunked bits", reported with
    the case, the family, and the chunk size, after one fix of a defect in the chunk loop itself.
  - `HYBRID_MEMORY_DIGEST`: the expected reading is that `chunk` 1, 5, and 7 move the whole region's
    digest while the caches' digest holds, because a chunked pass writes the activation rows from row
    0 again for each pass, so the region's activation rows hold the last pass's rows rather than the
    whole sequence's. That reading raises the design question the brief names: chunked prefill's
    gate reads the caches' digest, which reads unchanged, since the whole region's digest reads which
    rows the last pass wrote, a layout fact, not a computed value; and the committed
    `HYBRID_MEMORY_DIGEST` stays the gate of the unchunked forward, which reads it unchanged. The
    case asserts the expected reading. If a chunk size reads the whole region unchanged, or the
    caches' digest moves, the analysis is wrong: report the reading, and the caches' digest moving
    is the same stop as a bits `false`.
  - The memory reading is an observation with no bar. The memory a backbone holds stays sized for
    `limit` activation rows, since the layout sizes them with the cache; the reading prices what a
    layout sized for `chunk` rows would free, and the report names that as a limit.
- **Refusals, each a tested row.** A `chunk` of 0, −1, 2.5, or `NaN` refuses with `ARGUMENT` at
  construction. A pass after the first calls `check` before it, so a throw there rejects the forward.
- **Control.** `tmp/probes/s2-context/chunk.md` through `mutate.ts`: every pass after the first
  starts one row late, dropping that row. The bits case must fail mutated at its `readings`
  assertion and pass restored.

## Row 3: Llama's shift against llama.cpp's

- **Question.** With the shift on, does a Llama generation that reaches `limit` drop its oldest rows
  past the kept prefix, turn the kept keys as llama.cpp does, and continue to the tokens llama.cpp's
  server draws on the same file?
- **Unit instrument.** `tests/src/core/forwards/KernelForward.test.ts` § `shift()`: after a 10-row
  forward and a shift keeping 2 and dropping 3, the first block's value rows equal a cold forward's
  over the 7 cut tokens bit for bit, its 2 kept key rows bit for bit, and its 5 moved key rows within
  a relative error of 1e-5, since the first block's keys read their own token alone; the same moved
  rows unturned must read a relative error above 1e-2 (the instrument's own control). A base with
  delta blocks refuses `shift` with `UNSUPPORTED`. `tests/src/core/backbones/Backbone.test.ts`
  § `shift`: at a limit of 16 from a 5-token prompt with `keep` 2 and a cap of 20, the command list
  is `predict 0, 5 … 14`, `shift 6`, `predict 9 … 14`, `shift 6`, `predict 9, 10, 11`, and the
  generation ends with `limit` after 20 tokens; with a cap of 11 the cap wins with no shift, and
  `discard` 3 drops 3.
- **Reading instrument.** `tmp/probes/s2-context/shift.spec.ts`, its module `shift.ts`, and its
  config `vitest.config.ts`, which aliases `@src/core`, `@src/server`, and `@ctx` to the unit's
  worktree from the main checkout's root. Ollama is the binary `STUDY_OLLAMA` names, served through
  `StudyGenerationDaemon` from a store of its own under the probe folder, on a free loopback port the
  case asserts is not 11434; after the requests, `/api/ps` must read the model with `size_vram` 0,
  and the daemon's process must be gone after `stop`. Each request is a raw greedy generate with
  `STUDY_GENERATION_OPTIONS` (temperature 0, top-k 1, no penalty), `num_ctx` 256 (a multiple of 256,
  which llama.cpp pads `n_ctx` to, so its context is 256), the candidate's `num_keep`, and a
  `num_predict` of 256 − prompt + 64, with 5 log-probability alternatives. Ollama 0.40.16 launches
  llama-server with `--context-shift` for a file with no projector and sends `n_keep`
  (`llm/llama_server.go`). Learn draws the same candidate with `shift: { keep }`, where `keep` is
  `num_keep` plus 1 when the file's `tokenizer.ggml.add_bos_token` is `true`, as llama.cpp adds it,
  over a backbone at a limit of 256. The live run records Ollama's replies in `ollama.json` in the
  probe folder; the control's run replays them with no daemon.
- **Candidates, in order:** the raw prompts `1, 2, 3, 4, 5, 6, 7, 8, 9, 10,`, `Here is a list of
  fruits:\n1. Apple\n2. Banana\n3.`, and `Once upon a time, in a small village, there lived`, each with
  `num_keep` 4, Ollama's default, then each with `num_keep` 1.
- **Verdict rule, per candidate** (`judgeShift`), over the positions before Ollama's first merged
  entry, as `readStudyAgreementClean` reads them, comparing token bytes; position `256 − prompt` is
  the first draw whose logits read the shifted cache:
  - **refused:** Ollama's `prompt_eval_count` differs from learn's prompt count; learn or Ollama
    emits fewer than 256 − prompt + 64 tokens (an end token, or Ollama stopping at its context, which
    would mean its shift never ran); or the clean positions end before that count with no difference;
  - **pass:** every compared token equal, 64 past the shift included;
  - **tie:** the first difference sits past the shift where Ollama's top-1 minus top-2
    log-probability is below 1 nat, the agreement reader's `STUDY_AGREEMENT_MARGIN`;
  - **fail:** the first difference sits past the shift at a margin of 1 nat or more;
  - **void:** the first difference sits before the shift, so the two continuations read different
    caches at the shift and say nothing of it; the next candidate is read.
- **Row 3's outcome:** the first candidate that is neither void nor refused decides. Pass or tie:
  row 3 holds. Fail: a defect in learn's shift, or a difference from llama.cpp's shift this design
  did not see; one repair round, read from llama.cpp's source, then a design question. Every
  candidate void or refused: row 3 is unread, reported with each candidate's reason, and the
  Orchestrator rules on a further candidate set.
- **Rehearsal first** (`tmp/probes/s2-context/rehearsal.spec.ts`, no daemon): learn draws every
  candidate with its `keep` and with `keep` − 1, reads its cost, and prints, per candidate, whether
  it reaches the shift and 64 tokens past it, and where the control's tokens first move, with learn's
  own margin there. It decides nothing about row 3; it shows the live ticket's scale and whether the
  control can fail. If no candidate both reaches the shift and moves under the control past the
  shift at a learn margin of 1 nat or more, the live ticket still runs, and the control's result is
  read as the rehearsal predicts.
- **Control.** `tmp/probes/s2-context/keep.md` through `mutate.ts`: the shift keeps one leading row
  fewer and reads its dropped count from that kept count. The probe's replay run must fail mutated,
  the deciding candidate reading `fail` (a first difference past the shift at a decisive position),
  and pass restored. A mutated run that still passes is a control that fails to fail: one fix of the
  case (the next candidate whose rehearsal shows the control moving at a decisive position decides
  instead, named before the rerun), then the deviation contract's stop.

## Row 4: Qwen3.5's shift against a cold prefill of the kept tokens

- **Question.** With the shift on, is a Qwen3.5 conversation that reaches `limit` cut to its kept
  tokens and prefilled again, so its next tokens equal a cold backbone's over the kept tokens, bit
  for bit?
- **Instrument.** `tests/src/core/backbones/Backbone.test.ts` § `shift`, the hybrid case: a
  5-token prompt with `keep` 3 and a cap of 25 at a limit of 24 fills it after 19 draws; the cache
  holds 23 rows, so the cut keeps 3, drops 10, and keeps 14 tokens. The case derives the kept tokens
  by hand from that rule, runs a cold backbone's generation over them for 6 tokens, and reads the
  greedy keeping sampler's logits at the first draw after the cut against the cold backbone's
  `predict` over the kept tokens.
- **Thresholds.** The 6 tokens after the cut equal the cold backbone's; the first step's logits
  equal bit for bit; the forward's commands after the first 19 read `predict 0`, then
  `predict 14 … 18`; no `shift` command.
- **Outcomes.** All pass: row 4 holds. A tokens or logits mismatch with the command list as
  written: the cut or the cold run differs, a defect; repair. A `predict` after the cut whose `past`
  is not 0: the backbone reused delta state it cannot hold, a defect; repair.
- **Refusals, each a tested row.** A `keep` of −1 or 1.5 and a `discard` of 0 refuse with
  `ARGUMENT` on the first `next()`; a shift beside a drafter, and over a prompt that holds an image
  embedding, refuse with `UNSUPPORTED`.
- **Control.** `tmp/probes/s2-context/keep.md`, the same mutation as row 3's: the hybrid case must
  fail mutated at its tokens or logits assertion and pass restored.

## Observations, no bar

- The memory a chunked pass's activations take, per shape and row count, from the layout (row 2).
- The recompute Qwen3.5's shift costs: `cost.spec.ts` times each step of a greedy generation on
  Qwen3.5-0.8B q8_0 in the fast mode over 15 Node workers at a limit of 256 with `keep` 4, and
  prints the shift step, which prefills the 131 kept rows cold, against the mean of the 8 decode steps
  before it and the steps after it.
