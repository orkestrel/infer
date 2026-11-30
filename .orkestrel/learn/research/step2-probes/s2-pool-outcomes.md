# `s2-pool`: outcomes fixed before any ticket reads a lease, a slot, or a timing

Claim 13 of `.orkestrel/learn/designs/both-hosts.md`, as the brief fixes its rows. Every reading
runs on the tiny bases in ordinary tickets (`buildTinyBase`, the 3-block Llama decoder, and
`buildTinyHybridBase`, the 4-block Qwen3.5 base with 3 delta blocks and 1 attention block), in the
strict mode on a serial executor, unless it names otherwise. Every comparison against "a lone
backbone" or "a cold backbone" is a fresh `Backbone` over the same base in the strict mode, so it is
a bit claim: tokens equal, or logits equal bit for bit through `matchesBits`.

## Row 1: leases

- **Question.** Do concurrent strict generations over a `BackbonePool` each return a lone
  backbone's tokens, with no backbone holding two leases at once, an abort releasing its lease, and
  a backbone that threw `THREAD` destroyed rather than released?
- **Instrument.** `tests/src/core/pools/BackbonePool.test.ts`, in the `src:core` project. Each pool
  member is wrapped by `createTracedBackbone` (`tests/setup.ts`), which records `start` and `end`
  around each generation and call and `destroy`, keyed by the real backbone it runs on.
  `matchesSharedLease` reads whether one member started a call while its earlier one had not ended;
  `matchesConcurrentMembers` reads whether two members held leases at once. Both are proved over
  hand-built event orders in `tests/setup.test.ts`.
- **Cases and thresholds.**
  - Concurrency: a pool of size 2; the first generation takes its first token and holds its lease
    while its caller waits; the second runs to its end under `AbortSignal.timeout(2000)`; then the
    first finishes. Pass: both token lists equal a lone backbone's, `matchesSharedLease` is
    `false`, `matchesConcurrentMembers` is `true`, and exactly 2 members ran.
  - Abort: a pool of size 1; a generation takes one token, its signal aborts, its next `next()`
    rejects with `ABORT`; a second generation under `AbortSignal.timeout(2000)` then runs to its end.
    Pass: the second's tokens equal a lone backbone's, and 1 member ran.
  - `THREAD`: a pool of size 1 whose first member's executor throws a `LearnError` coded `THREAD` at
    its second multiply. Pass: the generation rejects with `THREAD`, the next generation under the
    timed wait draws a lone backbone's tokens, `create` ran once, 2 members ran, and the only
    `destroy` event is the first member's.
  - The forward calls: `embed`, `predict`, and `verify` on a pool of size 2 equal a lone backbone's
    bits, and the pool reports the first backbone's digest, mode, and limit.
- **Outcomes.** All pass: row 1 holds on tiny files. A tokens mismatch: the pool changes what a
  backbone computes, a stop (the deviation contract's moved strict result). A shared lease, or a
  timed wait missed with no control applied: the lease protocol is wrong; repair, then rerun the
  controls. A `THREAD` member released: repair.
- **Refusals, each a tested row.** A `create` that loads another base, mode, or limit: the waiting
  call rejects with `BINDING`, and that backbone is destroyed (its `destroy` event recorded). A
  `size` that is no positive integer: `createBackbonePool` rejects with `ARGUMENT` before `create`
  runs (the create recorder reads 0). Every call after `destroy` rejects with `DESTROYED`, and the
  pool's backbones are destroyed.

## Row 2: slots

- **Question.** On one backbone with `slots: 2`, do generations of several conversations each keep
  their own cache slot, so a conversation's next turn forwards only the rows past its slot's kept
  prefix, with tokens equal to a cold backbone's over the whole conversation, on both families?
- **Instrument.** `tests/src/core/backbones/Backbone.test.ts` § `slots`, in `src:core`. The
  backbone runs over `createRecordingForward` (`tests/setup.ts`), which records each forward
  command at the seam with the rows it names: `predict` with its `past`, `save` with its `rows`,
  and `load` with its copy's `rows`. The expected call lists are derived by hand from the
  generation rule (a turn of `n` tokens forwards its prompt and `n - 1` drawn tokens), written into
  the case before it runs. `tests/src/core/forwards/KernelForward.test.ts` proves the seam's `save`
  and `load` alone: a save, another sequence, a load, then a predict from the saved rows equals a
  cold forward's bits, and skipping the load misses them, on both families.
- **Cases and thresholds.**
  - Two conversations, `one` and `two`, each a 3-token prompt and a 3-token turn, then each a
    second turn of their prompt, their turn's tokens, one new token, and 2 tokens drawn, alternating
    on one backbone. Pass, on the attention base and on the hybrid base alike: the call list is
    exactly `predict 0, 3, 4; save 5; predict 0, 3, 4; save 5; load 5; predict 5, 7; save 8; load 5;
    predict 5, 7`, and all four turns' tokens equal a cold backbone's. On the hybrid base the slot
    holds its delta state too, since its `predict 5` runs only after a `load`.
  - The policy, named **least recently used**: with `slots: 2`, three conversations of one turn each,
    then the second conversation's next turn, then the first's. Pass: the third conversation drops
    the first, the parked slot used least recently; the second resumes from its 3 rows
    (`load 3, predict 3`); the first runs from row 0; the full list is `predict 0; save 3; predict 0;
    save 3; predict 0; save 3; load 3; predict 3; save 5; predict 0`; and both later turns' tokens
    equal a cold backbone's.
  - One slot, the default: a new key takes the one slot with its rows, so a prompt that extends the
    other key's rows forwards from row 4, with no `save` or `load`, and draws a cold backbone's
    tokens.
  - The provider: `LearnProvider` keys each conversation by its first message's `id`. A first turn,
    another conversation's turn, then the first conversation's second turn on a backbone with
    `slots: 2`. Pass: the `predict` after the last `load` names a `past` greater than 0, and the
    reply equals a fresh provider's.
  - The judge: `LearnJudge` over a pool of size 2 answers two concurrent asks with the lone judge's
    answers and model.
- **Outcomes.** All pass: row 2 holds on both families. A tokens mismatch on the hybrid base: a
  stop by the deviation contract ("a slot can't keep a Qwen3.5 conversation's tokens equal to a cold
  backbone's"). A call list that differs: the slot reuses less, or more, than its kept prefix; read
  the list, then repair.
- **Refusals, each a tested row.** `slots` of 0 or 1.5: `ARGUMENT`, naming `slots`. `slots: 2` over
  a forward that leaves `save` or `load` out: `UNSUPPORTED`. A `slot` key that is no string:
  `ARGUMENT` on the first `next()`.
- **A slot's memory, an observation.** A parked copy holds `8 * rows * groups * head` bytes for each
  attention block and one `DeltaState` beside them. `KernelForward.test.ts` reads the copy's array
  lengths on both tiny bases against hand counts. At the profile's limit of 2,048 rows, by that
  formula: Qwen3.5-0.8B (6 attention blocks, 2 key-value heads of 256 lanes, 18 delta blocks of
  1,122,304 bytes) 50,331,648 + 20,201,472 = 70,533,120 bytes; SmolLM2-135M (30 attention blocks,
  3 key-value heads of 64 lanes) 94,371,840 bytes. No real-file reading is planned.

## Row 3: calling threads

- **Not drafted; see the report's deviation.** No reading runs until the Orchestrator rules on it.

## Controls, each a planted fault on a tiny file through `mutate.ts`

Each runs `node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-falsify/scripts/mutate.ts --edits <file> -- node node_modules/vitest/vitest.mjs run --config vite.config.ts --project src:core <test file> -t "<case>"`
from the worktree root, with its edit file under the main checkout's `tmp/probes/s2-pool/`. Each
must exit nonzero mutated, at its named assertion read in the mutated log, and 0 restored, with
`restored: true`.

| Control | Edit file | Case | Must fail at |
| --- | --- | --- | --- |
| Both leases forced onto one backbone | `forced.md` | `BackbonePool > leases two concurrent generations` | the second generation's timed wait: `ABORT`, read as serial |
| A release moved ahead of the generation's end | `early.md` | `BackbonePool > leases two concurrent generations` | `matchesSharedLease` reads `true` |
| A release skipped on abort | `abort.md` | `BackbonePool > releases the lease of a generation its signal aborts` | the next generation's timed wait: `ABORT` |
| A slot keyed to the wrong conversation | `wrong.md` | `Backbone > slots > keeps each conversation's slot` (both rows) | the tokens against the cold backbone's |
| A `THREAD` backbone released | `thread.md` | `BackbonePool > destroys a backbone whose call failed with THREAD` | the create count or the destroy events |

A control that passes mutated means its case cannot see the fault: repair the case, never the
control, and rerun it. A wrong-slot control that passes because the tiny bases draw the same greedy
tokens over both conversations' rows is that case: lengthen the turns before rerunning.

## Committed digests

No sealed digest may move. The checks that read them run unchanged: the `src:core`, `src:server`,
and `setup` projects, and the `service:ollama` files `backbone`, `judge`, and `provider`.
