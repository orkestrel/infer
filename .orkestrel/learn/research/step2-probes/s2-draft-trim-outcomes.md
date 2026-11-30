# s2-draft-trim: outcomes, fixed before the first reading

Fixed on 2026-11-30, before any ticket. Brief: `tmp/units/s2-draft-trim-brief.md`. Probe: `tmp/probes/s2-draft-trim/` (`trim.test.ts` for the parts, `claim.test.ts` for claim 6, `helpers.ts`), which imports s2-draft-parts' recorder, plain cut, and controls from `tmp/probes/s2-draft-parts/` read-only. Worktree: `<home>/scoop/persist/t3code/user/worktrees/learn/t3-d74866d7-eedd0a575dc0a491`, from `8b3c343`.

## The candidates as drafted

| Candidate | Drafted | Where | Part it trims |
| --- | --- | --- | --- |
| 1. The delta-state copy each round | **built**: the round's copy goes into one set of arrays the forward allocates at construction and every round reuses, with no allocation, page faults, or garbage per round; after a transfer detaches those arrays (as `s2-thread`'s worker reply does), each round copies into fresh ones, as before | `KernelForward.#save`, called from `verify`; the arrays in `#copies` | `copy` |
| 2. The restore after a rejected round | **not built**: no trim lies inside the owned files. The restore's write-back is `restoreDeltaState` in `helpers.ts` and its replay is `DeltaMixer.replay`, both outside them, and neither can copy less, because a round changes every value of every delta block's window and matrices, and its first checked row, always kept, is always replayed. Candidate 1 changes the write-back's source to a reused array, so `restore` is read beside it as an observation | none | `restore`, observed |
| 3. The drafter's bookkeeping | **built**: the prefix compare reads the bytes only of the rows past the leading run whose token and state array are the very ones the drafter was fed before, an identity compare per row; it trusts an array it was fed to keep its bytes, which the backbone's states do, since it never writes a state array it handed over | `Drafter.#propose`; the arrays in `#given` | `draftBookkeeping` |
| 4. Lazy verify rows | **not built**, reported at `TRIM-DRAFTED` per the standing condition: the backbone draws with the sampler, so only it knows whether row 0's proposal holds, and projecting the later rows after that needs a seam operation (a later projection of the last round's rows) or a callback on `RoundCommand` that `s2-thread`'s worker cannot carry. The measured head (`s2-draft-parts-2`, fast: 1 row 10.37 ms, 2 rows 11.18, 3 rows 14.11) prices it as a loss as well: projecting row 0 alone and rows 1 and 2 after an accepted proposal costs 10.37 + p × 11.18 against 14.11, which loses wherever p, the share of rounds whose first proposal holds, passes 0.33, and the moon prompt's fast rounds hold it in about 14 of 20 (26 accepted of 40, 8 restores) | none | `head`, not read |

## Reading 1: the parts, both builds in one run

- **Arms.** The base build is the main checkout's `src`, which the probe reads equal to `8b3c343`'s (`git diff --stat 8b3c343 -- src` empty) and refuses otherwise; the trimmed build is the worktree's committed head, its `src` clean, named in the reading. Both load at once, each with its own recorded executors (15 workers each), recorded forward, and recorded drafter.
- **Slots.** Each repetition runs, per prompt, the base slot, the trimmed slot, and the base build again as the identical side, the base slots trading ends each repetition and the trimmed slot between them. The base and trimmed slots each run a plain and a drafted generation, the plain path first in odd repetitions and last in even ones; the identical side runs the drafted path alone. One unread plain and drafted generation per build and prompt warms the code first.
- **Inputs.** The sealed moon, week, and 12 × 12 prompts, unsalted, as s2-draft-parts read them; limit 256, cap 48, two proposals; 3 repetitions. Then two drafted runs per slot over the 170-token README prompt (24 new tokens) for the bookkeeping at length.
- **Instrument.** s2-draft-parts' cut, with one change in `helpers.ts`: a round's `copy` part ends at the row write's memory read, found as the read after the copy's reads among the reads before the round's first kernel command, which number the verify pass's rows plus 1 on the trimmed build (no copy read) and plus 2 on the base (`copyDeltaState`'s read). The reading records that count per run and refuses a run whose steady rounds read another count than its build's.
- **Tickets.** One per mode: fast (`PROBE_MODE=fast`) and strict.

### Bar per kept candidate

For a part and a prompt, the trimmed build's readings are its three repetitions' means over their steady rounds, and the pool is the six readings of the two base slots in the same run. The part **moves down** when the trimmed build's highest reading is under the pool's lowest; it **moves up** when the trimmed build's lowest is over the pool's highest. Under exchangeable readings, chance puts all three trimmed readings under all six base readings in 1 of 84 draws per prompt.

- **Candidate 1 is kept** when `copy` moves down on all three prompts in the fast mode, and moves up on none in either mode.
- **Candidate 3 is kept** when `draftBookkeeping` moves down on all three prompts in the fast mode and at length (the two trimmed long runs' medians under the four base long runs' lowest), and moves up on none in either mode.
- Both also need, in every check: every committed strict digest unchanged (the `src:core`, `setup`, and `service:ollama` `draft` and `backbone` files), every drafted generation's tokens equal to the base build's plain tokens for its prompt and repetition, the trimmed build's plain tokens equal too, and the long runs' tokens equal across slots; and the trim's mutation failing its case and passing restored.
- A candidate whose part does not move down in the fast mode is dropped and its code rewritten back, by the file tools, to `8b3c343`'s text, its case removed, and the other's reading stands, since each reads its own part.
- **Observations, not bars:** `restore`, `roundMs`, the plain token's `T` (trimmed against the base slot), and the strict mode's moves.

### Controls

1. **The untouched part.** `draftHead`, the drafter's two head multiplies, which no candidate touches, moves neither down nor up on any prompt in either mode. A move refuses the reading.
2. **The planted delay**, fast mode, on the trimmed build, one drafted moon run: 60 ms at the drafter call's start in even rounds lands in `draftBookkeeping` at 0.8 to 1.2 times the planted time per even steady round, and no other part moves past 0.25 times it (s2-draft-parts' `judgePlant`, as amended there). A miss refuses the reading.
3. **Sum and cut**, every slot: each steady round's remainder at most 5% of the round and each plain step's at most 5% of `T`; every steady round and step cut, with the copy-read count its build's.
4. **Builds.** The base `src` equal to `8b3c343`'s, the trimmed `src` clean at its committed head.

## Reading 2: claim 6, solo, at the end

- **Subject.** Claim 6 as written (`.orkestrel/learn/designs/both-hosts.md:79-82`): on the three sealed draft prompts, generation with the draft takes no longer than without it, outside the spread, with equal tokens.
- **Method.** s2-cpu-speed's final reading (`tmp/probes/s2-cpu-speed/final.test.ts`), drafted arm against plain, on the trimmed build: Qwen3.5-0.8B's `q8_0` file and its draft file, 15 workers, limit 512, 2 proposals, 48 new tokens, the arms `learn` (plain), `again` (plain, the identical side), and `drafted`, interleaved, their order turning each round, every arm started cold, round 0 warming every arm unread, then 5 read rounds. The Ollama, judge, and SmolLM2 arms are dropped, because claim 6 reads none of them.
- **Forms.** The sealed prompts unsalted, the text as written; and salted, the user turn opened with the label s2-cpu-speed's reading gave its first arm (`renderLabel(round, index + 2)`).
- **Modes.** Fast and strict, one solo ticket each, back to back, `--solo`, after the Orchestrator's message that the peers are told.
- **Reading.** Per form, mode, and prompt: the drafted total time over the plain one, paired round by round, as a median with its lowest and highest; the identical sides' `again` over `learn` the same way; tokens equal between every drafted and plain run of a round.

### Outcomes

Read per form, mode, and prompt. Claim 6's verdict reads the fast mode, unsalted, on all three prompts; the salted form and the strict mode are reported beside it.

- **Pass:** tokens equal and the drafted-over-plain median at or under 1.
- **Miss inside the spread:** tokens equal and the median over 1 but at or under the identical sides' highest ratio. Claim 6 is met as written, because the drafted run is no longer outside the spread; it is reported as a miss inside the spread.
- **Miss outside the spread:** tokens equal and the median over the identical sides' highest ratio. Claim 6 misses; the unit stops and reports, and the miss goes to the user, since restating the claim is the user's decision (Fable's design, `s2-draft-remedy`).
- **Unequal tokens** in any check: the unit stops and reports per the deviation contract, whatever the ratio.

## Refusals

A reading is refused, and the unit stops and reports, on: a base `src` other than `8b3c343`'s or a trimmed `src` not clean; a remainder past its bound; an uncut steady round or step, or none; a copy-read count other than its build's; the untouched part moving; the planted delay missing its part or leaking; a non-finite number; or unequal tokens. A committed strict digest that moves, or a trim that needs a seam operation, stops the unit per the brief's deviation contract.

## Mutations

Each runs `mutate.ts` from the worktree over an edit file of `tmp/units/`, with the touched test file alone as the command; exit 0 reads the mutated run failing and the restored run passing.

| Mutation | Edit | Case that must fail |
| --- | --- | --- |
| M1, candidate 1's reuse line | `#save` takes its fresh-copy branch on every round | `KernelForward` "reuses one set of arrays for every round's delta state, and the later round still restores to the bits of a cold forward" |
| M2, candidate 1's detach line | `#save` drops the detached-array check | `KernelForward` "copies a round's delta state into fresh arrays after a transfer detached the reused ones, and restores it to the bits of a cold forward" |
| M3, candidate 3's identity line | the identity run stops at row 1, so every row's bytes are compared, as before | `Drafter` "trusts a state array it was fed and forwards only the new row after that array changed in place, and forwards from the row whose new array holds other bytes" |

## Amendments

**2026-11-30, before any reading: the parts reading's base build moves to `20171cb`.** The worktree merged `main` at `20171cb` (merge `35597ef`, no conflicts), which carries `s2-encoder`, `s2-device`, and `s2-thread`. None of them touched `Drafter.ts`, `Backbone.ts`, or `KernelForward.ts`, so against `20171cb` the trimmed build differs from the base by the trims alone. The base build is the main checkout's `src`, read equal to `20171cb`'s, in place of `8b3c343`'s. Every slot, input, part, bar, control, refusal, mutation, and claim 6's reading is unchanged.

**2026-11-30, after a result, admitted by the Orchestrator: the copy-read count takes block 0's round check.** Ticket `s2-draft-trim-14r` (fast, exit 1, 137 s) refused its own reading before any part was read. Every base run read no cut steady round, and every trimmed run read a copy-read count of 1 against the 0 fixed above. The cause is read from the code alone. Block 0 is a delta block whose `mix` calls `#check(count)` when its rows are kept (`src/core/mixers/DeltaMixer.ts:117`), and that check reads `memory.buffer.byteLength` (`:245`) before the block's first multiply. So the reads before a round's first kernel command number the verify pass's rows plus 3 on the base and plus 2 on the trimmed build, one more than counted above on each. The copy-read count becomes the reads before the first command less the verify pass's rows less 2, reading 1 on the base and 0 on the trimmed build. Nothing else changes: no bar, slot, part, control, or refusal. The fast reading is read again under a new suffix, with every control.
