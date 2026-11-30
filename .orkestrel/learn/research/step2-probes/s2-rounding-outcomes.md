# s2-rounding: outcomes fixed before any reading (drafted 2026-11-29)

Terms: a **position** is one token of an Ollama reply that stands for one token by itself
(`readStudyAgreementClean`, `studies/generation/helpers.ts`). Its **margin** is Ollama's top
log-probability minus its second (`computeStudyAgreementMargin`); a position is **decisive** at a
margin of 1 nat or more. A **miss** is a position where learn's pick differs from Ollama's token;
its margin to learn's pick is Ollama's top log-probability minus its log-probability of learn's
pick (`collectStudyAgreementMisses`, `tests/setupStudy.ts`). An **outside pick** is a miss whose
pick matches none of Ollama's five alternatives by bytes. A **silent** token is one Ollama prints
with no bytes: a `control` token, or one whose bytes open with no complete UTF-8 character
(`collectStudyAgreementSilent`). The **zero-byte match** (`findStudyAgreementChoice`) matches a
silent pick to Ollama's zero-byte alternative only when Ollama lists exactly one zero-byte
alternative there and learn's own top five there hold no other silent token; a pick with bytes
matches by its bytes alone, as before.

**Source build, and the design's correction.** The 13 picks and two margins come from the
SmolLM2-135M-Instruct replays Ollama 0.40.16 recorded, which builds llama.cpp `b12177`; the AVX2
rounding read here is `b12177`'s `__AVX2__` branch of `quantize_row_q8_0`
(`tmp/ref/ollama-0.40.16-src/b12177-x86-quants.c` lines 310 to 391). The design's claim 16 names
`b12734`, the build step 1 read for Qwen3.5; for these replays it reads `b12177`.

**Why a learn-side rank.** Ollama's raw reply carries `"token":""` and no `bytes` for such an
alternative (`tmp/studies/sealed-135m-q6k/execution/trials/r1-s229-a1`, position 3), so the
recording names no token for it. Which token a zero-byte alternative stands for is therefore read
from learn's side, and the match refuses wherever another silent token could fill it.

**The population.** Item 3's 15 flagged positions (`cmp-numerics`, 2026-11-22), fixed here: on
`q8_0`, `sealed-055`@0; on `q6_K`, `sealed-157`@4 (margin 0.516), `sealed-187`@1, `sealed-221`@0,
`sealed-224`@0, `sealed-229`@3; on `q4_K_M`, `sealed-135`@19 (margin 0.523), `sealed-056`@27,
`sealed-066`@5, `sealed-109`@12, `sealed-158`@0, `sealed-199`@25, `sealed-218`@14, `sealed-229`@3,
`sealed-240`@3. The 13 without a margin are the outside picks; their 15 scenarios are the
population of readings 1 and 2.

## Reading 1, claim 17: the zero-byte match and the recount

**Question.** How many of the 13 outside picks stay outside Ollama's alternatives under the
zero-byte match?

**Instrument.** `tests/studies/agreement.test.ts` § a zero-byte alternative, then the probe
`tmp/probes/s2-rounding/picks.test.ts` run plain: each file's flagged scenarios read in the strict
mode on 15 Node workers at the sealed profile's limit, learn's top five and their log-probabilities
at every position; then `verdict.test.ts`'s first case over what it wrote.

**Controls, each of which voids the recount when it fails:**

- The cases: the match case matches, and the control case fails to match: a zero-byte alternative
  where learn's top five also hold another silent token (`<|im_start|>`, or a byte that opens a
  character) matches nothing; so do two zero-byte alternatives, none, a pick with bytes, and fewer
  ranked choices than Ollama lists.
- Item 3 reproduced: by bytes alone, the outside picks over the 15 scenarios are exactly the 13
  listed, and the two margins read 0.516 and 0.523 to three decimals.
- The arm: on one serial forward of each file's first flagged prompt, the kernel's `Q8_0` bytes
  equal learn's sealed rounding (`original` 0) and differ from the AVX2 rounding (`avx2` above 0).

| Outcome | Meaning |
| --- | --- |
| Both `<|im_end|>` picks (`q6_K` `sealed-229`@3, `q4_K_M` `sealed-066`@5) match | The reader's zero-byte gap is closed for them; their margins to learn's pick are reported, and the new count is 13 less the matches |
| A silent pick that is a lone byte opening a character matches | Ollama prints that token with no bytes too, against the guide's reading that such tokens "can't list"; the count drops by each, reported by class (control token or partial byte) |
| An `<|im_end|>` pick does not match | The rule refused (two zero-byte alternatives, or another silent token in learn's top five); reported with the refusing condition, and the pick stays outside |
| A matched pick's margin reaches 1 nat | Learn's pick sits at least 1 nat under Ollama's top there; reported, since no miss is decisive and a non-decisive position can still carry a wide margin to the pick |

## Reading 2, claim 16: the AVX2 verdict

**Question.** Applied to the compiled kernel and to the reference quantizer together, does the AVX2
rounding move any of the 13 picks, or either margin past 0.5 nat?

**Instrument.** `mutate.ts --edits tmp/probes/s2-rounding/avx2.md -- <test:probe picks.test.ts>`:
the mutated run writes the AVX2 arm, the restored run writes learn's arm again; then
`verdict.test.ts`'s second case. A flagged pick **moves** when the AVX2 pick differs from learn's;
a margin **moves past 0.5 nat** when the AVX2 arm's margin there is 0.5 nat or less, or its pick is
outside Ollama's five. Every other position of the 15 scenarios is read too.

**Controls:**

- On the mutated run, the kernel's bytes equal the AVX2 copy (`avx2` 0) and differ from learn's
  sealed rounding (`original` above 0), so the arm that ran is the mutated one; the restored run
  reads the reverse. Either failing voids the verdict.
- `mutate.ts` proves each restored file's SHA-256 equals its original; a refused restore stops the
  unit.
- The restored run's picks digest equals reading 1's, so learn's arm reads alike across runs.

| Outcome | Meaning |
| --- | --- |
| No flagged pick and neither margin moves | Claim 16 closes as read: Ollama's AVX2 rounding doesn't explain the 13 picks or the two margins at these positions |
| A flagged pick or a margin moves | A design question, reported: the AVX2 rounding reaches these picks, and adopting it would move sealed digests |
| A decisive position changes toward Ollama | Impossible on learn's arm, which agrees at every decisive position; if read, the unit stops (design § 5's rounding row) |
| A decisive position changes away from Ollama | Reported as a design question: the AVX2 arm would break the bar there |
| Other positions change | Counted and listed; they move picks at near ties only and say nothing about the flagged rows |

## Reading 3, claim 15: the fidelity reading

**Question.** Where does an F32 reading of the same weights pick otherwise than learn's quantized
arm, and how does it agree with Ollama?

**Population.** Per file, every scenario the reserve rule selects under the `learn` `-bar` criteria
(206, 202, and 198), on both arms; and the control subset, the first four main scenarios of each
stratum, on the copy carrying item 3's exponent flip (`flipStudyScales` on `blk.0.attn_q.weight`).

**Instrument.** `tmp/probes/s2-rounding/rows.test.ts`, one ordinary ticket per file, arm, and part:
`short` (every stratum but `long`), `long1` and `long2` (the halves of `long` in id order), and
`flipped` (the subset on the faulted copy). The decoded arm decodes every tensor with `widenTensor`
into an F32 file built by `buildGGUF` and reads it through the F32 kernel; both arms read strict on
15 Node workers at the sealed limit. `join.test.ts` joins the parts by scenario id, writes
`tests/services/ollama/fixtures/quantized{Q8,Q6K,Q4KM}.json` and `fidelity{Q8,Q6K,Q4KM}.json`, and
prints each arm's `computeStudyRowsDigest`; those digests are committed before the figures case
reads any score. The tracked test `tests/services/ollama/fidelity.test.ts` reads the committed rows
alone.

**Controls:**

- The joined quantized arm's digest equals item 3's pinned `rows` digest for its file. A different
  digest is a moved sealed digest: the unit stops.
- The planted exponent flip reads below the bar on the decoded arm in every stratum of the subset,
  and below the decoded arm's clean reading of the same subset. Failing voids the decoded arm.
- No harness fault on either clean arm; a stratum with a missing read is refused, as is an empty
  or non-finite figure.

| Outcome, per file | Meaning |
| --- | --- |
| The decoded arm meets the bar (99.5% of the decisive positions) in every stratum | An F32 copy of the weights agrees with Ollama as the quantized arm does; activation quantization isn't needed for the bar |
| The decoded arm misses the bar in a stratum | Reported with its positions: activation quantization carries agreement there; the quantized arm stays sealed either way |
| Differences between the arms, by kind | `mended` (the decoded arm agrees where the quantized doesn't), `broken` (the reverse), and the rest; the guide's two margins are expected among `mended`, as item 3's diagnostic read |
| A difference at a decisive position | Reported as a finding: an arm disagrees with Ollama at a decisive position |

**Observations.** Each arm's time per token, from each ticket's own reading, under shared load.

## Refusals

A reading that resolves no scenario, lists no row, or reports a missing or non-finite number is
refused, never read as zero or a pass. A ticket that passes its cap is split by its part's
scenarios and rerun; the split is recorded and changes no outcome.

## Amendment, 2026-11-30, before its ticket: the 4B miss under the AVX2 arm (Fable's next check)

Added after readings 1 and 2 exist, at the Orchestrator's instruction, as a new reading; nothing
above changes.

**Question.** Does the AVX2 rounding turn the campaign's one decisive disagreement, `qwen4b-012`
position 2 on Ollama's `qwen3.5:4b-q4_K_M` file (Ollama picks a newline at a 1.04-nat margin; learn
picks Ollama's third choice, a space and backquote), to Ollama's newline?

**Population.** `qwen4b-012` positions 0 to 3 of the committed replay `STUDY_QWEN4B_REPLAY`, the
file at `tmp/ref/qwen35-4b/model.gguf`; the file's `Q8_0` matrices (the delta blocks' alpha and
beta projections) are where the rounding reaches.

**Instrument.** `mutate.ts --edits tmp/probes/s2-rounding/fourb.md -- <test:probe
tmp/probes/s2-rounding/fourb.test.ts>`, the same four edits as `avx2.md`: the mutated run reads the
AVX2 arm, the restored run learn's sealed arm, each strict on 15 Node workers at the `qwen4b`
profile's limit, learn's top five and their log-probabilities at each position.

**Controls:**

- On one serial forward of the prompt's first 8 tokens, the mutated run's kernel bytes equal the
  AVX2 copy (`avx2` 0) and differ from learn's sealed rounding (`original` above 0); the restored
  run reads the reverse. Either failing voids the reading.
- The restored run reproduces the recorded miss: position 2 picks the space and backquote, and
  positions 0, 1, and 3 agree. A different restored reading voids the AVX2 reading.
- `mutate.ts` proves the restored file's digest.

| Outcome | Meaning |
| --- | --- |
| Position 2 turns to Ollama's newline under the AVX2 arm | The design's Rounding row is met (§ 5: the AVX2 arm turns a decisive position toward Ollama); it goes to the user as a design question, since adoption moves sealed digests |
| Position 2 holds its pick under the AVX2 arm | The Deferred row closes on both triggers: the AVX2 rounding doesn't explain the one decisive disagreement, as it doesn't explain the near ties' remainder; learn's rounding stays sealed |
| Position 0, 1, or 3 changes under the AVX2 arm | Reported beside the verdict; each position reads Ollama's forced prefix, so a change there is the rounding's own, not a consequence of position 2 |

Learn's newline log-probability at position 2 is reported on both arms, as an observation.
