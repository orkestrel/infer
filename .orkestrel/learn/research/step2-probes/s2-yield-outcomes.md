# s2-yield: outcomes fixed before any run (drafted 2026-11-29, phase A)

Terms: a **position** is one token of an Ollama reply that stands for one token by itself (the reply's
entries before the first merged one, `readStudyAgreementClean`, `studies/generation/helpers.ts:496`).
Its **margin** is Ollama's top log-probability minus its second, in nats
(`computeStudyAgreementMargin`, line 372). A position is **decisive** at a margin of 1 nat or more and
**close** under it. The **yield** is the count of close positions. The **AVX2 rule** is llama.cpp
`b12177`'s `__AVX2__` branch of `quantize_row_q8_0`
(`tmp/ref/ollama-0.40.16-src/b12177-x86-quants.c:310-391`): multiplier `127 / max` and ties to even.
Learn's quantizer is `quantizeQ8_0Row` (`src/core/helpers.ts`), multiplier `1 / (max / 127)` and ties
away from zero.

## Source build, read in phase A

- The design cites llama.cpp `b12734` (`.orkestrel/learn/designs/both-hosts.md`, claim 16). The x86
  quantizer source on disk is `b12177`, the build Ollama 0.40.16 pins
  (`.orkestrel/learn/research/compressed.md` § The quantizers Ollama 0.40.16 runs on this host).
  Ollama 0.40.16 recorded the SmolLM2 compressed replays, which hold the picks and margins claim 16
  names, so `b12177` is the matching source for them.
- The `b12734` copy under `tmp/ref/s1-absorb/llama/` holds no `arch/x86/quants.c`. Its tree listing
  (`tmp/ref/s1-absorb/llama-tree/tree.json`) gives that file 201,108 bytes; the `b12177` file on disk
  is 200,035 bytes. So the files differ, and whether `quantize_row_q8_0` differs between them is
  unread. The Qwen3.5 replays were recorded by Ollama 0.40.18, whose pinned build this probe did not
  read.

## Ticket 1: the yield (`yield.test.ts`)

Population: per file, the union of the scenarios the reserve rule selects under the replay's `learn`
`-bar` criteria, the ones learn's agreement tests read. Every recorded scenario is reported beside it.
"Top two tokens" are Ollama's: learn's own margins are in no committed row. Files: SmolLM2-135M
`q8_0`, `q6_K`, `q4_K_M`; Qwen3.5-0.8B `q8_0`; Qwen3.5-4B `q4_K_M`. The F32 base's recording is left
out, since an F32 multiply quantizes no activation. The other service fixtures (penalty, presence,
draft, images, thinking, replies, renders) are not read.

Controls: a synthetic continuation whose margins are all 2 nats reads 0 close, and at 0.5 nat reads
every position close. Each file's replay digest equals the pinned one, and its decisive count per
stratum equals the pinned `decisive` record. On the 4B rows, learn's one decisive disagreement equals
the pinned `qwen4b-012` position 2. A failed control voids the counts.

| Outcome, per file | Meaning for `s2-rounding` |
| --- | --- |
| Close count above 0 | At most these positions can turn between Ollama's top two; a rounding reading is sized at them, and a reading over decisive positions alone cannot see a turn that matters less than 1 nat |
| Close count 0 | No rounding change can turn a position between Ollama's top two under 1 nat; the file needs no rounding reading |
| Margins under 0.1, 0.25, 0.5 | How the close positions spread; the narrow bins are where a one-code change is most likely to turn a pick |
| `unknown` above 0 | Positions with fewer than two alternatives are outside both counts, and reported |

The bound "can turn" is Ollama's margin, an estimate of reach, not a proof: a rounding change could
move a logit by more than 1 nat. For the Qwen rows, which commit learn's picks, the disagreement
count and its decisive share are reported.

## Ticket 2: the arms (`rounding.test.ts`)

**Ties.** One block whose peak is 127 (both multipliers exactly 1) with values ±0.5, ±1.5, ±2.5, and
126.5. Expected, by hand: AVX2 `127 0 2 2 0 -2 -2 126`, learn `127 1 2 3 -1 -2 -3 127`. A mismatch
means the transcription or this reading of learn is wrong: fix it, and report a post-result change.
Control: a block with no tie reads equal byte for byte. Beside it, the count of 4,096 peaks whose two
multipliers differ in single precision (above 0: the multiplier choice can change a code with no tie
in the exact arithmetic; 0: on those peaks it cannot).

**Real values.** For each SmolLM2 file and the 0.8B file, one `predict` over the first selected
scenario's prompt, strict, serial executor, wrapped by a recording executor that copies each
`Q8_0` multiply's input rows and reads the kernel's quantized bytes. No tracked file changes.

Controls, each must hold or the file's comparison is void:

- The copy with both choices off equals learn's call on every row (`copy` 0). Learn's call equals the
  kernel's bytes on every row (`kernel` 0), so the compared rows are the ones the multiply read.
- The stored scales are equal between the arms (`scales` 0), since both store `max / 127`.
- The tie block is the control that the comparison can fail: it reads unequal.

| Outcome, per file | Meaning |
| --- | --- |
| No multiply takes `Q8_0` activations | AVX2 `Q8_0` rounding cannot reach this file. Its picks and margins (claim 16) cannot move by it, and `s2-rounding` reads no AVX2 arm on it |
| `Q8_0` multiplies, `quants` above 0 | The changed rounding reaches real activation values: claim 16's control holds on this file, and the full AVX2 reading can discriminate. `even` and `direct` say which choice does it |
| `Q8_0` multiplies, `quants` 0 | The arms are equal on the rows read: the comparison cannot discriminate there. Reported as such; it does not show equality on other prompts |

The expectation from the formats, to be read and not assumed: the `q6_K` and `q4_K_M` SmolLM2 files
may hold no `Q8_0` or `Q5_0` weight, in which case their 12 outside-alternative picks and both margins
past 0.5 nat are out of this rounding's reach. The 4B file's header is read for its `Q8_0` and `Q5_0`
tensors alone, with no forward.

This probe compares quantized codes only. It does not read whether any logit or pick moves.

## Ticket 3: the price (`price.test.ts`, solo)

A strict forced read on 15 Node workers of two selected scenarios per file: the three SmolLM2
compressed files, and the unquantized SmolLM2-135M file as the stand-in for the F32-kernel arm over
decoded weights (its header formats are reported). The cost per token times the selected population's
tokens gives each arm's seconds. `s2-rounding`'s price is then: the fidelity reading, the three F32
arms (the quantized arms' rows are committed as digests, so a miss list needs the quantized arm
rerun, priced too), plus one AVX2 arm per file ticket 2 shows reachable, each arm also planted-fault
controlled on the control subset. Load time per arm is added.

| Outcome | Meaning |
| --- | --- |
| An arm's seconds fit under the 290 s ticket cap with its load | One ticket per arm |
| They exceed it | The arm splits by stratum into several tickets, or the design caps the population at the close positions' scenarios |
| A read returns a harness fault (the stand-in's tokenizer or prompt count differs) | The F32 price is unread by this route; price it from the compressed arm and say so |

Limits: two scenarios give a rate, not a spread; the stand-in is not a decoded file; the AVX2 arm's own
speed is not timed and is priced as the quantized arm's, since `s2-rounding` changes the kernel's
rounding and multiplier alone. Under a mutation of the compiled kernel that assumption is unverified.
