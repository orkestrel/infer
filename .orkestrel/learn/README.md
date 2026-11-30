# learn campaign folder

The live campaign is the road to a finished, publishable pair, in the five steps of `plan.md` § Sequence (the user, 2026-11-28). Step 1 (`ROADMAP.md` items 4 and 7) closed on 2026-11-29 (`learn-step1-closed`, `36187ae`; audit closed `60c3611`), and step 2 (`ROADMAP.md` item 5, `@orkestrel/train` item 1) closed on 2026-11-30 (`learn-step2-closed`, `bb24b76`). Step 3 (preparing fine-tuning across `@orkestrel/template`, `@orkestrel/learn`, and `@orkestrel/train`) is active beside step 2's independent audit. Item 4's first chunk, Qwen3.5-0.8B, closed on 2026-11-26; item 3, compressed GGUF files, on 2026-11-22; and item 2, text generation on the Llama family, on 2026-11-21. The folder stays until learn and train are finished and published (`tenets.md`).

| File | Holds |
| --- | --- |
| `plan.md` | the plan to publication: the goal and exit criterion of the live step, repositories, governing skills, standing rules carried from item 4's first chunk, design questions, § Sequence's steps, the user's § Decisions, stops, deferrals, practices, and § State |
| `ledger.md` | one row per dispatched unit and per user ruling, from item 4's first chunk's close on |
| `tenets.md` | the user's standing directives, which every `ROADMAP.md` item holds |
| `designs/both-hosts.md` | step 2 reconciled design (`ROADMAP.md` item 5): 19 claims, rulings `R1`–`R13`, review changes `F1`–`F7` |
| `designs/prepare-finetuning.md` | step 3 reconciled design (`ROADMAP.md` items 6 and 16, `@orkestrel/train` items 2 and 3): `@orkestrel/template` Option A + 10 Qwen3.5 Jinja features, dynamic GGUF LoRA across all three forwards, PEFT <-> GGUF bijection, `mergeSafetensors` + `mergeGGUF`, GGUF v3 checkpoints, `traceHead`, `countFlips`, `group` folds, `studies/records/`, claims `C1`–`C15` |
| `s2-audit-verdict.md` | step 2 `orkestrel-falsify` reconciled verdict (`22/25` confirmed; `F1`, Claim 5b, and Claim 19 assigned to `s2-audit-fix`, kept until step 2's audit closes) |
| `research/compressed.md` | the compressed GGUF formats Ollama's files use, their block layouts, llama.cpp's quantized multiply, and the quantizers Ollama 0.40.16 runs, read for `ROADMAP.md` item 3 and used by item 4 |
| `research/narrate.md` | `reason` and `interpret` from typed state to text, read on 2026-11-25 for learn and train: the decision-head readings with their controls, the text readings, and what the consultation decided |
| `research/clustering-moe.md` | e-means and mixture-of-experts research for `ROADMAP.md` item 21 and `@orkestrel/train` item 13 |
| `research/editing.md` | weight editing, head/layer error tracing, negative flips, and checked self-correction for steps 3–4, `ROADMAP.md` item 20, and `@orkestrel/train` item 9 |
| `research/retraining.md` | full and section retraining, weight audits, adapter strength, and full-vs-compressed flips for step 4 and `@orkestrel/train` items 2, 11, 12 |
| `research/subjective.md` | subjective training over what the packages hold, and outside data into datasets: the answer, the stages, the pieces, and the user's rulings; it comes after learn and train |
| `research/outside.md` | methods, judges, datasets with licences, provider terms quoted, cleaning practice, and what to leave out |
| `research/qwen.md` | Qwen3.5's files, metadata, tensors, forward, states, memory, tokenizer, template, and gaps against learn, read for `ROADMAP.md` item 4 |
| `research/template.md` | the fleet survey for an enriched `@orkestrel/template`, read for `ROADMAP.md` item 16 |
| `research/guides/` | `draw.ts` generator for `tests/services/ollama/fixtures/guides.json.gz` (scaffold `0.0.145`) |
| `research/images/` | image replay and row scripts, pixel-oracle generator, and `top_logprobs` alternatives generator (`alternatives/`) |
| `research/jpeg-fixtures/` | `fetch.ts` fetcher and `--verify` checker for `tests/fixtures/jpeg/manifest.json` |
| `research/presence/` | `presence` sealed penalty set generator, recorder, replay renderer, and forced-row scripts |
| `research/qwen-files/` | `fetch.ts` fetcher for `qwen3.5:0.8b` projector and draft blobs |
| `research/qwen-agreement/` | the six scripts that drew, recorded, rendered, and read item 4's sealed agreement set, and under `oracle/` the four oracle scripts the draw and the evidence read, kept unchanged with their digests so its committed replay and rows can be regenerated |
| `research/qwen4b-agreement/` | 4B agreement set generator, seal/replay scripts, `qwen4b-012` diagnostic, and nibble-swap identity script |
| `research/qwen4b-decode/` | `4b-bf16` reference fetcher/gate, compressed-decoder rule rehearsal, 249-tensor 4B read, and `convert.ts` for `decodeRows.json` |
| `research/step1-read/` | `renders`, `replies`, `draft`, and `penalty` replay renderer and `learn` row runner |
| `research/step1-sets/` | step 1 sealed sets `renders`, `replies`, `images`, `draft`, `penalty`, and `addenda` supplement generators and recorders |
| `research/step2-probes/` | `README.md` index, 25 pre-registered `*-outcomes.md` files, and `s2-read-report.md` for step 2 |
| `research/thinking/` | `thinking.json` replay renderer and verifier for `addenda`'s 13 `parse` rows |

Items 2's, 3's, and 4's first-chunk debriefs are `.orkestrel/debrief.md`, beside this folder, until their scaffold rows land. Item 3's closed plan and ledger are in git at the tag `item-3-closed`, item 4's first chunk's at `item-4-first-chunk-closed`, step 1's at `learn-step1-closed` (`36187ae`), and step 2's at `learn-step2-closed` (`bb24b76`).

Read `tenets.md`, then `plan.md` § State, then the skills `plan.md` § Governing skills names for the first open step, then `plan.md` § Sequence and § Practices.

## Ids

- A `ROADMAP.md` item keeps its number for life, and a closed item's number is never reused.
- A debrief finding is `D` and a number in `.orkestrel/debrief.md`, cited as debrief D29.
- A unit is `U` and a number within its item, or a short name such as `dedupe`. Its brief and report carry the item's or step's prefix (`gen-` for item 2, `cmp-` for item 3, `qwn-` for item 4, `s1-` through `s5-` for steps 1 to 5, and `idea-` for research inquiries).
- An id is never renumbered.
