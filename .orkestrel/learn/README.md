# learn campaign folder

The live campaign is the road to a finished, publishable pair, in the five steps of `plan.md` § Sequence (the user, 2026-11-28); its first step, finishing Qwen3.5 (`ROADMAP.md` items 4 and 7), started that day. Item 4's first chunk, Qwen3.5-0.8B, closed on 2026-11-26; item 3, compressed GGUF files, on 2026-11-22; and item 2, text generation on the Llama family, on 2026-11-21. The folder stays until learn and train are finished and published (`tenets.md`).

| File | Holds |
| --- | --- |
| `plan.md` | the plan to publication: the goal and exit criterion of the live step, repositories, governing skills, the units carried from item 4's first chunk, design questions, § Sequence's five steps, the user's § Decisions, stops, deferrals, practices, and § State |
| `ledger.md` | one row per dispatched unit and per user ruling, from item 4's first chunk's close on |
| `tenets.md` | the user's standing directives, which every `ROADMAP.md` item holds |
| `research/compressed.md` | the compressed GGUF formats Ollama's files use, their block layouts, llama.cpp's quantized multiply, and the quantizers Ollama 0.40.16 runs, read for `ROADMAP.md` item 3 and used by item 4 |
| `research/delivery.md` | how Hugging Face delivers models to a browser (Transformers.js's variants and cache, the Hub's storage), and general-purpose compression measured on GGUF files, read for `ROADMAP.md` item 5 |
| `research/narrate.md` | `reason` and `interpret` from typed state to text, read on 2026-11-25 for learn and train: the decision-head readings with their controls, the text readings, and what the consultation decided |
| `designs/qwen35.md` | item 4's first chunk: the shape, the state rule, the numerics, the kernel, the proofs, the claims, the stops, and the units, which the second chunk builds on |
| `designs/qwen35-finish.md` | step 1 of `plan.md` § Sequence, finishing Qwen3.5: the claims, the files, the shape, the units, the stops, the JPEG fixtures' open decision, and the records it corrects, with Fable's 18 changes |
| `research/qwen-finish.md` | Qwen3.5's chat formats, draft head, and vision tower as Ollama 0.40.19 and llama.cpp `b12734` run them, read on 2026-11-28 for step 1 |
| `research/subjective.md` | subjective training over what the packages hold, and outside data into datasets: the answer, the stages, the pieces, and the user's rulings; it comes after learn and train |
| `research/outside.md` | methods, judges, datasets with licences, provider terms quoted, cleaning practice, and what to leave out |
| `research/qwen.md` | Qwen3.5's files, metadata, tensors, forward, states, memory, tokenizer, template, and gaps against learn, read for `ROADMAP.md` item 4 |
| `research/qwen-agreement/` | the six scripts that drew, recorded, rendered, and read item 4's sealed agreement set, and under `oracle/` the four oracle scripts the draw and the evidence read, kept unchanged with their digests so its committed replay and rows can be regenerated |
| `research/train-reading/` | the protocol, seal, row generator, and result of train's one reading on Qwen3.5-0.8B, and the scripts that sealed the rows, embedded them, fitted and scored the heads, and read the hosts, each copied unchanged from train's ignored probe folder to run from it again; `research/qwen.md` § 13 reads them |
| `research/template.md` | the fleet survey for an enriched `@orkestrel/template`, read for `ROADMAP.md` item 16 |

Items 2's, 3's, and 4's first-chunk debriefs are `.orkestrel/debrief.md`, beside this folder, until their scaffold rows land. Item 3's closed plan and ledger are in git at the tag `item-3-closed`, and item 4's first chunk's at `item-4-first-chunk-closed`.

Read `tenets.md`, then `plan.md` § State, then § Sequence and its first open chunk, then § Carried from the first chunk.

## Ids

- A `ROADMAP.md` item keeps its number for life, and a closed item's number is never reused.
- A debrief finding is `D` and a number in `.orkestrel/debrief.md`, cited as debrief D29.
- A unit is `U` and a number within its item, or a short name such as `dedupe`. Its brief and report carry the item's prefix (`gen-` for item 2, `cmp-` for item 3, `qwn-` for item 4).
- An id is never renumbered.
