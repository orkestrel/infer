# learn campaign folder

The live campaign is `ROADMAP.md` item 4, Qwen3.5's text model, resumed on 2026-11-25. Item 3, compressed GGUF files, closed on 2026-11-22, and item 2, text generation on the Llama family, on 2026-11-21. The folder stays until learn and train are finished and published (`tenets.md`).

| File | Holds |
| --- | --- |
| `plan.md` | item 4's holding plan: the goal, exit criterion, repositories, governing skills, the units carried from item 3, open design questions, stops, deferrals, practices, and § State |
| `ledger.md` | one row per dispatched unit and per user ruling, from item 3's close on |
| `tenets.md` | the user's standing directives, which every `ROADMAP.md` item holds |
| `research/compressed.md` | the compressed GGUF formats Ollama's files use, their block layouts, llama.cpp's quantized multiply, and the quantizers Ollama 0.40.16 runs, read for `ROADMAP.md` item 3 and used by item 4 |
| `research/delivery.md` | how Hugging Face delivers models to a browser (Transformers.js's variants and cache, the Hub's storage), and general-purpose compression measured on GGUF files, read for `ROADMAP.md` item 5 |
| `research/narrate.md` | `reason` and `interpret` from typed state to text, read on 2026-11-25 for learn and train: the decision-head readings with their controls, the text readings, and what the consultation decided |
| `designs/qwen35.md` | item 4's first chunk: the shape, the state rule, the numerics, the kernel, the proofs, the claims, the stops, and the units |
| `research/subjective.md` | subjective training over what the packages hold, and outside data into datasets: the answer, the stages, the pieces, and the user's rulings; it comes after learn and train |
| `research/outside.md` | methods, judges, datasets with licences, provider terms quoted, cleaning practice, and what to leave out |
| `research/qwen.md` | Qwen3.5's files, metadata, tensors, forward, states, memory, tokenizer, template, and gaps against learn, read for `ROADMAP.md` item 4 |
| `research/train-reading/` | the protocol, seal, row generator, and result of train's one reading on Qwen3.5-0.8B, copied from train's ignored probe folder; `research/qwen.md` § 13 reads them |
| `research/template.md` | the fleet survey for an enriched `@orkestrel/template`, read for `ROADMAP.md` item 16 |

Item 2's and item 3's debriefs are `.orkestrel/debrief.md`, beside this folder, until their scaffold rows land. Item 3's closed plan and ledger are in git at the tag `item-3-closed`.

Read `tenets.md`, then `plan.md` § State, then § Before item 4's design round.

## Ids

- A `ROADMAP.md` item keeps its number for life, and a closed item's number is never reused.
- A debrief finding is `D` and a number in `.orkestrel/debrief.md`, cited as debrief D29.
- A unit is `U` and a number within its item, or a short name such as `dedupe`. Its brief and report carry the item's prefix (`gen-` for item 2, `cmp-` for item 3, `qwn-` for item 4).
- An id is never renumbered.
