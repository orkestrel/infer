# Step 1: finishing Qwen3.5 (`ROADMAP.md` items 4 and 7)

The design for `plan.md` § Sequence step 1. It rests on `research/qwen-finish.md`, read from Ollama
`v0.40.19` and the llama.cpp build it pins (`b12734`) on 2026-11-28. Fable's review (`s1-fable`,
the same day) changed it in 18 places, each marked `C1` to `C18` below. The first chunk's design is
`designs/qwen35.md`; this one builds on it and moves none of its sealed digests.

Terms:
- **Draft block:** Qwen3.5's multi-token-prediction head. It guesses the next tokens, so the main
  model checks several in one pass. Learn names it a draft, apart from its decision `Head`.
- **Sealed set:** a test set committed before learn answers it.
- **Planted control:** a deliberately wrong input that must fail.
- **`stb_image`:** the C image decoder inside llama.cpp, which Ollama uses.
- **Projector:** Ollama's separate file that holds the vision encoder.

## 1. What step 1 claims

Each claim names its failing control (C3), and each reads on the 0.8B files unless it names 4B.

1. **The 4B file agrees with Ollama.** Learn's forced next token on `qwen3.5:4b-q4_K_M` agrees with
   Ollama's at 100% of at least 384 decisive positions of the sealed `qwen4b` set (`91b796f`).
   - **Control:** the planted fault fails under learn's reading.
2. **The 4-bit K formats read on every matrix kind** (C1). Tiny files hold `Q4_K` and `Q6_K` on the
   kinds the 4B file stores otherwise (`ssm_alpha` and `ssm_beta` in `Q8_0`), against the
   TypeScript reference.
   - **Control:** a planted scale flip disagrees.
3. **Thinking and tools render as Ollama renders them.** Learn's prompt for thinking on, off, and
   absent, reasoning in history, tool definitions, tool calls, and grouped tool results equals
   Ollama's `_debug_render_only` text byte for byte, on a sealed set of conversations.
   - **Control:** a render with one key out of Go's order differs.
   - Before `QWEN35_CHAT_TEMPLATE` retires, the mirror equals it on the first chunk's turns (C15).
4. **Replies parse as Ollama parses them.** From one `/api/chat` request with `logprobs` per reply,
   learn's streaming parser reads Ollama's own token texts and gives Ollama's `thinking`, `content`,
   and `tool_calls` (C13). Replies cut mid-tag by a small token cap are included, and one tool round
   trip runs through `createAgent`.
   - **Control:** a reply with its closing tag removed parses differently.
5. **Images agree with Ollama.**
   - **Pixels and resize, by Ollama as the oracle** (C11): Ollama answers a PNG of learn's decoded
     and resized pixels with the log-probabilities it gives the original file. PNG is lossless, and
     llama.cpp copies an image already at its target size unchanged.
   - **Prompt token count:** learn's count equals Ollama's `prompt_eval_count`.
   - **Forced next token:** learn agrees with Ollama at 100% of at least 384 decisive positions on
     the sealed image set (C17).
   - **Controls:** a PNG copy with one pixel changed by one level reads different values, and a
     swapped image fails.
6. **The draft block keeps every token, and its speed is read** (C3, C4).
   - With the draft block, learn's greedy tokens in the fast mode equal its tokens without it, and
     Ollama's.
   - Its accepted and generated counts match the daemon log's, within a tolerance set before the run.
   - A timing solo reads its speed against the same run without it.
   - **Stop:** a slower reading carries the speed to item 5's bars, before publication.
   - **Control:** a draft block given a wrong `eh_proj` row keeps the tokens and drops the accepted
     count.
7. **The presence penalty matches Ollama** (C14). Greedy runs at 1.5 agree up to the first
   non-decisive position.
8. **Both hosts** (C2). Each piece reads one committed result in Node and in Chromium on tiny files,
   by `tenets.md`, "Both hosts work in every item".

## 2. Which file reads what

- **The 4B `q4_K_M` file** reads claim 1 alone.
- **The 0.8B files** read claims 3 to 7. They are the `q8_0` model blob already in `tmp/ref/qwen35/`,
  its projector blob `5ba2eb9bf28c…` (207 MB), and the default `0.8b` tag's draft blob
  `b0108ebdcf5a…` (302,867,776 bytes, `draft_num_predict` 2). The smallest file proves each claim,
  by `tenets.md`, "Works well first".
- **The vision encoder runs in its own memory and executor** (C9). Its output is embedding rows, so
  the projector's bytes never add to the text model's 4 GiB. A tiny projector with other widths proves
  no size is fixed in code. A 4B reading with an image repeats the 0.8B one, so it is dropped as
  redundant (`tenets.md`, "Every planned piece lands before publication"), with the trigger: a defect
  that only a 4B image shows.

## 3. The shape

Every piece is host-free code in `src/core`, read the same on both hosts, by `tenets.md`,
"Environment law". Every added memory region sits after the weights or in its own memory, so no
sealed digest moves (C6).

- **Chat formats:**
  - A TypeScript mirror of Ollama's built-in `qwen3.5` renderer, as pure helpers. It writes Go's JSON
    key order and escaping for tool definitions, `%v` text for call arguments (`1e+06`), and Go's trim,
    which differs from JavaScript's at U+0085 and U+FEFF.
  - A streaming parser for thinking and `<tool_call>`, with its holdbacks.
  - A chat seam beside the Jinja template, for `think`, tools, and the renderer choice.
  - `LearnProvider` admits `think`, tools, and calls, and returns thinking and calls.
  - `QWEN35_CHAT_TEMPLATE` retires after claim 3's equality control, and train moves at its re-pin
    (C15). The Jinja subset is otherwise unchanged, since item 16 moves it in step 3.
  - The sampler gains a presence penalty.
- **Images:**
  - **The PNG decoder** admits every variant `stb_image` accepts, interlace included.
  - **The JPEG decoder** admits baseline and progressive coding, gray and three components, at 4:4:4,
    4:2:2, and 4:2:0 chroma, with restart markers. It refuses four components with `FORMAT` and a
    trigger, and refuses 12-bit and arithmetic coding, as `stb_image` does. Both transcribe
    `stb_image`'s arithmetic, with no EXIF rotation and no alpha.
  - **The size rule** is Ollama's, 8 to 4,096 tokens, with its fixed-point bicubic resize and the
    normalization.
  - **The projector reader** reads architecture `clip`.
  - **The vision forward** runs the patch convolution, `LayerNorm`, the 2-D rotary, unmasked
    attention, the table GELU, and the merger into the text model's embedding space.
- **Image rows in the backbone:**
  - Embedding rows stand in place of token ids.
  - The cache row and the rotary position separate. Today one `past` serves both
    (`src/core/mixers/AttentionMixer.ts:115`).
  - Positions run on three axes (time, row, and column) through `qwen35.rope.dimension_sections`. The
    next text position advances by the longer side of the token grid.
  - The cache is keyed past token ids, and the context limit counts image positions.
  - Ollama's space between an image and the text is kept.
- **The draft block:**
  - **The reader** reads its file: 17 tensors under architecture `qwen35`, with no trunk.
  - **Its forward** runs `eh_proj` over the two normed halves, one gated attention block with its own
    cache, the shared head norm, and the embedding's logits.
  - **The accept loop** lives in `generate`, and the draft is off while a sequence holds image rows,
    which is recorded as a limit (C16).
  - **A verification round** runs the target over the sampled token and the drafts in one forward,
    with a final state and logits row per position. The layout holds one logits row today
    (`src/core/types.ts:910`), so the added rows sit after the weights.
  - **The rollback** (C5): before each round, a copy of the delta blocks' convolution and delta
    states, held outside the kernel memory (20,201,472 bytes on 0.8B). On rejection the copy is
    restored, and only the delta blocks' `convolve` and `recur` rerun over the kept rows. Their
    projection rows are saved during the round, so no kernel changes.
  - llama.cpp's lagging state is ruled out: it would change what the memory holds after each
    predict and move `HYBRID_MEMORY_DIGEST`.
  - **The probe first** (C4): before the draft builds, time a three-token extension against three
    one-token predicts on 0.8B in the fast mode.
- **The study daemon** creates a model from a model file with its projector, draft, renderer, and
  parser. It uploads files past 2 GiB as a file-backed blob, as `s1-seal` found it must.

## 4. Units

The writers are disjoint by file and, in a shared kind file (`helpers.ts`, `constants.ts`,
`index.ts`, `tests/src/core/helpers.test.ts`, and the guide), by the declarations `s1-types` assigns
in its name table (C8). Each unit writes its guide Surface rows and its Chromium twin (C2). Every
new test follows § Practices' title grammar.

| Unit | Holds | Hours | After |
| --- | --- | --- | --- |
| `s1-types` | the types and seams for every piece; the per-unit name table; the folder names; the draft's entity name | 2 | the design |
| `s1-backbone` | `Backbone.ts`'s one writer (C7): embedding rows with separate cache and rotary positions, per-row final states and logits after the weights, and the delta-state copy with its replay | 2.5 | `s1-types` |
| `s1-formats` | the renderer mirror, the parser, the chat seam, the provider's admission, the presence penalty, and the template's retirement | 2.5 | `s1-types` |
| `s1-png` | the PNG decoder, the size rule, the resize, and the normalization (C10) | 2 | `s1-types` |
| `s1-jpeg` | the JPEG decoder | 3 | `s1-types`; the JPEG fixtures (§ 6) |
| `s1-encoder` | the projector reader and the vision forward, in their own memory and executor | 3.5 | `s1-types` |
| `s1-draft` | the draft probe (C4), the draft reader and forward, and the accept loop over `s1-backbone`'s seams | 1.5 after the backbone | `s1-backbone` |
| `s1-kformats` | the tiny K-format files and their reading (C1) | 0.5 | `s1-types` |
| `s1-daemon` | the daemon's model creation, the 2 GiB upload, the 0.8B projector and draft downloads, and the absence-wait fix | 1.5 | the 4B recording |
| `s1-agree4b` | learn's forced rows on the 4B set, the agreement test, and the planted control under learn; one 4B forced row timed first | 1.5 | the 4B recording |
| `s1-sets` | the sealed conversations, replies, images, and draft runs, each with reserve rows for one repair round and a small open set for the writers, authored by tracked generators and recorded on Ollama, beside the builds (C12) | 2 | `s1-daemon` |
| `s1-readings` | learn's reading of claims 3 to 8, with the draft's timing solo | 1.5 | the build units and `s1-sets` |
| `s1-train` | train's re-pin, its gates, and its move off `QWEN35_CHAT_TEMPLATE` | 0.5 | `s1-readings` |
| `s1-guide` | the guide's narrative, `ROADMAP.md`, and the plan | 1 | the readings |

**The estimate** (C18) is about 8 hours on the critical path if nothing repairs, and 9.5 with one
repair round on images. The path runs types (2), then either the backbone (2.5) and the draft's loop
(1.5), or JPEG or the encoder (3 to 3.5), then the readings (1.5) and the guide (1). Writer hours are
about 27. The basis is the first chunk's 9 hours from design to sealed agreement. No unit of this step
has been timed, and six writers' tests queue on one lane. The audit runs beside step 2.

## 5. Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Sealed digests | A moved digest of an earlier set, Llama's or the hybrid's, stops the unit | None; the change is wrong |
| Agreement | One repair round on the reserve rows, then a design question | A planted control passes, or a set falls short of its decisive floor |
| Pixels | Ollama's PNG round trip reads a decoded or resized image differently from its original (C11) | One repair round, then the variant moves to a deferral with its trigger, put to the user |
| Draft tokens | Greedy tokens with the draft differ from those without it | None; the rollback is wrong |
| Draft speed | The timing solo reads the draft slower | Carried to item 5's bars, before publication |
| Memory | A 0.8B reading with an image passes one 4 GiB memory | A design question |

## 6. The JPEG fixtures

No JPEG encoder ships with Node, the browser writes baseline only, and no image tool is installed
on this host (read 2026-11-28). The source of the progressive and chroma-variant fixtures is the
user's decision. Until it is made, `s1-jpeg` holds; every other unit runs.

## 7. Records this step corrects

- `research/qwen.md` § 8 marks the templates' `enable_thinking is …` tests as admitted. Learn admits
  only `defined`, `none`, and `string` (`src/core/compilers.ts:761`), and the templates use `is true`
  (0.8B) and `is false` (4B).
- `guides/learn.md` § Deferred and limits, "Other model families", says Ollama's files hold no vision
  tower and no head. The model blob holds neither; the same tags carry the tower in a projector layer
  and the head in a draft layer.
- `plan.md` § Open design questions names the `*-mtp-*` tags alone. The default `0.8b` tag carries
  and runs the head too.
