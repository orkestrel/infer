# Qwen3.5's chat formats, draft head, and vision tower in Ollama 0.40.19

Read for step 1 of `plan.md` § Sequence by the unit `s1-absorb` on 2026-11-28, and carried here unchanged but for this heading. Read from source, Ollama 0.40.19 runs every Qwen3.5 piece through its own Go renderer and parser plus `llama-server` from llama.cpp `b12734`. Nothing here was run on Ollama. The facts that most change the design:

- **Images follow llama.cpp, not Hugging Face.** The decoder is `stb_image`, the resize is a Pillow-style fixed-point bicubic, the limits are 8 to 4,096 image tokens, and Hugging Face's limits are 64 to 16,384 (§ 6).
- **The prompt of an image turn differs from the model's own template.** Ollama writes `<|vision_start|>`, the image rows, `<|vision_end|>`, and then a space before the user's text (§ 7).
- **The draft head is a separate GGUF layer**, and the default `qwen3.5:0.8b` tag carries and runs it; `4b-q4_K_M` runs none (§ 3).
- **Drafting needs a multi-token target forward with a rollback of the recurrent states.** Learn keeps only a pure extension of a Qwen3.5 sequence (§ 3, § 10).
- **A 4B model with its vision tower widened to `F32` passes one 4 GiB memory** at a 2,048-token limit (§ 10).

## Sources and shorthand

Each citation names a file and a line range at a pinned revision, as follows.

- **OL** is Ollama at tag `v0.40.19`: `OL path:line` is `https://github.com/ollama/ollama/blob/v0.40.19/path#Lline`.
- **LC** is llama.cpp at tag `b12734`, the build `OL LLAMA_CPP_VERSION:1` pins: `LC path:line` is `https://github.com/ggml-org/llama.cpp/blob/b12734/path#Lline`.
- **HF-T** is `transformers` at tag `v4.57.0`: `https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/path`.
- **HF-Q** is `https://huggingface.co/Qwen/Qwen3.5-<size>/resolve/main/<file>`.
- **Registry** is `https://registry.ollama.ai/v2/library/qwen3.5/manifests/<tag>` and `/blobs/<digest>`, read on 2026-11-28.
- **Probe** is a TypeScript header reader over learn's built `readGGUFHeader`, run through the lane with the label `s1-absorb` on 2026-11-28. It read each header in pieces from the local files and from registry blobs by byte range, stopping at the piece that completed the header; the last piece, at most 1 MiB, ran into tensor data that was neither parsed nor kept.
- **Learn** paths are this repository's.

The fetched sources stay under `tmp/ref/s1-absorb/`. This session offered no `WebFetch` tool, so a TypeScript fetch probe, run through the lane, saved them there; the file tools did not write them.

Ollama's llama.cpp patch adds a compatibility shim (`OL llama/compat/001-llama-cpp-hooks.patch`). Its `qwen35` handlers act on a file whose `general.architecture` is `qwen35` and that carries `qwen35.vision.block_count`, `qwen35.image_token_id`, `qwen35.ssm.v_head_reordered`, `qwen35.rope.mrope_interleaved`, or an `mtp.` or `v.` tensor (`OL llama/compat/llama-ollama-compat.cpp:932-948`). The projector blob's architecture is `clip`, and neither the model blob nor a draft blob carries such a key or tensor (Probe, § 3, § 4), so llama.cpp's upstream paths read the library files.

## 1. Thinking

### The switch

- The `qwen3.5` renderer is built with thinking on and with an empty think block for thinking off (`OL model/renderers/renderer.go:75-77`).
- A request's `think` resolves against the values `false` and `true` with the default `true`: an absent value or a level name such as `"low"` resolves to `true` (`OL model/renderers/qwen35.go:363-368`, `OL model/renderers/thinking.go:31-49`, `OL server/routes.go:3237-3239`).
- The renderer writes no beginning token (`OL model/renderers/qwen35.go:72-74`).

### The rendered text

The renderer writes the following text, where each `{content}` is trimmed with Go's `strings.TrimSpace` (`OL model/renderers/qwen35.go:286-288`).

| Turn | Exact text | Source |
| --- | --- | --- |
| Leading system turn, no tools | `<\|im_start\|>system\n{content}<\|im_end\|>\n`, written even when the content is empty | `OL qwen35.go:252-264` |
| User turn, and a later system turn | `<\|im_start\|>{role}\n{content}<\|im_end\|>\n` | `OL qwen35.go:293-297` |
| Assistant turn with a think block | `<\|im_start\|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}` | `OL qwen35.go:307-308` |
| Assistant turn without one | `<\|im_start\|>assistant\n{content}` | `OL qwen35.go:309-311` |
| End of an assistant turn | `<\|im_end\|>\n`, omitted when the assistant turn is the last message (a prefill) | `OL qwen35.go:290-291, 333-335` |
| Generation prompt, thinking on | `<\|im_start\|>assistant\n<think>\n` | `OL qwen35.go:349-353` |
| Generation prompt, thinking off | `<\|im_start\|>assistant\n<think>\n\n</think>\n\n` | `OL qwen35.go:354-356` |

The rules for an earlier assistant turn are as follows.

- The think block is written only when thinking is on and the turn follows the last user query (`OL qwen35.go:299`).
- The last user query is the last `user` message whose trimmed content is not wrapped in `<tool_response>` and `</tool_response>`; without one, it is the last message (`OL qwen35.go:269-282`).
- When the block is written and the message has a non-empty `thinking` field, the reasoning is that field trimmed, and the content is left as it is (`OL qwen35.go:92-95`).
- Otherwise the renderer splits the content at its first `</think>`: the reasoning is the text after the last `<think>` before it, or all the text before it, and the content loses its leading `\n` characters (`OL qwen35.go:101-111`). The split also runs when no block is written, so the tagged reasoning is dropped from the prompt.
- With `think` set to `false`, no earlier turn gets a think block, because the block requires thinking on (`OL qwen35.go:299`).

### The reply

The `qwen3.5` parser splits a reply as follows (`OL model/parsers/qwen35.go`).

- It starts in the thinking state when `think` is absent or `true` and the last message is not an assistant message with content; otherwise it starts in the content state (`:64-86`).
- In the thinking state it swallows one leading `<think>` and the whitespace around it (`:164-189`).
- At `</think>`, the text before it, trimmed of trailing whitespace, is thinking, and the text after it, trimmed of leading whitespace, is content (`:211-221`, `OL model/parsers/parsers.go:150-165`). When nothing follows the tag in that piece, the parser drops leading whitespace from later pieces until content starts (`qwen35.go:151-160, 256-257`).
- While streaming it holds back trailing whitespace and any suffix that could begin `</think>` or `<tool_call>` (`:222-254`).
- A `<tool_call>` that arrives with no `</think>` ends the thinking: the parser inserts the closing tag (`:235-243`).
- In the content state it passes the text to the tool-call parser of § 2 (`:112-119, 259-269`).
- The response carries `message.thinking` and `message.content` on `/api/chat`, and `thinking` and `response` on `/api/generate` with `raw` unset (`OL server/routes.go:546-551, 789-797, 3408-3423`). A `raw` generate request is not parsed.
- The parser asks `llama-server` to keep `<think>`, `</think>`, `<tool_call>`, and `</tool_call>` in the detokenized text (`qwen35.go:55-62`).

One edge follows from the code and was not run. The tool-call parser is flushed only by a content event (`qwen35.go:104-126`), and a final piece with no text produces none (`:259-262`). Text still held at the end, such as trailing whitespace, a partial tag, or an unterminated tool call, is then never emitted.

## 2. Tools

### Definitions

With a non-empty `tools` list, the system turn is written as follows (`OL model/renderers/qwen35.go:19-43, 230-251`). Each `TOOL_JSON` line stands for one tool object, and `SYSTEM` stands for a leading system message's trimmed content, which is omitted with its blank line when empty.

```text
<|im_start|>system
# Tools

You have access to the following functions:

<tools>
TOOL_JSON
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>

SYSTEM<|im_end|>
```

`TOOL_JSON` is Go's `json.Marshal` of the tool with a space added after each `:` and `,` outside strings (`OL model/renderers/json.go:15-57`). Its shape follows the Go structs.

| Object | Keys in order | Source |
| --- | --- | --- |
| Tool | `type`, `items` (omitted when empty), `function` | `OL api/types.go:313-317` |
| Function | `name`, `description` (omitted when empty), `parameters` | `OL api/types.go:612-616` |
| Parameters | `type`, `$defs`, `items`, `required` (each of the middle ones omitted when empty), `properties` (always written, `null` when absent), then unmodeled keys sorted | `OL api/types.go:505-535, 568-605` |
| Property | `anyOf`, `type`, `items`, `description`, `enum`, `properties`, `required` (omitted when empty), then unmodeled keys sorted; a one-member `type` is a string | `OL api/types.go:341-348, 426-458` |

`properties` keeps the request's key order (`OL api/types.go:361-424`). By default, Go's `json.Marshal` writes `<`, `>`, and `&` inside strings as six-character escapes: a backslash followed by `u003c`, `u003e`, or `u0026`. That is the Go library's behavior, and no render confirmed it here.

### Calls and results in the history

The renderer writes an assistant's `tool_calls` after its content (`OL model/renderers/qwen35.go:313-331`).

- The first call is preceded by `\n\n` when the trimmed content is not empty, and by nothing when it is empty. Each later call is preceded by `\n`.
- A call is `<tool_call>\n<function={name}>\n`, then `<parameter={key}>\n{value}\n</parameter>\n` for each argument in request order, then `</function>\n</tool_call>`.
- A value is written by `formatToolCallArgument` (`OL model/renderers/qwen3coder.go:220-242`): a string as it is; an object or array as compact `json.Marshal` text; absent as `null`; any other value through Go's `%v`. Arguments decode from JSON as `float64`, so `%v` writes a large number in exponent form, such as `1e+06`.

Consecutive `tool` messages share one user turn: `<|im_start|>user`, then `\n<tool_response>\n{content}\n</tool_response>` for each, then `<|im_end|>\n` (`OL qwen35.go:336-343`). `tool_name` and `tool_call_id` are not written.

### Parsing a reply's calls

The content parser works as follows (`OL model/parsers/qwen3coder.go`).

- Text before `<tool_call>` is content with trailing whitespace trimmed; the text between the tags is one call; whitespace after `</tool_call>` is dropped (`:149-216`).
- Inside a call, each `<tag=value>` becomes `<tag name="value">`, text between `function` and `parameter` tags is XML-escaped, and the result is read by Go's XML decoder (`:420-468`). A `</function>` inside an open parameter is text (`:454-460`).
- A parameter value loses one leading and one trailing `\n` (`:308-314`).
- The declared schema types the value: `null` in any letter case is null; without a declared type the value is a string; otherwise the order is `boolean`, `integer`, `number`, `array`, `object`, `string`, with `anyOf` types pooled (`:263-287, 316-418`). A `boolean`-only value that is neither `true` nor `false` becomes `false`.
- A call the XML decoder refuses fails the request (`:84-89`, `OL server/routes.go:3411-3416`).
- The response is `message.tool_calls`: an array of `{"id", "function": {"index", "name", "arguments"}}`, where `arguments` is an object in reply order and `id` is `call_` with 8 random characters (`OL api/types.go:229-238`, `OL server/routes.go:2882-2889, 3420-3423`).
- A non-streamed `/api/chat` response gathers calls only when the request names tools (`OL server/routes.go:2999-3007`).

The request fields are `ChatRequest.tools` and `think`, and each message's `thinking`, `images`, `tool_calls`, `tool_name`, and `tool_call_id` (`OL api/types.go:139-215`). `GenerateRequest` takes `images`, `think`, `raw`, `logprobs`, and `top_logprobs`, and no tools (`OL api/types.go:65-136`).

### Template features against learn's subset

Learn's subset admits `if`, `elif`, `else`, `for` with `loop.index`, `index0`, `first`, `last`, and `length`, `set` to one name, the comparisons, `in`, `+`, `~`, `and`, `or`, `not`, the inline `if`, the tests `defined`, `none`, and `string`, the filters `trim` and `length`, and `raise_exception` (Learn `guides/learn.md:1890-1897`, `src/core/compilers.ts:761`). The following table reads the 4B template (HF-Q `chat_template.jinja`, line numbers of that file) against it. Learn refuses a template at its first refused feature, executed or not.

| Feature | Template lines | Needed by | Admitted |
| --- | --- | --- | --- |
| `namespace()` and `set ns.name` | 1-2, 67, 73-74 | every render | no |
| `macro` with a default argument, and its call | 3-41, 55, 63, 71, 82 | every render | no |
| Slice `[::-1]` and subtraction | 67-69 | every render | no |
| Methods `startswith`, `endswith` | 72 | every render with a user turn | no |
| `split`, `rstrip`, `lstrip`, and the subscript `[-1]` | 94-96 | thinking: an assistant turn with `</think>` | no |
| Tests `iterable`, `mapping`, `undefined` | 6, 36, 45, 105 | tools and list content | no |
| Test `is false` (4B) and `is true` (0.8B) | 149 | thinking switch | **no** |
| Test `sequence`, filters `items`, `safe`, `string`, `tojson` | 50, 120, 122 | tools | no |
| Tuple loop target | 120 | tools | no |
| `loop.previtem`, `loop.nextitem` | 132, 138 | tool results | no |
| `is string`, `is defined`, `trim`, `length`, `in`, `raise_exception`, `~` | 4, 16, 82, 91, 107 | both | yes |

### Where the template and Ollama disagree

Ollama bypasses the Jinja text, and the two write different prompts in the following cases.

- A system message after the first: the template raises (lines 84-86); Ollama writes it.
- Thinking off with an earlier assistant turn after the last query: the template writes a think block (lines 100-101); Ollama writes none.
- The reasoning field: the template reads `reasoning_content` (line 91); Ollama reads `thinking`.
- Tool JSON: the template uses its `tojson` filter over the given object (line 50); Ollama re-orders keys by its structs and uses Go's escaping.
- Arguments: the template writes objects and arrays through `tojson` and other values as Python strings (line 122); Ollama writes compact JSON and Go's `%v`, so a boolean or a null differs.
- Images: the template writes the vision tokens with no following space (line 18); Ollama adds a space (§ 7).

## 3. The multi-token-prediction head

The head is a draft block that predicts the next token from the previous token and the target model's hidden state.

### Tags and layers

The head ships as its own manifest layer, media type `application/vnd.ollama.image.draft`, beside an unchanged model blob and projector blob (Registry manifests; `OL server/images.go:830-835`). `draft_num_predict` comes from each tag's parameter blob.

| Tag | Model blob | Draft blob | Draft bytes | `draft_num_predict` |
| --- | --- | --- | --- | --- |
| `0.8b`, `0.8b-mtp-q8_0` (one config digest) | `889ea3b9143c…` (that of `0.8b-q8_0`) | `b0108ebdcf5a…` | 302,867,776 | 2 |
| `2b-mtp-q4_K_M` | `20cb277f0967…` (that of `2b-q4_K_M`) | `413fa3f21db8…` | 615,957,824 | 1 |
| `4b-mtp-q4_K_M` | `a9d0a3e1d8c9…` (that of `4b-q4_K_M`, the local file's size) | `83ba6dc1b62e…` | 814,560,576 | 1 |
| `4b-mtp-q8_0` | `50ce062dbe80…` (that of `4b-q8_0`) | `83ba6dc1b62e…` | 814,560,576 | 2 |

- The manifests of `0.8b-q8_0`, `0.8b-bf16`, `2b`, `2b-q4_K_M`, `4b`, `4b-q4_K_M`, `4b-q8_0`, `9b`, and `9b-q4_K_M` hold no draft layer (Registry). `0.8b-bf16` carries the head inside its model blob as layer 24 (`research/qwen.md` § 1).
- The tag page also lists `2b-mtp-q8_0`, `9b-mtp-*`, `27b-mtp-q4_K_M`, and `35b-a3b-mtp-q4_K_M` (`https://ollama.com/library/qwen3.5/tags`); `2b-mtp-q8_0` and the larger ones were not read.
- Every parameter blob read also sets `presence_penalty` 1.5, `temperature` 1, `top_k` 20, and `top_p` 0.95 (Registry).

### The draft file

Each draft blob is a GGUF of 17 tensors under the architecture `qwen35`, with its own tokenizer, `block_count` equal to the trunk's count plus 1, `nextn_predict_layers` 1, and a `recurrent_layers` array whose last entry is `false` (Probe). It holds no trunk layer. Each matrix is `Q8_0`, including the `q4_K_M` tags' drafts, and each norm is `F32`. `N` is 32 for 4B and 24 for 0.8B and 2B. Shapes are innermost first.

| Tensor | 4B shape | 2B shape | 0.8B shape | Format |
| --- | --- | --- | --- | --- |
| `output_norm.weight` | [2560] | [2048] | [1024] | `F32` |
| `token_embd.weight` | [2560, 248320] | [2048, 248320] | [1024, 248320] | `Q8_0` |
| `blk.N.attn_k.weight` | [2560, 1024] | [2048, 512] | [1024, 512] | `Q8_0` |
| `blk.N.attn_k_norm.weight` | [256] | [256] | [256] | `F32` |
| `blk.N.attn_norm.weight` | [2560] | [2048] | [1024] | `F32` |
| `blk.N.attn_output.weight` | [4096, 2560] | [2048, 2048] | [2048, 1024] | `Q8_0` |
| `blk.N.attn_q.weight` | [2560, 8192] | [2048, 4096] | [1024, 4096] | `Q8_0` |
| `blk.N.attn_q_norm.weight` | [256] | [256] | [256] | `F32` |
| `blk.N.attn_v.weight` | [2560, 1024] | [2048, 512] | [1024, 512] | `Q8_0` |
| `blk.N.ffn_down.weight` | [9216, 2560] | [6144, 2048] | [3584, 1024] | `Q8_0` |
| `blk.N.ffn_gate.weight`, `ffn_up.weight` | [2560, 9216] | [2048, 6144] | [1024, 3584] | `Q8_0` |
| `blk.N.nextn.eh_proj.weight` | [5120, 2560] | [4096, 2048] | [2048, 1024] | `Q8_0` |
| `blk.N.nextn.enorm.weight` | [2560] | [2048] | [1024] | `F32` |
| `blk.N.nextn.hnorm.weight` | [2560] | [2048] | [1024] | `F32` |
| `blk.N.nextn.shared_head_norm.weight` | [2560] | [2048] | [1024] | `F32` |
| `blk.N.post_attention_norm.weight` | [2560] | [2048] | [1024] | `F32` |

The file sizes are as follows (Probe): the data offset is 10,943,808 in each, and the tensor bytes are 803,616,768 (4B), 605,014,016 (2B), and 291,923,968 (0.8B). The metadata repeats the trunk's shape keys (4B: dimension 2560, feed-forward 9216, 16 query heads, 4 key-value heads, head 256, rotary 64, sections [11, 11, 10, 0]), and `general.file_type` is 7.

### The forward

The graph is `graph_mtp` (`LC src/models/qwen35.cpp:510-669`). For a draft input at position `p` with token `x` and a state row `h`, it computes the following.

1. `e = token_embd[x]`, from the draft file's embedding, because it holds no `nextn.embed_tokens` (`:541-543`). An image position passes its image embedding as `e` (`:554-556`).
2. `u = eh_proj · concat(RMSNorm(e) × enorm, RMSNorm(h) × hnorm)`, with `e`'s half first (`:570-580`).
3. One gated attention block over `u`: `attn_norm`, the joint query and gate projection, the per-head `q` and `k` norms, the multi-axis rotary of § 7, attention at scale 1/16 over the draft's own key-value cache, the sigmoid gate, and `attn_output`; the residual adds `u` (`:582-633`).
4. The `post_attention_norm`, the SwiGLU feed-forward, and a residual (`:635-648`).
5. `h' = RMSNorm(·) × shared_head_norm`, and `logits = token_embd · h'` for the output rows (`:650-668`).

The state row `h` is defined as follows.

- The target's state is its final hidden row after `output_norm`, before the output projection (`LC src/models/qwen35.cpp:214-217`).
- The draft context catches up on every token the target decodes, image embeddings included, pairing the token at `p` with the target's state at `p − 1` (`LC common/speculative.cpp:2098-2202`).
- A draft round starts with the last sampled token and the target's last state. Each later step feeds the drafted token with the draft's own `h'` from the preceding step, at the following position (`:2245-2386`).
- Before each round the server removes the draft cache past the verified position (`LC tools/server/server-context.cpp:3909-3917`).

### How Ollama drafts and accepts

- **Gate.** The runner enables the head when a draft layer exists, or the model has `nextn_predict_layers` or legacy `mtp.` tensors (`OL llm/llama_server.go:927-941, 992-1004`). Without a draft layer or an explicit `draft_num_predict`, the option is set to 0 and no draft argument is passed (`OL server/routes.go:145-170`, `llama_server.go:892-898`). So `0.8b-bf16`'s embedded head does not run by default, and a request's `draft_num_predict` of 0 turns an `mtp` tag's head off.
- **Arguments.** `--spec-type draft-mtp --spec-draft-n-max N --spec-draft-backend-sampling --spec-draft-model PATH` (`OL llama_server.go:900-910`). The option is a load-time runner option (`OL api/types.go:714-723`).
- **Draft.** Greedy: the draft takes its top token for up to `N` steps; `probabilistic` is `false` and `p_min` is 0 (`LC common/common.h:344-353`, `common/speculative.cpp:1996-2018, 2323-2362`).
- **Verify.** The target decodes the sampled token and the drafts in one batch (`LC server-context.cpp:646-668`). At each position the request's own sampler chain samples; a draft is accepted while it equals that sample. At the first difference the target's token is emitted and the round ends; when every draft matches, one more target token is emitted (`LC common/sampling.cpp:698-730`, `server-context.cpp:4887-4927`). This path also applies at a temperature greater than 0, because the greedy draft leaves no distribution for rejection sampling (`speculative.cpp:2263-2266`, `server-context.cpp:4911`).
- **Rollback.** The target context keeps `n_rs_seq = N` rollback depth for the recurrent states, which `qwen35` supports by replaying the kept tokens through the delta rule (`LC common/common.h:417-428`, `common/common.cpp:1748`, `src/llama-context.cpp:186-199`, `src/llama-arch.cpp:1518-1541`). Rejected positions are removed after verification (`server-context.cpp:4997-5004`).
- **Log.** Each request logs `draft acceptance = … (A accepted / G generated)` to the daemon's standard error (`LC server-context.cpp:799-819`; `OL llm/llama_server.go:639-645, 1013`). The API response carries no draft count (`OL api/types.go:683-691`).

**Greedy output.** By the algorithm, every emitted token is the target's own sample at that position, so a greedy run with the head emits the tokens of a run without it. Bit equality of the logits is a separate claim: draft positions are computed in a multi-token batch, and no source read here states that the batch gives the same bits as one-token steps.

## 4. The projector blob

### The model blob beside it

The local `tmp/ref/qwen35-4b/model.gguf` holds the text model alone (Probe). It is GGUF version 3, 2,648,593,216 bytes, with the data offset 10,967,872, 426 tensors, and 41 metadata keys. `general.architecture` is `qwen35`, `general.file_type` is 15, `qwen35.block_count` is 32, and `qwen35.rope.dimension_sections` is [11, 11, 10, 0]. It holds no `qwen35.nextn_predict_layers` key and no tensor named `mtp.*`, `v.*`, `mm.*`, or `*.nextn.*`. Its tensors are `F32` 177, `Q4_K` 176, `Q6_K` 25, and `Q8_0` 48, and the data offset plus the 2,637,625,344 tensor bytes equals the file size.

### The 4B projector

The local `tmp/ref/qwen35-4b/projector.gguf` is GGUF version 3, 675,569,120 bytes, with the data offset 17,888, 298 tensors, and 28 metadata keys (Probe). The file was not hashed; its size equals the manifest layer of digest `e56a899b1540…` (Registry `4b-q4_K_M`).

| Key | Value |
| --- | --- |
| `general.architecture`, `general.type`, `general.name`, `general.size_label` | `clip`, `mmproj`, `Source`, `334M` |
| `general.license`, `general.license.link` | `apache-2.0`, `https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/LICENSE` |
| `general.base_model.count`, `.0.name`, `.0.organization`, `.0.repo_url` | 1, `Qwen3.5 4B Base`, `Qwen`, `https://huggingface.co/Qwen/Qwen3.5-4B-Base` |
| `general.tags` | [`image-text-to-text`] |
| `general.file_type`, `general.quantization_version` | 32, 2 |
| `clip.has_vision_encoder` | `true` |
| `clip.projector_type` | `qwen3vl_merger` |
| `clip.use_gelu` | `true` |
| `clip.vision.projection_dim` | 2560 |
| `clip.vision.image_size` | 768 |
| `clip.vision.patch_size` | 16 |
| `clip.vision.embedding_length` | 1024 |
| `clip.vision.feed_forward_length` | 4096 |
| `clip.vision.block_count` | 24 |
| `clip.vision.attention.head_count` | 16 |
| `clip.vision.attention.layer_norm_epsilon` | 9.999999974752427e-7 |
| `clip.vision.spatial_merge_size` | 2 |
| `clip.vision.image_mean`, `clip.vision.image_std` | [0.5, 0.5, 0.5], [0.5, 0.5, 0.5] |
| `clip.vision.is_deepstack_layers` | `false` for each of the 24 blocks |

No key names a window size, an attention window pattern, or a pixel minimum or maximum (Probe).

Each block `v.blk.N`, `N` from 0 to 23, holds the following tensors, in this file order, at the block's start plus the listed offset. A block spans 25,219,072 bytes.

| Tensor `v.blk.N.…` | Shape | Format | Offset in block | Bytes |
| --- | --- | --- | --- | --- |
| `attn_out.bias` | [1024] | `F32` | 0 | 4,096 |
| `attn_out.weight` | [1024, 1024] | `BF16` | 4,096 | 2,097,152 |
| `attn_qkv.bias` | [3072] | `F32` | 2,101,248 | 12,288 |
| `attn_qkv.weight` | [1024, 3072] | `BF16` | 2,113,536 | 6,291,456 |
| `ffn_up.bias` | [4096] | `F32` | 8,404,992 | 16,384 |
| `ffn_up.weight` | [1024, 4096] | `BF16` | 8,421,376 | 8,388,608 |
| `ffn_down.bias` | [1024] | `F32` | 16,809,984 | 4,096 |
| `ffn_down.weight` | [4096, 1024] | `BF16` | 16,814,080 | 8,388,608 |
| `ln1.bias`, `ln1.weight` | [1024] each | `F32` | 25,202,688, 25,206,784 | 4,096 each |
| `ln2.bias`, `ln2.weight` | [1024] each | `F32` | 25,210,880, 25,214,976 | 4,096 each |

The blocks are stored in name order (0, 1, 10 to 19, 2, 20 to 23, 3 to 9), from data offset 0 (Probe). The remaining tensors follow the blocks.

| Tensor | Shape | Format | Data offset | Bytes |
| --- | --- | --- | --- | --- |
| `mm.0.bias` | [4096] | `F32` | 605,257,728 | 16,384 |
| `mm.0.weight` | [4096, 4096] | `BF16` | 605,274,112 | 33,554,432 |
| `mm.2.bias` | [2560] | `F32` | 638,828,544 | 10,240 |
| `mm.2.weight` | [4096, 2560] | `BF16` | 638,838,784 | 20,971,520 |
| `v.post_ln.bias`, `v.post_ln.weight` | [1024] each | `F32` | 659,810,304, 659,814,400 | 4,096 each |
| `v.patch_embd.bias` | [1024] | `F32` | 659,818,496 | 4,096 |
| `v.patch_embd.weight` | [16, 16, 3, 1024] | `F32` | 659,822,592 | 3,145,728 |
| `v.patch_embd.weight.1` | [16, 16, 3, 1024] | `F32` | 662,968,320 | 3,145,728 |
| `v.position_embd.weight` | [1024, 2304] | `F32` | 666,114,048 | 9,437,184 |

The totals are `BF16` 98 tensors and 658,505,728 bytes, and `F32` 200 tensors and 17,045,504 bytes; the data offset plus the tensor bytes equals the file size (Probe).

### The 0.8B blob

The `0.8b` tags' projector `5ba2eb9bf28c…` (207,346,304 bytes, read by byte range) holds the same key names and tensor names (Probe). It differs as follows: `projection_dim` 1024, `embedding_length` 768, `feed_forward_length` 3072, `block_count` 12, `head_count` 12; `mm.0` [3072, 3072] and `mm.2` [3072, 1024]; `position_embd` [768, 2304]; 154 tensors, `BF16` 195,035,136 bytes and `F32` 12,301,312 bytes; data offset 9,856. HF-Q `config.json` agrees for 0.8B and 4B on depth, width, heads, feed-forward width, output width, `patch_size` 16, `spatial_merge_size` 2, `temporal_patch_size` 2, and `num_position_embeddings` 2304, with `hidden_act` `gelu_pytorch_tanh` and no deepstack index.

## 5. The vision encoder's forward

The graph is `mtmd_graph_qwen3vl` (`LC tools/mtmd/models/qwen3vl.cpp:3-186`), where `mtmd` is llama.cpp's multimodal library. `C` is the width (768 or 1024), `H` the head count, `d = C / H = 64`, and `M` the output width. The input is the prepared image of § 6, `W × Ht` pixels in planar red, green, and blue order (`LC tools/mtmd/mtmd-subcontext.cpp:820-840`).

1. **Patch embedding.** A convolution with the kernel `patch_embd.weight` and stride 16, plus one with `patch_embd.weight.1`, both over the same still frame, summed (`LC tools/mtmd/mtmd-graph.cpp:361-375`). The two kernels are the temporal slices of a two-frame convolution. The kernels' dimensions are width, height, input channel, output channel.
2. **Order.** The `(W/16) × (Ht/16)` patches are re-ordered into 2 × 2 blocks: by merged row, then merged column, then row within the block, then column within the block (`qwen3vl.cpp:18-31`, `mtmd-subcontext.cpp:1159-1180`).
3. **Patch bias.** Add `patch_embd.bias` (`qwen3vl.cpp:33-37`).
4. **Position embedding.** Read `position_embd` as a 48 × 48 grid and resize it bilinearly to `(W/16) × (Ht/16)` with aligned corners and no antialiasing, re-order it as in the order step, and add it (`qwen3vl.cpp:39-52`, `mtmd-graph.cpp:82-102`). With aligned corners, the source coordinate is the target index divided by `(target − 1) / 47`, with the four neighbors clamped to the grid, in `F32` (`LC ggml/src/ggml-cpu/ops.cpp:8340-8353, 8432-8468`). A 48 × 48 target uses the grid unchanged.
5. The graph has no class token and no norm before the blocks for this file (no `v.pre_ln` tensor; Probe, `qwen3vl.cpp:60-63`).
6. **Blocks.** For each block:
   1. `n = LayerNorm(x) × ln1.weight + ln1.bias`, with the file's epsilon (`mtmd-graph.cpp:399-422`).
   2. `qkv = attn_qkv · n + bias`; the first `C` values are queries, then keys, then values, each in `H` heads of 64 (`qwen3vl.cpp:75-97`).
   3. **Rotary** on queries and keys (`qwen3vl.cpp:103-109`; `ops.cpp:6351-6418, 6503, 6574-6576`). Element `i` of a head pairs with element `i + 32`, for `i` from 0 to 31. For `i < 16` the angle is `row × 10000^(−i/16)`; for `i ≥ 16` it is `column × 10000^(−(i − 16)/16)`, where row and column index the patch grid. The pair `(a, b)` becomes `(a cos − b sin, a sin + b cos)`, with single-precision `cos` and `sin`.
   4. **Attention** over every patch of the image, with no mask and no window, at scale 1/8, then `attn_out · o + bias` (`mtmd-graph.cpp:34, 558-628`).
   5. `x = x + attention`.
   6. `x = x + ffn_down · gelu(ffn_up · LN2(x) + bias) + bias`, where `LN2` uses `ln2` (`qwen3vl.cpp:126-141`, `mtmd-graph.cpp:424-512`).
7. **Post norm.** `LayerNorm × post_ln.weight + post_ln.bias`, per patch (`qwen3vl.cpp:163-166`).
8. **Merge and project.** Concatenate each 2 × 2 block's 4 patches into `4C` values, then `mm.2 · gelu(mm.0 · v + bias) + bias` (`qwen3vl.cpp:168-176`). The output is one row of `M` values per merged position, in raster order of the merged grid, with no later scaling.

The numeric details that decide how close a second implementation can come are as follows.

- **GELU** is the tanh approximation through a 16-bit table on the CPU: `x ≤ −10` gives 0, `x ≥ 10` gives `x`, and otherwise the result is the `F16` value of `0.5x(1 + tanh(√(2/π) x (1 + 0.044715x²)))` taken at `x` rounded to `F16` (`LC ggml/src/ggml-cpu/vec.h:992-999, 1029-1043`, `ggml-cpu.c:3927-3935`). `clip.use_gelu` selects it for the blocks, and the merger names it directly.
- **Attention precision.** Ollama passes `--flash-attn auto` for a CPU run unless `OLLAMA_FLASH_ATTENTION` is set (`OL llm/llama_server.go:664-689`, `OL ml/device.go:275-288`), and `mtmd` takes the same setting and enables flash attention when the backend supports it (`LC server-context.cpp:1270`, `mtmd-subcontext.cpp:176-213`). That path casts keys and values to `F16` (`mtmd-graph.cpp:583-598`). The CPU kernel keeps queries in `F32` and works in 64 × 64 tiles when the image has at least 64 patches; with fewer patches it also rounds queries to `F16` (`ops.cpp:9049-9088, 9344-9470, 9692-9696`; `LC ggml/src/ggml-cpu/common.h:9-10`). The sums are `F32`.
- **Matrix weights** are `BF16`. llama.cpp's generic CPU multiply converts the activations to the weight's dot type, `BF16` (`LC ggml/src/ggml-cpu/ggml-cpu.c:407, 1313-1366`). The same function holds a llamafile path (`:1339-1363`); which path Ollama's build takes was not established.

## 6. Image preparation

### What Ollama does

- Ollama sends the file's bytes to `llama-server` as they are, in base64; it decodes only WebP, which it re-encodes as PNG (`OL llm/llama_server.go:1800-1818, 2491-2506`).
- llama.cpp decodes with `stb_image` to 8-bit, 3-channel pixels (`LC tools/mtmd/mtmd-helper.cpp:462-468`); § 8 gives the decoder.
- The projector type sets patch 16, merge 2, bicubic resampling, no padding, round-half-even, and the token limits 8 to 4,096 (`LC tools/mtmd/mtmd-model.cpp:656-687`, `mtmd-model.h:264-269`). The file carries no pixel limit.
- Ollama adds `--image-min-tokens 1024` for the `qwen2vl` and `qwen3vl` architecture families only, not for `qwen35` (`OL llm/llama_server.go:1131-1140`).
- No batch-size cap lowers the maximum, because this projector decodes causally (`LC tools/mtmd/mtmd.cpp:4660-4681`, `server-context.cpp:1396-1411, 4567-4569`).

### The size

A still image's size is computed in single precision (`LC tools/mtmd/mtmd-image.cpp:123-161, 795-819`), with `w` and `h` the source width and height:

1. `W = max(32, round_half_even(w / 32) × 32)`, and `Ht` likewise from `h`.
2. When `W × Ht > 4,194,304`: `β = √(h × w / 4,194,304)`, and each side is `max(32, floor(side / β / 32) × 32)` from its source side.
3. Else, when `W × Ht < 8,192`: `β = √(8,192 / (h × w))`, and each side is `ceil(side × β / 32) × 32` from its source side.

The patch grid is `(W/16) × (Ht/16)`, and the image yields `(W/32) × (Ht/32)` tokens.

### The resize and normalization

When the size equals the source's, the pixels are copied (`mtmd-image.cpp:53-57`). Otherwise the resize is Pillow's separable resampling (`mtmd-image.cpp:210-511`):

- a horizontal pass, then a vertical pass, each skipped when that side is unchanged, with an 8-bit image between them;
- per output index `x`: `scale = in / out`, `f = max(1, scale)`, `support = 2f`, `center = (x + 0.5) × scale`, and the source range from `int(center − support + 0.5)` to `int(center + support + 0.5)`, clamped to the image;
- each weight is the cubic with `a = −0.5` at `(i − center + 0.5) / f` for source index `i`, normalized to sum 1 in double precision;
- each weight becomes the integer `trunc(w × 2^22 ± 0.5)`, with the sign of `w`;
- each channel sums from `2^21`, shifts right by 22, and clamps to 0 through 255.

Each value is then `F32(u8) / 255`, followed by `(v − 0.5) / 0.5` (`mtmd-image.cpp:7-14`, `mtmd-impl.h:929-957`).

### Beside Hugging Face's preprocessor

HF-Q `preprocessor_config.json` for 0.8B and 4B names `Qwen2VLImageProcessorFast`, `shortest_edge` 65,536 and `longest_edge` 16,777,216 (both pixel counts), patch 16, temporal 2, merge 2, and mean and standard deviation 0.5. The two paths disagree as follows.

| Step | Ollama 0.40.19 | Hugging Face (`transformers` 4.57.0) |
| --- | --- | --- |
| Token limits | 8 to 4,096 (8,192 to 4,194,304 pixels) | 64 to 16,384 (65,536 to 16,777,216 pixels) (HF-Q config) |
| Order of the size rules | round, raise each side to at least 32, then limit | round, then limit, with no floor of 32 before the limit check (HF-T `models/qwen2_vl/image_processing_qwen2_vl.py:70-80`) |
| Arithmetic of the size | `F32` | double (same lines) |
| Aspect ratio | no refusal in the size function | refused past 200 (same file, `:66-69`) |
| Resampler | Pillow-style 22-bit integer weights | torchvision bicubic with antialias on `uint8` tensors (HF-T `image_processing_utils_fast.py:315-363`); llama.cpp's own comment states torchvision rounds the weights to 16 bits (`LC mtmd-image.cpp:209, 363-373`) |
| Normalization | `(u8/255 − 0.5) / 0.5` | one fused `(u8 − 127.5) / 127.5` (HF-T `image_processing_utils_fast.py:434-448`) |
| EXIF orientation | ignored (§ 8) | applied by `load_image` (HF-T `image_utils.py:490`) |
| Colour conversion | `stb_image`'s 3-channel output | `convert("RGB")` of the imaging library (HF-T `image_utils.py:491`) |

The following sizes were computed from both formulas by a TypeScript probe run through the lane; the probe transcribes the cited functions and reads no image.

| Source | Ollama size, tokens | Hugging Face size, tokens |
| --- | --- | --- |
| 32 × 32 to 100 × 100 (32, 50, 80, 96, 100 square) | 96 × 96, 9 | 256 × 256, 64 |
| 256 × 256 | 256 × 256, 64 | 256 × 256, 64 |
| 640 × 480 | 640 × 480, 300 | 640 × 480, 300 |
| 800 × 600 | 800 × 608, 475 | 800 × 608, 475 |
| 1024 × 768 | 1024 × 768, 768 | 1024 × 768, 768 |
| 1920 × 1080 | 1920 × 1088, 2,040 | 1920 × 1088, 2,040 |
| 2048 × 2048 | 2048 × 2048, 4,096 | 2048 × 2048, 4,096 |
| 4000 × 3000 | 2336 × 1760, 4,015 | 4000 × 3008, 11,750 |
| 1000 × 4 | 992 × 32, 31 | refused |

## 7. Images in the prompt and in the text model

### The prompt

- With a renderer, Ollama's server writes image tags rather than vision tokens (`OL server/routes.go:129-130`). The renderer replaces each `[img]` in the content with `[img-K]` in order; the images left over are written as tags before the content, with one space when the content starts with a non-space character (`OL model/renderers/image_tags.go:13-39`). `K` counts images across the conversation. The content is then trimmed. A content already holding `[img-` gets no tag.
- The runner replaces each `[img-K]` with a per-process media marker and sends the bytes beside the prompt (`OL llm/llama_server.go:263-269, 1800-1818`). The marker count must equal the image count (`LC tools/mtmd/mtmd.cpp:1732-1740`).
- `mtmd` tokenizes the text around each marker with special tokens parsed, adds no beginning token for this file, and writes `<|vision_start|>`, the image chunk, and `<|vision_end|>` in the marker's place (`mtmd.cpp:1115-1121, 1854-1877, 1938-1940, 2155-2157`). No `<|image_pad|>` token is used.
- A user turn with one image therefore reads `<|im_start|>user\n<|vision_start|>`, the image rows, `<|vision_end|>`, then ` TEXT<|im_end|>\n`, with the space inside the text.
- In a `raw` request the caller writes `[img-0]` alone; vision tokens written by hand are added a second time (from the same two sources; not run).
- Hugging Face writes `<|vision_start|><|image_pad|><|vision_end|>` (template line 18) and expands the pad to the image's token count; the ids are 248053, 248054, and 248056 (HF-Q `config.json`).
- Two consecutive still images are not merged into one temporal pair, because only video frames are marked mergeable (`mtmd.cpp:205, 256-265, 1655-1672`).

### The embeddings and positions

- Each image row enters the decoder as its input embedding, in place of a token embedding (`LC tools/mtmd/mtmd-helper.cpp:111-193`, `server-context.cpp:1003-1029`).
- For image row `i` of a merged grid `nx` wide and `ny` tall, the position is `t = p0`, `h = p0 + floor(i / nx)`, `w = p0 + (i mod nx)`, and a fourth value 0, where `p0` follows `<|vision_start|>`'s position (`LC mtmd.cpp:5083-5092`, `mtmd-helper-common.h:110-122`).
- The next text position is `p0 + max(nx, ny)`, not `p0 + nx × ny` (`mtmd.cpp:5153-5156`, `mtmd-helper.cpp:189`).
- A text token's position is `[p, p, p, 0]` (`LC src/llama-batch.cpp:178-195`).
- `qwen35` uses the interleaved multi-axis rotary (`LC src/llama-model.cpp:4053-4060`). With `dimension_count` 64 and `dimension_sections` [11, 11, 10, 0], pair `i` from 0 to 31 (elements `i` and `i + 32`) turns by the angle `position[a] × 10,000,000^(−i/32)`, where the axis `a` is `t`, `h`, or `w` as `i mod 3` is 0, 1, or 2; every pair, 30 and 31 included, follows that rule (`ops.cpp:6365-6418`). The draft head uses the same rotary.
- Learn rotates every pair by one position (Learn `src/core/mixers/AttentionMixer.ts:77-123, 183-189`).
- The attention cache's causal mask hides a cell with the same `t` whose `(h, w)` comes later in raster order (`LC src/llama-kv-cache.cpp:1827-1843`, `llama-kv-cells.h:55-57`). The visible set is therefore the one a sequence-order causal mask gives. Delta layers take no position and read the rows in sequence order.
- The server decodes an image in pieces of at most the batch size (`mtmd-helper.cpp:162-173`). Ollama picks the batch from the context and free memory when a request names no `num_batch` (`OL server/routes.go:214-224`, `server/sched.go:848-879`), so the split depends on the host.
- `prompt_eval_count` counts each image row as a prompt token (`LC server-context.cpp:977, 4403-4404`, `OL llm/llama_server.go:1696-1701`).
- Ollama's history truncation estimates 768 tokens per image, while an image can take 4,096 (`OL server/prompt.go:26-60`). With a projector loaded, `llama-server` turns context shift off (`LC server-context.cpp:1425-1428`). Every manifest read here carries a projector layer.

## 8. Decoding PNG and JPEG

Ollama decodes neither format; llama.cpp's vendored `stb_image` 2.32 does, called for 3 channels (`LC vendor/stb/stb_image.h:1`, `tools/mtmd/mtmd-helper.cpp:38-39, 464`). A search of the fetched `mtmd` build file found no `STBI_` switch. In the following table and list, `stb` names that header.

| Variant | `stb_image` behavior | Source |
| --- | --- | --- |
| PNG bit depths | 1, 2, 4, 8, 16; depths under 8 only for gray and palette | `stb:5184-5188` |
| PNG colour types | gray, RGB, palette, gray with alpha, RGBA; 16-bit palette refused | `stb:5185-5188` |
| PNG 16-bit | each sample's high byte, with no rounding | `stb:1250-1269, 1323-1330` |
| PNG low-depth gray | scaled by 255, 85, or 17 for depths 1, 2, and 4 | `stb:4742, 4860-4893` |
| PNG alpha | dropped, with no compositing | `stb:1836-1851` |
| PNG `tRNS` | read into an alpha channel that the 3-channel output drops | `stb:5221-5246, 5287-5315` |
| PNG gray | the value copied to all 3 channels | `stb:1841-1844` |
| PNG interlace | none and Adam7 | `stb:4933-4976, 5191` |
| PNG other chunks | ancillary chunks skipped (gamma, colour profile, EXIF, and animation chunks among them, so an animated PNG gives its default image); an unknown critical chunk refused | `stb:5318-5328` |
| PNG checksums | not verified | `stb:4670, 5327-5328` |
| JPEG frame types | baseline, extended sequential, and progressive; other start-of-frame types refused | `stb:3427-3430` |
| JPEG precision | 8-bit only; arithmetic coding unsupported | `stb:135-136, 3334` |
| JPEG components | 1, 3, or 4 | `stb:3340` |
| JPEG sampling | factors 1 to 4 that divide the largest factor | `stb:3356-3375` |
| JPEG colour | YCbCr to RGB; RGB stored directly when the component ids spell `RGB` or the Adobe marker says so without JFIF; CMYK and YCCK converted; gray copied | `stb:3946, 4009-4050` |
| EXIF orientation | not read; no orientation code in the decoder | `stb` (a search for `exif` and `orientation` found nothing) |
| Size limit | each side at most 16,777,216 | `stb:854-855, 3337-3338` |

An exact match of the pixels needs the decoder's own arithmetic.

- **Inverse transform:** the integer routine derived from `jidctint`, with 12-bit constants, a column pass that keeps 2 extra bits, a shortcut for a column with no AC terms, and the row pass's rounding and level shift (`stb:2476-2585`). The SSE2 routine is stated bit-identical (`stb:2587-2589`).
- **Chroma upsampling** (`stb:3516-3722, 3974-4007`): vertical doubling `(3·near + far + 2) >> 2`; horizontal doubling with copied end samples; both axes through `t = 3·near + far`, then `(3·t0 + t1 + 8) >> 4` inside and `(t + 2) >> 2` at the ends; every other ratio repeats samples. The horizontal routine's second-to-last output uses weights that favour the preceding sample (`stb:3561`).
- **Colour conversion** (`stb:3724-3750`; a 3-channel output runs the scalar loop, `:3761, 3864-3883`): `y = (Y << 20) + 2^19`, `K(c) = int(c × 4096 + 0.5) << 8`, `R = (y + cr·K(1.402)) >> 20`, `G = (y − cr·K(0.71414) + ((−cb·K(0.34414)) & 0xffff0000)) >> 20`, `B = (y + cb·K(1.772)) >> 20`, each clamped.
- A decoder with a different inverse transform, upsampling filter, or rounding gives different pixels from the same JPEG.

## 9. The agreement reading

### What an image request returns

By the source, log-probabilities are returned with images. `/api/generate` takes `images` with `logprobs` and `top_logprobs` from 0 to 20, in `raw` mode too (`OL server/routes.go:331, 581-588, 760-786`). The runner sends `n_probs`, and `llama-server` reads them from the logits before sampling (`OL llm/llama_server.go:1767-1769`, `LC server-context.cpp:2250-2304, 4871-4872`), including on draft rounds (`:5013-5016`). No image refusal sits on that path. No request was sent.

### The smallest readings

The following settings apply to each reading.

- **Daemon:** a dedicated CPU daemon, never port 11434. Create each model with `files` (model and projector), `draft_files` where the head is read, `renderer` `qwen3.5`, and `parser` `qwen3.5` (`OL api/types.go:854-884`). Learn's study daemon creates a model from one file with a raw template (Learn `studies/generation/daemons/StudyGenerationDaemon.ts:226-233`, `constants.ts:687-688`).
- **Options:** `temperature` 0 and `presence_penalty` 0, because the penalty runs first in the sampler chain at every temperature and the tags set 1.5 (`LC common/common.h:268-269`, `common/sampling.cpp:392-414`). Log-probabilities come from the raw logits and carry no penalty. Set `num_batch` so the image split is fixed, and record `OLLAMA_FLASH_ATTENTION`.
- **File:** `0.8b-q8_0`'s blobs (`889ea3b9143c…` and `5ba2eb9bf28c…`) hold the smallest pair with no draft layer.

The readings are as follows.

| Claim | Reading | What it isolates |
| --- | --- | --- |
| Thinking and tools, prompts | `_debug_render_only` returns the rendered prompt with `[img-K]` tags and runs no generation (`OL server/routes.go:716-725, 3332-3341`; the model still loads). Compare bytes with learn's renderer: thinking on, off, history with reasoning, tools, calls, grouped results, and strings with `<`, `>`, and `&` | the renderer |
| Thinking and tools, parsing | Greedy `/api/chat`, and `/api/generate` `raw` on the same rendered prompt. Compare Ollama's `thinking`, `content`, and `tool_calls` with learn's parser over the raw text | the parser |
| Images, preparation | `prompt_eval_count` equals learn's text tokens plus 2 markers plus `nx × ny` | the size rule |
| Images, pixels and encoder | Greedy `raw` requests with `logprobs` and `top_logprobs`, scored at decisive positions as `research/qwen.md` § 12 does: an unresized PNG, a downscaled one, an upscaled one, a portrait one, and a baseline and a progressive JPEG with 4:2:0 chroma | decoder, resize, encoder, positions |
| Images, intermediate values | llama.cpp reads `MTMD_DEBUG_EMBEDDINGS` (`LC mtmd-subcontext.cpp:134`); the same files through llama.cpp's command line can give encoder outputs to compare, if that switch prints enough (not read past its declaration) | the encoder alone |
| Head, Ollama against itself | One `mtp` model, the same prompts with `draft_num_predict` 0 and `N`: tokens and log-probabilities compared | the unknown of § 3 |
| Head, learn against Ollama | Learn's greedy run with its head: tokens equal Ollama's, and accepted and generated counts equal the daemon log's | the head forward |

## 10. Gaps against learn

The following table orders the gaps by the first correct result each blocks: text formats, then images, then the head.

| # | Gap | First result blocked | Size | Why |
| --- | --- | --- | --- | --- |
| 1 | A renderer that writes Ollama's text for thinking, history, tools, calls, and results | thinking and tool prompts | medium | fixed text, but it needs Go's JSON key order and escaping, `%v` number text, and Go's trim (Learn `guides/learn.md:1941-1953` claims one user turn) |
| 2 | A streaming parser for thinking and `<tool_call>` | a reply with thinking or a call | medium | holdbacks, the XML read, and schema typing (§ 1, § 2) |
| 3 | `LearnProvider` admits `think`, tools, and calls, and returns `thinking` and calls | the same, through `@orkestrel/agent` | small | it refuses them at `checkProviderRequest` (Learn `src/core/helpers.ts:11671-11715`) |
| 4 | A study daemon that creates models with a projector, a draft, a renderer, and a parser | every Ollama reading of this step | small | one file and a raw template (§ 9) |
| 5 | PNG decoding that matches `stb_image` | an image request | medium | inflate, filters, Adam7, palette, and depth rules in the host-free core; `plan.md` records that no `@orkestrel` package decodes images |
| 6 | Resize and normalization | an image request | small | the size rule and one fixed-point resampler (§ 6) |
| 7 | A projector reader and weight layout | an image request | medium | architecture `clip`, 4-D kernels, `BF16` matrices with `F32` biases (§ 4) |
| 8 | The vision forward | an image request | large | patch convolution, `LayerNorm`, 2-D rotary, unmasked attention over up to 16,384 patches, and the table GELU are all added operations |
| 9 | Memory for the vision tower | 4B with an image | medium | derived: the 4B projector with `BF16` widened holds 1,334,056,960 weight bytes; added to the estimated text total of 3,307,872,256 bytes at 2,048 tokens (`research/qwen.md` § 6), it passes 4,294,967,296; with `BF16` kept, the sum is 3,983,423,488 before vision activations |
| 10 | Image rows in the backbone: embedding input, three-axis positions, a cache keyed past token ids, and the context limit | the first token after an image | medium | `predict`, `embed`, and `generate` take token ids (Learn `src/core/types.ts:1446-1531`); 640 × 480 takes 300 positions |
| 11 | JPEG decoding that matches `stb_image` | a JPEG request | large | baseline and progressive decoding, the integer transform, upsampling, and colour (§ 8) |
| 12 | A draft file reader and layout | the head | small | `qwen35` keys with one head block and no trunk (§ 3) |
| 13 | The head forward with its own cache, fed by the backbone's normed state | the head | medium | the attention mixer's operations plus `eh_proj`, with the state row exported |
| 14 | Multi-token target forward with recurrent rollback | a faster greedy run | large | a Qwen3.5 backbone continues only a pure extension (Learn `src/core/backbones/Backbone.ts:297-322`); a snapshot of the recurrent states is 20,201,472 bytes (0.8B) or 52,690,944 (4B) per round (`research/qwen.md` § 5) |
| 15 | The accept loop in `generate` | a faster greedy run | small | sample-and-match over the verified rows |
| 16 | A presence penalty | sampled agreement | small | learn's sampler has none (Learn `src/core/samplers/Sampler.ts:46-88`) |

## 11. Contradictions and unknowns

### Contradictions

- **`research/qwen.md` § 8 on the thinking test.** It records the tests of `enable_thinking is …` as admitted. The templates use `is false` (4B) and `is true` (0.8B), and learn admits only `defined`, `none`, and `string` (`src/core/compilers.ts:761`).
- **Which tags carry the head.** `plan.md` § Open design questions names the `*-mtp-*` tags. The default `0.8b` tag carries and runs it too, and `0.8b-bf16` embeds one that stays off by default (§ 3).
- **The guide on Ollama's files.** `guides/learn.md:986-988` says Ollama's files hold no vision tower and no multi-token-prediction head. The model blob holds neither; the same tags carry the vision tower in the projector layer, and the head in a draft layer (§ 3, § 4).
- **Template against renderer** (§ 2) and **Hugging Face's preprocessor against Ollama** (§ 6) disagree as listed.
- **Truncation estimate.** Ollama counts 768 tokens per image against up to 4,096 decoded (§ 7).

### Unknowns

- Whether Ollama's tokens and log-probabilities with the head equal those without it, at temperature 0, and under one seed at a greater temperature.
- Whether an image request with `logprobs` completes as the source reads; nothing was run.
- Which CPU multiply Ollama's build uses for the projector's `BF16` matrices, and which CPU variant a daemon on this host loads.
- Whether the daemon on this host enables flash attention for the projector.
- Whether Go's HTML escaping appears in a rendered tool definition, and whether the parser's end-of-reply edge in § 1 occurs; both are readable by one request each.
- Whether any build switch outside the fetched files changes `stb_image`'s behavior.
- How Hugging Face's imaging library decodes the PNG and JPEG variants of § 8; it was not read.
- The `transformers` release read is 4.57.0, and HF-Q `config.json` names `4.57.0.dev0`; whether they differ here was not checked.
- The headers of the 2B projector, the `2b-mtp-q8_0` draft, and every 9B or larger file.
- The cost of the vision forward and of a rollback on learn; no measurement was taken.
- Video input and audio were outside this reading.
