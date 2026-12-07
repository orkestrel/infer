# Qwen3.5's text model, read for `ROADMAP.md` item 4

> **Status note (2026-12-07):** Architecture reference for `Qwen3.5`. Gaps `1`–`9` and `11`–`14`, vision (`Encoder` + `GraphicsEncoder`), native `BF16` kernels, and `Drafter`/`GraphicsDrafter` (`draft.gguf`) all closed across `0.0.1`–`0.0.7`. Track B retains **Gap #10 (`infer #26` HF Safetensors base loader)**, `4B` graphics/image checks (`#29`), and inline `blk.24.` MTP GGUF loading. (`@orkestrel/interpret` note in §13 is historical.)


The five largest facts, each with its section:

1. **No Q4_K_M tag exists for 0.8B.** Ollama publishes `qwen3.5:0.8b-q8_0` (811,843,520 model bytes) and `0.8b-bf16` (1,558,654,336); the smallest first run on Ollama's own files is `0.8b-q8_0`, whose tensors are `Q8_0` and `F32` only (§ 1).
2. **A text model is a hybrid.** Three of every four layers are a gated delta rule layer (a 4-tap convolution plus a 128 × 128 matrix state per value head), the fourth is gated full attention with a head of 256 that decouples from `dimension / queries` (§ 3, § 4).
3. **Learn's attention assumptions fail on the first layer.** `computeHead` returns `dimension / queries` (128 for 0.8B, 160 for 4B), rotary pairs are adjacent (`2i`, `2i + 1`) over the whole head, and the output matrix is assumed `dimension` wide; Qwen3.5 uses a head of 256, pairs `i` and `i + 32` over the first 64 elements, and an output matrix `queries × 256` wide (§ 4).
4. **A prefix reuse keeps key and value rows only.** The delta rule's matrix state cannot roll back to an earlier position; llama.cpp rolls back only to snapshots of the last batch, and its default is none (§ 5).
5. **Ollama renders Qwen3.5 with its own Go renderer, with thinking on by default, while the GGUF template of 0.8B and 2B turns thinking off by default and the 4B template turns it on** (§ 8).

## Sources and shorthand

- **LC** is llama.cpp at tag `b12177` (the build Ollama v0.40.16 pins, `.orkestrel/infer/research/compressed.md:56`), read as raw files; `LC src/models/qwen35.cpp:161` names `https://github.com/ggml-org/llama.cpp/blob/b12177/src/models/qwen35.cpp#L161`.
- **OL** is Ollama at tag `v0.40.16`, read as raw files from `https://github.com/ollama/ollama`.
- **Registry** is `https://registry.ollama.ai/v2/library/qwen3.5/manifests/<tag>`, plus the tag listing at `https://ollama.com/library/qwen3.5/tags` read on 2026-11-25.
- **HF** is `https://huggingface.co/Qwen/Qwen3.5-<size>`: `config.json`, `tokenizer_config.json`, `tokenizer.json`, `chat_template.jinja`, and the file tree.
- **Probe** is a TypeScript probe, since deleted, over learn's built core `readGGUFHeader` export, run through the lane as `qwn-absorb` (exit 0, 501 ms on the local 4B blob). It read a prefix of each blob (the first 48 MiB of the local 4B blob, which is the local `a9d0a3e1…2ac50` in Ollama's store) and parsed the header alone. The 0.8B, 2B, and bf16 headers were read the same way from the first 24 MiB of each registry blob, fetched by an HTTP range request, with the file size from the manifest; each prefix holds about 11 MB of header and the first bytes of tensor data after it, so those fetches went past the header by about 13 MB each, and no weight was parsed, used, or kept (the prefixes are deleted). Learn's reader accepted every tensor format in all five files.
- **Learn** paths are this repository's.
- A dimension list `[a, b]` is GGUF order, innermost first: `a` is the input width and `b` the number of output rows.

## 1. The files

### Published sizes

Each Ollama tag is a model blob (text only), a separate projector blob (the vision tower), and small template, license, and parameter blobs. The model blob holds no vision tensor and, in the Ollama files, no multi-token-prediction tensor (Registry manifests; Probe, tensors outside `blk.` are `token_embd.weight` and `output_norm.weight` alone).

| Tag | Model blob bytes | Projector blob bytes | Model tensor formats (Probe) |
| --- | --- | --- | --- |
| `0.8b-q8_0` | 811,843,520 | 207,346,304 | `Q8_0` 187, `F32` 133 |
| `0.8b` (default) | 811,843,520 (same blob as `0.8b-q8_0`) | 207,346,304 | as `0.8b-q8_0`, plus a `draft` layer of 302,867,776 bytes |
| `0.8b-bf16` | 1,558,654,336 | 207,345,792 | `BF16` 195, `F32` 140, with a 25th block (Probe) |
| `2b-q4_K_M` | 1,274,396,992 | 671,372,768 | `Q4_K` 162, `Q6_K` 25, `F32` 133 |
| `2b` (default) and `2b-q8_0` | 2,012,012,448 | 671,372,768 | `Q8_0` 187, `F32` 133 |
| `2b-bf16` | 3,898,379,648 | 671,372,224 | not read |
| `4b-q4_K_M` and `4b` (default) | 2,648,593,216 | 675,569,120 | `Q4_K` 176, `Q6_K` 25, `Q8_0` 48, `F32` 177 |
| `4b-q8_0` | 4,482,403,136 | 675,569,120 | not read |
| `4b-bf16` | 8,666,611,968 | 675,568,576 | not read |

- Ollama publishes `0.8b`, `0.8b-q8_0`, `0.8b-bf16`, `0.8b-mtp-q8_0`, `0.8b-mxfp8`, `0.8b-nvfp4`, and `0.8b-mlx*` for 0.8B: no `Q4_K_M`. It publishes `2b-q4_K_M`, `2b-q8_0`, `2b-bf16`, `2b-mtp-q4_K_M`, `2b-mtp-q8_0` and the same MLX and fp4 kinds for 2B, and the same set for 4B (Registry tag listing; manifests for `0.8b`, `0.8b-q8_0`, `0.8b-bf16`, `2b`, `2b-q4_K_M`, `2b-q8_0`, `2b-bf16`, `4b`, `4b-q4_K_M`, `4b-q8_0`, `4b-bf16`).
- The model blob's byte count equals the header's data offset plus the tensor bytes: 4B is 10,967,872 + 2,637,625,344 = 2,648,593,216 (Probe, `dataOffset` and the tensor sum).
- The 0.8B Hugging Face repository holds `model.safetensors-00001-of-00001.safetensors` (1,746,942,600 bytes, one shard) and `model.safetensors.index.json` (HF file tree, `https://huggingface.co/api/models/Qwen/Qwen3.5-0.8B/tree/main`). The Qwen organization publishes no GGUF repository for 0.8B (`https://huggingface.co/api/models/Qwen/Qwen3.5-0.8B-GGUF` returns 401).
- Third-party GGUF for 0.8B exists: `unsloth/Qwen3.5-0.8B-GGUF` holds `Q8_0` (811,843,840 bytes), `Q4_K_M` (532,517,120), `Q6_K` (639,029,504), `BF16` (1,516,744,736), and many `UD-*` and `IQ*` kinds; `bartowski/Qwen_Qwen3.5-0.8B-GGUF` holds `Q4_K_M` (579,615,840) and `Q8_0` (835,325,024) (each repository's file tree, `https://huggingface.co/api/models/<repository>/tree/main`). Their tensor formats were not read.

### Vision tower and multi-token-prediction head

- Ollama's files carry the vision tower in a separate projector blob (`mmproj.gguf`, `application/vnd.ollama.image.projector`), so a reader of the model blob skips it by never opening that layer (Registry manifests).
- The Ollama `q8_0` and `q4_K_M` model blobs carry no multi-token-prediction tensor: 320 tensors for 0.8B and 2B, which equals 18 delta layers × 14 + 6 attention layers × 11 + 2 (Probe). `qwen35.block_count` is 24 and no `qwen35.nextn_predict_layers` key exists (Probe).
- The 0.8B `bf16` blob (Registry `dhiltgen/qwen3.5:0.8b-bf16-llamacpp`) carries the head: `qwen35.block_count` 25, `qwen35.nextn_predict_layers` 1, and 15 tensors under `blk.24.` (`attn_*`, `ffn_*`, `nextn.eh_proj.weight` [2048, 1024] `BF16`, `nextn.enorm.weight`, `nextn.hnorm.weight`, `nextn.shared_head_norm.weight`) (Probe). Its text bytes are 1,505,783,040 and its head bytes 40,916,992 (Probe sums).
- A text-only reader skips the head by reading `block_count − nextn_predict_layers` layers; llama.cpp loads layers `0 … n_layer−1` as the trunk and later layers as the head (LC `src/models/qwen35.cpp:55-127`, loops at `122-127`; recurrence flags marked only for `i < n_layer()` at `src/models/qwen35.cpp:17-23`).
- In the Hugging Face checkpoint the tensors sit under `model.language_model.`, the vision tower under `model.visual.`, and the head under `mtp.` (`.orkestrel/infer/research/qwen.md:18`); the converter drops `mtp.*` when `no_mtp` is set (LC `conversion/qwen.py:341-370`).

### Tag for the smallest first run

`qwen3.5:0.8b-q8_0` (blob `889ea3b9143c…`, 811,843,520 bytes): it is the smallest file Ollama publishes that learn already reads (`Q8_0` and `F32` only), it holds no multi-token-prediction tensor, and its metadata matches the 2B file's (§ 2). The `0.8b-bf16` tag needs the head skipped and `BF16` read (§ 6).

## 2. The metadata

Values read by Probe. `4B` is the local `4b-q4_K_M`; `0.8B` is `0.8b-q8_0`; `2B` is `2b-q4_K_M` and `2b-q8_0`. The `0.8b-bf16` file differs where § 1 says.

| Key | 4B | 2B | 0.8B | Read by llama.cpp at |
| --- | --- | --- | --- | --- |
| `general.architecture` | `qwen35` | `qwen35` | `qwen35` | `src/llama-arch.cpp:45` |
| `qwen35.block_count` | 32 | 24 | 24 (25 in `bf16`) | `qwen35.cpp:17-26` |
| `qwen35.context_length` | 262144 | 262144 | 262144 | |
| `qwen35.embedding_length` | 2560 | 2048 | 1024 | |
| `qwen35.feed_forward_length` | 9216 | 6144 | 3584 | |
| `qwen35.attention.head_count` | 16 | 8 | 8 | |
| `qwen35.attention.head_count_kv` | 4 | 2 | 2 | |
| `qwen35.attention.key_length` and `value_length` | 256, 256 | 256, 256 | 256, 256 | `src/llama-model.cpp:1608-1611` |
| `qwen35.attention.layer_norm_rms_epsilon` | 9.999999974752427e-7 | same | same | `qwen35.cpp:5` |
| `qwen35.rope.freq_base` | 10000000 | same | same | `src/llama-model.cpp:1576` |
| `qwen35.rope.dimension_count` | 64 | 64 | 64 | `src/llama-model.cpp:1616` |
| `qwen35.rope.dimension_sections` | [11, 11, 10, 0] | same | same | `qwen35.cpp:6` |
| `qwen35.ssm.conv_kernel` | 4 | 4 | 4 | `qwen35.cpp:9` |
| `qwen35.ssm.state_size` | 128 | 128 | 128 | `qwen35.cpp:11` |
| `qwen35.ssm.group_count` | 16 | 16 | 16 | `qwen35.cpp:13` |
| `qwen35.ssm.time_step_rank` | 32 | 16 | 16 | `qwen35.cpp:12` |
| `qwen35.ssm.inner_size` | 4096 | 2048 | 2048 | `qwen35.cpp:10` |
| `qwen35.attention.recurrent_layers` | bool × 32: `true, true, true, false` repeated | bool × 24, same pattern | bool × 24, same pattern | `qwen35.cpp:17-23` |
| `qwen35.full_attention_interval` | 4 | 4 | 4 | `qwen35.cpp:18-22` |
| `tokenizer.ggml.model` | `gpt2` | `gpt2` | `gpt2` | |
| `tokenizer.ggml.pre` | `qwen35` | `qwen35` | `qwen35` | `src/llama-vocab.cpp:2582-2585` |
| `tokenizer.ggml.tokens` | 248,320 strings | same | same | |
| `tokenizer.ggml.token_type` | 248,320 `int32` | same | same | |
| `tokenizer.ggml.merges` | 247,587 strings | same | same | |
| `tokenizer.ggml.eos_token_id` | 248046 | 248046 | 248046 | |
| `tokenizer.ggml.padding_token_id` | 248044 | 248044 | 248044 | |
| `tokenizer.ggml.add_bos_token` | `false` | `false` | `false` (absent in `bf16`) | |
| `tokenizer.chat_template` | 7,756 characters | 7,755 | 7,755 | § 8 |
| `general.file_type` | 15 | 15 (`q4_K_M`), 7 (`q8_0`) | 7 (`q8_0`), 32 (`bf16`) | |
| `general.quantization_version` | 2 | 2 | 2 | |

- **No `tokenizer.ggml.bos_token_id`.** Qwen3.5 adds no beginning token (`add_bos_token` is `false`; Probe).
- **`rope.dimension_sections` has 4 entries and sums to 32, which equals `dimension_count / 2`** (Probe; 11 + 11 + 10 + 0).
- **`ssm.inner_size` equals `time_step_rank × state_size`** in all three: 4096 = 32 × 128, 2048 = 16 × 128 (Probe).
- **Head counts for the delta rule:** 16 key heads (`group_count`) of width 128 and `time_step_rank` value heads of width 128 (`qwen35.cpp:59-65`).
- **Extra keys in the `2b-q4_K_M` file:** `quantize.imatrix.file`, `.dataset`, `.entries_count` (186), `.chunks_count` (128) (Probe). The `0.8b-bf16` file adds `tokenizer.ggml.scores` (248,320 `float32`) and `qwen35.nextn_predict_layers` (1), and lacks `general.type`, `general.name`, `general.size_label`, `general.license`, `general.tags`, `recurrent_layers`, and `add_bos_token` (Probe).
- **Learn's `readArchitecture` reads none of the `qwen35.*` keys:** it refuses any `general.architecture` other than `llama` (`src/core/helpers.ts:2193-2198`) and reads only the `Architecture` fields (`src/core/types.ts:361-378`: dimension, layers, queries, groups, width, vocabulary, theta, epsilon).
- **Hugging Face agrees on the shape keys:** `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim` 256, `linear_num_key_heads` 16, `linear_num_value_heads` 16 (0.8B, 2B) or 32 (4B), `linear_key_head_dim` 128, `linear_value_head_dim` 128, `linear_conv_kernel_dim` 4, `rms_norm_eps` 1e-06, `rope_theta` 10000000, `partial_rotary_factor` 0.25, `mrope_section` [11, 11, 10], `tie_word_embeddings` true, `attn_output_gate` true (HF `config.json` of 0.8B, 2B, and 4B). Disagreements are in § 10.

## 3. The tensors

All from Probe, local 4B blob unless stated. `N` is the layer index. Shapes are `[input width, output rows]`, innermost first.

### Names outside the layers

| Tensor | Shape (4B) | Format (4B) | Note |
| --- | --- | --- | --- |
| `token_embd.weight` | [2560, 248320] | `Q6_K` | tied output projection: no `output.weight` exists, and llama.cpp reuses `token_embd.weight` as the output (`qwen35.cpp:44-53`) |
| `output_norm.weight` | [2560] | `F32` | |

The embedding format by file: `Q6_K` in 4B and 2B `q4_K_M`, `Q8_0` in the `q8_0` files, `BF16` in the `bf16` file (Probe). Embedding bytes: 521,472,000 (4B `q4_K_M`), 417,177,600 (2B `q4_K_M`), 540,344,320 (2B `q8_0`), 270,172,160 (0.8B `q8_0`), 508,559,360 (0.8B `bf16`) (Probe sums).

### A gated delta layer (4B layer 0; layers where `recurrent_layers` is `true`)

14 tensors (Probe):

| Tensor | Shape (4B) | Format (4B layer 0) | Role |
| --- | --- | --- | --- |
| `blk.N.attn_norm.weight` | [2560] | `F32` | input RMS norm gain |
| `blk.N.attn_qkv.weight` | [2560, 8192] | `Q4_K` | rows `q` 2048, `k` 2048, `v` 4096 |
| `blk.N.attn_gate.weight` | [2560, 4096] | `Q4_K` | `z`, one row per value-head element |
| `blk.N.ssm_beta.weight` | [2560, 32] | `Q8_0` | `b`, one row per value head |
| `blk.N.ssm_alpha.weight` | [2560, 32] | `Q8_0` | `a`, one row per value head |
| `blk.N.ssm_dt.bias` | [32] | `F32` | `dt_bias` |
| `blk.N.ssm_a` | [32] | `F32` | holds `−exp(A_log)` (converter, LC `conversion/qwen.py:424-425`) |
| `blk.N.ssm_conv1d.weight` | [4, 8192] | `F32` | 4 taps for each of 8192 channels (2 × 16 × 128 + 32 × 128) |
| `blk.N.ssm_norm.weight` | [128] | `F32` | gated norm gain, shared by every value head |
| `blk.N.ssm_out.weight` | [4096, 2560] | `Q4_K` | output projection |
| `blk.N.post_attention_norm.weight` | [2560] | `F32` | feed-forward RMS norm gain |
| `blk.N.ffn_gate.weight` | [2560, 9216] | `Q4_K` | |
| `blk.N.ffn_up.weight` | [2560, 9216] | `Q4_K` | |
| `blk.N.ffn_down.weight` | [9216, 2560] | `Q6_K` | |

Shapes in 0.8B (layer 0): `attn_qkv` [1024, 6144], `attn_gate` [1024, 2048], `ssm_beta` and `ssm_alpha` [1024, 16], `ssm_dt.bias` and `ssm_a` [16], `ssm_conv1d` [4, 6144], `ssm_out` [2048, 1024], `ffn_gate` and `ffn_up` [1024, 3584], `ffn_down` [3584, 1024]. Shapes in 2B (layer 0): `attn_qkv` [2048, 6144], `attn_gate` [2048, 2048], `ssm_alpha` and `ssm_beta` [2048, 16], `ssm_out` [2048, 2048], `ffn_*` [2048, 6144] and [6144, 2048] (Probe). The qkv width equals `key_dim × 2 + value_dim` (`qwen35.cpp:59-65`, `81`).

### A gated full-attention layer (4B layer 3; every fourth layer, 3, 7, 11, …)

11 tensors (Probe):

| Tensor | Shape (4B) | Format (4B layer 3) | Role |
| --- | --- | --- | --- |
| `blk.N.attn_norm.weight` | [2560] | `F32` | input RMS norm gain |
| `blk.N.attn_q.weight` | [2560, 8192] | `Q4_K` | `queries × 2 × 256` rows: per head, the query then the gate |
| `blk.N.attn_k.weight` | [2560, 1024] | `Q4_K` | `kv heads × 256` rows |
| `blk.N.attn_v.weight` | [2560, 1024] | `Q6_K` | `kv heads × 256` rows |
| `blk.N.attn_q_norm.weight` | [256] | `F32` | per-head gain, shared by every query head |
| `blk.N.attn_k_norm.weight` | [256] | `F32` | per-head gain, shared by every key head |
| `blk.N.attn_output.weight` | [4096, 2560] | `Q4_K` | `queries × 256` columns |
| `blk.N.post_attention_norm.weight` | [2560] | `F32` | |
| `blk.N.ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight` | as in layer 0 | `Q4_K`, `Q4_K`, `Q6_K` | |

Shapes in 0.8B (layer 3): `attn_q` [1024, 4096], `attn_k` and `attn_v` [1024, 512], `attn_output` [2048, 1024]; so the attention width (2048) is twice the residual width (1024). Shapes in 2B (layer 3): `attn_q` [2048, 4096], `attn_k` and `attn_v` [2048, 512], `attn_output` [2048, 2048] (Probe). llama.cpp's loader names the same shapes (`qwen35.cpp:72-77`).

### Formats across the layers (Probe)

- **4B `q4_K_M`:** `attn_v` `Q6_K` in all 8 attention layers; `ffn_down` `Q6_K` in layers 0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 28, 29, 30, 31 and `Q4_K` elsewhere; `attn_gate`, `attn_qkv`, `ssm_out`, `attn_q`, `attn_k`, `attn_output`, `ffn_gate`, `ffn_up` `Q4_K`; `ssm_alpha` and `ssm_beta` `Q8_0`; every norm, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d`, `ssm_norm` `F32`.
- **2B `q4_K_M`:** `ssm_alpha`, `ssm_beta`, `ssm_out`, `attn_gate` `Q4_K`; `attn_qkv` `Q6_K` in layers 0, 1, 2, 5, 8, 14, 17, 20, 21, 22 and `Q4_K` elsewhere; `ffn_down` `Q6_K` in layers 0, 1, 2, 5, 8, 11, 14, 17, 20, 21, 22, 23; `attn_v` `Q6_K` in layers 11 and 23 and `Q4_K` in the other four.
- **`q8_0` files (0.8B, 2B):** every matrix `Q8_0` (including `ssm_alpha`, `ssm_beta`, the embedding); norms, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d`, `ssm_norm` `F32`.
- **`bf16` 0.8B:** every matrix `BF16`; the same small tensors `F32`.
- Item 3 read `Q4_K` and `Q6_K` against Ollama only through SmolLM2's feed-forward down matrices (`plan.md` § Open design questions). These files hold them on the attention, delta, and embedding matrices too, and learn's multiply takes any format on any matrix through `MultiplyCommand` (`src/core/types.ts:785`), so the added reading is one of agreement, not of a missing kernel.

### Hugging Face name map

Each mapping is named in the converter's table and the loader (LC `gguf-py/gguf/tensor_mapping.py:296-298, 446-447, 1008-1009, 1026-1027, 1044-1045, 1073-1074, 1084-1085, 1091-1092, 1119-1120`):

| Hugging Face (`layers.N.` under `model.language_model.`) | GGUF |
| --- | --- |
| `linear_attn.in_proj_qkv` | `attn_qkv` |
| `linear_attn.in_proj_z` | `attn_gate` |
| `linear_attn.in_proj_a` | `ssm_alpha` |
| `linear_attn.in_proj_b` | `ssm_beta` |
| `linear_attn.dt_bias` | `ssm_dt.bias` |
| `linear_attn.A_log` | `ssm_a` (stored as `−exp(A_log)`) |
| `linear_attn.conv1d.weight` | `ssm_conv1d.weight` (squeezed to 2-D) |
| `linear_attn.norm.weight` | `ssm_norm.weight` |
| `linear_attn.out_proj` | `ssm_out` |
| `input_layernorm`, `post_attention_layernorm` | `attn_norm`, `post_attention_norm` |

The converter changes values on the way (LC `conversion/qwen.py:424-431`):

- `A_log` becomes `−exp(A_log)`.
- Every tensor whose name ends in `norm.weight` gets `+ 1`, except `linear_attn.norm.weight`: the stored RMS gains are `w + 1`, and the gated delta norm gain is stored as is. The Hugging Face modeling file was not read; the exclusion in the converter is the evidence.
- `conv1d.weight` is squeezed.
- When `linear_num_key_heads ≠ linear_num_value_heads` (4B), the converter reorders the value heads from grouped to tiled order in `in_proj_qkv`'s value rows, `in_proj_z`, `in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, the value channels of `conv1d`, and the columns of `out_proj` (LC `conversion/qwen.py:495-520, 621-675`). For 0.8B and 2B the counts match (16 and 16), so no reorder applies.

## 4. The forward, operation by operation

The graph is `llama_model_qwen35::graph` (LC `src/models/qwen35.cpp:137-234`). Symbols: `D` embedding length, `V` 248,320, `F` feed-forward length, `Hq` query heads, `Hkv` key-value heads, `dh` 256, `R` rope dimension count 64, `Gk` key heads 16, `Gv` value heads (`time_step_rank`), `S` 128, `I = Gv × S`, `C = 2 × Gk × S + I` convolution channels, `ε` 9.999999974752427e-7. Per token `t` unless said. Text tokens carry no image; the text path needs only the operations listed.

### Embedding

1. `h₀ = token_embd[token]`, one row, no scale (`build_inp_embd`, `qwen35.cpp:146`). No beginning token is prepended (`add_bos_token` false; § 2).

### Layer loop (`qwen35.cpp:156-204`)

For each layer `il` in `0 … n_layer−1`:

1. `x = RMSNorm(h) × attn_norm` (`qwen35.cpp:161`), with `RMSNorm(v) = v / √(mean(v²) + ε)` over the row (`build_norm`, `src/llama-graph.cpp:1803-1829`; the CPU kernel at `ggml/src/ggml-cpu/ops.cpp:4121-4122`).
2. `a = delta_layer(x)` if `recurrent_layers[il]` (`qwen35.cpp:167-170`), else `a = attention_layer(x)`.
3. `h = h + a` (`qwen35.cpp:181`).
4. `y = RMSNorm(h) × post_attention_norm` (`qwen35.cpp:188`).
5. `ffn = ffn_down · (silu(ffn_gate · y) ⊙ ffn_up · y)`, with `silu(v) = v / (1 + e^(−v))` (`build_layer_ffn`, `qwen35.cpp:466-479`: `LLM_FFN_SILU`, `LLM_FFN_PAR`; no clamp, because `swiglu_clamp_shexp` defaults to 0, `src/llama-graph.cpp:2057-2058`).
6. `h = h + ffn` (`qwen35.cpp:196`).

### Gated delta layer (`build_layer_attn_linear`, `qwen35.cpp:334-464`)

1. **Projections.** `qkv = attn_qkv · x` (`C` rows), `z = attn_gate · x` (`I` rows), `b = ssm_beta · x` (`Gv` rows), `a = ssm_alpha · x` (`Gv` rows) (`qwen35.cpp:236-250, 357-366`).
2. **Beta.** `β = sigmoid(b)`, `sigmoid(v) = 1 / (1 + e^(−v))` (`qwen35.cpp:361`; `ggml/src/ggml-cpu/unary-ops.cpp:31-33`).
3. **Gate.** `g = softplus(a + ssm_dt.bias) × ssm_a`, with `softplus(v) = v > 20 ? v : log1p(e^v)` (`qwen35.cpp:368-372`; `unary-ops.cpp:80-82`). Because `ssm_a = −exp(A_log) < 0`, `g ≤ 0`.
4. **Convolution state.** Prepend the stored window, `3 × C` values (`n_embd_r`, `src/llama-hparams.cpp:208-232`), as three earlier columns before this batch's `qkv` columns, and store the last three columns of that joined input back (`build_conv_state`, `src/models/delta-net-base.cpp:446-470`). The stored values are pre-convolution `qkv`.
5. **Convolution.** For each channel `c` and token `t` of the joined input `W`: `y[c] = Σ_{k=0..3} W[c, t+k] × ssm_conv1d[k, c]` in single precision, no bias, the oldest column with tap 0 (`ggml_compute_forward_ssm_conv_f32`, `ggml/src/ggml-cpu/ops.cpp:9943-9990`).
6. **Activation.** `y = silu(y)` over all `C` channels (`qwen35.cpp:393`).
7. **Split.** `q = y[0 : Gk×S]`, `k = y[Gk×S : 2×Gk×S]`, `v = y[2×Gk×S : C]`, each cut into heads of `S` (`qwen35.cpp:403-419`).
8. **Normalize `q` and `k`.** Per head, `q ← q / √(Σq² + ε)` and the same for `k` (`build_gdn_l2_norm`, `src/models/models.h:14-18`: `rms_norm(x, ε/n)` times `1/√n`, which equals `x / √(Σx² + ε)`).
9. **Head match.** When `Gk ≠ Gv` (4B), value head `j` reads key head `j mod Gk` (`ggml_repeat` tiling at `qwen35.cpp:437-441`; the fused op's `iv1 % neq1` at `ops.cpp:11211-11212`). The converter stores the value-side tensors reordered so the tiling holds (§ 3).
10. **Delta rule update.** Per value head `j`, with state `M` of `S × S` (initial zero) laid out as `M[v][k]` at `v × S + k` (`ops.cpp:11239-11240`, "state is stored transposed"); per token, in order (`ops.cpp:11250-11271`; the reference form is `delta-net-base.cpp:316-367`):
    1. `M ← exp(g_j) × M`.
    2. `d[v] = (v_v − Σ_k M[v][k] × k_k) × β_j`.
    3. `M[v][k] ← M[v][k] + d[v] × k_k`.
    4. `o[v] = (Σ_k M[v][k] × q_k) × (1 / √S)`; the `1/√S` multiplies the dot, which equals scaling `q` first (`ops.cpp:11205, 11271`; `delta-net-base.cpp:316-318`).
    
    All in single precision over `S × S = 16,384` values per head per token, with dot products accumulated in `ggml_vec_dot_f32`. The chunked and fused forms are the same function written as blocks of 64 tokens (`build_delta_net_chunking`, `delta-net-base.cpp:16-284`; `CS` 64, `delta-net-base.cpp:61`); llama.cpp picks the fused op by default (`fused_gdn_ar` and `fused_gdn_ch` set `true` at `src/llama-context.cpp:348-349`, then probed at `726-727`).
11. **Gated norm.** For each value head: `o ← RMSNorm(o) × ssm_norm`, `ssm_norm` of `S` values shared by all heads, then `o ← o ⊙ silu(z_head)` (`build_norm_gated`, `qwen35.cpp:252-261`). The `ssm_norm` gain is stored without the `+ 1` (§ 3).
12. **Output.** `a = ssm_out · concat(o over heads)`, `I` columns by `D` rows (`qwen35.cpp:456-460`).

### Gated full-attention layer (`build_layer_attn`, `qwen35.cpp:263-332`)

1. **Projections.** `Qfull = attn_q · x` (`Hq × 2 × dh` rows), `K = attn_k · x` (`Hkv × dh`), `V = attn_v · x` (`Hkv × dh`) (`qwen35.cpp:274-278`).
2. **Split query and gate.** For each head `i`, `Q_i = Qfull[i × 2dh : i × 2dh + dh]` and `gate_i = Qfull[i × 2dh + dh : i × 2dh + 2dh]` (`qwen35.cpp:283-302`).
3. **Norms.** `Q_i ← RMSNorm(Q_i) × attn_q_norm` and `K_h ← RMSNorm(K_h) × attn_k_norm`, over each head's `dh` values with the same `ε` (`qwen35.cpp:289-295`).
4. **Rotary.** Interleaved multi-axis rotary (`LLAMA_ROPE_TYPE_IMROPE`, `src/llama-model.cpp:3820-3828`) on `Q` and `K` with `n_rot = R = 64`, base `θ = 10⁷`, no scaling (`get_rope_params`, `src/llama-model.cpp:2859-2874`): `theta_scale = θ^(−2/R)`, the pair `(x[i], x[i + R/2])` for `i = 0 … 31` turns by angle `pos × theta_scale^i`, and the remaining `dh − R = 192` elements of each head pass unchanged (`ops.cpp:6356, 6425, 6435-6446`; the cache `ggml_mrope_cache_init` at `ops.cpp:6204-6260`). A text token carries the position triple `[p, p, p, 0]` (`src/llama-batch.cpp:160-175`), and the sections `[11, 11, 10, 0]` cover all 32 pair sectors with `sector % 3` choosing axis `t`, `h`, `w` (`ops.cpp:6240-6246`), so a text-only token rotates as a plain partial NeoX rotary on its first 64 elements with every axis at position `p`.
5. **Attention.** `scores = (Q · K) × (1 / √dh)`, with `1/√256 = 0.0625` because `f_attention_scale` is 0 and the loader falls back (`qwen35.cpp:315`; `hparams.f_attention_scale` `src/llama-hparams.h:257`), a causal mask, softmax, then the weighted sum of `V`; query head `i` reads key-value head `i / (Hq / Hkv)` (GQA, `build_attn`).
6. **Gate.** `o ← o ⊙ sigmoid(gate)` over `Hq × dh` values (`qwen35.cpp:322-325`).
7. **Output.** `a = attn_output · o`, `Hq × dh` columns by `D` rows (`qwen35.cpp:328`).

### After the last layer

1. `h ← RMSNorm(h) × output_norm` (`qwen35.cpp:207`).
2. `logits = token_embd · h`, `V` rows, only for the last token of a prompt (`qwen35.cpp:230`, `crop_after_nextn` at `212-214`).

### Operations learn's kernels and `Backbone` lack

Learn's `Backbone` runs `multiply`, `attend`, and `gate` in the executor and everything else on the calling thread (`src/core/backbones/Backbone.ts:326-362`; `ExecutorInterface`, `src/core/types.ts:863`).

| Operation Qwen3.5 needs | Learn today |
| --- | --- |
| A head width of 256 independent of `D / Hq`, a query width `Hq × dh` that differs from `D` (0.8B: 2048 vs 1024), an output matrix `Hq × dh` wide | `computeHead` is `dimension / queries` (`src/core/helpers.ts:7043-7045`); the fused projection is `dimension + 2 × groups × head` (`helpers.ts:7055-7057`); `attend` reads the cache by that head |
| Per-head RMS norm of queries and keys | none; `#normalize` norms one residual row (`Backbone.ts:391-405`) |
| Partial rotary on 64 of 256 elements, pairs `i` and `i + 32`, with `θ = 10⁷` over `R` | `#rotate` turns adjacent pairs `2i` and `2i + 1` over the whole head with a table of `head / 2` pairs (`Backbone.ts:420-433`; `computeRotaryTable` `helpers.ts:8281`) |
| A query gate: split `Qfull` by head and multiply `attend`'s output by `sigmoid(gate)` | none |
| A causal 4-tap convolution over `C` channels with a 3-column window state, then `silu` | none |
| `sigmoid`, `softplus`, and a `1 / √(Σx² + ε)` normalization | `gate` kernel holds `silu(gate) × up` only (`GateCommand`, `types.ts:836`) |
| The delta rule update on a `128 × 128` state per value head per token | none |
| A gated RMS norm: `RMSNorm(o) × gain × silu(z)` | none |
| Two layer kinds in one loop, each with its own state | `#attend` then `#feed` for every layer (`Backbone.ts:315-322`) |
| Separate `attn_q`, `attn_k`, `attn_v`, and a feed-forward whose gate and up rows are separate tensors | learn fuses them into `projection` and `gate` runs (`computeWeightLayout`, `helpers.ts:8165-8239`); a fused run requires consecutive tensors of one format |
| A Qwen2-style `qwen35` pre-tokenizer pattern | § 7 |

## 5. The states

### What each layer keeps between steps

| Layer kind | State | Elements per layer | 4B bytes per layer (F32) | 0.8B and 2B bytes per layer (F32) |
| --- | --- | --- | --- | --- |
| Full attention | keys and values per token: `2 × Hkv × dh` | `512 × Hkv` per token (2048 for 4B, 1024 for 0.8B and 2B) | 8,192 per token | 4,096 per token |
| Gated delta | convolution window: `3 × C` | 24,576 (4B), 18,432 (0.8B, 2B) | 98,304 | 73,728 |
| Gated delta | delta matrix: `S × S × Gv` | 524,288 (4B), 262,144 (0.8B, 2B) | 2,097,152 | 1,048,576 |

Sources: shapes by LC `src/llama-hparams.cpp:208-250` (`n_embd_r`, `n_embd_s`); the recurrent cache is `F32` for both (the hybrid memory is built with `GGML_TYPE_F32` for both recurrent types, `src/llama-model.cpp:3363-3379`, with the Qwen3.5 layer filters at `3296-3303`); llama.cpp's key and value cache default is `F16` (`src/llama-context.cpp:4273-4274`); learn's cache is `F32` (`computeMemoryLayout`, `helpers.ts:8075-8101`: elements at 4 bytes). Layer counts: 0.8B and 2B hold 18 delta and 6 attention layers, 4B holds 24 and 8 (Probe, `recurrent_layers`).

### Totals at 128, 512, and 2,048 tokens (computed from the preceding shapes)

| Size | Fixed recurrent bytes (all delta layers, F32) | Key-value bytes at 128 / 512 / 2,048 tokens, F32 | Total at 128 / 512 / 2,048, F32 | Key-value bytes at 128 / 512 / 2,048, F16 |
| --- | --- | --- | --- | --- |
| 0.8B | 20,201,472 | 3,145,728 / 12,582,912 / 50,331,648 | 23,347,200 / 32,784,384 / 70,533,120 | 1,572,864 / 6,291,456 / 25,165,824 |
| 2B | 20,201,472 | 3,145,728 / 12,582,912 / 50,331,648 | 23,347,200 / 32,784,384 / 70,533,120 | 1,572,864 / 6,291,456 / 25,165,824 |
| 4B | 52,690,944 | 8,388,608 / 33,554,432 / 134,217,728 | 61,079,552 / 86,245,376 / 186,908,672 | 4,194,304 / 16,777,216 / 67,108,864 |

The recurrent part does not grow with the token count; the key-value part grows by 24,576 bytes per token (0.8B and 2B) or 65,536 (4B) in `F32`. Only the attention layers (one in four) hold a growing cache; a Llama-style model of the same depth grows a cache on every layer.

### What a prefix reuse can and cannot keep

- **Keys and values keep.** The rows of the first `p` tokens are a function of those tokens alone, so `Backbone`'s shared-prefix logic (`computeSharedPrefix`, `Backbone.ts:293-298`) holds for the attention layers.
- **The convolution window keeps only from a snapshot.** Its three columns are the pre-convolution projections of positions `p−3 … p−1` at that layer; they come from a forward over those tokens, and a later window does not contain them.
- **The delta matrix keeps only from a snapshot taken at `p`.** Each token decays the matrix and adds a rank-one update, so the matrix after `n > p` tokens cannot return to the matrix after `p`. llama.cpp states this for recurrent memory: "models like Mamba or RWKV can't have a state partially erased at the end of the sequence" (`src/llama-memory-recurrent.cpp:187-188`), and it rolls back only by "per-token snapshot index (bounded by the snapshots of the last ubatch)" (`llama-memory-recurrent.cpp:198`, taken at `212`), which exists only when `n_rs_seq > 0`; the default is 0 (`src/llama-context.cpp:4253`; clamped to 0 where the architecture lacks rollback, `204-208`).
- **One snapshot per reused prefix costs the recurrent total:** 20,201,472 bytes (0.8B, 2B) or 52,690,944 (4B) in `F32` (§ 5 table), plus nothing for keys and values already held.
- **A pure extension needs nothing.** A generation that appends one token at a time, as `Backbone.generate` does through `predict` (`Backbone.ts:219-237`), extends the state in place.

## 6. The memory

### Resident bytes (weights only)

Learn keeps each two-dimensional `Q5_0`, `Q8_0`, `Q4_K`, `Q6_K`, and `F32` matrix in its format and widens `F16`, `BF16`, and every one-dimensional tensor to `F32` (`guides/infer.md`; `computeWeightLayout`, `helpers.ts:8165-8239`). One 4 GiB WebAssembly memory is 4,294,967,296 bytes (`KERNEL_PAGES × 65536`, `constants.ts:731-734`). Sums over the Probe tensor tables, text layers only (the 0.8B `bf16` sum excludes `blk.24.`):

| File | Tensor bytes as stored | Resident in learn's layout (BF16 widened) | Resident with BF16 kept | Share of 4 GiB (widened) |
| --- | --- | --- | --- | --- |
| 0.8B `q8_0` | 800,881,920 | 800,881,920 | 800,881,920 | 18.6% |
| 0.8B `bf16` | 1,505,783,040 | 3,009,572,096 | 1,505,783,040 | 70.1% |
| 2B `q4_K_M` | 1,263,435,008 | 1,263,435,008 | 1,263,435,008 | 29.4% |
| 2B `q8_0` | 2,001,050,880 | 2,001,050,880 | 2,001,050,880 | 46.6% |
| 4B `q4_K_M` | 2,637,625,344 | 2,637,625,344 | 2,637,625,344 | 61.4% |
| 2B `bf16` | file 3,898,379,648 (header not read) | about twice the matrix bytes, over 4 GiB | about the file | not computed |
| 4B `q8_0` | file 4,482,403,136 (header not read) | over 4 GiB | | over 100% |
| 4B `bf16` | file 8,666,611,968 (header not read) | over 4 GiB | | over 100% |

### Weights plus states and activations at a 2,048-token limit (computed)

Learn's layout allocates the cache and activations for the full `limit` up front. The state column is from § 5. The activation column is an estimate: it applies `computeMemoryLayout`'s row kinds to Qwen3.5's widths (projected `max(attention q/k/v, C)`, attended `Hq × dh`, residual, normed, gated `2F`, product `F`, the logits row `V`, and the quantized region `4 × limit × widest`); it is not a layout `Backbone` builds.

| Size and file | Weights | State at 2,048 (F32) | Activation estimate | Total | Share of 4 GiB |
| --- | --- | --- | --- | --- | --- |
| 0.8B `q8_0` | 800,881,920 | 70,533,120 | 210,708,480 | 1,082,123,520 | 25.2% |
| 2B `q4_K_M` | 1,263,435,008 | 70,533,120 | 319,760,384 | 1,653,728,512 | 38.5% |
| 4B `q4_K_M` | 2,637,625,344 | 186,908,672 | 483,338,240 | 3,307,872,256 | 77.0% |

- The 2³¹ boundary (2,147,483,648 bytes) is crossed by the 4B `q4_K_M` total and by 2B `q8_0` (2,001,050,880 weights plus states and activations). The 0.8B `q8_0` and 2B `q4_K_M` runs stay under it. Item 4's carried 4 GiB address test (`plan.md` § Before item 4's design round, item 3) therefore blocks 2B `q8_0` and 4B only, not the 0.8B first run.
- **BF16 held resident** halves the widened size of a `bf16` file (0.8B: 3,009,572,096 to 1,505,783,040). It needs a `BF16` multiply: llama.cpp rounds the activations to `BF16` for a `BF16` weight (`vec_dot_type` `GGML_TYPE_BF16`, `ggml/src/ggml-cpu/ggml-cpu.c:404-409`), and learn's executor reads `F32` and `BF16` activations as `F32` (`ExecutorInterface.multiply` remarks, `types.ts:876-884`). Whether the rounding changes a decisive position was not measured.
- **Compressed residency** is already learn's behavior for `Q8_0`, `Q4_K`, and `Q6_K` matrices; it changes nothing for these files except the bytes in the table.
- **The embedding is the largest single matrix** and the output projection: 270,172,160 bytes at 0.8B `Q8_0` (33.7% of that file), 417,177,600 at 2B `q4_K_M` (33.0%), 521,472,000 at 4B `q4_K_M` (19.8%) (Probe sums over the table).

## 7. The tokenizer

### What the files carry

- **Model type:** `gpt2` (byte-level BPE) with `tokenizer.ggml.pre = qwen35` (Probe; all five files).
- **Pre-tokenizer pattern, as llama.cpp names it:** `LLAMA_VOCAB_PRE_TYPE_QWEN35`, set by `tokenizer_pre == "qwen35"` with `clean_spaces = false` (LC `src/llama-vocab.cpp:2582-2585`). Its expression text:
  `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+` (`llama-vocab.cpp:400-405`).
- **Pre-tokenizer pattern, as Hugging Face writes it** (`tokenizer.json` `pre_tokenizer`, a `Sequence` of a `Split` and a `ByteLevel`):
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`, `behavior` `Isolated`, `invert` false; then `ByteLevel` with `add_prefix_space` false and `use_regex` false. The two patterns differ only in how they write the case-insensitive contractions. `tokenizer_config.json` repeats the Hugging Face pattern as `pretokenize_regex`.
- **llama.cpp does not run that expression through a general regex engine.** It runs a hand-written splitter, `unicode_regex_split_custom_qwen35` (LC `src/unicode.cpp:777-905`, the header comment at 777-778: "letter-runs also consume Unicode combining marks"). Equivalence of the splitter and the regex text on arbitrary input was not tested here.
- **Digits split one at a time** (`\p{N}` with no quantifier; both patterns).
- **Merges:** 247,587 strings of the form `"left right"` in byte-level characters (first `"Ġ Ġ"`, `"ĠĠ ĠĠ"`, `"i n"`, `"Ġ t"`, `"ĠĠĠĠ ĠĠĠĠ"`; last `"ãĥĩ ãĥĥãĤŃ"`, `"èį· çī©"`, `"ãģĤãĤĬãģ¾ãģĻ ãģĭ"`) (Probe, `tokenizer.ggml.merges`). Hugging Face's `tokenizer.json` holds the same 247,587 merges and 248,044 base vocabulary entries (HF `tokenizer.json` `model`, `vocab.json` 6,722,759 bytes, `merges.txt` 3,353,259 bytes).
- **Vocabulary:** 248,320 tokens (`vocab_size`, `config.json`); ids 0 … 248,043 are normal (`token_type` 1), ids 248,044 … 248,076 are the 33 added tokens, ids 248,077 … 248,319 are 243 `[PADnnnnnn]` fillers of type 5 (Probe).
- **Added tokens** (Probe, ids and types; HF `tokenizer.json` lists ids 248,044 … 248,069, and `tokenizer_config.json` `added_tokens_decoder` ids 248,044 … 248,076):

| Id | Token | GGUF type |
| --- | --- | --- |
| 248044 | `<|endoftext|>` | 3 control |
| 248045 | `<|im_start|>` | 3 |
| 248046 | `<|im_end|>` | 3 |
| 248047 … 248052 | `<|object_ref_start|>`, `<|object_ref_end|>`, `<|box_start|>`, `<|box_end|>`, `<|quad_start|>`, `<|quad_end|>` | 3 |
| 248053 … 248057 | `<|vision_start|>`, `<|vision_end|>`, `<|vision_pad|>`, `<|image_pad|>`, `<|video_pad|>` | 3 |
| 248058, 248059 | `<tool_call>`, `</tool_call>` | 4 user-defined |
| 248060 … 248065 | `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>` | 3 |
| 248066, 248067 | `<tool_response>`, `</tool_response>` | 4 |
| 248068, 248069 | `<think>`, `</think>` | 4 |
| 248070 … 248076 | `<|audio_start|>`, `<|audio_end|>`, `<tts_pad>`, `<tts_text_bos>`, `<tts_text_eod>`, `<tts_text_bos_single>`, `<|audio_pad|>` | 3 |

- **Special-token matching:** llama.cpp matches every token whose attribute is control, user-defined, or unknown before the pre-tokenizer when `parse_special` is on (`llama-vocab.cpp:3419-3427`), longest text first (`3429-3433`).
- **End-of-generation tokens:** the file's `eos_token_id` is 248046 (`<|im_end|>`), and llama.cpp adds every token whose text is in a fixed list, among them `<|im_end|>` and `<|endoftext|>` (`llama-vocab.cpp:3262-3300`), so the end set is `{248044, 248046}` (Probe ids; LC lines). The Hugging Face `tokenizer_config.json` sets `eos_token` `<|im_end|>` and `pad_token` `<|endoftext|>`; `config.json` sets `eos_token_id` 248044 (§ 10).
- **No beginning token and no prefix space:** `bos_token` null, `add_bos_token` false, `add_prefix_space` false (HF `tokenizer_config.json`; Probe).
- **Decoder:** `ByteLevel` (HF `tokenizer.json` `decoder`).

### What learn's tokenizer lacks

- **The pre-tokenizer slot.** `Tokenizer` takes a list of `RegExp` patterns and splits text by each in turn (`src/core/tokenizers/Tokenizer.ts`, `#encodeText`; `splitPieces`, `helpers.ts:3613-3623`). The registered patterns are `smollm` and `gpt-2` (`TOKENIZER_PATTERNS`, `constants.ts:515-517`), and `readTokenizerPre` refuses any `tokenizer.json` pre-tokenizer other than `ByteLevel` or `Digits` then `ByteLevel` (`helpers.ts:2590-2631`). A `qwen35` entry in `TOKENIZER_PATTERNS` and a `Split` reader are the missing pieces. The `u`-flag `RegExp` carries `\p{L}`, `\p{M}`, `\p{N}`, and lookahead; llama.cpp avoids the `(?i:…)` modifier by writing each contraction letter as a class (`llama-vocab.cpp:400-405`), and a `RegExp` pattern in that expanded form needs no modifier support. Whether Node 22's engine reads `(?i:…)` was not tested here.
- **The `qwen35` merge scale.** `WordMerge` ranks pairs through a `Map` of `"left right"` strings (`Tokenizer.ts` `#ranks`); the table holds 247,587 entries instead of SmolLM2's 49,152 vocabulary. Not tested at that size.
- **Special-token splitting is present.** Learn splits on control and user-defined tokens (`TOKEN_TYPES.control` and `defined`, `Tokenizer.ts` constructor) and takes its end set from `END_TOKEN_NAMES`, which holds `<|im_end|>` and `<|endoftext|>` (`constants.ts:535-546`). Type `5` fillers are not split.
- **No Unicode normalization.** The Hugging Face `tokenizer.json` declares a `NFC` normalizer (HF `tokenizer.json` `normalizer`); llama.cpp's Qwen3.5 path applies none that was found, and learn applies none.

## 8. The chat template

### The text

The template in the GGUF equals Hugging Face's `chat_template.jinja` byte for byte in 0.8B (7,755 characters), 2B (7,755), and 4B (7,756) (Probe; HF `chat_template.jinja` of the three sizes; `tokenizer_config.json` of 0.8B carries the same text). The 0.8B `bf16` file's template equals its `q8_0` file's. The 4B text differs from the 0.8B and 2B texts at one condition (§ thinking switch).

### Features, each against learn's subset

Learn admits: text and `{{ }}`, `{% %}`, `{# #}` with `-` and `+` markers; `if`, `elif`, `else`; `for` with `loop.index`, `loop.index0`, `loop.first`, `loop.last`, `loop.length`; `set` to one name; `break`, `continue`; string, integer, float, `true`, `false`, `none` literals; names, `.name`, `[key]`, `[index]`; `+` and `~`; comparisons, `in`, `not in`, `and`, `or`, `not`, the inline `x if c else y`; the tests `defined`, `none`, `string`; the filters `trim` and `length`; `raise_exception` (`guides/infer.md`). It refuses every other tag, filter, test, function, subtraction, unary minus, list literals, tuple loop targets, method calls, and `loop` members beyond five (`guides/infer.md`; `JINJA_OPERATOR_FEATURES`, `JINJA_LOOP_REFUSALS`, `src/core/compilers.ts:640` for method calls). A render passes `messages`, `add_generation_prompt`, `bos_token`, `eos_token`, and `tools` and `documents` as none; no other variable (`guides/infer.md`).

| Feature in the Qwen3.5 template | Learn's subset |
| --- | --- |
| `{%- set image_count = namespace(value=0) %}` and `{%- set ns = namespace(multi_step_tool=true, last_query_index=messages\|length - 1) %}` | refused (`namespace`) |
| `{%- set ns.multi_step_tool = false %}` and `set ns.last_query_index = index` | refused (attribute target) |
| `{%- macro render_content(content, do_vision_count, is_system_content=false) %}` … `{%- endmacro %}` and its call | refused (`macro` tag, default argument, call of a template name) |
| `content is string` | admitted |
| `content is iterable and content is not mapping` | refused (`iterable`, `mapping`) |
| `content is none or content is undefined` | refused (`undefined`; `none` admitted) |
| `'image' in item or 'image_url' in item or item.type == 'image'` | admitted |
| `raise_exception('…')` | admitted |
| `messages\|length - 1`, `(messages\|length - 1) - loop.index0` | refused (subtraction) |
| `messages[::-1]` | refused (slice) |
| `messages[0].role`, `message.role == "user"`, `loop.first`, `loop.index0`, `loop.last`, `loop.index0 > ns.last_query_index` | admitted except the `ns.` reads |
| `…\|trim`, `…\|length` | admitted |
| `content.startswith('<tool_response>')`, `.endswith(…)`, `.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')` | refused (method calls, unary minus in `[-1]`) |
| `tools and tools is iterable and tools is not mapping`, `for tool in tools`, `tool \| tojson` | `for` admitted; `iterable`, `mapping`, `tojson` refused |
| `message.reasoning_content is string`, `message.tool_calls`, `message.tool_calls is iterable …`, `tool_call.function is defined`, `tool_call.arguments is defined` | `string` and `defined` admitted; `iterable` and `mapping` refused |
| `for args_name, args_value in tool_call.arguments\|items`, `args_value \| tojson \| safe if … else args_value \| string` | refused (tuple target, `items`, `tojson`, `safe`, `string` filter, `sequence` test) |
| `loop.previtem`, `loop.nextitem` | refused (`JINJA_LOOP_REFUSALS`) |
| `add_vision_id` (read, never passed) | admitted as undefined |
| `enable_thinking is defined and enable_thinking is …` | tests admitted; learn passes no `enable_thinking`, so the variable stays undefined |
| `~` joins (`'Picture ' ~ image_count.value ~ ': '`) | admitted |

Learn's compile refuses at load, so one refused construct anywhere in the source, executed or not, refuses the whole template (`guides/infer.md`). The Qwen3.5 template contains `macro`, `namespace`, `iterable`, `mapping`, `undefined`, subtraction, slicing, method calls, `tojson`, `items`, `safe`, the `string` filter, tuple targets, and `previtem` / `nextitem`; learn refuses the template at the first of them.

### The thinking switch

- **The 0.8B and 2B templates** end the generation prompt with `<|im_start|>assistant\n` then `<think>\n` when `enable_thinking is defined and enable_thinking is true`, and `<think>\n\n</think>\n\n` otherwise: thinking is off unless the variable is `true` (Probe, `tokenizer.chat_template` of the 0.8B and 2B files; HF `chat_template.jinja` last lines).
- **The 4B template** reverses it: `<think>\n\n</think>\n\n` when `enable_thinking is defined and enable_thinking is false`, and `<think>\n` otherwise: thinking is on unless the variable is `false` (Probe 4B; HF 4B `chat_template.jinja`).
- **Ollama bypasses the Jinja text.** Each Qwen3.5 tag's template layer is `{{ .Prompt }}` and its config names `"renderer":"qwen3.5","parser":"qwen3.5"` (local blob `b507b9c2…` content; Registry config blobs of `0.8b`, `0.8b-q8_0`, `0.8b-bf16`, `2b`, `2b-q4_K_M`, `4b-q8_0`; local `788a4d94…`). Ollama's Go renderer (OL `model/renderers/qwen35.go:203-359`, selected at `model/renderers/renderer.go:73-75`) writes the same text for the plain user and system turns, with `isThinking` true by default for every size and `emitEmptyThinkOnNoThink` true: it writes `<think>\n` when thinking is on and `<think>\n\n</think>\n\n` when the request's `think` value is `false` (`qwen35.go:349-357`; `Thinking()` `Values` `[false, true]`, `Default` true, `qwen35.go:363-368`). So Ollama's default for 0.8B and 2B is thinking on, where the GGUF template's default is off.
- **Ollama's sampling defaults** for every Qwen3.5 tag are `presence_penalty` 1.5, `temperature` 1, `top_k` 20, `top_p` 0.95 (Registry params blobs). Learn's sampler has top-k, top-p, temperature, and a draw, and no presence penalty (`guides/infer.md`).

### The text a user turn needs

For `[system, user]` and a generation prompt, with `SYSTEM` and `USER` the trimmed contents (each message content is passed through `|trim`, OL `qwen35.go:285-288`):

1. `<|im_start|>system\n` + `SYSTEM` + `<|im_end|>\n` (when a system message leads)
2. `<|im_start|>user\n` + `USER` + `<|im_end|>\n`
3. `<|im_start|>assistant\n`, then `<think>\n` (thinking on) or `<think>\n\n</think>\n\n` (thinking off)

Learn needs no Jinja to write this: it is the three lines above, which a renderer of fixed text writes. To run the real template for this turn, the executed features are the `render_content` macro with a default argument, `namespace` objects with attribute assignment, `messages[::-1]`, subtraction, `startswith` and `endswith`, `is string`, `is defined`, `|trim`, and `|length`; the others (`tojson`, `items`, `previtem`, tuple targets, `split`, `rstrip`, `lstrip`) are parsed and never executed for a turn without tools or an assistant message.

## 9. Gaps against learn

Ordered by what blocks a first correct token on `qwen3.5:0.8b-q8_0`. A size is small, medium, or large.

| # | Gap | Blocks the first token | Size | Why |
| --- | --- | --- | --- | --- |
| 1 | `readArchitecture` and `Architecture` read `llama` only, with `head = dimension / queries` | yes | medium | `qwen35.*` keys, a head of 256, a query width `Hq × 256`, layer kinds from `recurrent_layers`, `block_count − nextn_predict_layers` (§ 2, § 4) |
| 2 | Weight layout for 11-tensor and 14-tensor layers, separate `attn_q`, `attn_k`, `attn_v`, `ffn_gate`, `ffn_up`, 1-D and 2-D `F32` small tensors, `ssm_conv1d` `[4, C]` | yes | medium | `computeWeightLayout` and `computeLlamaDimensions` name Llama tensors only (`helpers.ts:8165-8239`) |
| 3 | Full-attention path: per-head q and k norm, partial NeoX rotary `R = 64`, query gate, `attend` with `dh = 256` and `Hq × dh ≠ D` | yes | medium | `attend` and the memory layout assume `head = D / Hq` (§ 4) |
| 4 | Gated delta path: convolution with window, `sigmoid`, `softplus`, L2 norm, the update on `128 × 128` per head, gated norm | yes | large | an operation family learn has none of; per token `4 × 16,384` multiply-adds per value head (0.8B: 16 heads, 18 layers) run on the calling thread or in an added WebAssembly kernel |
| 5 | Recurrent state in the memory layout and its reset, per sequence | yes | medium | two kinds of state, `F32`, zeroed at a sequence start (§ 5) |
| 6 | Tokenizer: `qwen35` pre-tokenizer entry, `Split` reading in the importer, a GGUF `pre` of `qwen35`, 247,587 merges | yes | small | `Tokenizer` takes `RegExp` lists already; the entry and the reader are missing (§ 7) |
| 7 | A user-turn prompt writer | for a chat prompt, not for a raw token check | small | three fixed lines (§ 8); a raw prompt of token ids needs none |
| 8 | Prefix reuse across calls for the recurrent layers | no | medium | `Backbone` reuses a token-list prefix of its cache; recurrent layers need a snapshot at the reused prefix (§ 5); a pure extension needs none |
| 9 | The Jinja subset for the real Qwen3.5 template | no | large | `macro`, `namespace`, three more tests, subtraction, slicing, method calls, tuple targets, `tojson`, `items`, `safe`, `string`, `previtem` (§ 8) |
| 10 | Import from Hugging Face safetensors: `model.language_model.` prefix, vision and `mtp.` skip, `A_log` to `−exp`, norm `+ 1`, conv squeeze, value-head reorder for 4B | no, for GGUF input | medium | `importBase` refuses `model_type` other than `llama` (`guides/infer.md`) |
| 11 | `BF16` held resident with `BF16`-rounded activations | no | medium | halves a `bf16` file's resident bytes (§ 6) |
| 12 | A presence penalty in the sampler | no, for a greedy reading | small | Ollama's defaults carry 1.5 (§ 8) |
| 13 | The 4 GiB address test | no, for 0.8B | small | the 0.8B totals stay under 2³¹ (§ 6) |
| 14 | `Q4_K` and `Q6_K` agreement on the attention, delta, and embedding matrices | no | small | the multiply is generic; the proof is a reading against Ollama |

## 10. Contradictions and unknowns

### Contradictions

1. **End token: `config.json` against the files.** HF `config.json` sets `text_config.eos_token_id` 248044 (`<|endoftext|>`); `tokenizer_config.json` sets `eos_token` `<|im_end|>` (248046); every GGUF sets `tokenizer.ggml.eos_token_id` 248046. llama.cpp ends on both (§ 7).
2. **Default thinking: GGUF template against Ollama's renderer, and among sizes.** The 0.8B and 2B templates default to thinking off, the 4B template and Ollama's renderer to thinking on (§ 8).
3. **Added tokens: `tokenizer.json` against `tokenizer_config.json`.** `tokenizer.json` lists 26 added tokens (ids 248,044 … 248,069), `tokenizer_config.json` 33 (to id 248,076), and the GGUF holds 33 plus 243 fillers. Twelve of `tokenizer.json`'s 26 are `special: false` (`<tool_call>`, `</tool_call>`, the `<|fim_*|>` tokens, `<|repo_name|>`, `<|file_sep|>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`), while the GGUF marks the `fim` and file tokens type 3 (control) and the `tool` and `think` tokens type 4 (user-defined). Both types split as special in llama.cpp (§ 7).
4. **Normalizer.** HF declares `NFC`; llama.cpp's `qwen35` path applies none found (§ 7).
5. **The multi-token-prediction head: HF and `bf16` against the Ollama `q8_0` and `q4_K_M` files.** HF `config.json` sets `mtp_num_hidden_layers` 1 and the safetensors hold `mtp.*`; the Ollama `bf16` 0.8B blob keeps it as layer 24; the Ollama `q8_0`, `q4_K_M` blobs drop it, and the Ollama default 0.8B tag adds it as a separate 302,867,776-byte `draft` layer (Probe; Registry).
6. **Rope sections.** HF writes three (`[11, 11, 10]`), the GGUF four (`[11, 11, 10, 0]`); the converter pads a missing field with the four-entry default (LC `conversion/qwen.py:677-690`, `_QWEN35_DEFAULT_MROPE_SECTION`). The fourth axis is unused for text.
7. **Norm gains and `A_log`.** HF stores zero-centered gains and `A_log`; the GGUF stores `w + 1` (except the gated norm's) and `−exp(A_log)` (§ 3). A reader of the safetensors must apply both.
8. **Value head order (4B only).** HF groups value heads by key head; the GGUF is reordered to the tiled order llama.cpp's `ggml_repeat` needs (§ 3, § 4). No disagreement in the graph itself.
9. **The `bf16` 0.8B file's key set differs from the `q8_0` file's** (31 keys against 41; `recurrent_layers` and `add_bos_token` absent; `nextn_predict_layers` and `scores` present). llama.cpp derives the recurrence from `full_attention_interval` when `recurrent_layers` is absent (`qwen35.cpp:17-23`).

### Unknowns (not settled by a primary source read here)

- Whether llama.cpp's `unicode_regex_split_custom_qwen35` equals the regular-expression text on every input, and whether Hugging Face's `Split` agrees with it on combining marks and unusual whitespace.
- Whether learn's `Q4_K` and `Q6_K` multiplies agree with Ollama on the attention, delta, and embedding matrices; the Probe reads formats, not agreement.
- Whether `BF16` activation rounding changes a decisive position against Ollama's `bf16` files.
- The headers of the `2b-bf16`, `4b-q8_0`, and `4b-bf16` blobs, and the tensor formats of the third-party 0.8B GGUF files.
- Whether Node 22's `RegExp` reads `(?i:…)`; the expanded form avoids the question.
- The Hugging Face modeling file's handling of the gated norm gain (inferred from the converter's `norm.weight` exclusion, `conversion/qwen.py:430`).
- The accumulation width of `ggml_vec_dot_f32` in llama.cpp's delta kernel (the convolution kernel's comment says that function sums in double precision, `ggml/src/ggml-cpu/ops.cpp:9983`; SIMD paths differ), which fixes how closely a single-precision TypeScript reference can match.
- The cost of the delta update on the calling thread: no measurement; the operation count per token is 4 passes of `128 × 128` per value head (0.8B: 18 layers × 16 heads = 288 heads; 4B: 24 layers × 32 heads = 768 heads).
- The sampling effect of `presence_penalty` 1.5 on a judge reading; the judge reads logits, not a sampled text.

## 11. The Hugging Face checkpoint

Read on 2026-11-19 from Hugging Face's `config.json`, the file tree, and `model.safetensors.index.json` for `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-0.8B-Base`. Nothing was run.

- **Model:** `Qwen3_5ForConditionalGeneration`, with `model_type` `qwen3_5` and text `qwen3_5_text`. Base and Instruct share the config.
- **Layers:** 24, in the pattern 3× Gated DeltaNet then 1× gated full attention. Full attention sits at layers 3, 7, 11, 15, 19, and 23.
- **Widths:** hidden 1024, intermediate 3584, vocabulary 248,320, with a tied output.
- **Full attention:**
  - 8 query heads and 2 key-value heads, at head size 256;
  - an output gate (`attn_output_gate`), and a q and k norm;
  - rotary on a quarter of each head (`partial_rotary_factor` 0.25), as interleaved mrope [11, 11, 10], with theta 1e7.
- **Gated DeltaNet:**
  - 16 query-key heads and 16 value heads, at 128;
  - a causal conv of kernel 4, `A_log`, `dt_bias`, and a gated norm;
  - `in_proj_{qkv,z,a,b}` and `out_proj`.
- **Files:**
  - BF16 weights, in one shard of 1.75 GB that `model.safetensors.index.json` maps;
  - tensors under `model.language_model.`, a vision tower under `model.visual.`, and a multi-token-prediction head under `mtp.`;
  - a `Split`-regex pre-tokenizer, which is a third shape for learn's tokenizer.
- **Rough cost against SmolLM2-135M:**
  - about 0.75 B text parameters, a quarter of them the embedding;
  - about 5 to 8 times the compute per token;
  - an estimate, not a reading, of 0.5 to 1 s per judge call at 75 tokens on 15 Node workers, by depth.
- **The fleet's tags:** `qwen3.5:2b-q4` and `qwen3.5:4b-q4` lead.

## 12. The forward, read against Ollama

A plain TypeScript forward of § 4, decoded to F32, read against Ollama on a dedicated CPU daemon on 2026-11-25. A position is decisive where Ollama's top two tokens are at least 1.0 nat apart.

- **It agrees at every decisive position:** 1,509 of 1,509 on four tiny files (dimension 32; a delta file, an attention file, the pattern of four, and one with fewer key heads than value heads) and 218 of 218 on `qwen3.5:0.8b-q8_0` over eight prompts. 255 of 256 of all its positions agree; the one that differs has Ollama's two leading tokens 0.098 nat apart.
- **The whole run equals the token-by-token run,** bit for bit, over every logit and state: 821 tokens a tiny file and 56 tokens of the real one.
- **Ten planted faults each disagree** on the tiny file that exercises them, beside an inert file that doesn't: the `1/√S` scale, the head norms, the delta's unit norms, the rotary on adjacent pairs and over the whole head, the query gate, the window shifted, `ssm_a`'s sign, `β`, the value heads grouped instead of tiled, and the gated norm's gain. The scale is nearly invisible, because the gated norm cancels it except through `ε`, so a test needs a value head with very small weights; grouping is readable only where value heads outnumber key heads, as in 4B.
- **The runner** is Ollama 0.40.18 over llama.cpp `b12651`, where § 4 was read at `b12177`. It stores attention keys and values at half precision and delta states at single precision. Rounding the cached keys and values to half precision closes the attention file's largest gap from 1.6e-2 to 3.7e-4 nat; the query and the sums stay single.
- **The real file's margins:** the largest gap on a shared alternative is 1.14 nat, on a chat prompt, with the top token agreeing. Half-precision caches don't close it, and rounding activations as `Q8_0` does didn't close it on the four prompts it was read on. Its cause is not established, so nothing here attributes it to quantization.
- **A file with one layer kind alone** stops the runner, so a one-kind file carries an inert layer of the other kind.
- **The tokenizer:** the `qwen35` expression over the file's metadata gives the runner's own ids on every prompt and on 34 of 34 awkward texts; a control without `\p{M}` gives 32.
- **A non-raw request** still renders a user turn on the real model, whatever its template, so every recording sends `raw: true`.
- **The delta update** at 0.8B's widths, one thread, a token's 18 layers: 35.8 ms in plain TypeScript, 1.99 ms in strict WebAssembly SIMD, and 1.59 ms relaxed. Single readings on a shared host, not solo.

## 13. Train's reading on the real file

`qwn-train` (`@orkestrel/train` `6bd2786`, tag `item-4-first-chunk-closed`, recorded in `guides/infer.md` § Deferred and limits) read once whether a head on Qwen3.5-0.8B's frozen features carries `reason`'s verdict to a domain it never saw, executed from the checkout's git-ignored probe folder on 2026-11-26.

- **The protocol,** written before any row: SHA-256 `52421aa07c7d857a29ee73c853747c8ab3970a07c5c0bc07d791f3fd85a48277`.
- **The rows,** sealed by digest before any feature existed (an order read from the files' times, the seal 1,508 s before the first feature file; no commit records it): SHA-256 `fbfc0683acd3b7df5fa342cde51c0edcb65b2a6c53f084b6abf5cde17a8c5105` over `rows.jsonl`. 600 rows, 596 distinct texts: 100 `met` and 100 `unmet` in each of `berth`, `loan`, and `shipment`, with `shipment` held out of every fit. The generator writes them from `@orkestrel/reason` 0.0.22 (`4d70ea8`), `@orkestrel/interpret` 0.0.28 (`4803f4f`) with its shipped general words and one glossary of five field labels per domain, and `seededRandom`; it calls no model, and the falsify round's lane A regenerated byte-equal rows from it. No hosted model wrote or labelled a row.
- **The reading** (`@orkestrel/train` `6bd2786`): depth 12 on the blob `889ea3b9…691f`, strict, 15 Node workers. The head, fitted on the 400 `berth` and `loan` rows in 5 folds over penalties 0.01 to 10, reads the 200 `shipment` rows at AUC 1.000 and accuracy 0.965; the shuffled-label control (seed 4201, 180 of 400 labels moved) reads AUC 0.8602. The difference is 0.1398, with a paired bootstrap 95% interval of 0.0878 to 0.1977 over 2,000 resamples (seed 4301).
- **The falsify round's re-read** (lane A, 2026-11-26): 26 sampled rows re-embedded on learn `962ea09` through the compiled kernels equal their stored features bit for bit; a refit with its own AUC and 1,000 resamples reads 0.1398, interval 0.0904 to 0.2012; and four more shuffle seeds keep the interval above 0, with lower bounds 0.2748, 0.2625, 0.8154, and 0.1608.
- **What it claims:** training works on this base. The task is easy by construction, and the reading claims nothing against another model.
