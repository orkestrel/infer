# Compressed GGUF formats: the facts item 3's design reads

> **Status note (2026-12-07):** Historical pre-item-3 reference. `Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`, `F16`, and `BF16` WASM SIMD and WebGPU kernels closed across `0.0.1`–`0.0.7`. Track B retains ARM NEON `Q6_K`/`Q8_0` repacking parity risk and additional GGUF types (`Q2_K`, `Q3_K`, `Q4_0`, `Q4_1`, `Q5_1`, `Q5_K`) until adopted.

Read on 2026-11-22 for `ROADMAP.md` item 3. Every source-code fact is quoted from llama.cpp at commit `8d60873dfb8619f2b5ed31adfbab07cccb40db5c` (`https://github.com/ggml-org/llama.cpp/tree/8d60873dfb8619f2b5ed31adfbab07cccb40db5c`), whose master head was dated 2026-11-22T11:40:10Z.

## The formats Ollama's files use

A header census of the local Ollama store (2026-11-22; the commit that adds this record carries the reading):

| File (Ollama tag) | `general.file_type` | Tensor formats |
| --- | --- | --- |
| `qwen3.5:2b-q4_K_M` | 15 (`Q4_K_M`) | Q4_K 174, Q6_K 21, F32 385, F16 148 (its vision tower) |
| `qwen3.5:4b-q4_K_M` | 15 | Q4_K 176, Q6_K 25, Q8_0 48 (`ssm_alpha`, `ssm_beta`), F32 177 |
| `gemma4:e2b-it-q4_K_M`, `gemma4:e4b-it-q4_K_M` | 15 | Q4_K, Q6_K, F32, and one BF16 |

In every file, `token_embd.weight` is Q6_K, and `blk.*.ffn_down.weight` is Q6_K in some layers and Q4_K in others. Item 3 therefore reads Q4_K, Q6_K, and Q8_0, beside the F32, F16, and BF16 learn reads today.

## Block layouts

From `ggml/src/ggml-common.h`:
- `#define QK_K 256` (line 89), `#define K_SCALE_SIZE 12` (line 90), `#define QK8_0 32` (line 251).
- **Q8_0** (lines 252–255), 34 bytes per 32 weights: `ggml_half d; // delta` and `int8_t qs[QK8_0]; // quants`.
- **Q4_K** (lines 327–337), 144 bytes per 256 weights: `ggml_half d; // super-block scale for quantized scales`, `ggml_half dmin; // super-block scale for quantized mins`, `uint8_t scales[K_SCALE_SIZE]; // scales and mins, quantized with 6 bits`, `uint8_t qs[QK_K/2]; // 4--bit quants`.
- **Q6_K** (lines 362–367), 210 bytes per 256 weights: `uint8_t ql[QK_K/2]; // quants, lower 4 bits`, `uint8_t qh[QK_K/4]; // quants, upper 2 bits`, `int8_t scales[QK_K/16]; // scales, quantized with 8 bits`, `ggml_half d; // super-block scale`.
- **Q8_K** (lines 371–375), the activation format for the K types: `float d; // delta`, `int8_t qs[QK_K]; // quants`, `int16_t bsums[QK_K/16]; // sum of quants in groups of 16`.

## Dequantization

From `ggml/src/ggml-quants.c`:
- **Q8_0** (`dequantize_row_q8_0`, lines 556–570): `y[i*qk + j] = x[i].qs[j]*d;`, with `d = GGML_FP16_TO_FP32(x[i].d)`.
- **Q4_K** (`dequantize_row_q4_K`, lines 1539–1561): each 64 weights take two 6-bit (scale, min) pairs from `get_scale_min_k4` (lines 889–896), then `*y++ = d1 * (q[l] & 0xF) - m1;` for the low nibbles and `*y++ = d2 * (q[l] >> 4) - m2;` for the high, where `d1 = d * sc` and `m1 = min * m`.
- **`get_scale_min_k4`:** `if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; } else { *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4); *m = (q[j+4] >> 4) | ((q[j-0] >> 6) << 4); }`.
- **Q6_K** (`dequantize_row_q6_K`, lines 1949–1978): each 128 weights rebuild 6-bit values from `ql` and `qh`, as in `(int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32`, then `y[l + 0] = d * sc[is + 0] * q1;`, with `is = l/16` and the 8-bit sub-block scales `sc`.

## How llama.cpp's CPU multiplies with them

- **The pairing** (`ggml/src/ggml-cpu/ggml-cpu.c`, `type_traits_cpu`): Q8_0 weights take `.vec_dot = ggml_vec_dot_q8_0_q8_0` with `.vec_dot_type = GGML_TYPE_Q8_0` (line 275); Q4_K takes `ggml_vec_dot_q4_K_q8_K` with `GGML_TYPE_Q8_K` (line 320); Q6_K takes `ggml_vec_dot_q6_K_q8_K` with `GGML_TYPE_Q8_K` (line 336).
- **The activations are quantized first** (`ggml_compute_forward_mul_mat`, lines 1313–1409): `const vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;`, then `if (src1->type != vec_dot_type)`, where "src1 is either packed from F32 into vec_dot_type", through that type's `from_float`.
- **Q8_0 activations** (`quantize_row_q8_0_ref`, `ggml-quants.c` lines 273–296): per 32 values, `const float d = amax / ((1 << 7) - 1);`, `y[i].d = GGML_FP32_TO_FP16(d);`, and `y[i].qs[j] = roundf(x0);`.
- **Q8_K activations** (`quantize_row_q8_K_ref`, lines 2784–2821): per 256 values, `const float iscale = -127.f/max;` where `max` is the signed value of largest magnitude, `y[i].qs[j] = MIN(127, v);` with `v = nearest_int(iscale*x[j])`, `y[i].d = 1/iscale;`, and `bsums` holding each 16-value group's sum.
- **What follows for agreement:** Ollama's logits on a compressed file carry the activation quantization's error as well as the weights'. A learn that dequantizes the weights and multiplies in F32 reads the same weights but different activations. The design round rules whether learn's agreement path mimics the activation quantization, and the reference implementations above are only the reference: the CPU's SIMD quantizers in llama.cpp's architecture folders may round differently.

## Why some tensors are Q6_K in a `Q4_K_M` file

From `src/llama-quant.cpp`:
- `use_more_bits` (line 528): `return i_layer < n_layers/8 || i_layer >= 7*n_layers/8 || (i_layer - n_layers/8)%3 == 2;`.
- `attn_v` under `Q4_K_M` (lines 674–675): `use_more_bits(qs.i_attention_wv, qs.n_attention_wv)) new_type = GGML_TYPE_Q6_K;`.
- `ffn_down` under `Q4_K_M` (lines 730–735): `if (use_more_bits(i_layer, n_layer)) new_type = GGML_TYPE_Q6_K;`.
- The default for `Q4_K_M` (line 988): `case LLAMA_FTYPE_MOSTLY_Q4_K_M: return GGML_TYPE_Q4_K;`.

## Ollama's SmolLM2 files

`https://ollama.com/library/smollm2/tags`, read 2026-11-22, lists for both `135m-instruct` and `360m-instruct`: `fp16`, `q2_K`, `q3_K_S`, `q3_K_M`, `q3_K_L`, `q4_0`, `q4_1`, `q4_K_S`, `q4_K_M`, `q5_0`, `q5_1`, `q5_K_S`, `q5_K_M`, `q6_K`, and `q8_0`. So item 3 can read agreement on Llama-family files in exactly the fleet's formats (`q8_0`, `q6_K`, `q4_K_M`) before Qwen3.5's architecture arrives in item 4.

## The quantizers Ollama 0.40.16 runs on this host

Read on 2026-11-22, before `cmp-types` fixes the quantizer's rounding. Ollama's tag `v0.40.16` (commit `d63b702609c4300a2ca07be2bdb0adb9834725e5`) vendors no ggml source; its `LLAMA_CPP_VERSION` file reads `b12177`, the llama.cpp release it builds. The files are llama.cpp at tag `b12177` (`https://github.com/ggml-org/llama.cpp/tree/b12177`), held in the checkout's reference scratch directory. Ollama's own patches to llama.cpp weren't read.
- **Q8_0 activations, for `Q8_0` and `Q5_0` weights** (`ggml/src/ggml-cpu/arch/x86/quants.c`, `quantize_row_q8_0`, lines 302–398, the `__AVX2__` branch): `const float d = maxScalar / 127.f;`, then `const float id = ( maxScalar != 0.0f ) ? 127.f / maxScalar : 0.0f;`, then `_mm256_round_ps( v0, _MM_ROUND_NEAREST )`. It rounds ties to even and scales by `127 / max`. The reference rounds ties away from zero (`roundf`) and scales by `1 / d`, so the two can differ at a tie and by one unit in the last place of the scale. The viability probe's quantizer matched the reference.
- **Q8_K activations, for `Q6_K` weights** (same file, lines 505–507): `quantize_row_q8_K` calls `quantize_row_q8_K_ref`. The reference is what runs.
- **Q8_K activations, for `Q4_K` weights:** on a host with AVX2, a `Q4_K` matrix whose row count is a multiple of 8 is repacked (`ggml/src/ggml-cpu/repack.cpp`, `ggml_repack_get_optimal_repack_type`, line 4930 on: `} else if (cur->type == GGML_TYPE_Q4_K) { if (ggml_cpu_has_avx2()) { if (cur->ne[1] % 8 == 0) { return &q4_K_8x8_q8_K;`). Its activations go through `ggml_quantize_mat_q8_K_4x8` (`ggml/src/ggml-cpu/arch/x86/repack.cpp`, lines 290 on): `iscale` is `127.f / maxScalar`, negated when the largest-magnitude value is positive, `y[i].d[row_iter] = maxScalar ? 1/iscale[row_iter] : 0`, and `_mm256_round_ps( v0, _MM_ROUND_NEAREST )`. That is the reference's arithmetic (`-127.f/max`, `1/iscale`, and `nearest_int`, which also rounds ties to even), except at an all-tiny block: the reference zeroes a block when `amax < 1e-30f`, this path only when the maximum is 0.
- **Not repacked on x86:** `Q6_K` and `Q8_0` repack only under NEON (the same function's `Q6_K` and `Q8_0` branches test `ggml_cpu_has_neon()`); `Q5_0` has no repack branch.
- **What follows:** to match Ollama's build on this host, learn's Q8_0 quantizer would round ties to even and scale by `127 / max`, while its Q8_K quantizer stays the reference's. Another host's build (ARM's NEON paths) may differ again. `cmp-types` rules which one learn's quantizers follow.

## Unknowns

- Whether Ollama's runner enables llama.cpp's repacked CPU buffers (its default), so that the `Q4_K` path above is the one it runs.
- Whether Ollama 0.40.16 runs a Llama-architecture model through ggml's CPU backend, and so through the kernels above. Item 2's agreement on the same file suggests a ggml path, but no source was read for it.
