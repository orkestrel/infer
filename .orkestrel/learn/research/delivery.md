# Delivering model files to a browser: how Hugging Face does it

Read on 2026-11-22, at the user's direction ("we need to consider how transformersjs does this, see how huggingface does this in the browser, only thing is they don't do gguf files but the strategy is what is important"), for `ROADMAP.md` item 5 (each host at full strength: the base file cached in the browser, model files served by byte range) and item 3's compression question.

## Transformers.js: pre-quantized variants, chosen per device and per module

- **Variants by data type.** "full-precision (`"fp32"`), half-precision (`"fp16"`), 8-bit (`"q8"`, `"int8"`, `"uint8"`), and 4-bit (`"q4"`, `"bnb4"`, `"q4f16"`)" (`https://huggingface.co/docs/transformers.js/guides/dtypes`). "The list of available quantizations depends on the model."
- **Chosen per module.** "Some encoder-decoder models, like Whisper or Florence-2, are extremely sensitive to quantization settings: especially of the encoder. For this reason, we added the ability to select per-module dtypes, which can be done by providing a mapping from module name to dtype." (same page)
- **Chosen by what exists.** The library "checks which ONNX files exist on the Hugging Face Hub for each dtype" (`ModelRegistry.get_available_dtypes(repoId)`, same page). A device is a load option: "setting `device: 'webgpu'` when loading a model" (`https://huggingface.co/docs/transformers.js/guides/webgpu`).
- **One file per variant, side by side.** SmolLM2-135M-Instruct's Hub repo (`https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct/tree/main/onnx`, read 2026-11-22) holds `model.onnx` (540,345,794 bytes, fp32), `model_fp16.onnx` (270,267,067), `model_int8.onnx` (137,147,867), `model_uint8.onnx` and `model_quantized.onnx` (137,147,981 each), `model_q4.onnx` (182,068,553), `model_q4f16.onnx` (117,691,126), and `model_bnb4.onnx` (175,434,623). For comparison, Ollama's GGUF files of the same model are 144,811,072 bytes (`q8_0`), 138,382,912 (`q6_K`), and 105,454,144 (`q4_K_M`), and learn's BF16 import is 270,814,720.

## Transformers.js: caching and fetching

- **Browser cache: the Cache API, not IndexedDB.** `useBrowserCache`: "Whether to use Cache API to cache models. By default, it is `true` if available." `cacheKey`: "Defaults to `transformers-cache`." IndexedDB isn't mentioned (`https://huggingface.co/docs/transformers.js/api/env`).
- **A pluggable cache.** `customCache` "must be an object that implements the `match` and `put` functions of the Web Cache API" (same page).
- **The runtime binaries are cached too.** `useWasmCache`: "Whether to pre-load and cache WASM binaries and the WASM factory (.mjs) for ONNX Runtime" (same page).
- **Shared across sites, experimentally.** `experimental_useCrossOriginStorage`: "Whether to use the Cross-Origin Storage API to cache model files across origins", default `false` (same page).
- **Node:** `useFSCache` caches files in `cacheDir` (same page).
- **Fetching is pluggable.** `remoteHost` "Defaults to the Hugging Face Hub"; `remotePathTemplate`; and `fetch`, "The fetch function to use. Defaults to `fetch`" (same page).

## The Hub's storage: compressed chunks that a browser never sees

- **Chunking.** Xet splits files into content-defined chunks of "approximately 64 KiB" (8 to 128 KiB) for deduplication (`https://huggingface.co/docs/xet/chunking`).
- **Compression per chunk.** A chunk's scheme is none, `LZ4`, or `ByteGrouping4LZ4`: "Byte grouping with 4-byte groups followed by LZ4 compression. Optimized for floating-point and other structured data where grouping bytes by position improves compression ratios" (`https://huggingface.co/docs/xet/xorb`). No page read gave a ratio on model weights.
- **A browser's download is plain bytes, by range.** A `Range: bytes=0-15` request for `https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/model.safetensors`, sent offering gzip, brotli, and zstd on 2026-11-22, answered `302 Found` to the `xet-bridge` CDN, then `206 Partial Content` with `content-length: 16` and `content-range: bytes 0-15/269060552`, and no `Content-Encoding`. The compressed chunks reach only clients that speak Xet's reconstruction protocol, which rebuilds files client-side (`https://huggingface.co/docs/xet/download-protocol`).

## General-purpose compression on GGUF files, measured

Measured on 2026-11-22 by `tmp/probes/cmp-compress/compress.ts` (lane ticket `cmp-compress`, exit 0, 172 s; journal `tmp/units/runs-cmp-compress.jsonl`), with Node 22's built-in `node:zlib` on the host's i7-10700, one thread. Each file was compressed and decompressed whole, and every round trip equaled the original byte for byte. Times are one run each, not medians.

| File | Bytes | gzip 6 | brotli 5, window 24 | zstd 3 | zstd 19 | Byte split, then zstd 3 |
| --- | --- | --- | --- | --- | --- | --- |
| Ollama's SmolLM2-135M `q4_K_M` | 105,454,144 | 3.3% | 3.0% | 3.2% | 3.4% | — |
| Ollama's SmolLM2-135M `q8_0` | 144,811,072 | 5.1% | 5.4% | 5.3% | 5.3% | — |
| Learn's SmolLM2-135M BF16 import | 270,814,720 | 21.9% | 22.1% | 22.1% | 23.1% | 28.9% |

Each cell is the share of bytes saved. The byte split puts every 2-byte value's low bytes first and its high bytes (the sign and exponent) after, as ZipNN-style schemes do; it ran only on the BF16 file.

**Times, in milliseconds (compress / decompress):**
- **zstd 3:** 240 / 113 on `q4_K_M`, 318 / 223 on `q8_0`, 621 / 477 on BF16.
- **zstd 19:** 21,974 / 130, 29,734 / 241, and 87,275 / 626: much slower to compress, for at most one more point.
- **gzip 6:** 2,230 / 336, 3,066 / 468, and 5,961 / 879.
- **brotli 5:** 810 / 222, 1,496 / 715, and 5,844 / 1,357.
- **The byte split with zstd 3:** 1,620 / 801 on BF16.

**What it says:** a compressed GGUF file is already near its entropy, so general-purpose compression saves 3 to 5% on it. A BF16 file saves about a fifth, and close to three tenths with the byte split. The 4-bit file is smaller than the BF16 file compressed any way measured here (105 MB against 193 MB).

## What it suggests for learn

- **Learn's byte-range reads work against the Hub as it serves files today:** plain bytes, `Accept-Ranges: bytes`, `206` answers.
- **Variant choice belongs to the consumer and the device,** as GGUF's tags already are (`q8_0`, `q6_K`, `q4_K_M`); a per-device default, such as a GPU path preferring 16-bit and a CPU path preferring 8- or 4-bit, is item 5's question.
- **The browser cache:** item 5 plans `@orkestrel/indexeddb`; transformers.js uses the Cache API, which stores a fetch `Response` as is. Item 5 weighs the two.
- **General-purpose compression** helps only as a storage or transfer layer: worth weighing for a BF16 file, and hardly for a compressed one (§ General-purpose compression on GGUF files, measured). `ROADMAP.md` item 5 lists it among its candidates.
