# The 4B reference: the scripts that fetched it, gated it, and read the miss on Ollama's side

The scripts here are `s1-decode-ref`'s probes of 2026-11-29, copied unchanged from
`tmp/probes/s1-decode-ref/`, with their outputs from `tmp/studies/s1-decode-ref/`. They carry out
unit 1 of Fable's decoder design (`plan.md` § State, "Fable's design of the decoder check"). No gate
runs them.

## Run one

Copy the scripts back to `tmp/probes/s1-decode-ref/`: their imports are relative to that folder, and
the store and miss probes read earlier outputs from `tmp/studies/s1-decode-ref/`. Run each from
learn's root through the execution lane, as its header says, with `STUDY_OLLAMA` naming the Ollama
binary for the store and miss probes, and `MISS_ARM=q4` or `MISS_ARM=bf16` for the miss probe.

## What each did

| File | Did |
| --- | --- |
| `fetch.ts` | Fetched the model layer of Ollama's `qwen3.5:4b-bf16` (`manifest.json`) in 32 byte ranges to `tmp/ref/qwen35-4b-bf16/model.gguf`, and proved its SHA-256, `bb5b8b1308515427ca45544a46ec828f7a5472a505f2e8c9e60f26ce665a4a4d` |
| `gate.test.ts` | The gate: every name of the `q4_K_M` file is in the reference, each holds the same dimensions, and the 177 `F32` tensors agree within one rounding unit (961,475 of 961,536 elements equal; 61 in `ssm_a` tensors one unit apart). Its three controls failed as they must |
| `gate.json` | Its output, every tensor's dimensions, formats, and largest difference |
| `blob.ts` | Read Node 22's `openAsBlob` reporting the 8,666,611,968-byte file as its size modulo 2^32 |
| `store.test.ts` | Built the dedicated store on port 11455 by streaming the file as the upload's body, and read the blob's digest back |
| `store.json` | Its output |
| `ports.ts` | The port check the store and miss probes import |
| `miss.test.ts` | The miss on Ollama's side: the method gate on the `q4_K_M` file and its shifted control, then the reference at `qwen4b-012` positions 0 to 3, classed by the committed rule |
| `q4.json`, `bf16.json` | Its outputs on the two files |

**The reading:** the method gate reproduces Ollama's recorded picks exactly at all four positions,
and its shifted control fails at positions 1 to 3. On the reference, Ollama picks a space and
backquote at position 2, the token learn picks in both kernel modes, with its top two 0.735 nat
apart: the committed **Turns** class.

## The tracked fixture

`convert.ts`, `s1-decode-read`'s brief 3 probe, wrote `tests/service/fixtures/decodeRows.json`
(SHA-256 `27ee2c548f94705347837892e03dcfd8c8b6648da06f75bf28e60c7b137df51c`) from
`read/rows-4b.jsonl`, each record unchanged, and with `--check` proves every record equal in order.
Run it from infer's root as `node .orkestrel/infer/research/qwen4b-decode/convert.ts --check`, after
pointing its `SOURCE` at the committed rows, which it already names. Its SHA-256 as copied:
`88982dbd79c07e2d5a40fbe730b7cbff34ec492e8a1b47616e0c074e9c9cffe1`.

Each file's SHA-256 as copied:

- `bf16.json`: `33d12ec53844eda261e389a0a03a04528e90dd6accdd8f9e6d8c858807f3cb3b`
- `blob.ts`: `09686d165a9b8d53b0194ad8938aa2f993fd58b7553b0563cd76236fbf4cc9dd`
- `fetch.ts`: `b4528f0714298fb62680bb987406b3003a3d0c74cb1efd4dbad841f7b9442b31`
- `gate.json`: `ce902cea48439b42c7176d96504d544536b1047a846f63e42a8b58f87fd8594c`
- `gate.test.ts`: `09a4f65cb24a4e39ece7e195d44f6552bd6fdd3b392b718581ab67b0e86515dc`
- `manifest.json`: `530cc2ae9e8592f2f134589c8373f4e88b724b2e02bd46bae12bc62fe99580b5`
- `miss.test.ts`: `c3b8c59750e2c6ed192614299ffeedbd807a55c4d8d1fd757e511471228a5e6b`
- `ports.ts`: `9119a4c07523039762bef7ad308b4722d774fcc3f0cf93799ee76b69d8e2eea5`
- `q4.json`: `a11366ec73bc1aa5949a7678756cee84f994f8c09e394eedd8b2b9c17b5a52ac`
- `store.json`: `ddd1aeb06640cb87f9f28da0d242598e03c51b204b27a803a7e6077a0db99474`
- `store.test.ts`: `8449f3c5804c2fb72dd6496f80580254c73d511edab8b15489d4502e2582494b`
