# Qwen3.5 agreement reading: the scripts that drew, recorded, and read it

The six scripts in this folder are the probes item 4's first chunk ran to draw the sealed Qwen3.5
set, record Ollama's replies to it, and compute learn's rows. Each is copied unchanged, on
2026-11-26, from the probe folder its header names, so the committed set, replay, and rows can be
regenerated after those folders are removed. No gate runs them.

## Run one

1. Copy the script to the folder its header's run line names, `tmp/probes/qwn-seal/` or
   `tmp/probes/qwn-agree/`: its imports are relative to that folder.
2. Run its header's command from learn's root through the execution lane, with the environment
   variables its header lists. The recorder also needs `STUDY_OLLAMA`, the Ollama binary.

## What each produced

| Script | Produced |
| --- | --- |
| `evidence.test.ts` | The sizing and planted-fault evidence read before the seal. It writes nothing. |
| `draw.test.ts` | The sealed set: `studies/generation/scenarios/qwen-*.json` and `studies/qwen/`, committed in `f9fca92` before any recording. |
| `seal.test.ts` | The set's three digests read from its files, and `study check` over the set and one trial. It writes nothing. |
| `record.test.ts` | Ollama's replies to all 310 trials, each a sealed result under the ignored `tmp/studies/qwen/`, in 34 resumable tickets of 108.9 minutes of trial time, on a dedicated CPU-only daemon. |
| `render.test.ts` | The replay `tests/service/fixtures/qwen.json`, SHA-256 `5cae890615a545cb28445413d821cec334765bf061d00373f95026839c59cd6c`, merged from the 310 sealed results; its `verify` mode proves the committed replay equal to every sealed result. Committed in `55533ad`. |
| `rows.test.ts` | Learn's forced rows over that replay, strict on 15 Node workers, in resumable pieces, merged to `tests/service/fixtures/qwenRows.json`, whose clean and flipped rows digests `tests/setupStudy.ts` pins. The rows took 1,033 s of reading. Committed in `55533ad`. |

Each script's SHA-256 as copied:

- `draw.test.ts`: `ad3f098dc72f35e3252dfdb7d481303461ed0abaf7084e5cad9e2b664ba5394d`
- `evidence.test.ts`: `2df947304f2fe3e912e9798ca382c1d2e6675621a9a500e9011cadef11727a77`
- `record.test.ts`: `446dc3e3433513f01f3138d74e3c525ac2dc3fc2f0b7b81781745aee48efe76f`
- `render.test.ts`: `f2aaf9033c22cded48ca6884c6ac28fb578db1290391b5e6f8239a26729595f5`
- `rows.test.ts`: `337cbe170586378ec093af4fbc70905f0944875c7d66217ba757036fb62fbafd`
- `seal.test.ts`: `38f85fe685405e17ad1165c2cfafc65a2d15b62f765f9f2d2d8310bad95d7279`

## The oracle's scripts

`oracle/` holds four scripts from the throwaway forward that ran before learn's code, copied
unchanged on 2026-11-28 from `tmp/probes/qwn-oracle/` before that folder went. `draw.test.ts` imports
`prompts.ts` from it, and `evidence.test.ts` reads the record `record.test.ts` writes with
`ORACLE_SET=real`. To run either, copy `oracle/` back to `tmp/probes/qwn-oracle/` first; to run the
recorder, copy it there too and run its header's command with `ORACLE_SET=real` and `STUDY_OLLAMA`.
`tiny.ts` builds the tiny files the recorder's `tiny` set reads, over learn's built `dist/`.

| Script | Holds or produced |
| --- | --- |
| `oracle/prompts.ts` | The comparison's raw prompts: the tiny files' texts, the real file's prose, code, digits, accented text, and fixed chat lines, and the tokenizer texts. |
| `oracle/record.test.ts` | Ollama's greedy replies with their log-probabilities, as `records/<set>.json`, on one dedicated CPU daemon; `real.json` is the record `evidence.test.ts` reads. |
| `oracle/serve.ts` | The daemon's wrapper, which runs `ollama serve` and keeps its log. |
| `oracle/tiny.ts` | The tiny `qwen35` files, as `files/<name>.gguf`. |

Each script's SHA-256 as copied:

- `oracle/prompts.ts`: `6aae304bc33ea66f92a2c09187a7d6f422df82bd76a16d363d7bfcdacd9b7d89`
- `oracle/record.test.ts`: `1e44e2fef2aa8a13b7d1abc3937215cb12d18144d330c3b413efc081cff4dee9`
- `oracle/serve.ts`: `19915e614f3e820248240760bb1436fe355db85fe340c5fb024f659f94a492f1`
- `oracle/tiny.ts`: `96a98a9febf1f5ffb7c4de13a8ceb12eb2bc80e37f5dcace85028ce7f7dfca75`

The recordings the replay came from stay under `tmp/studies/qwen/` until learn and train are
published. The replay's digest names the recording the tests read.
