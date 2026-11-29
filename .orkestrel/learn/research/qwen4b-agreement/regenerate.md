# Qwen3.5-4B agreement set: the scripts that priced, drew, and sealed it

The five scripts in this folder are the probes `s1-seal` ran on 2026-11-28 to price trials on
`qwen3.5:4b-q4_K_M`, draw one fresh mixed stratum of 40 prompts, and seal it before learn answered
any of it. Each is copied unchanged from `tmp/probes/s1-seal/`, so the committed set can be
regenerated after that folder is removed. No gate runs them.

## Run one

1. Copy the script back to `tmp/probes/s1-seal/`: its imports are relative to that folder.
   `draw.test.ts` also reads `research/qwen-agreement/oracle/prompts.ts` from this record.
2. Run its header's command from learn's root through the execution lane, with the environment
   variables its header lists. The store setup and the recorder also need `STUDY_OLLAMA`, the Ollama
   binary, and the 4B file at `tmp/ref/qwen35-4b/model.gguf` (SHA-256
   `a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50`, the model layer of the
   `qwen3.5:4b-q4_K_M` tag in Ollama's store).

## What each did

| Script | Did |
| --- | --- |
| `file.test.ts` | Read the file's digest, its tensor formats from a header prefix, both planted faults on the file's own bytes, and Node 22's refusal to read a file past 2 GiB in one call. It writes nothing. |
| `prepare.test.ts` | Built the dedicated store the `qwen4b` profile pins, uploading the file as a file-backed blob, and read the inventory digest `a8edc0cbbad0e52df2e5a0f221176c7d1adbd09715adee76ebdadaf4699b13c3`. |
| `record.test.ts` | Priced two trials (23.2 s at 54 prompt tokens, 21 of 32 positions decisive; 41.0 s at 1,713 tokens, 23 of 32). It records the set in resumable tickets under five minutes, and reads the floor with `QWB_MODE=summary`. |
| `draw.test.ts` | Drew the set from seed 20,261,128 through the tracked builders and wrote its 42 files: `studies/qwen4b/` and `studies/generation/scenarios/qwen4b-*.json`. |
| `seal.test.ts` | Read the set's three digests from its formatted files and ran `study check` over the set and one trial. It writes nothing. |

The set's digests (SHA-256): fixtures
`861fe053472bc0da8d3c7b909f9db60ba07e625d270f917b8af0bbc0f131e7bd`, rubric
`90669f66afc6c453b81c1d830357eeb377b4d837930d515c0b87b90742c13f05`, and scenarios with the rubric
`4096e80dd461c36c7b458faf7f17e91699abeb152f136b7214368befcab4aa3d`. `tests/setupStudy.ts` pins them,
and `tests/studies/qwen4b.test.ts` proves them.

`render.test.ts`, from `s1-agree4b`'s probe folder, merged the 40 sealed results into the replay
`tests/service/fixtures/qwen4b.json` (SHA-256
`08af09a5db4eb28725fa380a4b90691b83369340abe16ee22b222d28b4bab326`, 337,050 bytes) with
`QAB_MODE=render`, and proves it equal to every sealed result with `QAB_MODE=verify`.
`STUDY_QWEN4B_REPLAY` in `tests/setupStudy.ts` pins it. Run it from `tmp/probes/s1-agree4b/`.

## The miss's diagnostic and the replacement control

`s1-agree4b`'s brief 3, on 2026-11-29, ran two more probes from its own folder. Run them from
`tmp/probes/s1-agree4b/` as their headers say.

| File | Did |
| --- | --- |
| `diagnose.test.ts` | Fable's ruling A2: learn's own log-probabilities at `qwen4b-012`, positions 0 to 3, in the strict and the fast kernel modes, for Ollama's listed tokens and learn's top five. Its outcomes are written in its header and were fixed in the unit's report before it ran. |
| `diagnosis.json` | Its output. At position 2 both modes pick a space and backquote (token 1510), Ollama's third choice, with learn's top two 3.956 nats apart in the strict mode and 1.918 in the fast one. Positions 0, 1, and 3 agree in both modes. It reads the ruling's second outcome: confident wrong. |
| `identity.test.ts` | Computed the replacement control's identity, item 3's nibble swap over the 176 `Q4_K` tensors of the 4B file, by hashing each range with the swap applied in memory. It built no faulted copy and loaded no model. |
| `identity.json` | Its output, which `STUDY_QWEN4B_SWAP` in `tests/setupStudy.ts` pins. |

Each script's SHA-256 as copied:

- `diagnose.test.ts`: `41009f5f4223b68d929c7e064b9120f38d989b06f1898e3919a60837aa5b7e41`
- `identity.test.ts`: `4d4b1dccd6bdde8eadb5f8e413c816f80914d115b312533700e50d866619dc07`
- `render.test.ts`: `2ef99fb6b5ad8088dca2bbd9566f4c132d812137b267595f886a33b2ac3900c2`

- `draw.test.ts`: `6ff62d582ef5d61eac2c0fe8f8df56ed4e533a0abea71e4c2dbdb182127bebbb`
- `file.test.ts`: `17033761bf6b5eb5da9b4c65cd921cd308948a47a971bf746a8a4622ec7b6000`
- `prepare.test.ts`: `a7f72949f6fc456adfb4390ff560df1a3dfc57e46c33fa060f2ecac289a8aa5d`
- `record.test.ts`: `59258154652d009282f3dcb5c420f59c220d01e46657741b6cdcca99a4c4c831`
- `seal.test.ts`: `858ea985f57aa02906a5984c634a24da97bd77dd7ba352cee66e910588a25463`
