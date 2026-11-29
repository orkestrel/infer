# The presence set: the scripts that probed the penalty's yield, priced, drew, and sealed it

The scripts here are `s1-pen`'s probes of 2026-11-29, copied unchanged from `tmp/probes/s1-pen/`.
They carry out Fable's ruling E (`plan.md` § State), as the Orchestrator adapted it: a forced
penalty reading in a new sealed set, since the supplement was sealed. No gate runs them.

## Run one

Copy the scripts back to `tmp/probes/s1-pen/`: their imports are relative to that folder. Run each
test's header command from learn's root through the execution lane. The generator also reads
`studies/penalty/rubric.json` and `studies/generation/constants.ts`, and refuses to write while
`tmp/studies/presence/` exists.

## What each did

| File | Did |
| --- | --- |
| `yield.test.ts` | Counted, from Ollama's output in `tests/service/fixtures/penalty.json` alone, the decisive positions and those where the penalty changed Ollama's choice: 8 of 945 over every penalized row, 7 of 573 over the main rows |
| `yield.json` | Its output |
| `price.test.ts` | Priced two penalized rows on prompts no set holds, on a dedicated CPU-only daemon on port 11454: 2 moved of 124 decisive positions, 8.6 s |
| `price.json` | Its output |
| `sets.ts` | Holds the set's prompts, roles, rules, and the checks run before any write |
| `rows.ts` | Holds the request options and the priced prompts |
| `held.ts` | Finds a prompt an earlier declaration holds |
| `serve.ts` | Names the root and model, and served the pricing store on port 11454 |
| `generate.test.ts` | Wrote the set's 40 files, `studies/presence/` and `studies/qwen35/scenarios/presence-*.json`, and formatted them |
| `seal.test.ts` | Read the set's digests, strata, requests, rules, and driver admission, and ran `study check` |
| `mutate.md` | The mutation's edits: one byte in `presence-001.json` and one in the rubric, which failed the seal case and were restored |

The set's digests (SHA-256), which `STUDY_QWEN35_PRESENCE_SEALS` in `tests/setupStudy.ts` pins and
`tests/studies/qwen35.test.ts` proves: fixtures
`e2f4d9ead6907604ca8fc766f8904ed859a286491a3f2a923feb504ee32a3c5d`, rubric
`b734c5e6fd96904bdbc3422aa6f7f0518f451a6ed6064137660191952f37f06b`, and files
`2523b855d9ca1d3156c2194845c83481f3185ce9b5924fc0424472a15440fd13`.

## The recording, the replay, and the control from Ollama

`s1-pen`'s brief 2, on 2026-11-29, recorded the set and read its counts from Ollama alone. Copy
`record/recordPresence.test.ts` back to `tmp/probes/s1-sets/`, beside `serve.ts`, and the rest to
`tmp/probes/s1-pen/`.

| File | Did |
| --- | --- |
| `copy.ts` | Wrote the recorder's copy, adding the `presence` seal to its `SEALS` map |
| `record/recordPresence.test.ts` | Recorded the 38 rows on the `qwen35` profile's daemon on port 11453, and summarized them |
| `replay.test.ts` | Rendered `tests/service/fixtures/presence.json` (SHA-256 `266852ce6d9b5002cdcf3a1d4a1c703f688d022bc9e81c3773ec91e823781aa4`, 2,798,301 bytes) and proved it equal to all 38 sealed results |
| `count.test.ts` | Read the sealed `decisive`, `floor`, and `unpenalized` rules from the replay alone, under three readings of `presence-012` |
| `counts.json` | Its output: 1,470 decisive positions on the main rows, 1,445 of them unmoved (98.30%), no reserve row joined |
| `gap.test.ts` | Compared each row's entry bytes with its response |
| `unmapped.test.ts` | Listed the entries that map to no single id: one, at `presence-012` position 65 |

Each file's SHA-256 as copied:

- `copy.ts`: `24e9deb1f17cc6a248b159a01e35f52bef9ef972c78e4ddde026b7123345ebfb`
- `count.test.ts`: `48e5ce4ec5686fd9ab0282625c59a9a193637b67c3598e6f164d83e961f25a8e`
- `counts.json`: `c2bb1f9bf89e1d029c4c54506decd1997250d0e86a5d733a8c96832604330bc9`
- `gap.test.ts`: `9763c207a9421ea0e2b4b9833dfae6446a058bd0715e446b61dfee0e465ac00b`
- `record/recordPresence.test.ts`: `cf777b11dc6b52f403af707c14655ce612ce9045b94433c1f13f77d756c8a97e`
- `replay.test.ts`: `ef14471be174721c0aa9d2a05bfed4905f0a152b032324a29fdf6456f72609fa`, formatted after it last ran
- `unmapped.test.ts`: `65e45b74f8eb32792f374a7ef87b627b23673c0876c039666460895a6f9f80b7`

## Learn's forced rows

`s1-read`'s brief 3, on 2026-11-29, computed learn's picks on the 24 main rows with no comparison
with Ollama's tokens. The files under `learn/` are copied unchanged from `tmp/probes/s1-read/`; copy
them back there to run them. They ran against `tests/setupStudy.ts` before the Orchestrator folded
`loadStudyQwen35StrictBackbone` into `loadStudyQwen35Backbone(true)`.

| File | Did |
| --- | --- |
| `learn/presence.test.ts` | Ran learn forced in the strict mode on each row's prompt and Ollama's ids up to the row's cut, picking at the sealed penalty and at none (`S1_MODE=price`, `rows`, `merge`), into `tests/service/fixtures/presenceRows.json` (SHA-256 `1fdf1995e55443052817da4f0c528da72981eca1fd719749703b94a3954fc3d9`, 24 rows, 2,273 positions) |
| `learn/check.ts` | Merged, formatted, and hashed the rows, and ran the format, lint, and type checks |
| `learn/declare.ts` and `learn/blocks/` | Inserted the reading's lines into `tests/setupStudy.ts` at their anchors, in lane tickets |
| `learn/evidence.ts` | Wrote the unit's diffs and digests |

Each file's SHA-256 as copied:

- `learn/blocks/helpers.txt`: `2ed746a3d64ad35275ed536c471aa955ad46536c2ae02f49f8a621cf19b38f18`
- `learn/blocks/reader.txt`: `52a6c5047cb53b07bf1433a615be56ae2d7acf0aa50f74389428c0ea2cb549b4`
- `learn/blocks/replay.txt`: `3a535e4fb1c7b05982b2c97315157ebaf3a3079111736407267856b4cf5b62e1`
- `learn/blocks/rows.txt`: `8728a9fbf7e72eb6caffa24d9b9185fc2889fc0e3a71f74fa24445a0172902b8`
- `learn/check.ts`: `5418a8d038d5e977250df4b321be86d64901beb45fb05f9ae19e25341306582b`
- `learn/declare.ts`: `9dde7621441eb0eebca9a7f9e38849d164c0876f7cfa87087d67fdb5b3ed06c1`
- `learn/evidence.ts`: `1499fc15bd275e18fd0fa4df6f6c9850a32bac8cae152548d85468473fa459a0`
- `learn/presence.test.ts`: `96b28f3eeb34931dcf57487b85e00335b4c799c821e9bc0ae458de9310436591`

The sealing files, by SHA-256 as copied:

- `generate.test.ts`: `6fbc4de1247b9e57783937b9e8fa326b2455efcd8925784c782def425f0e7e2d`
- `held.ts`: `45355884333798adf8a611cf4ed3ceaac91ab1194bcf8626f9e361898d383e02`
- `mutate.md`: `ca2932bfc7d8fc1de3b53025ebcbcbf663a695339e6b3d9a3564c2c1d496ace9`
- `price.json`: `cdb713cdb5028cd0cb2f9de4c14c68509fd2dd2bb8365bc7cc4180253f9de7f8`
- `price.test.ts`: `ba5a0499964cddd5d5022e8dbe017e298e125f504ef767f09e95ce4b864e3021`
- `rows.ts`: `5f8561dd1d4c2d66c2a153592650d1a72d793f13d6b58d05828ea139e33ebb26`
- `seal.test.ts`: `7d6824d434e6bce91bde58b3ddf092100cee0ec554f445c370a0674183d792df`
- `serve.ts`: `b7a4893e3fbd7534643ffb7816a0f4ffd0c78fe10b333072e5d25e3301e90815`
- `sets.ts`: `97872d107e6f501cd12925d50d52f55d5215b88a72dc968e5af8af677f24f1bb`
- `yield.json`: `884140f196be24f0ad3bb5484990fb5838fe60d5077c92af341937b448033f4c`
- `yield.test.ts`: `93c79f4a132afcea3d0c81561e8b91f6403fcb72cf7eb7a87029b1ec5a313742`
