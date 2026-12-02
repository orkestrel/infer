# Claim 5's alternatives: the generator and recorder of Ollama's chat replies with `top_logprobs`

`s1-gen-read`'s files of 2026-11-29, copied from `tmp/probes/s1-gen-read/` and
`tmp/studies/s1-gen-read/`. They carry out Fable's ruling `s1-gen-rule` (`plan.md` § State, "Claim
5's scoring run"). No gate runs them.

| File | Did |
| --- | --- |
| `generate.test.ts` | Wrote the 16 requests: each main chat row's sealed body, `images-031` to `-038` and `addenda-047` to `-054`, with `,"top_logprobs":5` added and no other byte changed, each checked byte for byte against its sealed body |
| `manifest.json` | The requests, their rows, and their digests |
| `record.test.ts` | Sent each request once to the `qwen35` profile's dedicated CPU daemon on port 11453, Ollama 0.40.19 at the profile's model digest with `size_vram` 0, rendered `tests/service/fixtures/alternatives.json` (SHA-256 `26289b42b88b1cc7659062319a36365fc8d7088fd1f9f3672be53ed0d9108685`, 16 rows), and proved it equal to every recorded reply |

`controls.test.ts`, from `s1-gen-read`'s brief 2, planted a fault into each of the amended gate's two
controls outside the test file and read each fail; it read no margin. It was moved here from
`tmp/probes/s1-gen-read/` so the probe project no longer collects it.

Each file's SHA-256 as committed:

- `controls.test.ts`: `ad1f8a691dd53237716ab9ed65d6086a7836b75568216191f3b9655a433c2457`

- `generate.test.ts`: `04b085f5e0050f71b3c15b895f3c9e3d4cd56643ea80fc6d8af7df300a7e59fb`
- `manifest.json`: `6eeb21c5e06f48b09698ac8354115c59ef1c215dadb95d77ed009a4a15afc462`
- `record.test.ts`: `6adcf508afa70f66b4ad81319b522a614809eeac785cf9d9124b7f7a34ad578e`
