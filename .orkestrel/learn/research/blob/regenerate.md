# The daemon's upload past 4 GiB: the probe and the mutations

`s1-blob`'s files of 2026-11-29, copied unchanged from `tmp/probes/s1-blob/`. The repair streams each
model file as the upload's body under its `Content-Length`, in place of Node 22's `openAsBlob`,
which reports a file past 4 GiB as its size modulo 2^32. No gate runs these.

| File | Did |
| --- | --- |
| `real.test.ts` | Ran the repaired `StudyGenerationDaemon` on Ollama 0.40.19 over the 8,666,611,968-byte `4b-bf16` file, in a scratch store it removes: `prepare` stored the blob at its full size and digest, a second `prepare` over the held blob resolved, and `start` read `size_vram` 0. Copy it back to `tmp/probes/s1-blob/` to run it; it writes about 8.6 GB under `tmp/studies/` while it runs, so it stays out of the probe folder otherwise |
| `mutation.md` | Restored the old `openAsBlob` call: the case `uploads a file past 4 GiB as the body at its whole size` failed, reading a declared length of 1,048,576 for a sparse file of 4,296,015,872 bytes |
| `settle.md` | Made the upload wait for the whole body beside the reply: the case `settles an upload on a reply that arrives before the body is read` failed by timeout |

Each file's SHA-256 as copied:

- `mutation.md`: `91e3f7cbae8eb60f092ddfe0df9b80a69488910533a7ccac2ca1db20d21697a0`
- `real.test.ts`: `55ef897e51d4473d40c47cc42352ddfaff06ce61b40b541de8414b276be5ebba`
- `settle.md`: `5cf41c494576db07296800ce6832c971f3602d53501dd3568826d9ca18dffebd`
