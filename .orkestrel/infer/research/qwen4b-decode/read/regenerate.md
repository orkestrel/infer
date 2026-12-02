# The decoder rule over the 4B file: the probes that read it and its planted faults

The files here are `s1-decode-read`'s probes of 2026-11-29 (brief 2), copied unchanged from
`tmp/probes/s1-decode-read/`, with their outputs. They read the committed rule (`../rule/`) over the
4B `q4_K_M` file against Ollama's `4b-bf16` file. Copy them back to that folder, beside the rule's
files, to run them: their imports are relative to it. No gate runs them.

| File | Did |
| --- | --- |
| `identity.test.ts` | Read both files' SHA-256, the committed rule's copies, and the gate before any block |
| `book.ts` | Holds the files' identity, the rows file, and the host reading |
| `drive.test.ts` | The resumable driver: each compressed tensor's two ranges, the committed `readDecodeTensor` and `readDecodeProduct`, one row a tensor appended to `rows-4b.jsonl` |
| `plant.ts`, `plant.test.ts` | The four 4B controls, planted in memory: a `Q4_K` nibble swap, a `Q6_K` `ql` swap, bit 14 of a `Q8_0` scale, and the exponent flip in `blk.0.ssm_beta.weight` |
| `verdict.ts` | Whether a control held: failing in its planted block or tensor alone |
| `outcome.test.ts` | The totals and the committed outcome row |
| `identity-4b.json`, `tickets-4b.jsonl`, `control-*.json`, `outcome-4b.json`, `rows-4b.jsonl` | Their outputs |

**The reading:** Clean. 0 failing elements of 4,204,789,760 over 249 compressed tensors, 249 of 249
kernel rows within their bound, and each control failing in its place alone.

Each file's SHA-256 as copied:

- `book.ts`: `f0d10de0134841f6ddff477993490228c63a58eab9279748ed66d6ae94e8b16c`
- `control-flip.json`: `df9f2276ab3b0f36033cfc233bbb5557ffc90ca3df32f41c3f89f555a8db083a`
- `control-nibble.json`: `8d60ff3ee385f1346bb851ab71d911d2f0cd72a90c4bf1fe9259c4b3bc309d22`
- `control-ql.json`: `cd623ee3c4bf1fd38f3b548d5685888f14d900b77cd146144c7850a71624fdc1`
- `control-scale.json`: `2fde074cfb5464cb88424bbd479cad011f87bb84482967124d19d2409d13e682`
- `drive.test.ts`: `f946565570c541124d9451ae41310a97bed02465374ece7e166169de30d147c0`
- `identity-4b.json`: `64c1d290828ffbe9213303bbb7c412ba0be80d47c5f48183d5f5f9f28ecb6054`
- `identity.test.ts`: `9a5b42fc0463fd04dc5c1f577d884464dadf7602ec0fa9b342c16bde4ffc9d23`
- `outcome-4b.json`: `688715f0f60f1aa31446f81418a7adab15d4e27d160c2ce7cc8c0ec31901ee60`
- `outcome.test.ts`: `984e28b5edf60072ef9312f94ecb1713ef632393a73d73086a4d2d03547f60d8`
- `plant.test.ts`: `b2cbdcc7252684296cc1fce954ef375e9e165dd6d6f5a98a6e3ed66403051b90`
- `plant.ts`: `01ffe672b372a8580a2e4b86f4885af9b923e4698bcbcfd3d24c668cf04b422b`
- `rows-4b.jsonl`: `27531f7bd9e0578f3567ffd94bfa615272583d3dacb53ff81af10559ffa4169d`
- `tickets-4b.jsonl`: `1ef0c6b330df8b081821282794c0d415c1aba01340be9b664e21d2f6357ff845`
- `verdict.ts`: `a13a83a4e5d08d2b01cff2b90c0536b91c0478fa13dd30cba44a1701f6482cb0`
