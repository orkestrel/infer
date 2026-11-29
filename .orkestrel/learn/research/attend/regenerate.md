# The vision attention on the threaded pass: the probes that bounded, priced, and compared it

`s1-attend`'s probes of 2026-11-29 (briefs 1 and 2), from the worktree `tmp/wt/s1-attend`, with the
review fixes' mutations and `s1-train`'s link script. Each file's absolute paths had the home
folder replaced by `<home>/` when copied, so a script runs only after that part is put back; the
readings are unchanged. The worktree and its base and control trees were removed after the fold
(`ac793b7`). No gate runs these.

| File | Did |
| --- | --- |
| `spread.test.ts`, `spread-tiny.json` | Read the base tree's spread on the tiny projectors, from which the rule written first set `B_tiny` at 9e-4: the base code alone read up to 8.710e-5 |
| `arms.test.ts` | Encoded the 33 read images in both modes on the base tree, the candidate, and the control tree |
| `control.ts` | Built the control tree: the worktree with the vision window one row short in `src/core/helpers.ts` alone |
| `aside.ts` | Set aside 11 files a mismatched filter wrote, which ticket 11 encoded again to equal digests |
| `compare.test.ts`, `compare-spread.json`, `compare-arms.json`, `compare-control.json`, `compare-arms-tensor640.json` | The comparisons: the base's strict-against-fast spread, from which `B_real` was set at 4e-3; the candidate within it on all 33 images in both modes (largest 2.694e-3); the control past it on each (smallest 0.1234) |
| `verdict.ts`, `verdict.md` | The per-image verdict |
| `price.test.ts`, `price.json` | The strict pricing: one block's attention at 16,320 patches 108.4 and 109.8 s; a 640 × 480 encode 154 s to 27 s |
| `price-fast.test.ts`, `price-fast.json` | One fast block at 16,320 patches, 107.4 s |
| `window.md`, `refusal.md` | The mutations: the window one row short, failing the exact and the compiled cases at their lines; the thread executor's refusals disabled, failing the refusal case |
| `index.patch.md` | The export list's one-line patch |
| `review-heads.md`, `review-share.md` | The review fixes' mutations: the thread executor's reference vision pass over `command.patches`, and a kernel share starting each patch at head 0, each failing its new case at its line |
| `train-link.ts` | `s1-train`'s link from its worktree's `tmp/ref` to the main checkout's, made and removed with `rmdir` |

Each file's SHA-256 as committed:

- `arms.test.ts`: `f3ac0603be9839b602115e163a4aa7edfcaf5c34f2c4f0a8ea0f3a0437441a44`
- `aside.ts`: `5d4b5aec5e7b54c1ca85d0172bc9dfe099081b560e6073260002f233f81da7d7`
- `compare-arms-tensor640.json`: `a9500d74f70eb8d070df706778c6e1610630e85cc1f2070c5ca561bb62a33730`
- `compare-arms.json`: `780a636ef272dfe1183c2dbfe124b95e6ecf79b5301a5623284a1112dbd558c5`
- `compare-control.json`: `e01619dec56ebec43a84e8af7b0758465d97fcaa461c049a5b3a5eeedf1b936e`
- `compare-spread.json`: `120942edd9fb2fd86bcd4b529a5cdfbcc26496f159b13f835290face8531b4d1`
- `compare.test.ts`: `22496a13eb4fb001eb84ac2a8107499cc09a9d88ab95e453d4562137c8bbf6f6`
- `control.ts`: `63e58537006aaf44680ce6a560806e2c039a6c6f18fa64f1bcda605122754289`
- `index.patch.md`: `d84e7f91f1962ef562cf765482da521cd9ab3397dbf45565533ce17b27f61dfd`
- `price-fast.json`: `201685565c0e180fb1991e63ef60b911e58deecffb648637b48bf880e5e398ae`
- `price-fast.test.ts`: `6df2479319b9fd84f6fc7e343972d0644c94e738a6f173951bc272c1a52ee8c2`
- `price.json`: `bc90de9cf2e0a8fb360f85f03bb23ff2540ba91c6894ff68ecbab4bc4d7931f5`
- `price.test.ts`: `3532ecb987a8fb1d7a71a90b77c3ad6135094d971390e547d9a8d534c27a82bc`
- `refusal.md`: `7811d2c8a620350403445fb978bce64b1333357d3fedc7319281f438d9c7ba8c`
- `review-heads.md`: `7522ad2c8a27746ab71cab8d14f3191e6c7901ec6426820dd2b7f7b80f65cbfd`
- `review-share.md`: `359c15d1149fe3b8ac138602bb5bcd266b9613a55f17b9f1986ad5fa38d5a290`
- `spread-tiny.json`: `44ff17631ec786c01ac779f197aedbe08f8c7a9824ceecc1670870efa253a92a`
- `spread.test.ts`: `12e3fed6057449e14517ece5a3034a0bfeb35816b99a87494c0ceef4f9c277a9`
- `train-link.ts`: `f2645288a82220c6893bfd96cc2093a45b20a0695e27b486c7b8ae9710929182`
- `verdict.md`: `5453ee51e6daa8a2175d6baa3df9c50883d3e37e87a5a4e794fc0adfb08653b1`
- `verdict.ts`: `7ba310e9a3e444287fa4510bbe715436a0d7545d5451c83b0ee47ef7aad3281c`
- `window.md`: `4c8d03ec095759c9d44584d39a074b601fb7996300078017811a99891ed134a8`
