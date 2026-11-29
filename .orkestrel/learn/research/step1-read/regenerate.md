# Step 1's text readings: the scripts that wrote the replays and learn's rows

The two scripts here are `s1-read`'s probes of 2026-11-29, copied unchanged from
`tmp/probes/s1-read/`. Their imports are relative to that folder, so copy one back there to run it,
from learn's root, as its header says. No gate runs them.

| Script | Did |
| --- | --- |
| `replay.test.ts` | Merged each sealed set's results into a committed replay (`tests/service/fixtures/renders.json`, `replies.json`, `draft.json`, and `penalty.json`), and proves each equal to every sealed result |
| `rows.test.ts` | Ran learn's greedy runs on the 0.8B files in the fast mode for the draft and penalty sets, merged into `draftRows.json` and `penaltyRows.json`, whose digests `tests/setupStudy.ts` pinned before any score |

Each script's SHA-256 as copied:

- `replay.test.ts`: `f8ad5086dc03aa18d2b0f607e0001b8131c073bd7991715e25f5de4e56e3355b`
- `rows.test.ts`: `8563e213079c8f462b65f6374297cb008a6ae4ce21968856a3297dd2d5be9849`
