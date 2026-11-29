# Claim 6's timing solo: the probe that read the draft block's speed

`s1-draft-time`'s probe of 2026-11-29, copied unchanged from `tmp/probes/s1-draft-time/`, with its
readings. Copy it back to that folder to run it: its folder constant and one relative import name
it. No gate runs it.

| File | Did |
| --- | --- |
| `speed.test.ts` | On Qwen3.5-0.8B's `q8_0` file and its draft file, the fast mode, 15 Node workers, limit 256, draft count 2, greedy, a cap of 48 tokens: the draft unit's three chat-rendered prompts, each arm generated 3 times in alternating order after one warm run of each, the medians taken, and each draft run's tokens checked equal to the run without it |
| `speed-1.json` | The rehearsal's reading, an ordinary ticket, one run of each arm a prompt |
| `speed-3.json` | The solo's reading, one `--solo` ticket of 63.6 s |

**The reading** (the solo): with the draft, 1.184 times the time without it on "three facts about
the moon" (26 of 40 draft tokens accepted), 0.994 on "days of the week" (29 of 35), inside the
spread of the runs without it, and 1.350 on "12 times 12" (8 of 8). Every draft run's tokens equal
the run without it.

Each file's SHA-256 as copied:

- `speed-1.json`: `87d6e95cea931588ddc6efb0c440917d63ce3d990bbf960fc32633586707168b`
- `speed-3.json`: `a231bfa80c5326270b621b2fdb9acc3273b8d9c918514c972dc060e9a62ec730`
- `speed.test.ts`: `d7c436cbf0b0716e5428803a86fe58975b9b1753defdb153dc61314c7a900d21`
