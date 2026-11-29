# Claim 4's thinking replay: the script that rendered and proved it

`replay.test.ts` is `s1-think-read`'s probe of 2026-11-29, copied unchanged from
`tmp/probes/s1-think-read/`. It carries out arm A of Fable's ruling on the short `thinking` class
(`plan.md` § State, "Fable's ruling on the short class"). Copy it back to that folder to run it: its
imports are relative to it. No gate runs it.

| Mode | Did |
| --- | --- |
| `S1_MODE=render` | Rendered `tests/service/fixtures/thinking.json` from the supplement's 13 `parse` rows, `addenda-001` to `-012` and the joined reserve row `addenda-013`, opening no other row's result |
| `S1_MODE=verify` | Proved the replay equal to all 13 sealed results, its digest equal to `STUDY_QWEN35_THINKING_REPLAY`'s, and `STUDY_QWEN35_THINKING_JOURNAL` equal to the count journal's lines |
| `S1_MODE=trial` | Read learn's parse of the open row `addenda-open-001` alone, before the commit: equal to Ollama's, with both planted differences caught |

The replay's SHA-256 is `91b8c2fc4ae6c099b069ba346879e35821b6ef171b1cc7dbd54756b69dab5b77`, 315,338
bytes.

The script's SHA-256 as copied: `45d983ebabd432eafae58abcc4d2d0c572e53b47a3cb17942bf4f36ca55966ff`.
