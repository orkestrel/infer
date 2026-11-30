# s2-read report (COMPLETE, through 12c: 12b collected no case and 12c is its corrected rerun)

A copy of the unit's report, `tmp/units/s2-read-report.md`, dated 2026-11-30, with every home path redacted to `<home>/`.

Tree: `main` at `3ed7c93`, clean (`git status --porcelain` empty) at every check before and after each ticket from 13b to 12b.
Host: Windows 11, Git Bash, NVIDIA GeForce GTX 1660 SUPER, Node 22 first on PATH, `STUDY_OLLAMA` set for every `service:ollama` ticket.

Resident processes, recorded and not stopped (the user's desktop app): `ollama app.exe` (PID 9536), `ollama.exe` (PID 11924), `ollama.exe` (PID 21500). No `llama-server` process resident. Checked again after 12b: all three still present.

Lane: each solo ticket ran alone (`lane.ts --status` showed no holder or light run before and after each). The host busy share and free memory are printed by the cases that report them (listed per ticket below).

Adapter: the kernels case prints `vendor nvidia, architecture turing, fallback false`. The other cases print no adapter line; no fallback message appears in any journal.

## Tickets

| # | Claim | Journal | Exit | Seconds | Collected | Outcome |
|---|---|---|---|---|---|---|
| 1 | 14 | `s2-read-1` | 0 | 6.1 | 7 passed (`page and server`) | pass, every row holds |
| 2 | 3 | `s2-read-2` | 0 | 8.2 | 0 (harness fault, not counted) | rerun as 2b |
| 2b | 3 | `s2-read-2b` | 0 | 91.4 | 1 (control subset on the graphics half) | pass |
| 3 | 3 | `s2-read-3` | 0 | 91.7 | 1 (planted exponent flip) | pass |
| 4 | 3 | `s2-read-4` | 0 | 8.0 | 0 (harness fault) | rerun as 4b |
| 4b | 3 | `s2-read-4b` | 0 | 232.0 | 1 (first half) | pass |
| 5 | 3 | `s2-read-5` | 0 | 8.1 | 0 (harness fault) | rerun as 5b |
| 5b | 3 | `s2-read-5b` | 0 | 231.1 | 1 (second half) | pass |
| 6 | 3 | `s2-read-6` | 0 | 8.0 | 0 (harness fault) | rerun as 6b |
| 6b | 3 | `s2-read-6b` | 0 | 12.1 | 1 (bar over both halves) | pass |
| 7 | 3 | `s2-read-7` | 0 | 8.0 | 0 (harness fault) | rerun as 7b |
| 7b | 3 | `s2-read-7b` | 1 | 70.6 | 1 (greedy reply, old instrument) | miss, admitted by the amendment as the instrument's asymmetry; recorded as read |
| 7c | 3 | `s2-read-greedy-6` | 0 | 70.7 | 1 (greedy reply, repaired instrument) | pass |
| 8 | 18 | `s2-read-8` | 0 | 43.6 | 3 (compressed page, q8_0, q6_K, q4_K_M) | pass |
| 9 | 6 | `s2-read-9` | 0 | 40.9 | 8 (`Drafter`) | pass, tokens and controls |
| 10 | 8 | `s2-read-10` | 0 | 55.5 | 30 (`LearnProvider`) | pass, 30 of 30 |
| 11 | 5 | `s2-read-11` (solo, cap 480) | 0 | 309.5 | 1 (Qwen3.5-0.8B q8_0) | pass; host busy 0.41 |
| 12 | 5 | `s2-read-12` (solo, cap 290) | 1 | 69.4 | 1 (SmolLM2-135M-Instruct q8_0) | REFUSED reading; host busy 0.37 |
| 13 | 5, first token | `s2-read-13` (solo) | 0 | not captured | 0 of 25 (selection matched none) | NOT READ: harness fault, did not start |
| 13b | 5, first token | `s2-read-13b` (solo, cap 290) | 0 | 65.3 | 1 (SmolLM2-135M-Instruct strict true speed) | pass |
| 14 | 7, calibration | `s2-read-14` (solo, cap 290) | 0 | 25.4 | 2 (both `the learn judge on SmolLM2-135M` cases) | pass |
| 15 | 7, CPU | `s2-read-15` (solo, cap 290) | 0 | 190.9 | 1 (Qwen judge) | observation, no bar |
| 16 | 7, CPU | `s2-read-16` (solo, cap 290) | 0 | 191.5 | 1 (Qwen judge) | observation, no bar |
| 17 | 7, CPU | `s2-read-17` (solo, cap 290) | 0 | 198.6 | 1 (Qwen judge) | observation, no bar |
| 18 | 7, page | `s2-read-18` (solo, cap 450) | 0 | 313.2 | 1 (harness judge page) | pass |
| 19 | 4 | `s2-read-19` (solo, cap 290) | 0 | 161.7 | 1 (graphics against 15 Web Workers) | miss inside the spread, on decode 2 |
| 20 | 18 | `s2-read-20` (solo, cap 290) | 1 | 12.2 | 1 (kernels page) | kernel row read; the case's own ordering assertion failed on two device rows (below) |
| 21 | 6, timing | `s2-read-21` (solo, cap 290) | 0 | 115.4 | 1 (draft timing) | pass, all three prompts |
| 22 | 8, first token | `s2-read-22` (solo, cap 450) | 0 | 339.3 | 1 (image first token) | miss outside the spread |
| 23 | 18, gate | `s2-read-23` (solo, cap 290) | 0 | 62.7 | 1 (q8_0 median rate) | pass |
| 24 | 18, gate | `s2-read-24` (solo, cap 290) | 0 | 64.0 | 1 (q6_K median rate) | pass |
| 25 | 18, gate | `s2-read-25` (solo, cap 290) | 0 | 64.9 | 1 (q4_K_M median rate) | pass |
| 12b | 5 | `s2-read-12b` (solo, cap 290) | 0 | 7.9 | 0 of 25 (all skipped) | selection fault, not counted; reran as 12c |
| 12c | 5 | `s2-read-12c` (solo, cap 290) | 1 | 61.4 | 1 (line 410's SmolLM2-135M-Instruct q8_0 case, selection `reads SmolLM2-135M-Instruct q8_0 within 3 times Ollama`) | REFUSED reading: identical-sides band excludes 1 (third band); claim 5's SmolLM2 row reads unread |

## Printed numbers and rows

**Ticket 13b, claim 5 first-token (SmolLM2-135M-Instruct, strict true):** rate median 46.68 tokens/s (recorded 35.7); prefill at 1,024 tokens 3,459.6 ms (recorded 3,826); first token 136.4 ms (recorded 133.1). Pass: the rate and prefill sit within 0.8 of the recorded speeds, and the first token within 0.85. Adapter not printed.

**Ticket 14, claim 7 calibration (SmolLM2-135M-Instruct, seeded heads):** 75-token state at depth 18, median 83.7 ms (fastest 79.2, slowest 90.3 of 21). At the admitted limit of 128 tokens, depth 18: p50 131.3 ms (p90 148.8, p99 186.0, fastest 124.9, slowest 206.1 of 101; recorded beside 140.8 ms). Both cases pass.

**Tickets 15, 16, 17, claim 7 CPU (Qwen3.5-0.8B q8_0, depth 12 and depth 24, p50 over 101 calls):**
- ticket 15: depth 12 p50 548.5 ms; depth 24 p50 1,096.7 ms
- ticket 16: depth 12 p50 558.0 ms; depth 24 p50 1,098.5 ms
- ticket 17: depth 12 p50 593.7 ms; depth 24 p50 1,195.0 ms

Slowest depth-12 p50 is 593.7 ms, recorded beside 616 and 553.5 ms. No bar. Every depth-24 p50 is above 450 ms and above its depth-12 p50.

**Ticket 18, claim 7 page (graphics half, depth 12 and depth 24):** depth 12 p50s 160.8, 158.7, 159.9 ms (slowest 160.8, at or under 450 ms: pass). Depth 24 p50s 316.8, 316.1, 317.6 ms (above the slowest depth-12 p50: control holds). Pass.

**Ticket 19, claim 4 (graphics against 15 Web Workers, medians with lowest and highest of 5 rounds):**
- prefill: graphics 2.304 (2.026, 3.155); identical sides 1.461 (0.694, 1.489). Graphics median above identical highest: pass.
- decode 0: graphics 1.253 (1.034, 1.441); identical 0.998 (0.879, 1.118). Pass.
- decode 1: graphics 1.199 (1.075, 1.279); identical 1.042 (0.913, 1.121). Pass.
- decode 2: graphics 1.231 (1.099, 1.596); identical 0.964 (0.840, 1.235). Graphics median 1.2312 is under identical highest 1.2349 and above identical lowest 0.8398: **miss inside the spread**.

Claim 4 is not met as written; it stops and goes to the Orchestrator. Identical-sides band holding 1 is asserted by the case, which passed.

**Ticket 20, claim 18 kernels (ms per multiply, median; the case's assertion failed):**
- CPU, 1 token then 64 tokens: Q8_0 0.035 / 0.255; F32 0.015 / 0.130; Q5_0 0.020 / 0.295; F32 0.005 / 0.130; Q4_K 0.050 / 1.135; F32 0.050 / 0.980; Q6_K 0.070 / 1.345; F32 0.035 / 1.000. Every 64-token median is above its 1-token median.
- Graphics, 1 token then 64 tokens: F32 4.060 / **3.895** (64 under 1: fails); BF16 4.065 / 4.085; Q8_0 4.020 / 4.025; **Q5_0 4.035 / 4.010** (64 under 1: fails); Q4_K 3.950 / 3.990; Q6_K 3.480 / 4.000.

The case failed on `expected 3.894999995827675 to be greater than 4.060000002384186` at `tests/services/ollama/harness.test.ts:645`. Every row is present, so the kernel row reads per the outcomes (read), with the larger-count property failing on the two device rows named above, as the Orchestrator ruled. Not a refused reading: the adapter is hardware, no digest or VRAM refusal applies, and the cap did not end the ticket. Kernels hold no bar.

**Ticket 21, claim 6 timing (Qwen3.5-0.8B draft, fast mode, unsalted; drafted over plain median, lowest, highest; identical sides band):**
- moon: 0.960 (0.908, 1.054); identical 0.927 to 1.089; tokens equal. Pass.
- week: 0.863 (0.788, 0.869); identical 0.923 to 1.014; tokens equal. Pass.
- product: 0.927 (0.740, 0.980); identical 0.845 to 1.014; tokens equal. Pass.

Host busy share 0.591.

**Ticket 22, claim 8 first token (640 × 480 image, learn over Ollama, 5 rounds):** ratio median 11.703 (lowest 11.555, highest 12.034). Identical sides 0.990 (0.961 to 1.002): holds 1. Learn median 24,661 ms. Ollama by round, round 0 first: 3,574.3, 2,153.7, 2,048.5, 2,126.6, 2,121.9, 2,122.2 ms. Prompt counts equal in every round. Every round over 3: **miss outside the spread**. Observation: Ollama's round 0 is about 1.7 times its later rounds, the known limit recorded in the case. Host busy share 0.268.

**Tickets 23, 24, 25, claim 18 gates (median rate tokens/s against floor; lowest; highest):**
- q8_0: median 50.57 against floor 45; lowest 46.23, highest 53.63. Pass. Host busy 0.468, 105.3 GiB free.
- q6_K: median 52.61 against floor 51; lowest 45.08, highest 52.74. Pass. Host busy 0.476, 105.8 GiB free.
- q4_K_M: median 50.50 against floor 40; lowest 47.38, highest 50.51. Pass. Host busy 0.463, 106.0 GiB free.

**Ticket 12b:** the case collected 0 of 25; every case skipped (`Tests 25 skipped`, duration 6.61 s). The selection I sent was the one the brief table gives for ticket 12. It matched nothing: a selection fault, as the Orchestrator confirmed (ticket 12's journal records no command line). Not counted.

**Ticket 12c (rerun, corrected selection `reads SmolLM2-135M-Instruct q8_0 within 3 times Ollama`):** collected exactly 1 case, line 410's SmolLM2-135M-Instruct q8_0 case, which failed on its own assertion at `tests/services/ollama/generation.test.ts:420`: `expected [ true, true, false ] to strictly equal [ true, true, true ]`. That is the identical-sides check: the third band excludes 1, so this is a refused reading, not a miss. Printed numbers, all void as a reading: prefill median 2.831 (2.725, 3.105), at or under 3; decodes 3.264, 3.066, 3.191 (recorded; no bar); identical-sides medians 0.994, 0.993, and the third band's median not read here. Adapter not printed. Host busy and free memory are not printed in this case's journal. Duration 61.4 s; exit 1. Resident processes unchanged (9536, 11924, 21500); no `llama-server`.

**Earlier printed numbers** (tickets 1 to 12, unchanged from the partial report): claim 3 counts and shifts, claim 5 Qwen ratios (prefill 2.357; decodes 1.506, 1.548, 1.465; drafted 1.308, 1.434, 1.390; identical sides 1.005, 0.993, 1.000), claim 5 SmolLM2 refusal (identical-sides bands 0.953 to 0.984 and 0.945 to 1.048 and 0.922 to 0.965; the first and third exclude 1), claim 18 compressed-page tokens equal Node's strict tokens.

## Claim lines

- **Claim 14:** pass (ticket 1).
- **Claim 3:** pass. Tickets 2b, 3, 4b, 5b, 6b, 7c pass. Ticket 7b's miss is recorded as read and superseded by the amendment.
- **Claim 4:** miss inside the spread (ticket 19, decode 2). Goes to the Orchestrator.
- **Claim 5:** unread as written. Qwen3.5-0.8B: pass (ticket 11). SmolLM2-135M-Instruct: its prefill and decode row reads **unread**, because ticket 12 and its rerun 12c were both refused (identical-sides bands exclude 1; 12b collected no case). Ticket 13b's first-token reading passes.
- **Claim 6:** pass. Tokens pass (ticket 9), timing pass (ticket 21).
- **Claim 7:** pass on the page (ticket 18), calibration pass (ticket 14). CPU reading recorded with no bar (tickets 15 to 17).
- **Claim 8:** miss outside the spread on the first-token row (ticket 22). Goes to the user. The image path passes (ticket 10).
- **Claim 18:** the kernel row reads (ticket 20; two device rows fail the 64-over-1 ordering, as printed). Compressed-page tokens pass (ticket 8). Per-file speed gates pass (tickets 23 to 25).

## Stops and refusals

- **Refused:** ticket 12 (claim 5, SmolLM2 prefill): identical-sides bands excluding 1. Noted per the amendment; the window ran on.
- **Selection fault:** ticket 12b collected 0 of 25. Not counted; reran once as 12c with the Orchestrator's corrected selection.
- **Refused again:** ticket 12c (claim 5, SmolLM2 prefill): the third identical-sides band excludes 1. Claim 5's SmolLM2 row reads unread, a claim not read as written, for the Orchestrator.
- **Failed assertion, not refused:** ticket 20's kernel ordering, as above.
- **Equality misses:** none. Claim 3's tokens and greedy replies held (ticket 7c).
- **Miss outside the spread:** claim 8's first-token row (ticket 22). Its claim stops; the window ran on.
- **Miss inside the spread:** claim 4 (ticket 19).
- **Not started:** ticket 13 (run before the window, 0 collected; superseded by 13b).
