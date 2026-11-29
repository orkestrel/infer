# s2-baseline: outcomes fixed before any run (drafted 2026-11-29, phase A)

Terms: a **ticket** is one command run through the shared execution lane. **Self time** is the time
a profile's samples sit in a function's own code. The **calling thread** is the thread that calls
the backbone and runs the work between kernel calls; a **kernel thread** is one of the 15 workers.
The **draft block** is the small second model that proposes tokens; `verify` is the forward that
checks them, 3 rows at a time. A **ratio** against Ollama reads as how many times slower learn is
(Ollama's rate over learn's rate; learn's time over Ollama's time). The **spread** is the lowest to
the highest of the paired readings. A **paired** reading divides two arms of one round.

No outcome here is a pass or a fail of a step 2 claim. The readings set factors and rank work.

## Ticket 1: rehearsal (`rehearsal.test.ts`)

| Outcome | Meaning |
| --- | --- |
| Green: the profile's origin is a loopback port other than 11434 and free, the executable exists, each model file has its size, every request fits learn's 512-token limit and the daemon's 2,048 context, every prefill prompt holds exactly 256 tokens, no two requests of a model share more than 8 leading tokens, and the judge state holds 128 tokens | The solo ticket's requests are well formed as far as no daemon can tell |
| Red on one of those | Repair the builder and rerun before any later ticket |
| Port 11453 held | Read the holder; stop no process this unit did not start |

Controls, each of which must be refused: a request past the token limit, the origin on port 11434,
an empty reading, a non-finite reading, and sides of unequal length. A control that is accepted
makes the rehearsal's checks no evidence.

Not read here: the daemon's replies, so a field Ollama rejects or ignores first shows in the solo
ticket's warm round.

## Tickets 2 and 3: profiles (`profile.ts forward`, `profile.ts judge`)

Each report holds four rankings: kernel threads with and without waiting, and the calling thread
under the backbone or judge frames and unrestricted. Waiting is the idle, program, and root frames,
the worker loop's own frame, and the host's `wait`.

| Outcome | Meaning |
| --- | --- |
| The calling thread's non-kernel work (normalize, add, quantize, gather, pool, state copies) is a large share of the forward | The tuning unit's candidates are on the calling thread, while the workers idle |
| The kernel threads' busy time sits mostly in one or two kernels (the `Q8_0` multiply, `attend`, `convolve`, `recur`) | The candidates are those kernels |
| The kernel threads wait for most of the window and the calling thread's share is small | The cost is dispatch and wake-up across 15 threads; the candidate is the sharing of work, and a worker count reading follows in the tuning unit |
| The judge's ranking differs from the forward's (pooling or readout ranks high) | The judge bar has its own candidates |
| No kernel thread's profile is written, because a terminated worker writes none (unverified either way) | The ticket exits 3. The probe changes how its workers end, reported as a post-result change |

Wasm frames are named from the kernel module's export section; a function the module does not
export keeps its index.

Controls. The ticket exits 3 unless it reads 15 kernel-thread profiles and 1 calling-thread
profile with time in both. A planted 500 ms busy function on the calling thread must rank in the
unrestricted table with at least 400 ms and must be absent from the table restricted to forward
frames.

## Ticket 4: the draft's prompt (`draft.test.ts`)

The arms are one `predict`, the `verify` rounds exactly as the drafted generation runs its prompt,
a second `predict`, and, on the short prompt, one `predict` per token. The cache is emptied before
each arm. Prompts: the sealed moon prompt, and a 256-token prompt for how the cost grows.

| Outcome (verify over predict, paired median and spread, against the identical sides' spread) | Meaning |
| --- | --- |
| Outside the identical sides' spread and above 1 | `verify` costs more than `predict`, by that ratio; running the draft's prompt in one forward is a ranked candidate, worth the difference in milliseconds on that prompt |
| Inside the spread | The prompt run does not explain the draft's cost; the candidate is dropped, and the cost lies in the steps or the draft block |
| Below 1 outside the spread | Suspect the instrument (cache not emptied, or order); rule nothing until explained |
| Top tokens differ between arms | The arms did not run the same forward; the timing is void and the difference is reported with the file and line |

Controls: the identical sides must read a spread that contains 1; the per-token arm must read
slower than one `predict` outside that spread. If either fails, the ticket's timing is unread. This
is an ordinary ticket, so the host load beside it is reported and limits the reading.

## Ticket 5: the pool (`pool.ts`)

Four requests of up to 32 greedy tokens. Arms, alternated over 2 rounds: one backbone on 15
workers in turn; two backbones on 8 and 7 workers on one calling thread; the same two, each on its
own calling thread (a second thread of one process). Resident bytes are the process's resident set
over the arm, which also holds the test runner's own growth.

| Outcome (tokens a second over the single backbone's) | Meaning |
| --- | --- |
| One calling thread at or below 1 (expected, unverified: the thread executor blocks its caller during each kernel call) | A pool on one thread gives no throughput; claim 13 must read responsiveness apart, or each lease needs its own calling thread |
| One calling thread above 1 in both rounds | A pool on one thread gains throughput |
| Two calling threads above 1 in both rounds | Two backbones beat one in throughput when each lease has its own thread, at the resident bytes read |
| Two calling threads at or below 1 | Splitting the workers loses; the pool buys concurrency, not throughput, and decision 1's table says so |
| The rounds disagree on the side of 1 | Unread for throughput; both are reported |
| Split tokens differ from the single backbone's | Reported against claim 13's equal tokens; the throughput still reads, with token counts |

Control: two requests forced at once onto one backbone must read as serial: their wall time over
the same two in turn is not below 1 by more than the rounds' spread of the single arm. A forced
ratio well below 1 means the harness reads overlap where none can exist, and the pool arms are
unread. A ratio above 1 is expected on a hybrid base, which forwards a whole sequence again when
generations interleave. The two-thread arm also reports the share of its window in which both sides
ran; a share near 0 means the sides ran in turn and the arm is unread.

## Ticket 6: the first reading, solo (`first.test.ts`)

Judge first: 3 repeats of 41 calls after 2 warm calls, each repeat a fresh load of the 0.8B file
alone, depth 12, 128 tokens, 15 workers. Then the daemon on the `qwen` study profile's port, its
store in this folder, CPU only; 5 read rounds after 1 warm round, arms reversed on odd rounds.
Readings per model: prefill rate at 256 tokens; decode rate after the first token and first-token
time on each sealed draft prompt (up to 48 tokens); for the 0.8B file also with the draft at 2
proposals, against Ollama without the draft and with it.

| Outcome | Meaning |
| --- | --- |
| Each ratio, median and spread | Claim 5's factors are set from it, with no pass or fail; first-token time is reported apart |
| Judge p50 in each repeat; the slowest is the reading | Claim 7's distance from 450 ms |
| Drafted over plain total time, per prompt | Claim 6's distance on this host |
| Drafted tokens differ from plain tokens | Reported against claim 6's equal tokens |
| Ollama's drafted arm reports no draft counts | Whether Ollama drafted is unverified; only the plain Ollama ratio is used |
| learn's and Ollama's prompt token counts differ | The ticket fails; the ratios of those rows are not used |
| A reply too short to give a rate | The reading refuses; the rows already written are kept and the prompt is reported unread |
| A model with `size_vram` above 0 | The unit stops and reports, per the brief |

Ollama's decode rate is its own `eval_count - 1` over `eval_duration`; its stream's rate is
recorded beside it. Ollama's prefill rate is `prompt_eval_count` over `prompt_eval_duration`, and
learn's is the tokens over one `predict`'s time, which includes the last row's logits. Ollama keeps
its default thread count; learn runs 15 workers.

Controls. Calibration: learn against learn (the same backbone, a second arm each round) must read a
paired ratio whose spread contains 1, for each model and measure; where it does not, that measure's
ratio is reported as unheld. A planted difference: SmolLM2 on 1 worker against 15 must read a
decode ratio above 1 with its whole spread above the calibration's. If it does not, the instrument
cannot see a difference and no ratio is used. The daemon must stop and its port read free.
