# `reason` and `interpret` from typed state to text, read for learn and train

> **Status note (2026-12-07):** Historical `2026-11-25` SmolLM2 probe record. Faithful rewording (`train #2`/`Wave 3A`), `group` folds, `score`, `SchemaMask`, and `eval-b` head discrimination (`smollm2-head` `f1 0.9778` matching `tev1`) closed across `0.0.1`–`0.0.7`. Retains permanent `STOP` on concatenating `scanNumbers` features and zero-natural-row register trigger. (`@orkestrel/interpret` items excluded from Track B.)

Read on 2026-11-25, at the user's direction: "I want to take a look at it from the flipside and using it to generate text from the reason input from the reason package, which is more of what it was supposed to be … I want to see if there is a way to use that ability with both the reason and interpret package to improve both/either learn and/or train." Claude Fable 5.2 was consulted with the full packet, as the user asked.

Every evaluation set named here had been read before, so nothing in this file claims a gain. It chooses a design.

## What interpret's writing side does (`@orkestrel/interpret` 0.0.26)

- **One line per result.** A three-rule loan definition refused by its debt rule narrates as `unmet: 1 rule(s)`, where `reason`'s result holds each rule's state, its checks, and the values it read. The count is of met rules, so the line reads as one rule unmet.
- **Four refusals it misstates.** When `success` is false:
  - logical says `unread: 0 rule(s)` and names no field;
  - quantitative says `scored 10 across 1 group(s); failed: …`, a value `reason` says is no answer;
  - symbolic says `solved ` and nothing after it;
  - inferential ignores the depth-cap error and says `derived 1 fact(s)`.
- **No fleet consumer.** No package calls `narrate` or `describe` besides interpret. `qualifier` owns the per-premise statement (`Premise`, `checkToPremise`, `renderPremise`).

## The probe

Scripts and outputs are untracked: learn's narrate scratch probe directory (`generator.ts`, `voices.json`, the protocols, and the reworded files) and train's narrate scratch probe directory (`heads.ts` to `heads5.ts`, `reading.ts`, and outputs). Each round's protocol was written before its data.

- **The generator.** A `contract` shape of six flags is drawn under a seed; a `reason` definition of 18 rules maps the flags to one of 11 lines and one of 7 categories; and interpret's `Narrator.line` fills that line's template in one voice. The names, numbers, and instructions a sentence holds are drawn beside the subject and never enter `reason`, so its part is a table of flags to labels. A Sonnet lane wrote 35 templates each for seven lines and 16 each for the other four, blind to every row, label, and test.
- **The head.** SmolLM2-135M's frozen features at depth 18, the weighted 7-way category head of item 1, trained as the third and fourth heads of 2026-11-20 were. `A0` and `A1` reproduced those heads' digests bit for bit (`baa8eec8…` and `7b73947f…`).

| Arm | Register test, of 68 at 5 false | At 0.5 (kept, false) | Correction AUC | Endurance, of 12 at 12 false | At 0.5 (kept, false) | Correction AUC |
| --- | --- | --- | --- | --- | --- | --- |
| `A0`: base, 6,645 rows | 4 | 0, 0 | 0.657 | 4 | 2, 1 | 0.823 |
| `A2`: `A0` + 1,133 template rows | 2 | 0, 1 | 0.772 | 7 | 4, 3 | 0.875 |
| `C1`: `A0` + `A2`'s rows, labels shuffled | 1 | 0, 0 | 0.745 | 4 | 2, 1 | 0.848 |
| `A3`: `A0` + 4,000 template rows | 16 | 4, 1 | 0.884 | 6 | 4, 8 | 0.915 |
| `B1`: `A0` + 4,000, a record header on some | 18 | 18, 6 | 0.881 | 5 | 5, 10 | 0.920 |
| `G6`: `A0` + 600 template rows, a third corrections | 18 | 8, 3 | 0.837 | 9 | 6, 6 | 0.936 |
| `P6`: `A0` + 592 of those, reworded and checked | 22 | 8, 2 | 0.871 | 8 | 8, 7 | 0.970 |
| `K0`: `A0` + `P6`'s rows, labels shuffled | 0 | 0, 2 | 0.521 | 7 | 1, 1 | 0.913 |
| `A1`: `A0` + 1,133 drafted rows | 39 | 25, 1 | 0.903 | 7 | 7, 4 | 0.958 |
| `A4`: `A1` + 4,000 template rows | 41 | 40, 5 | 0.919 | 10 | 10, 12 | 0.966 |
| `B2`: `A1` + 4,000 with the header | 44 | 44, 8 | 0.923 | 9 | 10, 16 | 0.960 |
| `C2`: `A1` + 4,000, labels shuffled | 15 | 4, 0 | 0.805 | 5 | 1, 0 | 0.894 |
| `M2`: `A1` + 4,000 with the header, a quarter corrections | 37 | 46, 13 | 0.905 | 8 | 11, 31 | 0.969 |
| `H6`: `A1` + 600 template rows | 32 | 34, 6 | 0.900 | 9 | 8, 8 | 0.971 |
| `Q6`: `A1` + the 592 reworded | 37 | 33, 2 | 0.891 | 11 | 9, 6 | 0.991 |
| `K6`: `A1` + the 592, labels shuffled | 21 | 7, 2 | 0.741 | 8 | 3, 2 | 0.944 |
| `T1`: `A1` + nine features from `scanNumbers` | 37 | 23, 2 | 0.891 | 10 | 7, 4 | 0.980 |
| `T0`: `A1` + the nine features, shuffled | 38 | 25, 1 | 0.903 | 7 | 7, 3 | 0.952 |
| `tev1` | 53 | 59, 8 | 0.978 | 8 | 9, 20 | 0.905 |
| Mica | 60 | 32, 0 | 0.960 | 9 | 7, 7 | 0.987 |

**Intervals** on the AUC difference (paired bootstrap, 95%), register test then endurance:

| Difference | Register test | Endurance |
| --- | --- | --- |
| `P6` − `A0` | +0.214 (0.136 to 0.288) | +0.147 (0.043 to 0.283) |
| `P6` − `K0` | +0.350 (0.293 to 0.412) | +0.057 (0.006 to 0.119) |
| `P6` − `G6` | +0.034 (0.007 to 0.064) | +0.035 (−0.002 to 0.099) |
| `Q6` − `A1` | −0.012 (−0.041 to 0.016) | +0.033 (0.002 to 0.078) |
| `Q6` − `tev1` | −0.087 (−0.138 to −0.041) | +0.086 (−0.002 to 0.220) |

## The verdicts, by the rule each round fixed

1. **Round 1 failed.** `A2` kept 0 of 68 and `A3` 4 at 0.5, where the rule asked 10. `A4`'s 15 more corrections came with 4 more false ones, where the rule admitted 3. Its control (`A5`, not in the table) was badly built: labels shifted over rows sorted by label, not shuffled, so it taught "formal record means correction" and read 18 of 68. Rounds 2, 3, and 5 shuffled at random.
2. **Round 2 failed beside the drafted rows:** 2 and 5 more of 68 where the rule asked 7. Alone, `B1` passed.
3. **Round 3 failed both bars:** `P6` kept 4 more than `G6`, and `Q6` 5 more than `H6`, where the rule asked 7.
4. **Round 4 failed:** the typed features kept 37 against 39 without them and 38 shuffled.
5. **Round 5** added the missing control and the intervals, and decided nothing.

**What stands:**
- Where a head has no natural rows in a register, 592 generated and reworded rows, labelled by no model, move its ranking a long way, and the shuffled control shows the labels carry it.
- Beside 1,133 drafted rows, they add nothing the register test can show. A drafted row is worth more.
- No arm on frozen 135M features reaches `tev1` on the register test, which keeps the rare-class stop's reading: that gap waits for adapters or a larger decoder.
- A cutoff fixed at 0.5 hides ranking a head has: `A1` keeps 25 at 0.5 and 39 at 5 false. Train's law already has the caller pick the cutoff.

## The text readings

- **Read-back.** An exact check over digits held 991 of 1,000 narrated sentences and caught 300 of 300 planted changes of one number. It's a regular expression in the probe, not interpret: interpret's `scanNumbers` held every value in 979 and caught 298. Over 600 rewordings by Haiku, the digits and a substring match kept 592; its 8 refusals were all "19-day" for "19 days". Neither sees polarity, a swap of the old and new values, or whether a label survived the rewording.
- **Free generation.** SmolLM2-135M-Instruct, asked to say a two-number record in its own words, copied the record in 54 of 60 replies and lost or changed a number in 21.
- **Choosing.** It scored a well-formed sentence above the same sentence with three word swaps in 198 of 200 pairs, and matched a context's voice in 98 of 200, which is chance. Scoring one sentence took 0.76 s, because `predict` returns the last token's logits alone.

## The consultation (Claude Fable 5.2, read-only)

Its decisions, each checked against the source before this record:
- **The relation:** learn and train import none of `reason`, `interpret`, `qualifier`, or `rater`, and no package composes them. They meet through rows and text, and the tenet holds.
- **interpret:** repair the four refusals on its own visit; build no account of evidence, voices, or read-back until something consumes one. The evidence statement belongs to `reason`, as a name transfer from `qualifier`, and never to interpret.
- **train:** generated rows enter nothing before item 2. There they earn one priced arm of its sealed read, in a list that joins every fit and no held fold, beside an arm on the existing rows and a shuffled control. A row `group` for folds is decided at item 2 on recorded conversations.
- **learn:** `score` and a closed-choice sampler wait for a consumer. `GenerationOptions.sampler` is already a seam a consumer can fill; `LearnProvider` builds its own sampler.
- **The idea the packet missed:** train item 2 has no named task for its generation adapter. Make it faithful rewording: `reason` and `interpret` write unlimited record-and-sentence pairs at no labelling cost, the score is mechanical (every value kept, text not copied), and the base model fails it today (54 of 60 copied, 21 of 60 lost a number).

## Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Generated rows for a decision head | Dropped while natural rows exist for the register | Train item 2's sealed read, as one arm; or a register with no natural rows |
| Typed features beside frozen ones | Dropped (round 4) | None named |
| Free rewording by SmolLM2-135M | Dropped (54 of 60 copied) | The headroom reading after item 4, or an adapter |
