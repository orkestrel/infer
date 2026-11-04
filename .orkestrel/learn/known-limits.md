# Known limits of the reader

What `interpret` reads wrong or lets through, kept here rather than fixed, under the freeze in `plan.md` § Sequence (O33). Each row holds its example message, so a run can test it. M3 reads which of these cost decisions, and those come back with their numbers.

A row leaves this list when a fix lands after M3 shows it costs decisions, or when a later reader closes it. A new reading rule enters `interpret` before M3 only if it is a wrong decision reproduced through the whole model and it holds for a class of messages.

| Example message | What it does | Why it stays | Source |
| --- | --- | --- | --- |
| `116 panels, and each panel is 440 watts` | claims `panels: 440` | stopped by the design session, as depth tuned against sum recipes | `plan.md` D22 |
| `17 panels … though we first planned 31 panels` | holds 31 | the same stop | `plan.md` D22 |
| `amount 50000, and up` | claims 50000 | punctuation breaks the following-word test, which is pinned by one named test | `plan.md` D25 |
