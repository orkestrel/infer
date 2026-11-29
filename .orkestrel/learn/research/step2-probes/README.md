# Step 2's probes: outcomes fixed before each run

Each probe of `designs/both-hosts.md` § 4 writes its outcomes before any of its tickets runs
(`tmp/units/s2-probes-protocol.md`), and the Orchestrator commits them here first, so each outcome
is fixed before a result exists. A probe's readings are recorded here when it returns `PROBE-READ`.

| Probe | Outcomes | SHA-256 of the drafted file | Committed before |
| --- | --- | --- | --- |
| `s2-adapter` | `s2-adapter-outcomes.md` | `f9fbe7739a54bd49d9ce0f97410342c1f02b519593b28a24afb647339d78fb9b` | its first ticket |
| `s2-relay` | `s2-relay-outcomes.md` | `ccefd47d877421fd8f19dfbd0b6263d352b00cf0e7a254ae9fcdaa58026dc0fc` | its first ticket |
| `s2-yield` | `s2-yield-outcomes.md` | `ac0e8dfd6c33c3a0edba4d6f4c39ba6bb3383e2558bbdb3f78d011717f0b5fd2` | its first ticket; its ticket 3 runs as an ordinary ticket, since a price claims nothing |
| `s2-seam` | `s2-seam-outcomes.md` | `00b573f7f759c478ee6ea9a7b23942bc071860d7cd3f5cac1bc21a431039a037` | its first ticket; its timing ticket runs as an ordinary ticket, its timings read under shared load; risk 3's timing sits in `s2-unpack`, as the briefs place it |
