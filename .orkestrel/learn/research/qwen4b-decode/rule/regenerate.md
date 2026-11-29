# The decoder rule: the probes that wrote it and rehearsed it on SmolLM2-135M-Instruct

The files here are `s1-decode-read`'s probes of 2026-11-29 (brief 1), copied unchanged from
`tmp/probes/s1-decode-read/`, with their outputs. They carry out unit 2 of Fable's decoder design
(`plan.md` § State, "Fable's design of the decoder check") up to its rehearsal. Copy them back to
that folder to run them: their imports are relative to it. No gate runs them.

| File | Holds |
| --- | --- |
| `rule.ts` | The nearest-level rule per format (`judgeDecodeSub`) and the kernel arm with its bound (`computeDecodeBound`) |
| `faults.ts` | The planted faults: a `Q4_K` nibble swap, a `Q5_0` nibble swap, a `Q6_K` `ql` swap, bit 14 of a `Q8_0` scale, and the 4B exponent flip in `blk.0.ssm_beta.weight` (`plantDecodeFlip`, unrun) |
| `files.ts` | The per-file read against the reference |
| `blocks.ts` | Hand-built blocks for the rule's controls |
| `controls.test.ts` | The rule's controls: both sides of the half-step bound, the end case per format, the zero-step count, the midpoint tie, the subnormal scale, and the refusals |
| `rehearse.test.ts` | The rehearsal over SmolLM2-135M-Instruct's three compressed files against its unquantized weights |
| `shapes.test.ts` | The kernel arm at each format and row width of the 4B file, on random blocks, reading that file's header alone |
| `price.json` | The 4B read's price: about 302 s in two tickets |
| `shapes.json`, `rehearsal-*.json` | Their outputs |

**The rehearsal** (ticket `s1-decode-read-46`): 0 failing elements in the three clean files, and
each planted fault failing in its planted block alone, at 26 to 226 times its bound; the kernel arm
within its bound on every row, and its control, a mismatched read, failing.

Each file's SHA-256 as copied:

- `blocks.ts`: `99ae897b9e364f9cb26bae602e50b9248351ec58e8ea58e06c4e862dc2f661e6`
- `controls.test.ts`: `1350468a8fe21e4b8e6ab355b50769c6dcda545d88a2297a621b470dfbe3581e`
- `faults.ts`: `e5b07f77d0f231c21494a26a143ea91e795fa733b9d308b3a390aea20de7b86d`
- `files.ts`: `e78b67d197985189097cc9913aabfed1ef1a1ca10b04cca480c1063a42edfdbc`
- `price.json`: `27521c35161fae7ff52ec69579f2798547a19de1e2c3152c3e6872747c0581e2`
- `rehearsal-135m-instruct-q4_K_M.json`: `84879f78d349fa4a86b0473dbab7cbc99926f701a9551b1d1d3693148393a3ce`
- `rehearsal-135m-instruct-q6_K.json`: `e411bbb2df35616f0ce67513695bd0475317d92d6dbf8ccd335d3f6c6b74ccf5`
- `rehearsal-135m-instruct-q8_0.json`: `8d44286d611c9583f256038207fa410a53847f7954185187158ebe5c7353e847`
- `rehearse.test.ts`: `fc8b4aa6d98926425efec67a524b77bea22b5211260254d25eaadc82eddc0d69`
- `rule.ts`: `1d907f1816f49222ba14ab22703010c3b61668abc1aa6f2d4d105c60b8fabccd`
- `shapes.json`: `3740a22f19d108fca2a30b103161679d238bbd1146f4d938dcd9e5842c507f98`
- `shapes.test.ts`: `ea3775e5babf7af3f08af1d1b364f2bfd9b4bdb205689822df0341e7252c6037`
