# Step 1's sealed sets: the scripts that wrote, sealed, and record them

The scripts in this folder are the probes `s1-sets` ran on 2026-11-28 to author step 1's sets for
claims 3 to 7 of `designs/qwen35-finish.md`: `renders`, `replies`, `images` (its PNG part), `draft`,
and `penalty`. Each is copied unchanged from `tmp/probes/s1-sets/`. Their imports are relative to that
folder, so copy a script back there to run it, from learn's root, as its header says.

The Orchestrator ran `generate.test.ts` again before the seal commit, then the format pass, and all
254 written files read byte-equal to the sealed ones.

| Script | Does |
| --- | --- |
| `sets.ts` | Holds every row's request, stratum, and role, and each set's rules |
| `png.ts` | Draws the pictures and writes their PNG layouts |
| `generate.test.ts` | Writes the set files: `studies/<set>/{study,rubric}.json` and `studies/qwen35/scenarios/` |
| `serve.ts` | Prepares the store and serves it with its log kept, for the draft's acceptance lines |
| `record.test.ts` | Records the sets in resumable tickets (`S1_MODE=record`), and reads them (`S1_MODE=summary`) |
| `seal.test.ts` | Reads the digests, runs `study check`, and rehearses against a protocol server |
| `read.test.ts` | Read the tag tokens and priced the model, on prompts no set holds |
| `penalty.test.ts` | Checked the penalty rule's premise: Ollama's reported log-probabilities carry no penalty |
| `mutate.md` | The unit's mutation edits, on two files it owns whole |

`tests/setupStudy.ts` pins the sets' digests as `STUDY_QWEN35_SEALS`, and
`tests/studies/qwen35.test.ts` proves them.

Each script's SHA-256 as copied:

- `sets.ts`: `4c0e14a201d3ce87a749fbc3a23e50d60921ee9b510c50e3c3b7769050848912`
- `png.ts`: `dbabdd158ace5ea15fcf33df5e618724efd0eabb3fc34f43cc0831402d1ffacb`
- `generate.test.ts`: `ac42759a1ab0db6846340a92ed52e6d285c0fa928dd3408e2329ab413412dfc9`
- `serve.ts`: `ec68ba009d6bbdfaee30f537741661763cb414622d0aa4f770056af5eeee546c`
- `record.test.ts`: `788ea5d1326d88a4cde292e1aab1e22b0d74a8f2429cb407105fc9fe0537b3bb`
- `seal.test.ts`: `7992cb0319e7e66f8d5905a022f07b6e642d0f6f1a388c796f54150cbe7fcd3e`
- `read.test.ts`: `526191d9d57da626793f2cfdb6334f4fa1fe62964ff877cddc4a8ff273e46473`
- `penalty.test.ts`: `792e081c03a6ea9f897a27fe0bbc582c0616c75b810573ca8b64ec8239271052`
- `mutate.md`: `e223a2eba14ad4de1f06b5059a1deb4137d0452146803558a36e79738b847e3f`
