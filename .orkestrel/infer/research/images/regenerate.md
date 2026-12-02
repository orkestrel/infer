# Claim 5's image reading: the probes that rendered the replays, computed learn's rows, and wrote the pixel oracle's files

`s1-image-read`'s probes of 2026-11-29 (briefs 1 and 2), copied unchanged from
`tmp/probes/s1-image-read/`. Copy them back to that folder to run them: their imports are relative
to it. No gate runs them.

| File | Did |
| --- | --- |
| `price.test.ts`, `price.json` | Brief 1's price: each read image's prepared size and tokens, and the encoder's time; one image of `images-014`, `-015`, and `-036` prepares at 4,080 tokens |
| `replay.test.ts` | Rendered `tests/service/fixtures/images.json` and `tests/service/fixtures/jpeg.json` from the sealed results of each set's main rows and swap controls, and proved each equal to every sealed result |
| `rows.test.ts` | Computed learn's rows, `tests/service/fixtures/imagesRows.json` and `tests/service/fixtures/jpegRows.json`: prompt counts, forced next tokens in the strict mode on raw rows, and `createAgent` replies on main chat rows, with the three large-image rows written as waiting |
| `oracle.test.ts` | Wrote the pixel oracle's files under `tmp/studies/s1-image-read/oracle/`: learn's decoded and resized pixels as a PNG for each read raw row's image, a copy with one sample changed by one level, and each request with the images replaced; `oracle-manifest.json` lists them with their SHA-256 |
| `readers.test.ts` | Checked the new readers of `tests/setupStudy.ts` on planted inputs built from Ollama's replay alone |

**The pixel oracle's recording** (`s1-pixel-run`, 2026-11-29): `pixels.test.ts`, copied from
`tmp/probes/s1-pixel-run/record.test.ts` (it imports `../s1-sets/serve.ts`, so copy it back there),
sent each of the 91 requests as its file holds it to the `qwen35` profile's dedicated daemon on port
11453, Ollama 0.40.19 at the profile's model digest with `size_vram` 0, and wrote
`tests/service/fixtures/pixels.json` (SHA-256
`a4a57772ba6594da718adf9b9e353e672753d44c266e23b84a6931c0c0f86e42`, 91 rows) with no reply compared
with an original. Its SHA-256 as copied:
`483eb4e8805e3f75aef3232fa37f14eee390e122e374b2c2f26028758d674baa`.

**The rows on the routed encoder** (brief 3, 2026-11-29): `rows.test.ts` is replaced by its brief 3
form (SHA-256 `0400bd3a990e69468ea323139d5b46cde65203f2f5267501e24b68adcfd01852`), which selects the
large rows by `S1_ROWS=large`, runs them in long tickets, and caches under
`tmp/studies/s1-image-read/routed/`. `check.test.ts`
(`05df7418faa6b2c610556138eb3f1bce80262840f72666bb62f829e18f1773ca`) and `check-strict.json` and
`check-fast.json` hold the backbone at 4,167 rows and the placeholder forward over the 4,103-row
prompt in each mode; `moved.ts` (`76227a21ba774a112779dd260684375131bcc11e18996f3d6364217cf4553876`)
and `moved.json` the comparison with brief 2's rows, learn against learn; `finite.ts`
(`fbac2c8fa7e8f0664a3146e5bed227e788030d3a2e21acb45415a50124dbee7a`) the encodes' finiteness and
digest check.

**Regenerating the rows:** `rows.test.ts` caches by image and row, not by source. After a change to
the encoder, run it over an empty cache folder, or it returns the old rows and their digests match
without testing anything.

Each file's SHA-256 as copied:

- `oracle-manifest.json`: `37e422afad557f43c1800908da6ae60c23f9fdfe523ce6a356199f7bbed46f8b`
- `oracle.test.ts`: `51174bbaa76d883c3c34d8e8e61009aa8cb7d81d15d0c0f4c480e326c16d9e7e`
- `price.json`: `650246a40547672a989e98668c069dc3bbfb5888ae801a7c4629dcf413a493ae`
- `price.test.ts`: `ef64598c47bfa2cb196cecc58b1f1d37748ce5d7a6ddbc8fe36ead66cccb66ee`
- `readers.test.ts`: `62a9a071a7ef1a63c50e99d621b17cabafba1591fa6779719c1631283693b520`
- `replay.test.ts`: `a677b22147d6ecc25a559975b9596db17ed4a15b476927d89f1ce5e169484103`
- `rows.test.ts`: `f08de1baccfe2c10cf10f34251ccb448a4b5e89d618f5420f70b3441f5893191`
