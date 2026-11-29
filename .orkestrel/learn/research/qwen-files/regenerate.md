# Qwen3.5-0.8B's projector and draft blobs: the script that fetched them

`fetch.ts` is the probe `s1-daemon` ran on 2026-11-28. It fetched the projector and draft layers of
Ollama's default `qwen3.5:0.8b` tag from the registry into the ignored `tmp/ref/qwen35/`, beside the
`q8_0` model blob already there. It is copied unchanged from `tmp/probes/s1-daemon/`, SHA-256
`89c992750eba3b5f08261c324271924b56c3bc14f1c0be6b02145721c6b282ac`. Run it from learn's root as its
header says, after copying it back to that folder.

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `projector.gguf` | 207,346,304 | `5ba2eb9bf28c5b5ff7a705f07bd9269f0f2dbd6cb2b4c46d5f98ed8d15d18883` |
| `draft.gguf` | 302,867,776 | `b0108ebdcf5adea94899909c0cd6c12565f079f819991e68e464cb2e69a5d93d` |

Both are layers of the registry's `qwen3.5:0.8b` manifest, config
`sha256:1226d1a5284ac9844d3cac42321227d361d4417af63515132495e5afaf9c2462`. The script checks each
file's size and digest against the manifest before it renames the file into place.
