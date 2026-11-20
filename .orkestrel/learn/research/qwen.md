# Qwen3.5-0.8B, read for `ROADMAP.md` item 4

Read on 2026-11-19 from Hugging Face's `config.json`, the file tree, and `model.safetensors.index.json` for `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-0.8B-Base`. Nothing was run.

- **Model:** `Qwen3_5ForConditionalGeneration`, with `model_type` `qwen3_5` and text `qwen3_5_text`. Base and Instruct share the config.
- **Layers:** 24, in the pattern 3× Gated DeltaNet then 1× gated full attention. Full attention sits at layers 3, 7, 11, 15, 19, and 23.
- **Widths:** hidden 1024, intermediate 3584, vocabulary 248,320, with a tied output.
- **Full attention:**
  - 8 query heads and 2 key-value heads, at head size 256;
  - an output gate (`attn_output_gate`), and a q and k norm;
  - rotary on a quarter of each head (`partial_rotary_factor` 0.25), as interleaved mrope [11, 11, 10], with theta 1e7.
- **Gated DeltaNet:**
  - 16 query-key heads and 16 value heads, at 128;
  - a causal conv of kernel 4, `A_log`, `dt_bias`, and a gated norm;
  - `in_proj_{qkv,z,a,b}` and `out_proj`.
- **Files:**
  - BF16 weights, in one shard of 1.75 GB that `model.safetensors.index.json` maps;
  - tensors under `model.language_model.`, a vision tower under `model.visual.`, and a multi-token-prediction head under `mtp.`;
  - a `Split`-regex pre-tokenizer, which is a third shape for learn's tokenizer.
- **Rough cost against SmolLM2-135M:**
  - about 0.75 B text parameters, a quarter of them the embedding;
  - about 5 to 8 times the compute per token;
  - an estimate, not a reading, of 0.5 to 1 s per judge call at 75 tokens on 15 Node workers, by depth.
- **The fleet's tags:** `qwen3.5:2b-q4` and `qwen3.5:4b-q4` lead.
