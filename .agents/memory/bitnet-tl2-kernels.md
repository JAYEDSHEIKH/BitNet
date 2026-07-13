---
name: bitnet.cpp TL2 kernel path (x86)
description: Why TL2 (x86 lookup-table kernel) was never functional out of the box in this bitnet.cpp fork, and what it actually requires to run.
---

TL2 needs three independent things to line up, and this repo's default tooling
silently fails at all three without erroring loudly:

1. **CMake flag was hardcoded off regardless of `--quant-type`.** `setup_env.py`
   passed `-DBITNET_X86_TL2=OFF` unconditionally on the cmake command line, so
   even `--quant-type tl2` never actually compiled the `GGML_BITNET_X86_TL2`
   code paths — only the kernel *header* got codegen'd, not the compile flag
   that gates it. Must explicitly pass `-DBITNET_X86_TL2=ON` when quant_type
   is tl2/tl1.
   **Why:** easy to miss because codegen + conversion both "succeed" and only
   the resulting binary silently falls back to generic paths.

2. **TL2 requires per-model kernel codegen**, not just a different GGUF
   quant type — `utils/codegen_tl2.py` bakes block-size params (BM/BK/bm)
   specific to a model's matrter dims directly into `include/bitnet-lut-kernels.h`
   (compiled source, not data). Switching models means regenerating and
   recompiling this header, or using `--use-pretuned` with a matching
   `preset_kernels/<model_name>/` entry if one exists.
   **Why:** this is a real workflow tradeoff — TL2 is not a drop-in runtime
   quant-type switch like I2_S is; treat it as a per-model build variant.

3. **`utils/convert-hf-to-gguf-bitnet.py` (vendored converter) only recognizes
   the older sentencepiece-tokenizer BitNet checkpoints** (`1bitLLM/*`,
   registered as `BitnetForCausalLM`, needs `tokenizer.model`). The newer
   official `microsoft/BitNet-b1.58-2B-4T` checkpoint uses
   `"BitNetForCausalLM"` (capital N) and ships only a fast `tokenizer.json`,
   no `tokenizer.model` — `set_vocab()` hardcodes sentencepiece extraction
   and throws `FileNotFoundError` on that model without the alias fix below.
   **How to apply:** register `"BitNetForCausalLM"` as an alias in
   `Model.register(...)` pointing at the same `BitnetModel` class to unblock
   architecture dispatch — but this only fixes the name-dispatch step, not
   the sentencepiece-only vocab assumption. For newer HF checkpoints that
   ship only `tokenizer.json`, use an older `1bitLLM/*`-style checkpoint
   (has `tokenizer.model`) instead, or extend `set_vocab()`.

Benchmarked (bitnet_b1_58-large, 700M, same model, both AVX512, same box):
TL2 eval throughput ~39-44 tok/s vs I2_S ~30-36 tok/s — consistently faster,
no crashes, but only tested on one small model with pretuned kernels.
