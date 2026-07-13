# bitnet.cpp (Microsoft BitNet)

## Overview
This is Microsoft's official `bitnet.cpp` inference framework for 1-bit LLMs (BitNet b1.58). It's already a native C++ project: a fork of `llama.cpp` (vendored as the `3rdparty/llama.cpp` git submodule) with BitNet-specific ternary-weight GEMM/GEMV kernels (`src/ggml-bitnet-mad.cpp`, `src/ggml-bitnet-lut.cpp`) plugged into ggml. Building it produces standard llama.cpp binaries — `llama-cli`, `llama-server`, `llama-bench`, `llama-quantize`, etc. — with **no Python required to run inference**. Python (`setup_env.py`, `run_inference.py`, `run_inference_server.py`, `utils/convert-*.py`) is only used to download/convert Hugging Face checkpoints to GGUF and to invoke the build; if you already have a `ggml-model-i2_s.gguf` file, you can run `llama-cli`/`llama-server` directly.

## Quickstart (verified working in this Replit container)
```bash
# 1. Init the llama.cpp submodule (only needed once)
git submodule update --init --recursive

# 2. Build (uses gcc/g++ + explicit AVX2/FMA flags — see "Environment quirks" below)
python3 setup_env.py --quant-type i2_s   # builds via CMake; will also try to download/convert a model if --hf-repo is passed

# 3. Get a model: either let setup_env.py download+convert one with --hf-repo,
#    or manually place a pre-quantized GGUF at models/<name>/ggml-model-i2_s.gguf
huggingface-cli download microsoft/BitNet-b1.58-2B-4T-gguf --local-dir models/BitNet-b1.58-2B-4T

# 4. Run inference directly against the compiled binary (no Python needed)
./build/bin/llama-cli -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf -p "Hello" -n 128 -t 2 -cnv
# or via the thin convenience wrapper (same thing, fewer flags to remember):
python3 run_inference.py -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf -p "Hello" -cnv

# Server (OpenAI-compatible-ish HTTP API), also a direct binary:
./build/bin/llama-server -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf -t 2
```
No workflow is configured to auto-start a server, since no model has been downloaded yet (multi-GB) and a CLI is one-shot/interactive by nature. If you want `llama-server` always running in the preview, download a model first and ask to set up a workflow for it.

## Environment quirks fixed for this Replit container
- `3rdparty/llama.cpp` is a git submodule and was **not** checked out on import — always run `git submodule update --init --recursive` first, or `setup_env.py`'s build step fails with "Cannot find source file bitnet-lut-kernels.h" / missing ggml sources.
- Installed `cmake`, `clang`, `ninja` via system dependencies (not present by default).
- This container's `clang` can't link (`Scrt1.o`/`crti.o` not found — its Nix closure doesn't include working CRT startup files), so `setup_env.py` now **probes clang and falls back to gcc/g++** automatically (`pick_compiler()` in `setup_env.py`). gcc/g++ (from the `replit-runtime-path` toolchain) build the whole project cleanly.
- `-march=native` is rejected here (`NIX_ENFORCE_NO_NATIVE`), and baking it in isn't safe anyway if the build machine differs from where the binary eventually runs. `setup_env.py` now passes explicit `-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON` (`isa_flags()`), which is a safe baseline for any x86_64 CPU from ~2013+. Pass `--use-avx512` only if you've confirmed the target CPU supports it.
- `include/bitnet-lut-kernels.h` must exist for **any** build (I2_S included) because `ggml-bitnet-lut.cpp` `#include`s it unconditionally — its contents are only active under `GGML_BITNET_ARM_TL1`/`GGML_BITNET_X86_TL2`. Previously `setup_env.py` always ran the TL1/TL2 codegen (which only knows 3 hardcoded model shapes) even for plain `--quant-type i2_s` builds, so it would crash with `NotImplementedError` for any other model. Fixed: i2_s builds now just write a placeholder header and skip codegen, so **any** GGUF model works with i2_s.

## Performance notes (if inference feels slow vs. llama.cpp)
BitNet's ternary I2_S kernel is a much newer, less-tuned kernel family than llama.cpp's mainline quant kernels (q4_0/q8_0 etc., tuned over years), so some gap is expected even though it's the same architecture. The repo already ships real (non-rewrite) levers to close it — use these before considering anything more drastic:
- **`--quant-type tl2` (x86) / `tl1` (ARM) with `--use-pretuned`**: swaps in lookup-table kernels with per-model autotuned tile sizes, for the 3 models with presets in `preset_kernels/` (`bitnet_b1_58-3B`, `bitnet_b1_58-large`, `Llama3-8B-1.58-100B-tokens`). See `src/README.md` for the measured speedups.
- **`utils/tune_gemm_config.py`**: autotunes tile sizes for a model shape not already in `preset_kernels/`.
- **`--quant-embd`**: quantizes embeddings to Q6_K, cutting memory traffic.
- **`include/gemm-config.h`**: manual `ROW_BLOCK_SIZE`/`COL_BLOCK_SIZE`/`PARALLEL_SIZE` tuning; current defaults already match the repo's own benchmarked-optimal config for x86.
A full from-scratch reimplementation (custom model loader, hand-rolled AVX2/NEON kernels, autotuner) was considered and explicitly rejected — it would duplicate this already-vectorized, already-integrated kernel path for uncertain gain.

## User preferences
- Wants a llama.cpp-style workflow: build once, drop a GGUF in the right folder, run one command — no Python required at runtime. Python is fine to keep as an offline/legacy tool for HF-checkpoint download+conversion only.
- Prefers fixing/using what's already there over rewriting, once shown the existing architecture already matches the goal.
