# BitNet CLI

`bitnet` is a thin C++ dispatcher that wraps `llama-cli` with a clean two-command interface for running 1-bit LLMs.

## Commands

### `bitnet run`

```
bitnet run <model.gguf> [--state] [prompt words …]
```

| Form | Behaviour |
|---|---|
| `bitnet run model.gguf` | Interactive REPL — passes `-i` to `llama-cli` |
| `bitnet run model.gguf Hello world` | One-shot — joins words into `-p "Hello world"` |
| `bitnet run model.gguf --state …` | Same as above, plus live throughput display and a summary block |

**`--state` flag**

Forks `llama-cli` with a pipe so the dispatcher can track byte counts and wall time. During generation it prints a live `~X tok/s` counter on stderr. After the run it prints:

```
─────────────────────────────────────────────────────
 tokens generated : 312
 wall time        : 4.21 s
 throughput       : 74.1 tok/s
 threads          : 8
 kernel           : I2_S
─────────────────────────────────────────────────────
```

The kernel label (`I2_S`, `TL1`, or `TL2`) is baked in at compile time by `CMakeLists.txt`.

### `bitnet help`

Prints a usage summary.

## Installation (Ubuntu)

```bash
bash install.sh
```

The installer:
1. Checks for `git`, `cmake`, and `g++`
2. Detects AVX-512 support from `/proc/cpuinfo` and enables it automatically
3. Clones / updates the repo to `~/.bitnet/src`
4. Builds the binary with CMake
5. Symlinks it to `~/.local/bin/bitnet`

Prompt before any `sudo apt-get` call.

## Building manually

```bash
# Standard AVX2 build (recommended baseline)
python3 setup_env.py --quant-type i2_s

# Opt into AVX-512 (only if the CPU supports avx512f + avx512vnni)
python3 setup_env.py --quant-type i2_s --use-avx512
```

The `bitnet` binary is written to `build/bin/bitnet`.

## Quick start

```bash
# Interactive REPL
bitnet run ./models/my-model.gguf

# One-shot with throughput summary
bitnet run ./models/my-model.gguf --state "Explain 1-bit quantisation in one sentence"
```

## Model format

The model must be a local `.gguf` file quantised to the format expected by this build (typically `I2_S`). No network access or manifest lookup is performed at runtime.
