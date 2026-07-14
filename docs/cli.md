# `bitnet` CLI

The `bitnet` binary is a thin subcommand dispatcher that wraps
`llama-cli` and `llama-server` (the inherited llama.cpp binaries) behind
a single, user-friendly interface.  End-users never need to touch Python,
raw llama flags, or build steps.

## Build

Build as part of the normal CMake configure step — the `bitnet` target is
included automatically when you build the project:

```bash
# Standard I2_S build (with AVX512 for this Replit box):
python3 setup_env.py --quant-type i2_s --use-avx512

# The bitnet binary lands alongside llama-cli / llama-server:
ls build/bin/bitnet
```

## Usage

```
bitnet run   <model> [prompt] [llama-cli flags...]
bitnet serve <model> [llama-server flags...]
bitnet pull  <name>
bitnet list
```

`<model>` is either:
- A **name** from `bitnet list` (e.g. `bitnet-2b-4t`, alias `2b`) — the
  model is resolved from the cache and pulled automatically if absent.
- A **file path** to a `.gguf` file — passed directly without any manifest
  lookup.

### Examples

```bash
# One-command inference (auto-pulls model on first run):
build/bin/bitnet run 2b "What is the capital of France?"

# Chat mode (-cnv is passed through to llama-cli):
build/bin/bitnet run 2b -cnv

# Use an explicit file path instead of a manifest name:
build/bin/bitnet run models/bitnet_b1_58-3B/ggml-model-i2_s.gguf "Hello"

# Start a REST server on 127.0.0.1:8080:
build/bin/bitnet serve 2b

# Download a model without running it:
build/bin/bitnet pull bitnet-2b-4t

# See all known models and cache status:
build/bin/bitnet list
```

### Passing extra flags

Any flags after the model argument are forwarded verbatim to the
underlying binary.  A bare string (no leading `-`) before the first flag
is treated as the prompt:

```bash
# Equivalent: bitnet run 2b -p "Hello" -n 64 -t 4
build/bin/bitnet run 2b "Hello" -n 64 -t 4
```

## Model manifest (`models.json`)

`models.json` at the repo root lists known BitNet models with their
Hugging Face GGUF URLs and quantisation type.  `bitnet pull` downloads
from this manifest; `bitnet list` shows its contents.

To add a private or custom model, copy `models.json` to
`~/.bitnet/models.json` (takes priority) and add your entry:

```json
{
  "models": [
    {
      "name": "my-model",
      "aliases": ["mm"],
      "description": "My fine-tuned BitNet model",
      "quant": "i2_s",
      "gguf_url": "https://example.com/my-model.gguf",
      "tl2_preset_url": null
    }
  ]
}
```

## Cache directory

Downloaded models are stored in `~/.bitnet/models/` as
`<model-name>.gguf`.

## Design notes

- **No Python required at runtime.**  The dispatcher is pure C++17.
- **No inference reimplementation.**  `bitnet run` and `bitnet serve`
  call `execvp(2)` (Unix) / `_execvp` (Windows) to replace the current
  process with `llama-cli` / `llama-server`.  Signals, stdin/stdout, and
  exit codes pass through transparently.
- **TL2 note.** If a model in the manifest has a `tl2_preset_url` set, the
  CLI prints a notice but does not switch kernels at runtime — TL2 requires
  a separate per-model compile pass.  See `docs/codegen.md` and the
  `tl2-investigation` branch for details.
- **Thread count / AVX512.** The dispatcher inherits whatever the binary was
  compiled with.  It does not add or remove `-t` flags — see `docs/build.md`.
