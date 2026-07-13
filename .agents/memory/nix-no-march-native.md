---
name: Don't rely on -march=native in Nix/Replit sandboxes
description: -march=native is silently rejected in this environment (NIX_ENFORCE_NO_NATIVE), which breaks CMake/Makefile-based C/C++ builds that default to it for CPU-optimized kernels.
---

When a C/C++ project's build system (commonly CMake options like `GGML_NATIVE`, or a Makefile passing `-march=native` directly) tries to auto-detect and use the host CPU's full instruction set, the compiler silently drops the flag here: `warning: Skipping impure flag -march=native because NIX_ENFORCE_NO_NATIVE is set`. This can leave SIMD-dependent code half-configured (e.g. macros like `__AVX2__` never get defined even though the CPU supports it), causing confusing "undeclared identifier" build errors deep in vectorized code paths.

**Why:** Nix enforces reproducible builds and disallows flags that make the output depend on the exact build-machine CPU. This is also *correct* behavior to want anyway if the artifact might run on a different machine later (e.g. a deploy target with a different CPU than the dev sandbox).

**How to apply:** Instead of `-march=native` / `GGML_NATIVE=ON`, pass explicit, conservative ISA flags for the target architecture — e.g. on x86_64: `-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON` (safe baseline for any CPU since ~2013). Only enable narrower/newer extensions (AVX512, VNNI, etc.) behind an explicit opt-in flag the user sets after confirming their target CPU supports it — never auto-detect and bake them in.
