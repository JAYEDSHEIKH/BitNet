# Build options

## AVX512 (`BITNET_ENABLE_AVX512`, default OFF)

`BITNET_ENABLE_AVX512` is a CMake option (default `OFF`) that turns on AVX512
codegen (`GGML_AVX512=ON`) for the I2_S/GEMM kernels. It's off by default
because baking AVX512 instructions into a binary makes it crash with
`Illegal instruction` on any CPU that doesn't support them — and unlike
AVX2, AVX512 support is not universal across x86_64 hardware still in use.

**This Replit build has it enabled**, because the sandbox's CPU (Intel Xeon
Platinum 8581C) supports full AVX512 including AVX512-VNNI. If you rebuild
for different/older/unknown x86 hardware, rebuild with it left at its
default `OFF` (or explicitly `-DBITNET_ENABLE_AVX512=OFF`) unless you've
confirmed the *deploy* target supports AVX512 — not just the machine you're
building on.

Enable it via `setup_env.py`:
```bash
python3 setup_env.py --quant-type i2_s --use-avx512
```
or directly via CMake:
```bash
cmake -B build -DBITNET_ENABLE_AVX512=ON ...
```

Does not touch the ARM/NEON path — this is x86-only, matching how
`GGML_AVX512` already behaves upstream in llama.cpp.

## Thread count

Neither `run_inference.py`/`run_inference_server.py` nor the underlying
`llama-cli`/`llama-server` binaries hardcode a thread count. If you don't
pass `-t`, llama.cpp's own default kicks in: `n_threads = -1` in
`common.h`'s `cpu_params`, which at runtime resolves to
`std::thread::hardware_concurrency()`-based detection (see
`common/common.cpp`). Pass `-t N` explicitly only if you want to override
that.
