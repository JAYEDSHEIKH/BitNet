---
name: Nix/Replit clang can't link C/C++
description: In this Replit/Nix container, system clang fails to link (missing Scrt1.o/crti.o/-lgcc), even though it compiles fine and cmake detects it as a working compiler.
---

When a C/C++ project's CMake configure step succeeds with clang but the actual build fails at the link stage with errors like `cannot find Scrt1.o`, `cannot find crti.o`, `cannot find -lgcc`, the clang toolchain installed via `installSystemDependencies` in this environment lacks properly wired CRT startup files.

**Why:** Observed with `installSystemDependencies({ packages: ["clang", ...] })` — clang 19 compiles a trivial `.c` file to a `.o` fine, but linking fails because its Nix closure doesn't include working glibc CRT objects the way the `gcc`/`g++` wrapper does.

**How to apply:** Before hardcoding a build to use clang (many upstream C/C++ projects default to it), probe it with a trivial compile+link (`echo 'int main(){}' > /tmp/t.c && clang /tmp/t.c -o /tmp/t`). If it fails, fall back to `gcc`/`g++` — they are pre-wired correctly in this environment and produce working binaries. Don't assume "clang is installed" means "clang can link here."
