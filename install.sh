#!/usr/bin/env bash
# install.sh — BitNet CLI installer for Ubuntu
#
# What it does:
#   1. Checks for git, cmake, a C++ compiler; offers to apt-install if missing.
#   2. Clones (or updates) this repository.
#   3. Detects AVX512 support from /proc/cpuinfo; enables the build flag only
#      when avx512f AND avx512vnni are both present.
#   4. Builds a Release configuration (existing thread-default and kernel-flag
#      fixes are preserved — this script does not override them).
#   5. Symlinks build/bin/bitnet → ~/.local/bin/bitnet.
#   6. Prints a one-line reminder to add ~/.local/bin to PATH if needed.
#   7. Ends with a usage example.

set -euo pipefail

# ── Configuration ─────────────────────────────────────────────────────────────
REPO_URL="https://github.com/JAYEDSHEIKH/BitNet"
# NOTE: change to "main" once this cli-packaging branch is merged.
BRANCH="cli-packaging"
CLONE_DIR="${BITNET_SRC_DIR:-$HOME/.bitnet/src}"
INSTALL_DIR="${BITNET_BIN_DIR:-$HOME/.local/bin}"

# ── Colours ───────────────────────────────────────────────────────────────────
bold=$'\e[1m'; reset=$'\e[0m'; green=$'\e[32m'; yellow=$'\e[33m'; red=$'\e[31m'

info()  { echo "${bold}[bitnet]${reset} $*"; }
ok()    { echo "${green}[bitnet]${reset} $*"; }
warn()  { echo "${yellow}[bitnet]${reset} $*"; }
die()   { echo "${red}[bitnet] ERROR:${reset} $*" >&2; exit 1; }

# ── 1. Dependency check ───────────────────────────────────────────────────────
info "Checking dependencies..."

missing=()
command -v git    >/dev/null 2>&1 || missing+=("git")
command -v cmake  >/dev/null 2>&1 || missing+=("cmake")
{ command -v g++ >/dev/null 2>&1 || command -v clang++ >/dev/null 2>&1; } \
    || missing+=("build-essential")

if [ ${#missing[@]} -gt 0 ]; then
    warn "Missing packages: ${missing[*]}"
    echo ""
    read -rp "Install them now with 'sudo apt-get install'? [y/N] " answer
    if [[ ! "$answer" =~ ^[Yy]$ ]]; then
        die "Cannot continue without required packages."
    fi
    sudo apt-get update -qq
    sudo apt-get install -y git cmake build-essential
    ok "Dependencies installed."
else
    ok "All dependencies present."
fi

# ── 2. Clone or update ────────────────────────────────────────────────────────
if [ -d "$CLONE_DIR/.git" ]; then
    info "Updating existing clone at $CLONE_DIR ..."
    git -C "$CLONE_DIR" fetch --quiet origin
    git -C "$CLONE_DIR" checkout --quiet "$BRANCH"
    git -C "$CLONE_DIR" pull --quiet --ff-only
    ok "Repository updated."
else
    info "Cloning $REPO_URL (branch: $BRANCH) → $CLONE_DIR ..."
    mkdir -p "$(dirname "$CLONE_DIR")"
    git clone --branch "$BRANCH" --quiet "$REPO_URL" "$CLONE_DIR"
    ok "Repository cloned."
fi

cd "$CLONE_DIR"

# ── 3. AVX512 detection ───────────────────────────────────────────────────────
info "Checking CPU for AVX512 support..."
AVX512_CMAKE_FLAG=""
if grep -q "avx512f"    /proc/cpuinfo 2>/dev/null && \
   grep -q "avx512vnni" /proc/cpuinfo 2>/dev/null; then
    ok "avx512f + avx512vnni detected — will build with BITNET_ENABLE_AVX512=ON."
    AVX512_CMAKE_FLAG="-DBITNET_ENABLE_AVX512=ON"
else
    warn "AVX512 (or VNNI) not detected — building without it (safe default)."
    AVX512_CMAKE_FLAG="-DBITNET_ENABLE_AVX512=OFF"
fi

# ── 4. CMake configure + build ────────────────────────────────────────────────
info "Configuring build..."
cmake -B build -DCMAKE_BUILD_TYPE=Release "$AVX512_CMAKE_FLAG" \
    2>&1 | grep -v "^--" | grep -v "^$" || true

info "Building (this may take several minutes)..."
# Build: the dispatcher + the llama-cli inference binary.
# llama-server is included because the root CMakeLists.txt forces it on.
cmake --build build --target bitnet llama-cli -j"$(nproc)"
ok "Build complete."

# Verify the key binary is there
[ -f "build/bin/bitnet" ]   || die "build/bin/bitnet not found after build."
[ -f "build/bin/llama-cli" ] || die "build/bin/llama-cli not found after build."

# ── 5. Install symlink ────────────────────────────────────────────────────────
mkdir -p "$INSTALL_DIR"
ln -sf "$CLONE_DIR/build/bin/bitnet" "$INSTALL_DIR/bitnet"
ok "Symlinked: $INSTALL_DIR/bitnet → $CLONE_DIR/build/bin/bitnet"

# ── 6. PATH reminder ──────────────────────────────────────────────────────────
if ! echo "$PATH" | tr ':' '\n' | grep -qx "$INSTALL_DIR"; then
    warn "Add to PATH (not done automatically):"
    echo "    export PATH=\"\$HOME/.local/bin:\$PATH\""
    echo "  Add that line to ~/.bashrc or ~/.profile to make it permanent."
fi

# ── 7. Usage example ──────────────────────────────────────────────────────────
echo ""
ok "Installation complete!"
echo ""
echo "  Example:"
echo "    ${bold}bitnet run ~/models/yourmodel.gguf${reset}"
echo "    ${bold}bitnet run ~/models/yourmodel.gguf \"What is 2+2?\"${reset}"
echo "    ${bold}bitnet run ~/models/yourmodel.gguf --state \"Explain quantum computing\"${reset}"
echo "    ${bold}bitnet help${reset}"
echo ""
