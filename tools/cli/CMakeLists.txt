cmake_minimum_required(VERSION 3.14)

# ── bitnet dispatcher binary ────────────────────────────────────────────────
# Thin subcommand dispatcher; links nothing from llama.cpp — it invokes
# llama-cli / llama-server as sibling subprocesses via execvp(2).
# The only dependency is nlohmann/json, already vendored in llama.cpp.

add_executable(bitnet bitnet.cpp)

target_include_directories(bitnet PRIVATE
    ${CMAKE_SOURCE_DIR}/3rdparty/llama.cpp/common  # for json.hpp
)

# Require C++17 for std::filesystem
target_compile_features(bitnet PRIVATE cxx_std_17)

# On Linux, std::filesystem sometimes needs explicit linking against libstdc++fs
# (GCC < 9).  Modern GCC/Clang on our Replit Nix environment is fine without
# it, but add it conditionally so the build works on older distros too.
if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_link_libraries(bitnet PRIVATE stdc++fs)
endif()

# Place alongside llama-cli / llama-server in build/bin/
set_target_properties(bitnet PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
