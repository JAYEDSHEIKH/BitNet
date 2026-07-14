cmake_minimum_required(VERSION 3.14)

# ── bitnet dispatcher binary ─────────────────────────────────────────────────
# Thin subcommand dispatcher: parses run/help and exec()s llama-cli.
# For --state mode it forks, pipes stdout+stderr, tracks throughput live,
# then prints a summary block. No llama.cpp library linkage — purely C++17.

add_executable(bitnet bitnet.cpp)

target_compile_features(bitnet PRIVATE cxx_std_17)

# Propagate the kernel-type choice so bitnet.cpp can name it in --state output.
if (BITNET_X86_TL2)
    target_compile_definitions(bitnet PRIVATE BITNET_KERNEL_TL2)
elseif (BITNET_ARM_TL1)
    target_compile_definitions(bitnet PRIVATE BITNET_KERNEL_TL1)
# else: no define → defaults to I2_S in bitnet.cpp
endif()

# GCC < 9: needs explicit libstdc++fs for std::filesystem
if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_link_libraries(bitnet PRIVATE stdc++fs)
endif()

set_target_properties(bitnet PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# ── Argument-parsing unit tests ───────────────────────────────────────────────
# Tests the arg-parsing contract for `bitnet run`:
#   • first non-flag token → prompt (-p injection)
#   • --state stripped; rest forwarded verbatim
#   • no passthrough of unrelated flags as prompts

add_executable(bitnet-test test_args.cpp)
target_compile_features(bitnet-test PRIVATE cxx_std_17)

if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_link_libraries(bitnet-test PRIVATE stdc++fs)
endif()

set_target_properties(bitnet-test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

enable_testing()
add_test(NAME bitnet-arg-parsing
         COMMAND ${CMAKE_BINARY_DIR}/bin/bitnet-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
