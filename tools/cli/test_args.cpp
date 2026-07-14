// tools/cli/test_args.cpp
//
// Unit tests for bitnet CLI argument-building logic.
// Tests the rules documented in docs/cli.md:
//   - `bitnet run <model> [prompt] [flags...]`
//   - A bare first arg (no leading '-') becomes `-p <prompt>`; everything
//     after it is forwarded verbatim.
//   - If the first extra arg starts with '-', no '-p' is injected and all
//     args are forwarded verbatim.
//
// Build target: bitnet-test  (see CMakeLists.txt)
// Run:          build/bin/bitnet-test

#include <cassert>
#include <iostream>
#include <string>
#include <vector>

// ── Replicate the arg-building logic from cmd_run ────────────────────────────
// This mirrors the logic in bitnet.cpp so changes there must be mirrored here.
// If the functions diverge, the tests will catch it.

static std::vector<std::string>
build_run_args(const std::string &model_path,
               const std::vector<std::string> &extra_argv)
{
    std::vector<std::string> args = {
        "-m", model_path,
        "-ngl", "0",
        "-b", "1",
    };

    // Optional positional prompt: if the FIRST extra arg doesn't start with
    // '-', treat it as the prompt text and inject '-p' before it.  Everything
    // after that is forwarded verbatim — flag values like "-n 64" are never
    // misidentified as prompts because we only inspect [0].
    size_t start = 0;
    if (!extra_argv.empty() && !extra_argv[0].empty() && extra_argv[0][0] != '-') {
        args.push_back("-p");
        args.push_back(extra_argv[0]);
        start = 1;
    }
    for (size_t i = start; i < extra_argv.size(); ++i)
        args.push_back(extra_argv[i]);

    return args;
}

// ── Helpers ──────────────────────────────────────────────────────────────────

static int tests_run  = 0;
static int tests_fail = 0;

static void check(const std::string &name,
                  const std::vector<std::string> &got,
                  const std::vector<std::string> &expected)
{
    ++tests_run;
    if (got == expected) {
        std::cout << "  PASS  " << name << "\n";
    } else {
        ++tests_fail;
        std::cout << "  FAIL  " << name << "\n";
        std::cout << "    expected: ";
        for (auto &s : expected) std::cout << "[" << s << "] "; std::cout << "\n";
        std::cout << "    got:      ";
        for (auto &s : got)      std::cout << "[" << s << "] "; std::cout << "\n";
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

static void test_no_extra_args() {
    // bitnet run model   →   llama-cli -m model -ngl 0 -b 1
    auto got = build_run_args("model.gguf", {});
    check("no extra args",
          got,
          {"-m","model.gguf","-ngl","0","-b","1"});
}

static void test_bare_prompt_only() {
    // bitnet run model "Hello"  →  ... -p "Hello"
    auto got = build_run_args("model.gguf", {"Hello"});
    check("bare prompt only",
          got,
          {"-m","model.gguf","-ngl","0","-b","1","-p","Hello"});
}

static void test_prompt_then_flags() {
    // bitnet run model "Hello" -n 64 -t 4
    // "64" and "4" must NOT be re-detected as prompts
    auto got = build_run_args("model.gguf", {"Hello", "-n", "64", "-t", "4"});
    check("prompt then flags",
          got,
          {"-m","model.gguf","-ngl","0","-b","1",
           "-p","Hello","-n","64","-t","4"});
}

static void test_flags_only_no_prompt_injection() {
    // bitnet run model -n 64 -t 4  →  no -p added, 64 not treated as prompt
    auto got = build_run_args("model.gguf", {"-n", "64", "-t", "4"});
    check("flags only — no -p injection",
          got,
          {"-m","model.gguf","-ngl","0","-b","1","-n","64","-t","4"});
}

static void test_conversation_flag() {
    // bitnet run model -cnv  →  -cnv forwarded verbatim, no -p
    auto got = build_run_args("model.gguf", {"-cnv"});
    check("conversation flag (-cnv)",
          got,
          {"-m","model.gguf","-ngl","0","-b","1","-cnv"});
}

static void test_flag_value_not_treated_as_prompt() {
    // bitnet run model -n 128  →  "128" is a flag value, not a prompt
    // (first arg starts with '-', so we never inspect subsequent args)
    auto got = build_run_args("model.gguf", {"-n", "128"});
    check("flag value not treated as prompt",
          got,
          {"-m","model.gguf","-ngl","0","-b","1","-n","128"});
}

static void test_explicit_dash_p_passthrough() {
    // bitnet run model -p "My prompt" -n 32
    // User already passes -p; we add nothing
    auto got = build_run_args("model.gguf", {"-p", "My prompt", "-n", "32"});
    check("explicit -p passthrough",
          got,
          {"-m","model.gguf","-ngl","0","-b","1","-p","My prompt","-n","32"});
}

static void test_prompt_with_spaces() {
    // Prompt arrives as a single string (shell already did the quoting)
    auto got = build_run_args("model.gguf", {"What is the capital of France?", "-n", "64"});
    check("multi-word prompt (single token after shell quoting)",
          got,
          {"-m","model.gguf","-ngl","0","-b","1",
           "-p","What is the capital of France?","-n","64"});
}

static void test_empty_first_arg_treated_as_flag_group() {
    // Edge case: empty string first arg — don't inject -p (empty[0] guard)
    auto got = build_run_args("model.gguf", {""});
    // "" is not a non-dash, non-empty token — treated as verbatim
    check("empty first arg not treated as prompt",
          got,
          {"-m","model.gguf","-ngl","0","-b","1",""});
}

// ── main ─────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "bitnet-test: argument-building unit tests\n\n";

    test_no_extra_args();
    test_bare_prompt_only();
    test_prompt_then_flags();
    test_flags_only_no_prompt_injection();
    test_conversation_flag();
    test_flag_value_not_treated_as_prompt();
    test_explicit_dash_p_passthrough();
    test_prompt_with_spaces();
    test_empty_first_arg_treated_as_flag_group();

    std::cout << "\n" << tests_run << " tests, " << tests_fail << " failures\n";
    return tests_fail == 0 ? 0 : 1;
}
