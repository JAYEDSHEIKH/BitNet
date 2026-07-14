// tools/cli/test_args.cpp
//
// Unit tests for the bitnet run argument-building logic.
//
// Rules under test (mirrors bitnet.cpp exactly):
//   bitnet run <model> [--state] [prompt words...]
//
//   • --state is stripped and never forwarded to llama-cli
//   • If prompt_words is non-empty, first word is NOT checked mid-stream;
//     all prompt words are joined and -p is prepended as a single block.
//     (Unlike the old per-token scan, the new code joins first then prepends.)
//   • -i (interactive) is added when there is no prompt.
//   • Base flags: -m <model> -ngl 0 -b 1
//   • In --state mode, -v is appended (tested separately).

#include <cassert>
#include <iostream>
#include <string>
#include <vector>

// ── Replicate arg logic from cmd_run in bitnet.cpp ────────────────────────────
// Must stay in sync with the production code.

static std::vector<std::string>
build_run_args(const std::string &model,
               const std::vector<std::string> &extra,   // argv[3..] as given
               bool *out_state = nullptr,
               bool *out_verbose = nullptr)
{
    bool show_state = false;
    std::vector<std::string> prompt_words;

    for (auto &a : extra) {
        if (a == "--state") { show_state = true; }
        else                { prompt_words.push_back(a); }
    }

    if (out_state)   *out_state   = show_state;
    if (out_verbose) *out_verbose = show_state; // -v added iff --state

    bool is_repl = prompt_words.empty();

    std::vector<std::string> args = {
        "-m",   model,
        "-ngl", "0",
        "-b",   "1",
    };

    if (is_repl) {
        args.push_back("-i");
    } else {
        std::string prompt;
        for (size_t i = 0; i < prompt_words.size(); ++i) {
            if (i) prompt += ' ';
            prompt += prompt_words[i];
        }
        args.push_back("-p");
        args.push_back(prompt);
    }

    if (show_state) args.push_back("-v");

    return args;
}

// ── Test harness ──────────────────────────────────────────────────────────────

static int tests_run = 0, tests_fail = 0;

static void check(const std::string &name,
                  const std::vector<std::string> &got,
                  const std::vector<std::string> &want) {
    ++tests_run;
    if (got == want) {
        std::cout << "  PASS  " << name << "\n";
        return;
    }
    ++tests_fail;
    std::cout << "  FAIL  " << name << "\n";
    std::cout << "    want:";
    for (auto &s : want) std::cout << " [" << s << "]";
    std::cout << "\n    got: ";
    for (auto &s : got)  std::cout << " [" << s << "]";
    std::cout << "\n";
}

static void check_bool(const std::string &name, bool got, bool want) {
    ++tests_run;
    if (got == want) { std::cout << "  PASS  " << name << "\n"; return; }
    ++tests_fail;
    std::cout << "  FAIL  " << name
              << " (want " << want << ", got " << got << ")\n";
}

// ── Tests ─────────────────────────────────────────────────────────────────────

static void t_no_args_gives_interactive() {
    auto got = build_run_args("m.gguf", {});
    check("no extra args → -i (REPL)",
          got, {"-m","m.gguf","-ngl","0","-b","1","-i"});
}

static void t_one_shot_single_word() {
    auto got = build_run_args("m.gguf", {"Hello"});
    check("single prompt word → -p Hello",
          got, {"-m","m.gguf","-ngl","0","-b","1","-p","Hello"});
}

static void t_one_shot_multi_word() {
    // Multi-word prompts: the caller already splits them as separate argv tokens.
    // build_run_args joins them back with spaces.
    auto got = build_run_args("m.gguf", {"What","is","France?"});
    check("multi-word prompt joined",
          got, {"-m","m.gguf","-ngl","0","-b","1","-p","What is France?"});
}

static void t_state_flag_stripped_repl() {
    bool state_flag = false;
    auto got = build_run_args("m.gguf", {"--state"}, &state_flag);
    // --state with no prompt → REPL + -i + -v; --state itself not forwarded
    check("--state only → REPL + -v",
          got, {"-m","m.gguf","-ngl","0","-b","1","-i","-v"});
    check_bool("state flag parsed", state_flag, true);
}

static void t_state_flag_stripped_oneshot() {
    bool state_flag = false;
    auto got = build_run_args("m.gguf", {"--state","Hello"}, &state_flag);
    check("--state + prompt → one-shot + -v, --state not forwarded",
          got, {"-m","m.gguf","-ngl","0","-b","1","-p","Hello","-v"});
    check_bool("state flag parsed (before prompt)", state_flag, true);
}

static void t_state_after_prompt() {
    // --state can appear anywhere in extra args; all non-flag words → prompt
    bool state_flag = false;
    auto got = build_run_args("m.gguf", {"Hello","--state"}, &state_flag);
    check("prompt then --state → same result",
          got, {"-m","m.gguf","-ngl","0","-b","1","-p","Hello","-v"});
    check_bool("state flag parsed (after prompt)", state_flag, true);
}

static void t_no_state_no_v() {
    bool state_flag = false;
    auto got = build_run_args("m.gguf", {"Hi"}, &state_flag);
    check("no --state → no -v appended",
          got, {"-m","m.gguf","-ngl","0","-b","1","-p","Hi"});
    check_bool("state flag false", state_flag, false);
}

static void t_multiple_words_with_state() {
    auto got = build_run_args("m.gguf", {"--state","Tell","me","a","joke"});
    check("--state + 4-word prompt joined",
          got, {"-m","m.gguf","-ngl","0","-b","1","-p","Tell me a joke","-v"});
}

// ── main ──────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "bitnet-test: argument-building unit tests\n\n";

    t_no_args_gives_interactive();
    t_one_shot_single_word();
    t_one_shot_multi_word();
    t_state_flag_stripped_repl();
    t_state_flag_stripped_oneshot();
    t_state_after_prompt();
    t_no_state_no_v();
    t_multiple_words_with_state();

    std::cout << "\n" << tests_run << " tests, " << tests_fail << " failures\n";
    return tests_fail == 0 ? 0 : 1;
}
