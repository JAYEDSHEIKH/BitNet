// tools/cli/bitnet.cpp
//
// Commands (the complete surface — nothing else):
//
//   bitnet run <model.gguf> [--state] [prompt words...]
//     No prompt  → interactive REPL (Ctrl-D or /bye exits)
//     Prompt     → one-shot, stream tokens, exit
//     --state    → same, plus live tok/s display + summary after each turn
//
//   bitnet help
//
// Model is ALWAYS a local .gguf path supplied by the user.
// This binary never downloads, converts, or resolves named models.
// Inference is done by sibling binary llama-cli (found next to this binary).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#  include <sys/select.h>
#  include <sys/wait.h>
#  include <unistd.h>
#endif

namespace fs  = std::filesystem;
namespace clk = std::chrono;
using hrc     = clk::steady_clock;

// ---------------------------------------------------------------------------
// Kernel name — baked in at compile time via CMake define
// ---------------------------------------------------------------------------
#if defined(BITNET_KERNEL_TL2)
static constexpr const char *KERNEL_NAME = "TL2";
#elif defined(BITNET_KERNEL_TL1)
static constexpr const char *KERNEL_NAME = "TL1";
#else
static constexpr const char *KERNEL_NAME = "I2_S";
#endif

// ---------------------------------------------------------------------------
// Binary location helpers
// ---------------------------------------------------------------------------

static fs::path self_dir(const char *argv0) {
    std::error_code ec;
#ifndef _WIN32
    auto p = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) return p.parent_path();
#endif
    return fs::path(argv0).parent_path();
}

static std::string sibling_binary(const fs::path &bin_dir,
                                  const std::string &name) {
    auto p = bin_dir / name;
    if (fs::exists(p)) return p.string();
    return name;  // fall back to PATH
}

// ---------------------------------------------------------------------------
// Live display on stderr (so it doesn't mix with token output on stdout)
// ---------------------------------------------------------------------------

static int    s_live_len    = 0;  // columns of the current \r line
static bool   s_live_active = false;

static void live_update(double toks_per_sec, double elapsed) {
    char buf[128];
    int n = snprintf(buf, sizeof(buf),
                     "\r  generating...  %.1f tok/s  (%.1f s elapsed)  ",
                     toks_per_sec, elapsed);
    fwrite(buf, 1, n, stderr);
    fflush(stderr);
    s_live_len    = n;
    s_live_active = true;
}

static void live_clear() {
    if (!s_live_active) return;
    fprintf(stderr, "\r%*s\r", s_live_len + 2, "");
    fflush(stderr);
    s_live_active = false;
    s_live_len    = 0;
}

// ---------------------------------------------------------------------------
// Timing parser — reads llama-cli's -v output from its stderr
// ---------------------------------------------------------------------------

struct Timings {
    int    eval_tokens    = -1;
    double eval_toks_sec  = -1.0;
    double total_ms       = -1.0;
    int    n_threads      = -1;
};

static Timings parse_llama_stderr(const std::string &buf) {
    Timings t;
    std::istringstream ss(buf);
    std::string line;
    while (std::getline(ss, line)) {
        // "... eval time = 1234.56 ms /  127 runs  (  9.72 ms per token, 102.89 tokens per second)"
        // matches both llama_print_timings and llama_perf_context_print prefixes
        auto ep = line.find("eval time =");
        if (ep != std::string::npos && line.find("prompt") == std::string::npos) {
            double ms; int runs; double ms_per; double tps;
            if (sscanf(line.c_str() + ep,
                       "eval time = %lf ms / %d run%*s (%*[^,], %lf tokens per second)",
                       &ms, &runs, &tps) == 3) {
                t.eval_tokens   = runs;
                t.eval_toks_sec = tps;
            }
        }
        // "... total time = 1357.89 ms /  137 tokens"
        auto tp = line.find("total time =");
        if (tp != std::string::npos) {
            double ms;
            if (sscanf(line.c_str() + tp, "total time = %lf", &ms) == 1)
                t.total_ms = ms;
        }
        // "system_info: n_threads = 2 ..."
        if (line.find("system_info:") != std::string::npos) {
            auto np = line.find("n_threads =");
            if (np != std::string::npos) {
                int nt;
                if (sscanf(line.c_str() + np, "n_threads = %d", &nt) == 1)
                    t.n_threads = nt;
            }
        }
    }
    return t;
}

static void print_summary(const Timings &t,
                          double wall_sec,
                          int wall_tokens_approx,
                          bool is_repl,
                          int turns) {
    // Prefer llama's own measurements; fall back to our wall-clock counts.
    int    toks   = (t.eval_tokens    > 0) ? t.eval_tokens    : wall_tokens_approx;
    double tps    = (t.eval_toks_sec  > 0) ? t.eval_toks_sec  : (wall_sec > 0 ? wall_tokens_approx / wall_sec : 0.0);
    double dur    = (t.total_ms       > 0) ? t.total_ms / 1000.0 : wall_sec;
    int    nthrd  = (t.n_threads      > 0) ? t.n_threads      : (int)std::thread::hardware_concurrency();

    fprintf(stderr, "\n──────────────────────────────────────────────\n");
    if (is_repl && turns > 1)
        fprintf(stderr, "  turns            : %d\n", turns);
    fprintf(stderr,     "  tokens generated : %d\n",  toks);
    fprintf(stderr,     "  wall time        : %.2f s\n", dur);
    fprintf(stderr,     "  avg throughput   : %.1f tok/s\n", tps);
    fprintf(stderr,     "  kernel           : %s\n",  KERNEL_NAME);
    fprintf(stderr,     "  threads          : %d\n",  nthrd);
    fprintf(stderr,     "──────────────────────────────────────────────\n");
    fflush(stderr);
}

// ---------------------------------------------------------------------------
// Subprocess runner used by --state mode
// ---------------------------------------------------------------------------

#ifndef _WIN32

// One "turn" of stats while we watch the pipes.
struct TurnState {
    hrc::time_point start;
    bool            running       = false;  // tokens flowing right now
    size_t          turn_bytes    = 0;
    int             quiet_ticks   = 0;      // consecutive 100 ms ticks w/ no stdout
    bool            ever_started  = false;
};

static void end_turn(TurnState &ts, double &total_sec_accum,
                     size_t &total_bytes_accum, int &turns) {
    live_clear();
    double elapsed = clk::duration_cast<clk::milliseconds>(
                         hrc::now() - ts.start).count() / 1000.0;
    total_sec_accum   += elapsed;
    total_bytes_accum += ts.turn_bytes;
    ++turns;
    ts.running     = false;
    ts.turn_bytes  = 0;
    ts.quiet_ticks = 0;
}

// 1 tick = 100 ms of select() timeout.
// After TURN_END_TICKS consecutive quiet ticks during generation → turn done.
static constexpr int TURN_END_TICKS = 8;  // 800 ms

static void run_with_stats(const std::string &cli,
                           std::vector<std::string> args,
                           bool is_repl) {
    // Build null-terminated argv (args[0] = cli path by convention)
    args.insert(args.begin(), cli);
    std::vector<const char *> argv;
    argv.reserve(args.size() + 1);
    for (auto &a : args) argv.push_back(a.c_str());
    argv.push_back(nullptr);

    int pipe_out[2], pipe_err[2];
    if (pipe(pipe_out) || pipe(pipe_err)) {
        perror("bitnet: pipe"); exit(1);
    }

    pid_t pid = fork();
    if (pid < 0) { perror("bitnet: fork"); exit(1); }

    if (pid == 0) {
        // child: connect its stdout/stderr to our pipes; stdin stays real TTY
        dup2(pipe_out[1], STDOUT_FILENO);
        dup2(pipe_err[1], STDERR_FILENO);
        close(pipe_out[0]); close(pipe_out[1]);
        close(pipe_err[0]); close(pipe_err[1]);
        execvp(cli.c_str(), const_cast<char **>(argv.data()));
        perror(("bitnet: exec: " + cli).c_str());
        _exit(1);
    }

    // parent
    close(pipe_out[1]); close(pipe_err[1]);

    bool          out_open = true, err_open = true;
    bool          gen_started = false;  // true once first stdout byte arrives
    std::string   stderr_buf;           // buffered after gen starts; forwarded before
    TurnState     ts;
    double        total_sec   = 0.0;
    size_t        total_bytes = 0;
    int           turns       = 0;
    char          rbuf[8192];

    while (out_open || err_open) {
        fd_set rfds;
        FD_ZERO(&rfds);
        if (out_open) FD_SET(pipe_out[0], &rfds);
        if (err_open) FD_SET(pipe_err[0], &rfds);
        int maxfd = std::max(pipe_out[0], pipe_err[0]) + 1;
        struct timeval tv = {0, 100000};  // 100 ms

        int sel = select(maxfd, &rfds, nullptr, nullptr, &tv);

        // ── stdout (model tokens) ───────────────────────────────────────────
        bool got_stdout = false;
        if (out_open && sel > 0 && FD_ISSET(pipe_out[0], &rfds)) {
            ssize_t n = read(pipe_out[0], rbuf, sizeof(rbuf));
            if (n > 0) {
                (void)write(STDOUT_FILENO, rbuf, n);
                got_stdout      = true;
                gen_started     = true;
                ts.turn_bytes  += (size_t)n;
                ts.quiet_ticks  = 0;
                if (!ts.running) {
                    ts.start   = hrc::now();
                    ts.running = true;
                    ts.ever_started = true;
                }
            } else {
                out_open = false;
            }
        }

        // ── stderr (loading messages → forward; generation phase → buffer) ──
        if (err_open && sel > 0 && FD_ISSET(pipe_err[0], &rfds)) {
            ssize_t n = read(pipe_err[0], rbuf, sizeof(rbuf));
            if (n > 0) {
                if (!gen_started) {
                    // loading phase: show to user in real-time
                    (void)write(STDERR_FILENO, rbuf, n);
                } else {
                    // generation phase: buffer for timing parse + summary
                    stderr_buf.append(rbuf, n);
                }
            } else {
                err_open = false;
            }
        }

        // ── live display & turn-end detection ──────────────────────────────
        if (ts.running) {
            if (!got_stdout) {
                ++ts.quiet_ticks;
                // REPL: detect end-of-turn after sustained quiet
                if (is_repl && ts.quiet_ticks >= TURN_END_TICKS) {
                    end_turn(ts, total_sec, total_bytes, turns);
                    continue;
                }
            }
            if (ts.running) {  // still in generation
                double elapsed = clk::duration_cast<clk::milliseconds>(
                                     hrc::now() - ts.start).count() / 1000.0;
                // rough token estimate: average ~3 bytes/token for English
                double approx_tps = elapsed > 0.05
                                    ? (ts.turn_bytes / 3.5) / elapsed
                                    : 0.0;
                live_update(approx_tps, elapsed);
            }
        }
    }

    // Flush any remaining turn that didn't end via quiet detection
    if (ts.running)
        end_turn(ts, total_sec, total_bytes, turns);

    live_clear();

    // Forward any buffered stderr to the user now (timing lines, etc.)
    if (!stderr_buf.empty())
        fwrite(stderr_buf.data(), 1, stderr_buf.size(), stderr);
    fflush(stderr);

    // Wait for child
    int status = 0;
    waitpid(pid, &status, 0);

    // Parse llama-cli timing and print summary
    Timings t = parse_llama_stderr(stderr_buf);
    // rough wall-clock token count (byte-based) as fallback
    int approx_toks = (int)(total_bytes / 3.5);
    print_summary(t, total_sec, approx_toks, is_repl, turns > 0 ? turns : 1);

    int rc = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    exit(rc);
}

#else  // _WIN32 stub — compile-time placeholder; extend if Windows support needed

static void run_with_stats(const std::string &, std::vector<std::string>, bool) {
    fprintf(stderr, "bitnet: --state mode is not yet supported on Windows\n");
    exit(1);
}

#endif  // !_WIN32

// ---------------------------------------------------------------------------
// exec helper (replaces current process — no fork overhead for non-state runs)
// ---------------------------------------------------------------------------

[[noreturn]] static void exec_binary(const std::string &bin,
                                     std::vector<std::string> args) {
    args.insert(args.begin(), bin);
    std::vector<const char *> argv;
    argv.reserve(args.size() + 1);
    for (auto &a : args) argv.push_back(a.c_str());
    argv.push_back(nullptr);
#ifndef _WIN32
    execvp(bin.c_str(), const_cast<char **>(argv.data()));
#else
    _execvp(bin.c_str(), const_cast<char *const *>(argv.data()));
#endif
    perror(("bitnet: exec: " + bin).c_str());
    exit(1);
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

static void cmd_help(const char *prog) {
    printf(
        "Usage:\n"
        "  %s run <model.gguf> [--state] [prompt]\n"
        "\n"
        "  <model.gguf>  Path to a local GGUF model file.\n"
        "\n"
        "  No prompt     Interactive REPL — type a message, get a response,\n"
        "                repeat. Ctrl-D or /bye exits.\n"
        "\n"
        "  With prompt   One-shot: stream tokens to stdout, then exit.\n"
        "\n"
        "  --state       Add live tok/s display during generation and a\n"
        "                summary block (tokens, time, throughput, kernel,\n"
        "                threads) printed after each turn.\n"
        "\n"
        "  %s help\n"
        "                Print this message.\n",
        prog, prog);
}

[[noreturn]] static void cmd_run(int argc, char **argv,
                                 const fs::path &bin_dir) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s run <model.gguf> [--state] [prompt]\n",
                argv[0]);
        exit(1);
    }

    std::string model = argv[2];

    // Parse remaining args: extract --state flag, collect prompt words
    bool show_state = false;
    std::vector<std::string> prompt_words;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--state") {
            show_state = true;
        } else {
            prompt_words.push_back(a);
        }
    }

    // Join prompt words into a single string
    std::string prompt;
    for (size_t i = 0; i < prompt_words.size(); ++i) {
        if (i) prompt += ' ';
        prompt += prompt_words[i];
    }
    bool is_repl = prompt.empty();

    // Locate sibling llama-cli
    std::string cli = sibling_binary(bin_dir, "llama-cli");

    // Build base args: disable GPU offload, batch=1 for 1-bit kernels
    std::vector<std::string> args = {
        "-m",   model,
        "-ngl", "0",
        "-b",   "1",
    };

    if (is_repl) {
        args.push_back("-i");   // interactive mode
    } else {
        args.push_back("-p");
        args.push_back(prompt);
    }

    if (show_state) {
        // Add verbose flag so llama-cli emits timing to stderr
        args.push_back("-v");
        run_with_stats(cli, std::move(args), is_repl);
        // run_with_stats calls exit()
    }

    // Non-state: replace current process cleanly
    exec_binary(cli, std::move(args));
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char **argv) {
    if (argc < 2) {
        cmd_help(argv[0]);
        return 1;
    }

    fs::path bd  = self_dir(argv[0]);
    std::string sub = argv[1];

    if (sub == "run") {
        cmd_run(argc, argv, bd);  // [[noreturn]]
    }

    if (sub == "help" || sub == "-h" || sub == "--help") {
        cmd_help(argv[0]);
        return 0;
    }

    fprintf(stderr, "bitnet: unknown command '%s'\n", sub.c_str());
    cmd_help(argv[0]);
    return 1;
}
