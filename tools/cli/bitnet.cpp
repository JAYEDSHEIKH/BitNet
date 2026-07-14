// tools/cli/bitnet.cpp
//
// Thin dispatcher: parses subcommands and invokes llama-cli / llama-server as
// subprocesses.  All inference and serving logic stays in those binaries —
// this file only resolves models and exec()s the right child process.
//
// Subcommands
//   bitnet run   <model> [prompt...]   – resolve model, exec llama-cli
//   bitnet serve <model>               – resolve model, exec llama-server
//   bitnet pull  <name>                – download GGUF to ~/.bitnet/models/
//   bitnet list                        – list known models from manifest
//
// Model argument may be:
//   • A name from models.json  (e.g. "bitnet-2b-4t")  → auto-resolved / pulled
//   • A file path              (e.g. "models/foo.gguf") → used as-is

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#ifdef _WIN32
#  include <process.h>   // _execvp / _spawnvp
#  include <windows.h>
#else
#  include <unistd.h>    // execvp, fork
#  include <sys/wait.h>  // waitpid
#endif

#include "json.hpp"

namespace fs = std::filesystem;
using json   = nlohmann::json;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static fs::path home_dir() {
    const char *h = std::getenv("HOME");
    if (h && *h) return fs::path(h);
#ifdef _WIN32
    const char *ud = std::getenv("USERPROFILE");
    if (ud && *ud) return fs::path(ud);
#endif
    return fs::path(".");
}

static fs::path cache_dir() {
    return home_dir() / ".bitnet" / "models";
}

// Return the directory that contains the currently running binary.
static fs::path self_dir(const char *argv0) {
    try {
#ifdef _WIN32
        char buf[MAX_PATH] = {};
        GetModuleFileNameA(nullptr, buf, sizeof(buf));
        return fs::path(buf).parent_path();
#else
        // /proc/self/exe works on Linux; fall back to argv[0]
        std::error_code ec;
        auto p = fs::read_symlink("/proc/self/exe", ec);
        if (!ec) return p.parent_path();
        return fs::path(argv0).parent_path();
#endif
    } catch (...) {
        return fs::path(argv0).parent_path();
    }
}

// Walk up from `start` looking for `filename`, up to `max_levels` parents.
static std::optional<fs::path> find_upward(const fs::path &start,
                                           const std::string &filename,
                                           int max_levels = 4) {
    fs::path cur = start;
    for (int i = 0; i <= max_levels; ++i) {
        auto candidate = cur / filename;
        if (fs::exists(candidate)) return candidate;
        if (cur == cur.parent_path()) break;
        cur = cur.parent_path();
    }
    return std::nullopt;
}

// Locate models.json: ~/.bitnet/models.json first, then walk up from binary.
static std::optional<fs::path> find_manifest(const fs::path &bin_dir) {
    auto user_manifest = home_dir() / ".bitnet" / "models.json";
    if (fs::exists(user_manifest)) return user_manifest;
    return find_upward(bin_dir, "models.json");
}

// Locate a sibling binary (llama-cli, llama-server) next to this binary.
static fs::path sibling_binary(const fs::path &bin_dir, const std::string &name) {
#ifdef _WIN32
    auto p = bin_dir / (name + ".exe");
    if (fs::exists(p)) return p;
    return bin_dir / name;  // let exec fail with a clear error
#else
    auto p = bin_dir / name;
    if (fs::exists(p)) return p;
    // Fallback: try PATH (useful if running from a non-build-dir install)
    return fs::path(name);
#endif
}

// ---------------------------------------------------------------------------
// Manifest loading
// ---------------------------------------------------------------------------

struct ModelEntry {
    std::string name;
    std::vector<std::string> aliases;
    std::string gguf_url;
    std::string quant;
    std::string tl2_preset_url;  // empty = none
    std::string description;
};

static std::vector<ModelEntry> load_manifest(const fs::path &manifest_path) {
    std::ifstream f(manifest_path);
    if (!f) {
        std::cerr << "bitnet: cannot open manifest " << manifest_path << "\n";
        return {};
    }
    json j;
    try { f >> j; } catch (const json::exception &e) {
        std::cerr << "bitnet: manifest parse error: " << e.what() << "\n";
        return {};
    }
    std::vector<ModelEntry> entries;
    for (auto &item : j.value("models", json::array())) {
        ModelEntry m;
        m.name        = item.value("name", "");
        m.gguf_url    = item.value("gguf_url", "");
        m.quant       = item.value("quant", "i2_s");
        m.description = item.value("description", "");
        // tl2_preset_url may be explicitly null in JSON — handle that case.
        if (item.contains("tl2_preset_url") && item["tl2_preset_url"].is_string())
            m.tl2_preset_url = item["tl2_preset_url"].get<std::string>();
        for (auto &a : item.value("aliases", json::array()))
            m.aliases.push_back(a.get<std::string>());
        if (!m.name.empty()) entries.push_back(std::move(m));
    }
    return entries;
}

static const ModelEntry *find_model(const std::vector<ModelEntry> &models,
                                    const std::string &key) {
    for (auto &m : models) {
        if (m.name == key) return &m;
        for (auto &a : m.aliases)
            if (a == key) return &m;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Model resolution (name → local path, pulling if needed)
// ---------------------------------------------------------------------------

// Returns true if `arg` looks like a file path rather than a manifest name.
static bool looks_like_path(const std::string &arg) {
    return arg.find('/') != std::string::npos ||
           arg.find('\\') != std::string::npos ||
           arg.size() > 5 && arg.substr(arg.size() - 5) == ".gguf";
}

// Download url → dest using curl, invoked as a subprocess via execvp (not
// std::system) so no shell is involved and neither the URL nor the dest path
// can inject shell metacharacters.
static bool curl_download(const std::string &url, const fs::path &dest) {
    std::string dest_str = dest.string();
#ifdef _WIN32
    // On Windows use _spawnvp (synchronous, no shell).
    const char *args[] = {
        "curl", "-L", "--progress-bar", "-o",
        dest_str.c_str(), url.c_str(), nullptr
    };
    int rc = _spawnvp(_P_WAIT, "curl", const_cast<char *const *>(args));
    return rc == 0;
#else
    pid_t pid = fork();
    if (pid < 0) { std::perror("bitnet: fork"); return false; }
    if (pid == 0) {
        // child: exec curl directly — no shell, no metacharacter risk
        const char *args[] = {
            "curl", "-L", "--progress-bar", "-o",
            dest_str.c_str(), url.c_str(), nullptr
        };
        execvp("curl", const_cast<char **>(args));
        std::perror("bitnet: exec curl");
        _exit(1);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) { std::perror("bitnet: waitpid"); return false; }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
#endif
}

// Ensure the model is local; return its path (or empty on failure).
static fs::path pull_model(const ModelEntry &m, bool verbose = true) {
    std::error_code ec;
    fs::create_directories(cache_dir(), ec);

    fs::path dest = cache_dir() / (m.name + ".gguf");
    if (fs::exists(dest)) {
        if (verbose)
            std::cout << "bitnet: using cached model at " << dest << "\n";
        return dest;
    }

    if (m.gguf_url.empty()) {
        std::cerr << "bitnet: no gguf_url for model '" << m.name << "'\n";
        return {};
    }

    std::cout << "bitnet: pulling " << m.name << "\n"
              << "  from " << m.gguf_url << "\n"
              << "  to   " << dest << "\n";

    if (!m.tl2_preset_url.empty())
        std::cout << "  note: a TL2 preset is available for this model "
                     "(tl2_preset_url in models.json); this build defaults to "
                     "the I2_S-compiled binary — rebuild with TL2 to use it.\n";

    if (!curl_download(m.gguf_url, dest)) {
        std::cerr << "bitnet: download failed\n";
        fs::remove(dest, ec);  // clean partial file
        return {};
    }
    std::cout << "bitnet: pull complete → " << dest << "\n";
    return dest;
}

// Resolve a model argument to an absolute local path.
// If it looks like a path, return it directly; otherwise consult manifest.
static fs::path resolve_model(const std::string &arg,
                              const std::vector<ModelEntry> &models,
                              bool auto_pull) {
    if (looks_like_path(arg)) return fs::path(arg);

    const ModelEntry *m = find_model(models, arg);
    if (!m) {
        // Not in manifest — maybe it's a bare filename without slashes
        std::cerr << "bitnet: model '" << arg << "' not found in manifest.\n"
                  << "  Run 'bitnet list' to see known models, or pass a full "
                     "file path.\n";
        return {};
    }

    // Check cache first
    fs::path cached = cache_dir() / (m->name + ".gguf");
    if (fs::exists(cached)) {
        if (!m->tl2_preset_url.empty())
            std::cout << "bitnet: using TL2 preset available for this model "
                         "(current binary defaults to I2_S; rebuild with TL2 "
                         "to activate it)\n";
        return cached;
    }

    if (!auto_pull) {
        std::cerr << "bitnet: model '" << arg << "' not in cache. "
                     "Run 'bitnet pull " << arg << "' first.\n";
        return {};
    }

    return pull_model(*m);
}

// ---------------------------------------------------------------------------
// exec helpers
// ---------------------------------------------------------------------------

// Build a null-terminated argv vector from a list of strings and exec.
// On Unix this replaces the current process (signals, fd, etc. pass through).
// On Windows we use _execvp which does the same.
[[noreturn]] static void exec_binary(const std::string &bin,
                                     std::vector<std::string> args) {
    // args[0] should be the binary name by convention
    args.insert(args.begin(), bin);

    std::vector<const char *> cargs;
    cargs.reserve(args.size() + 1);
    for (auto &a : args) cargs.push_back(a.c_str());
    cargs.push_back(nullptr);

#ifdef _WIN32
    _execvp(bin.c_str(), const_cast<char *const *>(cargs.data()));
#else
    execvp(bin.c_str(), const_cast<char **>(cargs.data()));
#endif
    // execvp only returns on failure
    std::perror(("bitnet: exec failed: " + bin).c_str());
    std::exit(1);
}

// ---------------------------------------------------------------------------
// Subcommand implementations
// ---------------------------------------------------------------------------

static void cmd_list(const std::vector<ModelEntry> &models,
                     const std::optional<fs::path> &manifest_path) {
    if (models.empty()) {
        std::cout << "bitnet: no models in manifest";
        if (manifest_path) std::cout << " (" << *manifest_path << ")";
        std::cout << "\n";
        return;
    }
    std::cout << "Known models";
    if (manifest_path) std::cout << " (from " << *manifest_path << ")";
    std::cout << ":\n\n";
    for (auto &m : models) {
        std::cout << "  " << m.name;
        if (!m.aliases.empty()) {
            std::cout << "  (aliases: ";
            for (size_t i = 0; i < m.aliases.size(); ++i)
                std::cout << (i ? ", " : "") << m.aliases[i];
            std::cout << ")";
        }
        std::cout << "\n";
        if (!m.description.empty()) std::cout << "    " << m.description << "\n";
        std::cout << "    quant: " << m.quant;
        if (!m.tl2_preset_url.empty()) std::cout << "  [TL2 preset available]";
        std::cout << "\n";

        fs::path cached = cache_dir() / (m.name + ".gguf");
        std::cout << "    cache: ";
        if (fs::exists(cached)) std::cout << "✓ " << cached;
        else std::cout << "not downloaded";
        std::cout << "\n\n";
    }
}

static void cmd_pull(const std::string &name,
                     const std::vector<ModelEntry> &models) {
    const ModelEntry *m = find_model(models, name);
    if (!m) {
        std::cerr << "bitnet: unknown model '" << name
                  << "'. Run 'bitnet list' to see available models.\n";
        std::exit(1);
    }
    auto path = pull_model(*m, /*verbose=*/true);
    if (path.empty()) std::exit(1);
}

[[noreturn]] static void cmd_run(const std::string &model_arg,
                                 const std::vector<std::string> &extra_argv,
                                 const std::vector<ModelEntry> &models,
                                 const fs::path &bin_dir) {
    auto model_path = resolve_model(model_arg, models, /*auto_pull=*/true);
    if (model_path.empty()) std::exit(1);

    fs::path cli = sibling_binary(bin_dir, "llama-cli");

    // Base flags: disable GPU offload (BitNet is CPU-only), batch=1 for
    // 1-bit kernels, pass the resolved model.  Any extra argv is appended
    // verbatim so power users can still pass -t, -c, --temp etc.
    std::vector<std::string> args = {
        "-m", model_path.string(),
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

    exec_binary(cli.string(), std::move(args));
}

[[noreturn]] static void cmd_serve(const std::string &model_arg,
                                   const std::vector<std::string> &extra_argv,
                                   const std::vector<ModelEntry> &models,
                                   const fs::path &bin_dir) {
    auto model_path = resolve_model(model_arg, models, /*auto_pull=*/true);
    if (model_path.empty()) std::exit(1);

    fs::path srv = sibling_binary(bin_dir, "llama-server");

    std::vector<std::string> args = {
        "-m", model_path.string(),
        "-ngl", "0",
        "-cb",              // continuous batching
        "--host", "127.0.0.1",
        "--port", "8080",
    };
    for (auto &a : extra_argv) args.push_back(a);

    std::cout << "bitnet: starting llama-server on 127.0.0.1:8080 …\n";
    exec_binary(srv.string(), std::move(args));
}

// ---------------------------------------------------------------------------
// Usage / main
// ---------------------------------------------------------------------------

static void print_usage(const char *prog) {
    std::cout <<
        "Usage:\n"
        "  " << prog << " run   <model> [prompt] [llama-cli flags...]\n"
        "  " << prog << " serve <model> [llama-server flags...]\n"
        "  " << prog << " pull  <name>\n"
        "  " << prog << " list\n"
        "\n"
        "<model> is either a name from 'bitnet list' or a path to a .gguf file.\n"
        "\n"
        "Cache directory: ~/.bitnet/models/\n"
        "Manifest:        models.json (repo root or ~/.bitnet/models.json)\n";
}

int main(int argc, char *argv[]) {
    if (argc < 2) { print_usage(argv[0]); return 1; }

    std::string subcmd = argv[1];

    if (subcmd == "-h" || subcmd == "--help" || subcmd == "help") {
        print_usage(argv[0]);
        return 0;
    }

    // Locate manifest
    fs::path bd = self_dir(argv[0]);
    auto manifest_path = find_manifest(bd);
    std::vector<ModelEntry> models;
    if (manifest_path) {
        models = load_manifest(*manifest_path);
    } else {
        // Non-fatal: user might be passing raw paths
        std::cerr << "bitnet: warning: models.json not found — "
                     "named models unavailable\n";
    }

    if (subcmd == "list") {
        cmd_list(models, manifest_path);
        return 0;
    }

    if (subcmd == "pull") {
        if (argc < 3) { std::cerr << "Usage: bitnet pull <name>\n"; return 1; }
        cmd_pull(argv[2], models);
        return 0;
    }

    if (subcmd == "run") {
        if (argc < 3) {
            std::cerr << "Usage: bitnet run <model> [prompt] [flags...]\n";
            return 1;
        }
        std::string model_arg = argv[2];
        std::vector<std::string> extra(argv + 3, argv + argc);
        cmd_run(model_arg, extra, models, bd);
        // never returns
    }

    if (subcmd == "serve") {
        if (argc < 3) {
            std::cerr << "Usage: bitnet serve <model> [flags...]\n";
            return 1;
        }
        std::string model_arg = argv[2];
        std::vector<std::string> extra(argv + 3, argv + argc);
        cmd_serve(model_arg, extra, models, bd);
        // never returns
    }

    std::cerr << "bitnet: unknown subcommand '" << subcmd << "'\n";
    print_usage(argv[0]);
    return 1;
}
