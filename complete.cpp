// academia-complete: llama.cpp's llama-simple, its model loaded once for many completions, which
// academia's tool `answer` completes its cases with (FUNCTIONAL-SPECS.md, FS-40, FS-45, FS-46). One
// source, built for the CPU as academia-complete and, in the Arc image, with SYCL as
// academia-complete-sycl.
//
// `academia-complete -m <model.gguf> [--gpu-layers <n>] [--gpu <n>] [--threads <n>]` loads the
// model, writes the line "ready" on standard output, then reads requests on standard input, each a
// line "<bytes> <tokens>" and then that many bytes of prompt, and answers each on standard output
// with a line "<bytes>" and the completion's bytes: greedy, at most <tokens> tokens, until the
// model ends its turn, in a context of its own, as llama-simple completes one prompt. A completion
// that fails is no answer, not even in part: it says why on standard error and exits 4 where no
// context could be made for it, and 3 otherwise. Standard output carries nothing else; llama.cpp's
// own log goes to standard error.
//
// --gpu-layers puts that many of the model's layers on one GPU device its backends offer (none
// unless given), the one whose number, from 0, --gpu gives (0 unless given); with no such device,
// it prints NO_DEVICE and exits 1 before it loads anything. --threads is the threads it computes
// with on the CPU, for a prompt's batch as for a token (llama.cpp's default unless given).
// `academia-complete --list-devices` prints one line for each GPU device its backends offer and
// exits 0, or prints NO_DEVICE and exits 1.
//
// --test-end <where>:<how> is for tests alone, and nothing here is otherwise without it: the
// process really ends as it loads the model (completer-loading), as it makes its first context
// (completer-context) or once it has written its first answer (completer-answer), with the status
// that a failure there has (error), by SIGKILL (killed), or by the kernel, as it takes memory
// (memory; academia.ending's take_memory() is the same for Python's parts).
#include "llama.h"

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

static const char * NO_DEVICE = "academia-complete: no SYCL device";

// How a completion ended: whole, or with the status the process then exits with (answer.py).
enum { WHOLE = 0, FAILED = 3, NO_CONTEXT = 4 };

// What --test-end gives, empty without it.
static std::string test_end;

// The file's first line, without its end: false where it cannot be read.
static bool first_line(const char * path, char * out, int size) {
    FILE * f = fopen(path, "r");
    if (f == NULL) {
        return false;
    }
    bool got = fgets(out, size, f) != NULL;
    fclose(f);
    if (got) {
        out[strcspn(out, "\n")] = '\0';
    }
    return got;
}

// Takes memory until the kernel kills this process, and only where it will: once it is the first
// that the kernel would kill, and its container has a limit, which is looked at here, whatever the
// server found. Otherwise it says why, takes none and returns, as it does once it has taken twice
// the limit, which then holds no one.
static void take_memory() {
    const char * score = "/proc/self/oom_score_adj";
    char line[64];
    FILE * f = fopen(score, "r+");      // which makes no file
    bool raised = f != NULL && fputs("1000", f) >= 0;
    if (f != NULL && fclose(f) != 0) {  // where it is written
        raised = false;
    }
    if (!raised || !first_line(score, line, sizeof(line)) || strcmp(line, "1000") != 0) {
        fprintf(stderr, "academia-complete: test_end: no memory is taken: %s could not be raised\n", score);
        return;
    }
    char * end = line;
    unsigned long long limit = 0;
    if (first_line("/sys/fs/cgroup/memory.max", line, sizeof(line)) && line[0] >= '0' && line[0] <= '9') {
        errno = 0;      // what reading the file may have left
        limit = strtoull(line, &end, 10);
        if (errno != 0) {
            end = line;
        }
    }
    if (end == line || *end != '\0') {
        fprintf(stderr, "academia-complete: test_end: no memory is taken: the container has no memory limit, or none that can be read\n");
        return;
    }
    const size_t piece = 16 << 20;
    for (unsigned long long taken = 0; taken / 2 < limit; taken += piece) {
        // Each page is written, so that the process really holds it; volatile, so that it is done.
        volatile char * held = (volatile char *) malloc(piece);
        if (held == NULL) {
            fprintf(stderr, "academia-complete: test_end: no more memory could be taken\n");
            return;
        }
        for (size_t i = 0; i < piece; i += 4096) {
            held[i] = 1;
        }
    }
    fprintf(stderr, "academia-complete: test_end: twice the memory limit was taken, and nothing was killed\n");
}

// Whether the process is to end at `where` as it would for a failure there. One that is to be
// killed there is, and does not return, unless it could not be.
static bool test_ends(const char * where) {
    const std::string at = std::string(where) + ":";
    if (test_end.compare(0, at.size(), at) != 0) {
        return false;
    }
    const std::string how = test_end.substr(at.size());
    if (how == "killed") {
        raise(SIGKILL);
    } else if (how == "memory") {
        take_memory();
    }
    fprintf(stderr, "academia-complete: test_end %s: it ends here, as the test asks\n", test_end.c_str());
    return true;
}

#ifdef ACADEMIA_SYCL
#include <sycl/sycl.hpp>

// Whether SYCL offers a GPU device. Asked before the backends load: ggml's SYCL backend ends the
// process with a message of its own when it finds no device as it registers.
static bool sycl_has_gpu() {
    try {
        return !sycl::device::get_devices(sycl::info::device_type::gpu).empty();
    } catch (const sycl::exception &) {
        return false;
    }
}
#endif

// The GPU devices the backends offer: every device that is neither the CPU nor an accelerator
// beside it, such as BLAS.
static std::vector<ggml_backend_dev_t> gpu_devices() {
    std::vector<ggml_backend_dev_t> out;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        enum ggml_backend_dev_type t = ggml_backend_dev_type(dev);
        if (t != GGML_BACKEND_DEVICE_TYPE_CPU && t != GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            out.push_back(dev);
        }
    }
    return out;
}

static bool read_exact(std::string & out, size_t n) {
    out.resize(n);
    size_t got = 0;
    while (got < n) {
        size_t r = fread(&out[got], 1, n - got, stdin);
        if (r == 0) {
            return false;
        }
        got += r;
    }
    return true;
}

// The completion of `prompt` in `out`: WHOLE, or, having said why, what kept it from being so.
static int complete(llama_model * model, const llama_vocab * vocab, const std::string & prompt, int n_predict, int n_threads, std::string & out) {
    const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, true, true);
    std::vector<llama_token> tokens(n_prompt > 0 ? n_prompt : 0);
    if (n_prompt < 1 || llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens.data(), tokens.size(), true, true) < 0) {
        fprintf(stderr, "academia-complete: the prompt could not be tokenized\n");
        return FAILED;
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_prompt + n_predict - 1;
    cparams.n_batch = n_prompt;
    cparams.no_perf = true;
    if (n_threads > 0) {
        cparams.n_threads = n_threads;
        cparams.n_threads_batch = n_threads;
    }
    llama_context * ctx = test_ends("completer-context") ? NULL : llama_init_from_model(model, cparams);
    if (ctx == NULL) {
        fprintf(stderr, "academia-complete: no context could be made\n");
        return NO_CONTEXT;
    }
    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    int ended = WHOLE;
    std::vector<char> piece(256);
    llama_batch batch = llama_batch_get_one(tokens.data(), tokens.size());
    llama_token next;
    for (int n_pos = 0; n_pos + batch.n_tokens < n_prompt + n_predict;) {
        if (llama_decode(ctx, batch)) {
            fprintf(stderr, "academia-complete: decoding failed\n");
            ended = FAILED;
            break;
        }
        n_pos += batch.n_tokens;
        next = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, next)) {
            break;
        }
        int n = llama_token_to_piece(vocab, next, piece.data(), (int32_t) piece.size(), 0, true);
        if (n < 0) {
            // The token is longer than the buffer: what is answered is its length, negated.
            piece.resize((size_t) -(int64_t) n);
            n = llama_token_to_piece(vocab, next, piece.data(), (int32_t) piece.size(), 0, true);
        }
        if (n < 0) {
            fprintf(stderr, "academia-complete: a token could not be read back\n");
            ended = FAILED;
            break;
        }
        out.append(piece.data(), n);
        batch = llama_batch_get_one(&next, 1);
    }
    llama_sampler_free(smpl);
    llama_free(ctx);
    return ended;
}

static int serve(llama_model * model, int n_threads) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    fprintf(stdout, "ready\n");
    fflush(stdout);
    char head[64];
    while (fgets(head, sizeof(head), stdin) != NULL) {
        unsigned long bytes = 0;
        int n_predict = 0;
        if (sscanf(head, "%lu %d", &bytes, &n_predict) != 2 || n_predict < 1) {
            fprintf(stderr, "academia-complete: a request's head is not \"<bytes> <tokens>\": %s", head);
            return 2;
        }
        std::string prompt;
        if (!read_exact(prompt, bytes)) {
            fprintf(stderr, "academia-complete: a request's prompt was cut short\n");
            return 2;
        }
        std::string out;
        int ended = complete(model, vocab, prompt, n_predict, n_threads, out);
        if (ended != WHOLE) {
            return ended;
        }
        fprintf(stdout, "%zu\n", out.size());
        fwrite(out.data(), 1, out.size(), stdout);
        fflush(stdout);
        if (test_ends("completer-answer")) {
            return FAILED;
        }
    }
    llama_model_free(model);
    return 0;
}

static llama_model * load(const std::string & path, llama_model_params mparams) {
    llama_model * model = llama_model_load_from_file(path.c_str(), mparams);
    if (model == NULL) {
        fprintf(stderr, "academia-complete: %s could not be loaded\n", path.c_str());
    }
    return model;
}

int main(int argc, char ** argv) {
    std::string path;
    long gpu_layers = 0;
    long gpu = 0;
    int n_threads = 0;
    bool list = false;
    for (int i = 1; i < argc; i++) {
        bool has_value = i + 1 < argc;
        if (strcmp(argv[i], "--list-devices") == 0) {
            list = true;
        } else if (strcmp(argv[i], "-m") == 0 && has_value) {
            path = argv[++i];
        } else if (strcmp(argv[i], "--gpu-layers") == 0 && has_value) {
            gpu_layers = strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--gpu") == 0 && has_value) {
            gpu = strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--threads") == 0 && has_value) {
            n_threads = (int) strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--test-end") == 0 && has_value) {
            test_end = argv[++i];
        } else {
            fprintf(stderr, "academia-complete: %s is not an option it takes\n", argv[i]);
            return 2;
        }
    }
    if (!list && path.empty()) {
        fprintf(stderr, "usage: academia-complete -m <model.gguf> [--gpu-layers <n>] [--gpu <n>] [--threads <n>] | --list-devices\n");
        return 2;
    }
#ifdef ACADEMIA_SYCL
    if (!sycl_has_gpu()) {
        // On standard output for --list-devices, on standard error otherwise, so that the
        // protocol's output carries nothing else.
        fprintf(list ? stdout : stderr, "%s\n", NO_DEVICE);
        return 1;
    }
#endif
    ggml_backend_load_all();
    std::vector<ggml_backend_dev_t> gpus = gpu_devices();
    if (list || gpu_layers > 0) {
        if (gpus.empty() || (!list && (gpu < 0 || (size_t) gpu >= gpus.size()))) {
            // On standard output for --list-devices, on standard error otherwise, so that the
            // protocol's output carries nothing else.
            fprintf(list ? stdout : stderr, "%s\n", NO_DEVICE);
            return 1;
        }
        if (list) {
            for (ggml_backend_dev_t dev : gpus) {
                printf("%s\t%s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
            }
            return 0;
        }
    }
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = (int32_t) gpu_layers;
    // Every layer on the one GPU device, none split across others.
    ggml_backend_dev_t one[2] = {gpu_layers > 0 ? gpus[gpu] : NULL, NULL};
    if (gpu_layers > 0) {
        mparams.devices = one;
        mparams.split_mode = LLAMA_SPLIT_MODE_NONE;
        mparams.main_gpu = 0;
    }
    if (test_end.compare(0, 18, "completer-loading:") == 0) {
        // llama.cpp asks it as it loads, and loads no further where it answers false.
        mparams.progress_callback = [](float, void *) { return !test_ends("completer-loading"); };
    }
    llama_model * model = load(path, mparams);
    // Asked again in case llama.cpp did not: the model is not said to be loaded.
    if (model == NULL || test_ends("completer-loading")) {
        return 1;
    }
    return serve(model, n_threads);
}
