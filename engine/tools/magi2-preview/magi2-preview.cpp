// SPDX-License-Identifier: Apache-2.0
#include "llama-magi2.h"
#include "models/magi2-preview-conditioning.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  define NOMINMAX
#  include <windows.h>
#  include <shellapi.h>
#endif

namespace {
using options = std::map<std::string, std::string>;
namespace fs = std::filesystem;
volatile std::sig_atomic_t interrupted = 0;
constexpr size_t max_prompt_bytes = 1 << 20;

void on_interrupt(int) { interrupted = 1; }

void usage() {
    std::puts(
        "Usage: inferssd-magi2-preview --model PREVIEW_INDEX --text-encoder QWEN_GGUF\n"
        "    --turbo TURBO_INDEX --audio AUDIO_INDEX --prompt-file UTF8_FILE\n"
        "    --output-dir EMPTY_DIR --device GGML_NAME [options]\n"
        "Options:\n"
        "    --negative-prompt-file FILE  Override the official negative prompt (empty file disables it)\n"
        "    --width N --height N         Multiples of 16, default 448 by 256\n"
        "    --steps N --seed N           Denoising steps (1-100), default 100, seed 42\n"
        "    --threads N                  CPU threads\n"
        "    --ssd-settings FILE          InferSSD settings TOML\n"
        "    --telemetry FILE             InferSSD JSONL telemetry\n"
        "Inputs are NFC UTF-8. The tool writes video.rgb and audio.f32le.");
}

std::vector<std::string> arguments(int argc, char ** argv) {
#ifdef _WIN32
    (void) argv;
    std::unique_ptr<wchar_t *, decltype(&LocalFree)> wide(
        CommandLineToArgvW(GetCommandLineW(), &argc), LocalFree);
    if (!wide) { throw std::runtime_error("cannot read Windows command line"); }
    std::vector<std::string> result;
    for (int i = 1; i < argc; ++i) {
        const auto * arg = wide.get()[i];
        const int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, arg, -1, nullptr, 0, nullptr, nullptr);
        if (size <= 0) { throw std::runtime_error("invalid Windows command line argument"); }
        std::string value(size, '\0');
        if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, arg, -1, value.data(), size, nullptr, nullptr)) {
            throw std::runtime_error("cannot convert Windows command line to UTF-8");
        }
        value.pop_back();
        result.push_back(std::move(value));
    }
    return result;
#else
    return {argv + 1, argv + argc};
#endif
}

options parse(const std::vector<std::string> & args) {
    const std::array<std::string, 13> allowed = { "--model", "--text-encoder", "--turbo", "--audio",
        "--prompt-file", "--negative-prompt-file", "--output-dir", "--device", "--width", "--height",
        "--steps", "--seed", "--threads" };
    options result;
    for (size_t i = 0; i < args.size(); i += 2) {
        const auto & key = args[i];
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end() &&
                key != "--ssd-settings" && key != "--telemetry") {
            throw std::runtime_error("unknown option " + key);
        }
        if (i + 1 >= args.size() || args[i + 1].empty() || args[i + 1].compare(0, 2, "--") == 0 ||
                !result.emplace(key, args[i + 1]).second) {
            throw std::runtime_error("missing value or duplicate option " + key);
        }
    }
    return result;
}

const std::string & required(const options & args, const char * name) {
    const auto it = args.find(name);
    if (it == args.end()) { throw std::runtime_error(std::string("missing ") + name); }
    return it->second;
}

const char * optional(const options & args, const char * name) {
    const auto it = args.find(name);
    return it == args.end() ? nullptr : it->second.c_str();
}

template<class T>
T number(const options & args, const char * name, T fallback, T minimum, T maximum) {
    const auto it = args.find(name);
    if (it == args.end()) { return fallback; }
    const auto & input = it->second;
    T value{};
    const char * end = input.data() + input.size();
    const auto parsed = std::from_chars(input.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < minimum || value > maximum) {
        throw std::runtime_error(std::string("invalid number for ") + name);
    }
    return value;
}

std::string prompt_file(const std::string & path) {
    std::ifstream file(fs::u8path(path), std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open prompt file " + path); }
    std::string text(max_prompt_bytes + 1, '\0');
    file.read(text.data(), text.size());
    if (file.bad() || size_t(file.gcount()) > max_prompt_bytes) {
        throw std::runtime_error("prompt must be a readable UTF-8 file of at most 1 MiB");
    }
    text.resize(size_t(file.gcount()));
    return text;
}

std::vector<llama_token> tokenize(const llama_model * model, const std::string & text) {
    const auto bytes = int32_t(text.size());
    const auto count = llama_magi2_preview_text_tokenize(model, text.data(), bytes, nullptr, 0);
    if (count == std::numeric_limits<int32_t>::min()) { throw std::runtime_error("cannot tokenize MAGI-2 prompt"); }
    if (count == 0) { return {}; }
    std::vector<llama_token> ids(size_t(-count), 0);
    if (llama_magi2_preview_text_tokenize(model, text.data(), bytes, ids.data(), -count) != -count) {
        throw std::runtime_error("cannot tokenize MAGI-2 prompt");
    }
    return ids;
}

struct conditioning {
    std::vector<float> positive, negative;
    int32_t positive_rows = 0, negative_rows = 0;
};

conditioning encode_text(const char * path, const std::string & prompt, const std::string & negative,
        int32_t threads, const llama_ssd_options * ssd) {
    auto mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    mp.devices = no_devices;
    mp.n_gpu_layers = 0;
    mp.use_mmap = true;
    std::array<llama_model_kv_override, 2> overrides{};
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::snprintf(overrides[0].key, sizeof(overrides[0].key), "tokenizer.ggml.pre");
    std::snprintf(overrides[0].val_str, sizeof(overrides[0].val_str), "magi2-qwen35");
    mp.kv_overrides = overrides.data();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(path, mp), llama_model_free);
    if (!model) { throw std::runtime_error("cannot load Qwen3.5 text encoder"); }
    const auto positive_ids = tokenize(model.get(), prompt);
    const auto negative_ids = tokenize(model.get(), negative);
    if (positive_ids.empty()) { throw std::runtime_error("positive prompt has no tokens"); }

    auto cp = llama_context_default_params();
    cp.n_batch = uint32_t(std::max(positive_ids.size(), negative_ids.size()));
    cp.n_ctx = cp.n_batch;
    cp.n_ubatch = std::min(cp.n_batch, uint32_t(256));
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.ssd_options = ssd;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(llama_init_from_model(model.get(), cp), llama_free);
    if (!context) { throw std::runtime_error("cannot initialize Qwen3.5 text encoder"); }

    char error[512]{};
    const auto branch = [&](const std::vector<llama_token> & ids, std::vector<float> & values) {
        if (ids.empty()) { return; }
        const size_t elements = ids.size() * LLAMA_MAGI2_PREVIEW_TEXT_CHANNELS;
        auto * grant = llama_ssd_host_reserve(context.get(), elements * sizeof(float), error, sizeof(error));
        if (!grant) { throw std::runtime_error(error); }
        try { values.resize(elements); }
        catch (...) { llama_ssd_host_reservation_finish(grant, false); throw; }
        llama_ssd_host_reservation_finish(grant, true);
        if (!llama_magi2_preview_text_encode(context.get(), ids.data(), ids.size(), values.data(),
                values.size(), error, sizeof(error))) {
            throw std::runtime_error(error);
        }
    };
    conditioning result;
    branch(positive_ids, result.positive);
    branch(negative_ids, result.negative);
    result.positive_rows = int32_t(positive_ids.size());
    result.negative_rows = int32_t(negative_ids.size());
    return result;
}

bool progress(size_t step, int32_t layer, uint64_t, void *) {
    if (layer == 0) { std::fprintf(stderr, "MAGI-2 denoising step %zu\n", step + 1); }
    return !interrupted;
}

void write_raw(const fs::path & path, const void * data, size_t size) {
    if (size > size_t(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("raw output exceeds supported file size");
    }
    auto temporary = path;
    temporary += ".partial";
    std::ofstream file(temporary, std::ios::binary);
    file.write(static_cast<const char *>(data), std::streamsize(size));
    file.close();
    if (!file) { throw std::runtime_error("cannot write raw output"); }
    fs::rename(temporary, path);
}

int run(const options & args) {
    const auto & model = required(args, "--model");
    const auto & text_encoder = required(args, "--text-encoder");
    const auto & turbo = required(args, "--turbo");
    const auto & audio = required(args, "--audio");
    const auto & device = required(args, "--device");
    const auto out = fs::u8path(required(args, "--output-dir"));
    const auto prompt = prompt_file(required(args, "--prompt-file"));
    const char * negative_file = optional(args, "--negative-prompt-file");
    const auto negative = negative_file ? prompt_file(negative_file) : llama_magi2_preview_default_negative_prompt();
    if (prompt.empty()) { throw std::runtime_error("prompt is empty"); }
    if (!fs::is_directory(out) || !fs::is_empty(out)) {
        throw std::runtime_error("output directory must already exist and be empty");
    }
    for (const auto * file : { &model, &text_encoder, &turbo, &audio }) {
        if (!fs::is_regular_file(fs::u8path(*file))) { throw std::runtime_error("missing model input " + *file); }
    }
    const int32_t width = number<int32_t>(args, "--width", 448, 16, INT32_MAX);
    const int32_t height = number<int32_t>(args, "--height", 256, 16, INT32_MAX);
    const int32_t steps = number<int32_t>(args, "--steps", 100, 1, 100);
    const uint64_t seed = number<uint64_t>(args, "--seed", 42, 0, UINT64_MAX);
    const auto default_threads = int32_t(std::max(1u, std::thread::hardware_concurrency()));
    const int32_t threads = number<int32_t>(args, "--threads", default_threads, 1, INT32_MAX);

    char error[512]{};
    size_t nv = 0, na = 0;
    if (!llama_magi2_preview_latent_sizes(width, height, &nv, &na, error, sizeof(error))) {
        throw std::runtime_error(error);
    }
    constexpr size_t rgb_stride = 3 * 125;
    const uint16_t little = 1;
    if (*reinterpret_cast<const uint8_t *>(&little) != 1 || sizeof(float) != 4) {
        throw std::runtime_error("raw media requires little-endian float32");
    }
    if (size_t(width) > SIZE_MAX / rgb_stride / size_t(height)) {
        throw std::runtime_error("raw video output is too large");
    }

    ggml_backend_load_all();
    if (!ggml_backend_dev_by_name(device.c_str())) { throw std::runtime_error("GGML device not found: " + device); }
    const char * settings = optional(args, "--ssd-settings");
    const char * telemetry = optional(args, "--telemetry");
    const llama_ssd_override automatic[] = {{ "vram.budget", "auto" }};
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> ssd(
        llama_ssd_options_create(settings, settings ? nullptr : automatic, settings ? 0 : 1,
            telemetry, error, sizeof(error)), llama_ssd_options_free);
    if (!ssd) { throw std::runtime_error(error); }

    std::fprintf(stderr, "MAGI-2 encoding text\n");
    // Do not attach the denoiser trace or CUDA model placement to the CPU-only Qwen context.
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> text_ssd(
        llama_ssd_options_create(settings, nullptr, 0, nullptr, error, sizeof(error)), llama_ssd_options_free);
    if (!text_ssd) { throw std::runtime_error(error); }
    const auto text = encode_text(text_encoder.c_str(), prompt, negative, threads, text_ssd.get());
    if (interrupted) { return 130; }
    std::unique_ptr<llama_magi2_preview_session, decltype(&llama_magi2_preview_close)> session(
        llama_magi2_preview_open(model.c_str(), device.c_str(), threads, ssd.get(), error, sizeof(error)),
        llama_magi2_preview_close);
    if (!session) { throw std::runtime_error(error); }

    std::vector<float> v(nv), a(na), out_v(nv), out_a(na);
    if (!llama_magi2_preview_initialize_noise(width, height, seed, {v.data(), nv}, {a.data(), na}, error, sizeof(error))) {
        throw std::runtime_error(error);
    }
    const llama_magi2_preview_request request{ width, height, steps, text.positive_rows, text.negative_rows,
        {v.data(), nv}, {a.data(), na}, {text.positive.data(), text.positive.size()},
        {text.negative.data(), text.negative.size()}, {out_v.data(), nv}, {out_a.data(), na} };
    llama_magi2_preview_stats stats{};
    const auto status = llama_magi2_preview_denoise(session.get(), &request, &stats, progress, nullptr, error, sizeof(error));
    if (status == LLAMA_MAGI2_PREVIEW_CANCELLED || interrupted) { return 130; }
    if (status != LLAMA_MAGI2_PREVIEW_OK) { throw std::runtime_error(error); }
    std::fprintf(stderr, "MAGI-2 denoise %.3f s, %llu expert reads, %llu read bytes\n",
        stats.denoise_us / 1e6, (unsigned long long) stats.expert_reads, (unsigned long long) stats.expert_read_bytes);

    std::fprintf(stderr, "MAGI-2 decoding video\n");
    std::vector<uint8_t> rgb(size_t(width) * size_t(height) * rgb_stride);
    if (!llama_magi2_preview_decode_video_rgb8(session.get(), turbo.c_str(), width, height, {out_v.data(), nv},
            rgb.data(), rgb.size(), nullptr, error, sizeof(error))) {
        throw std::runtime_error(error);
    }
    if (interrupted) { return 130; }
    std::fprintf(stderr, "MAGI-2 decoding audio\n");
    std::vector<float> pcm(441000 * 2);
    if (!llama_magi2_preview_decode_audio_pcm(session.get(), audio.c_str(), {out_a.data(), na},
            {pcm.data(), pcm.size()}, nullptr, error, sizeof(error))) {
        throw std::runtime_error(error);
    }
    if (interrupted) { return 130; }
    write_raw(out / "video.rgb", rgb.data(), rgb.size());
    write_raw(out / "audio.f32le", pcm.data(), pcm.size() * sizeof(float));
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    try {
        const auto args = arguments(argc, argv);
        if (args.empty() || (args.size() == 1 && args.front() == "--help")) {
            usage();
            return args.empty() ? 2 : 0;
        }
        std::signal(SIGINT, on_interrupt);
        return run(parse(args));
    } catch (const std::exception & e) {
        std::fprintf(stderr, "MAGI-2 Preview: %s\n", e.what());
        return 1;
    }
}
