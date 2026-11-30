// SPDX-License-Identifier: Apache-2.0
// Native vocab-only parity: goldens from local original Preview tokenizer
// (tokenizers 0.22.2, official isolated pre-split). No model weights/run.
#include "models/magi2-preview-conditioning.h"
#include "llama-ssd.h"
#include "ggml.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#endif

namespace {
const char * positive = "A small brass bell swings and rings three times in a quiet room.";
const char * negative = R"MAGI(Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards, low quality, worst quality, poor quality, noise, background noise, hiss, hum, buzz, crackle, static, compression artifacts, MP3 artifacts, digital clipping, distortion, muffled, muddy, unclear, echo, reverb, room echo, over-reverberated, hollow sound, distant, washed out, harsh, shrill, piercing, grating, tinny, thin sound, boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, jarring transition, sudden silence, looping artifact, music, instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, disorganized, messy, cheap sound, emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, undynamic, boring, reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, fake emotion, exaggerated, overly dramatic, melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, stuttering, stammering, mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, creaky voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, plosives, p-pops, coughing, clearing throat, sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural pauses, awkward silence, choppy, disconnected, multiple speakers, two voices, background talking, out of tune, off-key, autotune artifacts)MAGI";
const std::vector<llama_token> expected_positive = {32, 2526, 34844, 27491, 54891, 321, 23769, 2250, 2942, 303, 264, 11012, 2956, 13};
const std::vector<llama_token> expected_negative = {
    33, 1246, 40589, 11, 888, 325, 3736, 11, 1064, 11, 69942, 3447, 11, 64413, 11, 1647,
    11, 4138, 11, 34415, 11, 5167, 11, 1064, 11, 7830, 17024, 11, 11447, 4131, 11, 3238,
    4131, 11, 220, 41, 47, 36, 38, 24315, 46525, 11, 26381, 11, 31084, 11, 4799, 18645,
    11, 29463, 14336, 5888, 11, 29463, 14336, 11947, 11, 401, 9853, 11, 801, 876, 2974, 11,
    5605, 898, 385, 268, 46975, 11, 72115, 18645, 11, 1990, 6588, 11, 44318, 3870, 11, 2250,
    13795, 11, 1599, 1208, 303, 279, 3870, 11, 11107, 27484, 11, 3238, 4131, 11, 11447, 4131,
    11, 7604, 4131, 11, 11639, 11, 3870, 11639, 11, 195080, 11, 2696, 11, 29437, 11, 16966,
    273, 11, 1064, 11, 24315, 33877, 11, 220, 44, 47, 18, 33877, 11, 7143, 59771, 11,
    48193, 11, 295, 40929, 11, 76739, 11, 23644, 11, 1627, 11, 311, 21634, 11, 2956, 1627,
    11, 888, 5331, 415, 634, 639, 11, 40423, 4950, 11, 27786, 11, 36251, 680, 11, 24149,
    11, 13632, 473, 11, 57121, 11, 1046, 1060, 11, 24007, 3706, 11, 14979, 4950, 11, 688,
    5360, 11, 20869, 71065, 11, 9766, 220, 36, 48, 11, 888, 11147, 13908, 11, 41557, 3799,
    11, 492, 19254, 8869, 11, 10647, 20513, 11, 60477, 35426, 11, 4477, 11, 39594, 11, 82945,
    4268, 11, 60212, 11, 13041, 11639, 11, 43697, 4950, 6043, 11, 50240, 11, 801, 60120, 11,
    44318, 11, 11533, 4950, 11, 19169, 1657, 11, 9766, 9403, 11, 5418, 822, 11, 2199, 1657,
    11, 1391, 572, 5130, 11, 56055, 11, 21461, 11, 74574, 588, 11, 9766, 514, 87754, 11,
    1962, 4878, 11, 26859, 11, 5122, 494, 264, 5148, 11, 220, 32, 40, 7497, 11, 26388,
    11, 1414, 4534, 1284, 38274, 11, 220, 51, 51, 50, 11, 1583, 2747, 475, 11, 12062,
    19169, 11, 59097, 11, 37157, 21100, 11, 92947, 2319, 749, 11, 83752, 11, 1505, 286, 1155,
    11, 68079, 11, 632, 5943, 1653, 11, 18647, 11, 7234, 7497, 11, 87421, 286, 11, 352,
    64348, 286, 11, 37573, 9407, 11, 1678, 7874, 8540, 11, 5605, 68723, 18863, 11, 3743, 26670,
    2820, 11, 324, 12713, 11, 24602, 50775, 11, 272, 1072, 88, 7497, 11, 10463, 26850, 11,
    18477, 1471, 7573, 11, 13988, 10463, 10054, 11, 8545, 25108, 11, 76592, 57431, 3703, 11, 280,
    2226, 1821, 11, 280, 2195, 3595, 11, 38288, 286, 11, 31665, 26696, 11, 20127, 9825, 286,
    11, 11750, 2166, 4778, 11, 31178, 11, 11750, 2166, 6103, 11, 35917, 680, 11, 77959, 82868,
    11, 27817, 20513, 11, 45425, 3181, 11, 37792, 11, 5081, 20670, 11, 1330, 22589, 11, 3870,
    7169, 11, 680, 314, 24439, 11, 974, 15697, 11, 2979, 349, 2792, 33877,
};
void require(bool condition, const char * message) {
    if (!condition) { throw std::runtime_error(message); }
}
std::vector<llama_token> preview_tokens(const llama_model * model, const char * prompt) {
    const int32_t bytes = static_cast<int32_t>(std::strlen(prompt));
    const int32_t requested = llama_magi2_preview_text_tokenize(model, prompt, bytes, nullptr, 0);
    require(requested < 0 && requested != std::numeric_limits<int32_t>::min(), "Preview token sizing failed");
    std::vector<llama_token> ids(static_cast<size_t>(-requested));
    require(llama_magi2_preview_text_tokenize(model, prompt, bytes, ids.data(), int32_t(ids.size())) == -requested,
            "Preview tokenization failed");
    return ids;
}
// Opt-in real checkpoint verification, through the ordinary native loader and
// the exact conditioning API above. No separate scheduler, kernels or reader.
using clock_type = std::chrono::steady_clock;
double elapsed_seconds(clock_type::time_point start) {
    return std::chrono::duration<double>(clock_type::now() - start).count();
}

void write_exact(const std::filesystem::path & path, const void * data, size_t bytes) {
    require(!std::filesystem::exists(path), "conditioning artifact already exists");
    auto temporary = path;
    temporary += ".partial";
    require(!std::filesystem::exists(temporary), "partial conditioning artifact already exists");
    require(bytes <= size_t(std::numeric_limits<std::streamsize>::max()), "conditioning artifact too large");
    std::ofstream file(temporary, std::ios::binary);
    file.write(static_cast<const char *>(data), std::streamsize(bytes));
    file.close();
    require(bool(file) && std::filesystem::file_size(temporary) == bytes, "conditioning artifact write failed");
    std::filesystem::rename(temporary, path);
}

int encode_real(const char * path, const char * dir, int threads, int ubatch, const std::string & selection) {
    require(threads > 0 && ubatch > 0 && ubatch <= 429, "invalid native CPU threads/ubatch");
    require(selection == "both" || selection == "positive" || selection == "negative", "invalid conditioning branch selection");
    require(std::filesystem::is_directory(dir), "conditioning output directory not found");
    const uint16_t little_endian = 1;
    require(*reinterpret_cast<const unsigned char *>(&little_endian) == 1 && sizeof(float) == 4 &&
            sizeof(llama_token) == 4, "conditioning requires little-endian IEEE float32/int32");

    auto start = clock_type::now();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    mp.devices = no_devices;
    mp.n_gpu_layers = 0;
    mp.use_mmap = true;
    mp.use_mlock = false;
    std::array<llama_model_kv_override, 2> override{};
    override[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::snprintf(override[0].key, sizeof(override[0].key), "%s", "tokenizer.ggml.pre");
    std::snprintf(override[0].val_str, sizeof(override[0].val_str), "%s", "magi2-qwen35");
    mp.kv_overrides = override.data();
    std::puts("QWEN_REAL_MODEL_LOAD_START backend=CPU mmap=1");
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path, mp), llama_model_free);
    require(bool(model), "real native Qwen3.5 model load failed");
    require(llama_model_n_layer(model.get()) == 64 && llama_model_n_embd(model.get()) == 5120 &&
            llama_vocab_n_tokens(llama_model_get_vocab(model.get())) == 248320 &&
            llama_model_n_params(model.get()) > 20000000000ull,
            "not the full Preview Qwen3.5 geometry");
    std::printf("QWEN_REAL_MODEL_LOAD_PASS seconds=%.6f n_params=%llu bytes=%llu backend=CPU mmap=1\n",
        elapsed_seconds(start), (unsigned long long)llama_model_n_params(model.get()),
        (unsigned long long)llama_model_size(model.get()));

    const auto positive_ids = preview_tokens(model.get(), positive);
    const auto negative_ids = preview_tokens(model.get(), negative);
    require(positive_ids == expected_positive && negative_ids == expected_negative,
            "real-model tokenizer does not match official fixed prompt IDs");

    char error[512] = {};
    // The same host admission used by dense SSD contexts, not a new policy.
    const llama_ssd_override settings[] = {{"host.headroom_mib", "2048"}, {"host.budget_mib", "28672"}};
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> options(
        llama_ssd_options_create(nullptr, settings, 2, nullptr, error, sizeof(error)), llama_ssd_options_free);
    require(bool(options), error);
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 429;
    cp.n_ubatch = uint32_t(ubatch);
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.embeddings = false;
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.ssd_options = options.get();

    start = clock_type::now();
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    require(bool(ctx), "real native Qwen context initialization failed");
    std::printf("QWEN_REAL_CONTEXT_READY seconds=%.6f n_ctx=%u n_batch=%u n_ubatch=%u threads=%d\n",
        elapsed_seconds(start), llama_n_ctx(ctx.get()), llama_n_batch(ctx.get()), llama_n_ubatch(ctx.get()), threads);

    const auto branch = [&](const char * label, const std::vector<llama_token> & ids) {
        const size_t elements = ids.size() * llama_magi2_preview_text_width;
        const size_t bytes = elements * sizeof(float);
        auto * reservation = llama_ssd_host_reserve(ctx.get(), bytes, error, sizeof(error));
        require(reservation != nullptr, error);
        std::vector<float> features;
        try { features.resize(elements); }
        catch (...) { llama_ssd_host_reservation_finish(reservation, false); throw; }
        llama_ssd_host_reservation_finish(reservation, true);
        std::printf("QWEN_REAL_BRANCH_START branch=%s rows=%zu floats=%zu\n", label, ids.size(), elements);
        const auto begin = clock_type::now();
        require(llama_magi2_preview_text_encode(ctx.get(), ids.data(), ids.size(), features.data(),
                features.size(), error, sizeof(error)), error);
        const double seconds = elapsed_seconds(begin);
        for (size_t row = 0; row < ids.size(); ++row) {
            const auto * first = features.data() + row * llama_magi2_preview_text_width;
            const auto * last = first + llama_magi2_preview_text_width;
            require(std::all_of(first, last, [](float x) {
                return std::isfinite(x) && ggml_bf16_to_fp32(ggml_fp32_to_bf16(x)) == x;
            }), "real conditioning contains invalid or non-BF16-rounded value");
            const auto range = std::minmax_element(first, last);
            require(*range.first != *range.second, "constant real conditioning row");
        }
        const auto prefix = std::filesystem::path(dir) / (std::string("conditioning-") + label);
        write_exact(prefix.string() + ".f32le", features.data(), bytes);
        write_exact(prefix.string() + ".tokens.i32le", ids.data(), ids.size() * sizeof(llama_token));
        std::printf("QWEN_REAL_BRANCH_PASS branch=%s rows=%zu floats=%zu bytes=%zu seconds=%.6f finite=1 nonconstant=1 bf16_rounded=1\n",
            label, ids.size(), elements, bytes, seconds);
    };
    if (selection != "negative") {
        branch("positive", positive_ids);
        llama_ssd_host_note_memory_change(ctx.get());
    }
    if (selection != "positive") {
        branch("negative", negative_ids);
        llama_ssd_host_note_memory_change(ctx.get());
    }
    ctx.reset();
    model.reset();
#if defined(__APPLE__) || defined(__linux__)
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
        const auto rss = uint64_t(usage.ru_maxrss);
#else
        const auto rss = uint64_t(usage.ru_maxrss) * 1024;
#endif
        std::printf("QWEN_REAL_ENCODER_MAXRSS bytes=%llu\n", (unsigned long long)rss);
    }
#endif
    std::printf("QWEN_REAL_ENCODER_COMPLETE branches=%s backend=CPU\n", selection.c_str());
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    try {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        if ((argc == 6 || argc == 7) && std::string(argv[1]) == "--encode-real") {
            return encode_real(argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]), argc == 7 ? argv[6] : "both");
        }
        require(argc == 2, "usage: test-magi2-preview-conditioning QWEN35_VOCAB_ONLY.gguf | --encode-real QWEN35_BF16.gguf OUT_DIR CPU_THREADS UBATCH [both|positive|negative]");
        llama_model_params params = llama_model_default_params();
        params.vocab_only = true;
        params.n_gpu_layers = 0;
        ggml_backend_dev_t no_devices[] = { nullptr };
        params.devices = no_devices;
        std::array<llama_model_kv_override, 2> override{};
        override[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        std::snprintf(override[0].key, sizeof(override[0].key), "%s", "tokenizer.ggml.pre");
        std::snprintf(override[0].val_str, sizeof(override[0].val_str), "%s", "magi2-qwen35");
        params.kv_overrides = override.data();
        std::unique_ptr<llama_model, decltype(&llama_model_free)> preview(
            llama_model_load_from_file(argv[1], params), llama_model_free);
        require(bool(preview), "cannot load native Preview vocabulary");
        require(preview_tokens(preview.get(), positive) == expected_positive, "fixed positive token ID mismatch");
        require(preview_tokens(preview.get(), negative) == expected_negative, "fixed negative token ID mismatch");
        require(preview_tokens(preview.get(), u8"\u4f60\u597d\u4e16\u754c") == std::vector<llama_token>({95933, 95887, 96278, 96418}), "CJK isolation mismatch");
        require(preview_tokens(preview.get(), "Bright JPEG") == std::vector<llama_token>({33,1246,220,41,47,36,38}), "ASCII isolation mismatch");
        require(preview_tokens(preview.get(), u8"a𠀀b𠮷c") == std::vector<llama_token>({64,172,61084,222,65,172,254,106,115,66}), "supplementary scalar mismatch");
        std::string too_long;
        for (int i = 0; i < 7100; ++i) { too_long += " a"; }
        require(preview_tokens(preview.get(), too_long.c_str()).size() == 7000, "right truncation missing");
        std::puts("MAGI2_QWEN35_TOKEN_IDS_PASS positive=14 negative=429 native_vocab_only=1");

        params.kv_overrides = nullptr;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> vanilla(
            llama_model_load_from_file(argv[1], params), llama_model_free);
        require(bool(vanilla), "cannot load ordinary Qwen3.5 vocabulary");
        const auto ordinary_count = llama_tokenize(llama_model_get_vocab(vanilla.get()), negative,
            int32_t(std::strlen(negative)), nullptr, 0, false, true);
        require(ordinary_count == -416, "ordinary Qwen3.5 tokenizer changed");
        require(llama_magi2_preview_text_tokenize(vanilla.get(), positive, int32_t(std::strlen(positive)), nullptr, 0)
                == std::numeric_limits<int32_t>::min(), "ordinary Qwen3.5 vocabulary accepted as Preview");
        std::puts("MAGI2_QWEN35_VANILLA_UNCHANGED negative=416");
        char error[256] = {};
        require(!llama_magi2_preview_text_encode(nullptr, nullptr, 0, nullptr, 0, error, sizeof(error)) && error[0],
                "missing context was accepted");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "MAGI-2 conditioning test: %s\n", e.what());
        return 1;
    }
}
