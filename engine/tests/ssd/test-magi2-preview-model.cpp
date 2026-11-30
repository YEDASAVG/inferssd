// SPDX-License-Identifier: Apache-2.0
#include "llama-magi2.h"
#include "../../src/ssd/magi2-private-lowram-budget.h"

#if defined(LLAMA_MAGI2_TEST_SCHEMA)
#include "models/magi2-preview-model.h"
#include "models/magi2-preview-pipeline.h"
#include "ssd/options.h"
#include "ssd/cpu-runtime.h"
#if defined(__APPLE__)
#include "ggml-ssd/telemetry/same-run-window.h"
#endif
#endif

#include "nlohmann/json.hpp"
extern "C" {
#include "sha256.h"
}

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <chrono>
#include <memory>
#include <string>
#include <vector>
#include <utility>
#include <cstdio>
#include <cmath>
#include <set>
#include <stdexcept>

#ifdef __APPLE__
#include <libproc.h>
#include <poll.h>
#include <fcntl.h>
#include <cerrno>
#include <cstdlib>
#include <thread>
#include <sys/stat.h>
#if defined(LLAMA_MAGI2_TEST_SCHEMA)
#include "ggml-ssd/host/ledger-native.h"
#endif
#include <sys/resource.h>
#include <unistd.h>
#endif

struct process_usage {
    uint64_t disk_read_bytes = 0, lifetime_peak_footprint = 0;
    bool observed = false;
};

static process_usage process_usage_now() {
#ifdef __APPLE__
    rusage_info_v4 value{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&value)) == 0) {
        return {value.ri_diskio_bytesread, value.ri_lifetime_max_phys_footprint, true};
    }
#endif
    return {};
}


static void require(bool condition, const char * message) {
    if (!condition) { throw std::runtime_error(message); }
}

static std::string sha_hex(const void * data, size_t bytes);

struct native_smoke_media {
    const char * turbo_manifest = nullptr, * rgb_output = nullptr;
    const char * audio_manifest = nullptr, * pcm_output = nullptr;
};

struct native_smoke_conditioning {
    std::vector<float> positive, negative;
    std::string capture_sha256;
};


static int run_denoise_smoke(const char * source, const char * device, const char * trace,
        int width, int height, int stop_after, bool fused_hc,
        const native_smoke_media & media = {}, const native_smoke_conditioning * real = nullptr, int32_t steps = 1) {
    require(steps >= 1 && steps <= 100, "invalid Preview smoke step count");
    require(bool(media.turbo_manifest) == bool(media.rgb_output) &&
            bool(media.audio_manifest) == bool(media.pcm_output) &&
            (!media.pcm_output || media.rgb_output), "incomplete native media proof paths");
    if (media.rgb_output) {
        require(!std::filesystem::exists(std::filesystem::u8path(media.rgb_output)), "refusing to replace RGB proof file");
    }
    if (media.pcm_output) {
        require(!std::filesystem::exists(std::filesystem::u8path(media.pcm_output)) &&
                std::filesystem::absolute(std::filesystem::u8path(media.rgb_output)).lexically_normal() !=
                std::filesystem::absolute(std::filesystem::u8path(media.pcm_output)).lexically_normal(),
            "PCM proof file exists or aliases RGB");
    }
    char error[512] = {};
    const llama_ssd_override config[] = {{"vram.budget", "auto"}, {"model.hc_fused", fused_hc ? "1" : "0"}};
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> options(
        llama_ssd_options_create(nullptr, config, 2, trace, error, sizeof(error)), llama_ssd_options_free);
    require(bool(options), error);

    const auto before_load = std::chrono::steady_clock::now();
    const auto load_counters = process_usage_now();
    std::unique_ptr<llama_magi2_preview_session, decltype(&llama_magi2_preview_close)> session(
        llama_magi2_preview_open(source, device, 6, options.get(), error, sizeof(error)), llama_magi2_preview_close);
    require(bool(session), error);
    const auto load_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - before_load).count();
    std::printf("MAGI2_PREVIEW_RESIDENT_PASS device=%s load_us=%lld\n", device, static_cast<long long>(load_us));
    std::fflush(stdout);

    size_t nv = 0, na = 0;
    require(llama_magi2_preview_latent_sizes(width, height, &nv, &na, error, sizeof(error)), error);
    std::vector<float> v(nv), a(na), c, u;
    std::vector<float> result_v(v.size()), result_a(a.size());
    require(llama_magi2_preview_initialize_noise(width, height, 42, {v.data(), v.size()},
        {a.data(), a.size()}, error, sizeof(error)), error);
    if (!real) {
        // Deliberately synthetic conditioning to verify wiring only.
        c.resize(LLAMA_MAGI2_PREVIEW_TEXT_CHANNELS * 2);
        u.resize(LLAMA_MAGI2_PREVIEW_TEXT_CHANNELS);
        for (size_t i = 0; i < c.size(); ++i) { c[i] = .07f * std::sin(.013f * float(i)); }
        for (size_t i = 0; i < u.size(); ++i) { u[i] = .05f * std::cos(.009f * float(i)); }
    } else {
        std::printf("MAGI2_PREVIEW_NATIVE_CONDITION capture_sha256=%s native_rng=1 exact_reference=0\n",
            real->capture_sha256.c_str());
    }
    const auto & cond = real ? real->positive : c;
    const auto & uncond = real ? real->negative : u;
    const int32_t nc = real ? 14 : 2, nu = real ? 429 : 1;
    std::printf("MAGI2_PREVIEW_INPUT_HASH video=%s audio=%s cond=%s uncond=%s\n",
        sha_hex(v.data(), v.size()*sizeof(float)).c_str(), sha_hex(a.data(), a.size()*sizeof(float)).c_str(),
        sha_hex(cond.data(), cond.size()*sizeof(float)).c_str(), sha_hex(uncond.data(), uncond.size()*sizeof(float)).c_str());
    const llama_magi2_preview_request request{width, height, steps, nc, nu, {v.data(), v.size()}, {a.data(), a.size()},
        {cond.data(), cond.size()}, {uncond.data(), uncond.size()}, {result_v.data(), result_v.size()}, {result_a.data(), result_a.size()}};
    llama_magi2_preview_stats stats{};
    const auto denoise_counters = process_usage_now();
    const auto status = llama_magi2_preview_denoise(session.get(), &request, &stats,
        [](size_t step, int32_t layer, uint64_t us, void * data) {
            const int stop = *static_cast<const int *>(data);
            if (layer % 5 == 0 || layer == 39 || layer == stop) {
                std::printf("MAGI2_PREVIEW_BLOCK step=%zu layer=%d wall_us=%llu\n", step, layer,
                            static_cast<unsigned long long>(us));
                std::fflush(stdout);
            }
            return layer != stop;
        }, &stop_after, error, sizeof(error));
    if (stop_after >= 0) {
        require(status == LLAMA_MAGI2_PREVIEW_CANCELLED, error[0] ? error : "did not cancel after the requested block");
        const auto nonzero = [](float x) { return x != 0.0f; };
        require(std::none_of(result_v.begin(), result_v.end(), nonzero) &&
            std::none_of(result_a.begin(), result_a.end(), nonzero), "cancelled graph published partial latents");
        std::printf("MAGI2_PREVIEW_BLOCK_PROBE layer=%d shape=%dx%d cancelled_without_outputs=1\n", stop_after, width, height);
        return 0;
    }
    require(status == LLAMA_MAGI2_PREVIEW_OK, error);
    const auto final_counters = process_usage_now();
    const auto delta = [](const std::vector<float> & a0, const std::vector<float> & a1) {
        double sum = 0;
        for (size_t i = 0; i < a0.size(); ++i) {
            require(std::isfinite(a1[i]), "nonfinite denoiser output");
            const double d = double(a1[i]) - a0[i];
            sum += d * d;
        }
        return std::sqrt(sum / a0.size());
    };
    const double d_v = delta(v, result_v), d_a = delta(a, result_a);
    require(d_v > 1e-6 && d_a > 1e-6 && stats.expert_calls == 36*uint64_t(steps) && stats.expert_reads > 0,
        "denoiser did not update both native latents or did not read actual experts");
    std::printf("MAGI2_PREVIEW_DENOISE_SMOKE device=%s shape=%dx%d steps=%d blocks=40 synthetic_conditioning=%d "
        "expert_calls=%llu read_requests=%llu runtime_bytes=%llu request_prepare_us=%llu denoise_us=%llu "
        "peak_device_workspace_bytes=%zu video_update_rms=%.7g audio_update_rms=%.7g\n",
        device, width, height, steps, real ? 0 : 1, static_cast<unsigned long long>(stats.expert_calls),
        static_cast<unsigned long long>(stats.expert_reads), static_cast<unsigned long long>(stats.expert_read_bytes),
        static_cast<unsigned long long>(stats.preparation_us), static_cast<unsigned long long>(stats.denoise_us),
        stats.peak_device_workspace_bytes, d_v, d_a);
    if (load_counters.observed && denoise_counters.observed && final_counters.observed &&
            load_counters.disk_read_bytes <= denoise_counters.disk_read_bytes &&
            denoise_counters.disk_read_bytes <= final_counters.disk_read_bytes) {
        std::printf("MAGI2_PREVIEW_DARWIN_USAGE load_disk_read_bytes=%llu request_disk_read_bytes=%llu "
            "lifetime_peak_phys_footprint=%llu\n",
            static_cast<unsigned long long>(denoise_counters.disk_read_bytes - load_counters.disk_read_bytes),
            static_cast<unsigned long long>(final_counters.disk_read_bytes - denoise_counters.disk_read_bytes),
            static_cast<unsigned long long>(final_counters.lifetime_peak_footprint));
    }
    if (media.turbo_manifest && media.rgb_output) {
        // Keep the validated full-shape denoised latents independently
        // recoverable. A later codec/device refusal must not turn into an
        // unnecessary repeat of the original expensive expert pass.
        if (real && width == 448 && height == 256) {
            const auto video_path = std::filesystem::u8path(std::string(media.rgb_output) + ".video-latent.f32le");
            const auto audio_path = std::filesystem::u8path(std::string(media.rgb_output) + ".audio-latent.f32le");
            require(!std::filesystem::exists(video_path) && !std::filesystem::exists(audio_path),
                "refusing to replace completed latent checkpoints");
            const auto write_latent = [](const std::filesystem::path & path, const std::vector<float> & data) {
                const size_t bytes = data.size()*sizeof(float);
                std::ofstream out(path, std::ios::binary);
                require(bool(out.write(reinterpret_cast<const char *>(data.data()), bytes)) && bool(out.flush()),
                    "cannot write completed native latent checkpoint");
                return sha_hex(data.data(), bytes);
            };
            const auto video_sha = write_latent(video_path, result_v);
            const auto audio_sha = write_latent(audio_path, result_a);
            std::printf("MAGI2_PREVIEW_LATENT_CHECKPOINT video_floats=%zu audio_floats=%zu video_sha=%s audio_sha=%s\n",
                result_v.size(), result_a.size(), video_sha.c_str(), audio_sha.c_str());
        }
        std::puts("MAGI2_PREVIEW_NATIVE_VIDEO_BEGIN");
        std::fflush(stdout);
        constexpr size_t frames = 125, channels = 3;
        std::vector<uint8_t> rgb(size_t(width)*height*frames*channels);
        llama_magi2_preview_video_stats decode{};
        const auto started = std::chrono::steady_clock::now();
        require(llama_magi2_preview_decode_video_rgb8(session.get(), media.turbo_manifest, width, height,
            {result_v.data(), result_v.size()}, rgb.data(), rgb.size(), &decode, error, sizeof(error)), error);
        const auto video_wall_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count();
        const auto extrema = std::minmax_element(rgb.begin(), rgb.end());
        require(*extrema.first < *extrema.second && decode.stages > 0, "constant or empty RGB output");

        std::vector<float> pcm;
        llama_magi2_preview_audio_stats audio{};
        constexpr size_t stereo_frames = 441000;
        long long audio_wall_us = 0;
        double stereo_rms = 0, stereo_diff_rms = 0;
        if (media.audio_manifest && media.pcm_output) {
            std::puts("MAGI2_PREVIEW_NATIVE_AUDIO_BEGIN");
            std::fflush(stdout);
            pcm.resize(stereo_frames*2);
            const auto audio_started = std::chrono::steady_clock::now();
            require(llama_magi2_preview_decode_audio_pcm(session.get(), media.audio_manifest,
                {result_a.data(), result_a.size()}, {pcm.data(), pcm.size()}, &audio, error, sizeof(error)), error);
            audio_wall_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - audio_started).count();
            double sq = 0, stereo_diff = 0;
            for (size_t i = 0; i < stereo_frames; ++i) {
                const double left = pcm[i*2], right = pcm[i*2+1];
                require(std::isfinite(left) && std::isfinite(right), "nonfinite native PCM");
                sq += left*left + right*right;
                stereo_diff += (left-right)*(left-right);
            }
            stereo_rms = std::sqrt(sq/(stereo_frames*2));
            stereo_diff_rms = std::sqrt(stereo_diff/stereo_frames);
            require(stereo_rms > 1e-6 && stereo_diff_rms > 1e-6 && audio.stages > 0, "empty or mono native PCM");
        }

        // Do not write a partial pair if either requested native decoder fails.
        std::ofstream rgb_file(std::filesystem::u8path(media.rgb_output), std::ios::binary);
        require(bool(rgb_file.write(reinterpret_cast<const char *>(rgb.data()), rgb.size())) && bool(rgb_file.flush()),
            "cannot write RGB proof");
        std::printf("MAGI2_PREVIEW_VIDEO_SMOKE shape=%dx%d frames=%zu fps=12.5 decode_graph_us=%llu decode_wall_us=%lld "
            "rgb_sha=%s synthetic_conditioning=%d audio_decoded=%d\n", width, height, frames,
            static_cast<unsigned long long>(decode.graph_wall_us), static_cast<long long>(video_wall_us),
            sha_hex(rgb.data(), rgb.size()).c_str(), real ? 0 : 1, pcm.empty() ? 0 : 1);
        if (!pcm.empty()) {
            std::ofstream pcm_file(std::filesystem::u8path(media.pcm_output), std::ios::binary);
            const size_t bytes = pcm.size()*sizeof(float);
            require(bool(pcm_file.write(reinterpret_cast<const char *>(pcm.data()), bytes)) && bool(pcm_file.flush()),
                "cannot write PCM proof");
            std::printf("MAGI2_PREVIEW_AUDIO_SMOKE stereo_frames=%zu hz=44100 rms=%.8g stereo_diff_rms=%.8g "
                "decode_graph_us=%llu resample_us=%llu audio_wall_us=%lld pcm_sha=%s\n",
                stereo_frames, stereo_rms, stereo_diff_rms, static_cast<unsigned long long>(audio.graph_wall_us),
                static_cast<unsigned long long>(audio.resample_us), audio_wall_us, sha_hex(pcm.data(), bytes).c_str());
        }
        const auto after_media = process_usage_now();
        if (final_counters.observed && after_media.observed && after_media.disk_read_bytes >= final_counters.disk_read_bytes) {
            std::printf("MAGI2_PREVIEW_DARWIN_MEDIA_USAGE media_disk_read_bytes=%llu lifetime_peak_phys_footprint=%llu\n",
                static_cast<unsigned long long>(after_media.disk_read_bytes - final_counters.disk_read_bytes),
                static_cast<unsigned long long>(after_media.lifetime_peak_footprint));
        }
    }
    return 0;
}

using json = nlohmann::json;
namespace fs = std::filesystem;

static std::string sha_hex(const void * data, size_t bytes) {
    const char digits[] = "0123456789abcdef";
    unsigned char sum[SHA256_DIGEST_SIZE]{};
    sha256_hash(sum, static_cast<const unsigned char *>(data), bytes);
    std::string result(2 * sizeof(sum), 0);
    for (size_t i = 0; i < sizeof(sum); ++i) {
        result[2*i] = digits[sum[i] >> 4];
        result[2*i+1] = digits[sum[i] & 0x0f];
    }
    return result;
}

static std::vector<char> read_metadata(const fs::path & file, size_t limit) {
    const auto size = fs::file_size(file);
    require(size && size <= limit, "unexpected metadata file size");
    std::ifstream in(file, std::ios::binary);
    std::vector<char> bytes(static_cast<size_t>(size));
    require(bool(in.read(bytes.data(), bytes.size())) && in.peek() == std::ifstream::traits_type::eof(),
        "cannot read fixed metadata file");
    return bytes;
}

static std::vector<float> read_tensor(const fs::path & entries_dir, const json & j,
        size_t rows, size_t channels, const char * order) {
    require(j.at("dtype") == "f32le" && j.at("shape") == json::array({rows, channels}) && j.at("row_order") == order,
        "replay tensor dtype, shape or row order mismatch");
    const fs::path name = fs::u8path(j.at("file").get<std::string>());
    require(!name.empty() && name.filename() == name && name != "." && name != ".." && !name.has_root_name(),
        "replay tensors must be named siblings of the input manifest");
    const auto where = entries_dir / name;
    const auto count = rows*channels, bytes = count*sizeof(float);
    require(fs::is_regular_file(where) && fs::file_size(where) == bytes, "replay tensor size mismatch");
    std::ifstream in(where, std::ios::binary);
    std::vector<float> values(count);
    require(bool(in.read(reinterpret_cast<char *>(values.data()), bytes)) && in.peek() == std::ifstream::traits_type::eof(),
        "cannot read exact replay tensor bytes");
    require(j.at("sha256") == sha_hex(values.data(), bytes), "replay tensor checksum mismatch");
    require(std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }), "nonfinite replay tensor");
    return values;
}

static json write_tensor(const fs::path & directory, const char * file, const std::vector<float> & values,
        size_t rows, size_t channels, const char * order) {
    const size_t bytes = values.size()*sizeof(float);
    require(values.size() == rows*channels && std::all_of(values.begin(), values.end(),
        [](float v) { return std::isfinite(v); }), "native decoded latent has an invalid shape or nonfinite values");
    std::ofstream out(directory / file, std::ios::binary | std::ios::out);
    require(bool(out.write(reinterpret_cast<const char *>(values.data()), bytes)) && bool(out.flush()),
        "cannot write native denoiser output");
    return {{"file", file}, {"dtype", "f32le"}, {"shape", json::array({rows, channels})},
        {"row_order", order}, {"sha256", sha_hex(values.data(), bytes)}};
}

static int run_denoise_replay(const char * source, const char * device, const char * trace, const char * input_manifest,
        const char * output_directory) {
    const uint32_t little = 1;
    require(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
        *reinterpret_cast<const unsigned char *>(&little) == 1, "replay requires IEEE F32 little-endian host");
    const auto fixture = fs::u8path(input_manifest);
    const auto bytes = read_metadata(fixture, 1u << 20);
    const auto j = json::parse(bytes);
    const auto model = read_metadata(fs::u8path(source), 16u << 20);
    constexpr char expected_model[] = "1ae1259f181e33df1237331a57d7372487b5623757d280918c145f1d7420177c";
    constexpr char expected_revision[] = "2dea51b64db47ee5b4402d36fd90829a0c58913b";
    constexpr char expected_prompt[] = "A small brass bell swings and rings three times in a quiet room.";
    constexpr char negative_sha[] = "5ac0746de6c7e0388a16122d9c7e751b1cb067242218bf6f41ec1e88271cdcb9";
    require(j.at("format") == "inferssd-magi2-preview-replay-v1" &&
            j.at("model_revision") == expected_revision && j.at("model_index_sha256") == expected_model &&
            sha_hex(model.data(), model.size()) == expected_model, "unrecognized Preview replay fixture or checkpoint");
    require(j.at("prompt") == expected_prompt && j.at("negative_prompt_sha256") == negative_sha &&
            j.at("seed") == 42 && j.at("width") == 448 && j.at("height") == 256 &&
            j.at("refiner") == false && j.at("prompt_enhancement") == false,
            "replay fixture differs from the fixed Preview reference");
    const int steps = j.at("steps").get<int32_t>();
    require(steps >= 1 && steps <= 100, "unsupported replay step count");
    const auto & tensors = j.at("tensors");
    auto v = read_tensor(fixture.parent_path(), tensors.at("initial_video"), 14336, 48, "t,h,w,channel");
    auto a = read_tensor(fixture.parent_path(), tensors.at("initial_audio"), 250, 64, "time,channel");
    auto c = read_tensor(fixture.parent_path(), tensors.at("cond_text"), 14, 5120, "token,channel");
    auto u = read_tensor(fixture.parent_path(), tensors.at("uncond_text"), 429, 5120, "token,channel");

    const auto out_dir = fs::u8path(output_directory);
    require(!fs::exists(out_dir), "replay output directory already exists");
    require(!fs::exists(fs::u8path(trace)), "replay trace path already exists");
    std::vector<float> result_v(v.size()), result_a(a.size());
    const llama_magi2_preview_request request{448, 256, steps, 14, 429, {v.data(), v.size()}, {a.data(), a.size()},
        {c.data(), c.size()}, {u.data(), u.size()}, {result_v.data(), result_v.size()}, {result_a.data(), result_a.size()}};
    char error[512]{};
    const llama_ssd_override conf[] = {{"vram.budget", "auto"}};
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> settings(
        llama_ssd_options_create(nullptr, conf, 1, trace, error, sizeof(error)), llama_ssd_options_free);
    require(bool(settings), error);
    std::unique_ptr<llama_magi2_preview_session, decltype(&llama_magi2_preview_close)> session(
        llama_magi2_preview_open(source, device, 6, settings.get(), error, sizeof(error)), llama_magi2_preview_close);
    require(bool(session), error);
    llama_magi2_preview_stats stats{};
    require(llama_magi2_preview_denoise(session.get(), &request, &stats,
        [](size_t step, int32_t layer, uint64_t wall, void *) {
            if (layer == 39) {
                std::printf("MAGI2_PREVIEW_REPLAY_STEP step=%zu last_block_wall_us=%llu\n",
                            step, static_cast<unsigned long long>(wall));
                std::fflush(stdout);
            }
            return true;
        }, nullptr, error, sizeof(error)) == LLAMA_MAGI2_PREVIEW_OK, error);
    require(fs::create_directory(out_dir), "could not create the new output directory");
    const auto video = write_tensor(out_dir, "video-latent.f32", result_v, 14336, 48, "t,h,w,channel");
    const auto audio = write_tensor(out_dir, "audio-latent.f32", result_a, 250, 64, "time,channel");
    const json result = {{"format", "inferssd-magi2-preview-denoiser-output-v1"},
        {"input_fixture_sha256", sha_hex(bytes.data(), bytes.size())}, {"model_index_sha256", expected_model},
        {"device", device}, {"steps", steps}, {"denoiser_only", true}, {"denoise_us", stats.denoise_us},
        {"runtime_expert_read_bytes", stats.expert_read_bytes}, {"video_latent", video}, {"audio_latent", audio}};
    std::ofstream report(out_dir / "manifest.json");
    require(bool(report << result.dump(2) << '\n') && bool(report.flush()), "cannot write replay result metadata");
    std::printf("MAGI2_PREVIEW_REPLAY_PASS steps=%d denoiser_only=1\n", steps);
    return 0;
}

static native_smoke_conditioning read_native_conditioning(const char * manifest) {
    const uint32_t little = 1;
    require(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
        *reinterpret_cast<const unsigned char *>(&little) == 1, "conditioning fixture requires IEEE F32 little endian");
    const fs::path path = fs::u8path(manifest);
    const auto bytes = read_metadata(path, 1u << 20);
    const auto j = json::parse(bytes);
    constexpr char prompt[] = "A small brass bell swings and rings three times in a quiet room.";
    const bool has_prompt = j.contains("prompt"), has_prompt_sha = j.contains("prompt_sha256");
    require(j.at("format") == "inferssd-magi2-preview-native-conditioning-v1" &&
            j.at("model_revision") == "2dea51b64db47ee5b4402d36fd90829a0c58913b" &&
            (has_prompt || has_prompt_sha) && (!has_prompt || j.at("prompt") == prompt) &&
            (!has_prompt_sha || j.at("prompt_sha256") == sha_hex(prompt, sizeof(prompt)-1)) &&
            (!j.contains("denoiser_seed") || j.at("denoiser_seed") == 42) &&
            j.at("negative_prompt_sha256") == "5ac0746de6c7e0388a16122d9c7e751b1cb067242218bf6f41ec1e88271cdcb9" &&
            j.at("hidden_layer") == 62 && j.at("native_encoder") == true,
        "native conditioning fixture does not identify the fixed Preview Qwen encoder/case");
    const auto & tensors = j.at("tensors");
    auto cond = read_tensor(path.parent_path(), tensors.at("cond_text"), 14, 5120, "token,channel");
    auto uncond = read_tensor(path.parent_path(), tensors.at("uncond_text"), 429, 5120, "token,channel");
    return {std::move(cond), std::move(uncond), sha_hex(bytes.data(), bytes.size())};
}

#if defined(__APPLE__) && defined(LLAMA_MAGI2_TEST_SCHEMA)
static void enable_fixed_work_replay(llama_ssd_options & options, bool routed_planar) {
    require(options.debug.main_intervals && !options.debug.profile && !options.debug.trace,
            "fixed-work capture requires only the main_intervals observer");
    auto replay = std::make_shared<ssd::clock_closure::same_run_holder>();
    static constexpr const char * keys[] = {
        "INFERSSD_TEST_MTL0_FULL40_FIXED_WORK_V1",
        "INFERSSD_TEST_MTL0_PIPELINED_EXACT_UPPER_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_CONTROL_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_CPU_BF16_PAIRS_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_CPU_BF16_QUADS_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_CPU_BF16_SLOTS_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_CPU_CERTIFIED_DOWN_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_CPU_EXACT_UPPER_KERNELS_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_CPU_EXACT_UPPER_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_CPU_SPARSE_BF16_SLOTS_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_EARLY_RAW_ACK_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_EXPERT_ARENA_GROW_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_FIFO_OVERLAP_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_FIFO_SIMD_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_INDEXED_INPUT_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_NATIVE_BF16_INPUT_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_PREPACKED_INPUT_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_RAW_BF16_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_RESIDENT_CUT_AUDIT_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_RESIDENT_OVERLAP_V1",
        "INFERSSD_TEST_MTL0_REAL_WARM_RING_GPU_SLOTS_V1",
        "INFERSSD_TEST_MTL0_RELEASE_ROUTED_BEFORE_DENSE_TAIL_V1",
    };
    for (const char * key : keys) {
        if (const auto * value = std::getenv(key)) {
            replay->settings.emplace(key, value);
        }
    }
    if (const auto * fixed = replay->setting("INFERSSD_TEST_MTL0_FULL40_FIXED_WORK_V1")) {
        require(std::strcmp(fixed, "1") == 0, "invalid fixed-work scope");
        replay->fixed_work = true;
    }
    if (const auto * warm = replay->setting("INFERSSD_TEST_MTL0_REAL_WARM_CONTROL_V1")) {
        require(std::strcmp(warm, "1") == 0 && replay->fixed_work, "warm tape requires an owned fixed-work replay");
        replay->warm_control = true;
    }
    require(!routed_planar || (replay->warm_control && replay->fixed_work),
            "routed resident planar requires owned warm matched work");
    replay->routed_resident_test_planar = routed_planar;
    options.debug.same_run = std::move(replay);
}

// Exact privately owned original one-step denoiser, no text or codec.
static int run_resident_window_full40(const char * model, const char * device, const char * trace,
        const char * condition_manifest, const char * output_directory, bool routed_planar) {
    require(std::string(device)=="MTL0","exact physical Metal device only");
    const auto meta=read_metadata(fs::u8path(model),16u<<20);
    require(sha_hex(meta.data(),meta.size())=="1ae1259f181e33df1237331a57d7372487b5623757d280918c145f1d7420177c",
            "window probe requires the pinned original denoiser index");
    const auto condition=read_native_conditioning(condition_manifest);
    require(condition.capture_sha256=="b63e6def0a49b439eb0efb98df1b7b3fab9ba346620cad7ac565c2454ac85b3b",
            "window probe requires retained exact original conditioning");
    char error[512]{};
    const llama_ssd_override config[]={{"vram.budget","auto"},{"model.hc_fused","1"},
        {"prefill.graph_lane_scratch_owners","2"}};
    std::unique_ptr<llama_ssd_options,decltype(&llama_ssd_options_free)> options(
        llama_ssd_options_create(nullptr,config,3,trace,error,sizeof(error)),llama_ssd_options_free);
    require(bool(options),error);
    enable_fixed_work_replay(*options, routed_planar);
    size_t nv=0,na=0;
    require(llama_magi2_preview_latent_sizes(448,256,&nv,&na,error,sizeof(error)),error);
    std::vector<float> v(nv),a(na),out_v(nv),out_a(na);
    require(llama_magi2_preview_initialize_noise(448,256,42,{v.data(),v.size()},{a.data(),a.size()},error,sizeof(error)),error);
    require(sha_hex(v.data(),v.size()*4)=="52fe50b61cc9796f258bedd74bf46842c7d9a278b5d73634ad66861beee13fe5" &&
            sha_hex(a.data(),a.size()*4)=="9f82809fff8769d747751130e34ab67b7d81f6cfb8acee10384a425612076242" &&
            sha_hex(condition.positive.data(),condition.positive.size()*4)=="ee4b2dc32c6f643c0e6c096ff80ba374a308aa04f110f5de9d5fcd4b0857855d" &&
            sha_hex(condition.negative.data(),condition.negative.size()*4)=="21cfe726ea719a1a7dbdd89f0e0d029186908a33e80ca0224f51d9f4ee2b342d",
            "original tensor hashes differ");

    const llama_magi2_preview_request request{448,256,1,14,429,
        {v.data(),v.size()},{a.data(),a.size()},
        {condition.positive.data(),condition.positive.size()},{condition.negative.data(),condition.negative.size()},
        {out_v.data(),out_v.size()},{out_a.data(),out_a.size()}};
    int cpu_participants = 6;
#if defined(__APPLE__)
    if (const char * literal = std::getenv("INFERSSD_TEST_MTL0_REAL_WARM_CPU_PARTICIPANTS_V1")) {
        require(routed_planar && (!std::strcmp(literal, "6") || !std::strcmp(literal, "8")),
                "private original routed trial requires exactly 6 or 8 CPU participants");
        cpu_participants = literal[0] - '0';
    }
#endif
    const auto begin=std::chrono::steady_clock::now();
    std::unique_ptr<llama_magi2_preview_session,decltype(&llama_magi2_preview_close)> session(
        llama_magi2_preview_window_open(model,device,cpu_participants,options.get(),error,sizeof(error)),llama_magi2_preview_close);
    require(bool(session),error);
    const auto fixed_us=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-begin).count();
    std::printf("MAGI2_ROLLING_FULL40_ADAPTERS_FIXED_OPEN us=%lld\n",static_cast<long long>(fixed_us));
    std::fflush(stdout);
    llama_magi2_preview_window_receipt r{};
    require(llama_magi2_preview_window_full_step(session.get(),&request,&r,error,sizeof(error)),error);
    session.reset();
    const auto after=process_usage_now();

    uint64_t resident_bytes=r.fixed_read_bytes,resident_chunks=r.fixed_read_calls,expert_roles=0,expert_bytes=0;
    uint64_t max_native_weight_buffer=0;
    for (int l=0;l<40;++l) {
        const bool routed=l>=2 && l<=37;
        require(r.layer_read_bytes[l]==(routed?213382456ull:682503480ull) &&
            r.layer_read_calls[l]==(routed?76:184) && r.layer_buffer_bytes[l]>0 &&
            r.layer_buffer_bytes[l]==r.layer_released_bytes[l] &&
            r.layer_buffer_bytes[l]<=r.layer_admitted_bytes[l] &&
            r.layer_pending_before[l]==r.layer_pending_after_publish[l] &&
            r.layer_pending_before[l]==r.layer_pending_after_release[l] &&
            bool(r.layer_expert_reads[l])==routed && bool(r.layer_expert_read_bytes[l])==routed &&
            r.layer_live_footprint_before[l]>0 && r.layer_live_footprint_published[l]>0 &&
            r.layer_live_footprint_after_graph[l]>0 && r.layer_live_footprint_after_release[l]>0,
            "actual layer weight/reservations/native source conservation mismatch");
        resident_bytes+=r.layer_read_bytes[l];resident_chunks+=r.layer_read_calls[l];
        expert_roles+=r.layer_expert_reads[l];expert_bytes+=r.layer_expert_read_bytes[l];
        max_native_weight_buffer=std::max(max_native_weight_buffer,r.layer_buffer_bytes[l]);
    }
    require(r.fixed_read_bytes==262914112ull && r.fixed_read_calls==70 &&
            r.fixed_buffer_bytes<=r.fixed_admitted_bytes && resident_bytes==10674696448ull &&
            resident_chunks==3542 && r.expert_calls==36 && r.expert_reads==expert_roles && r.expert_read_bytes==expert_bytes &&
            r.peak_live_weight_buffer_bytes==r.fixed_buffer_bytes+max_native_weight_buffer &&
            after.observed && after.lifetime_peak_footprint>0 &&
            std::any_of(out_v.begin(),out_v.end(),[](float x){return x!=0;}) &&
            std::any_of(out_a.begin(),out_a.end(),[](float x){return x!=0;}),
           "full native read/drain/output proof failed");
    const auto dir=fs::u8path(output_directory);
    require(!fs::exists(dir) && fs::create_directory(dir),"refusing to replace full40 private evidence");
    const auto vid=write_tensor(dir,"video-latent.f32le",out_v,14336,48,"t,h,w,channel");
    const auto aud=write_tensor(dir,"audio-latent.f32le",out_a,250,64,"time,channel");
    const auto list=[](const uint64_t (&x)[40]) {return std::vector<uint64_t>(x,x+40);};
    json result={{"scope","exact physical rolling 448x256 full one step: 40 blocks and native postsolver, denoise only"},
        {"physical_device",device},{"input_capture_sha256",condition.capture_sha256},{"full_40_completed",true},
        {"fixed_resident_buffer_bytes",r.fixed_buffer_bytes},{"fixed_load_us",fixed_us},
        {"native_request_prepare_us",r.request_prepare_us},{"native_denoise_graph_us",r.denoise_graph_us},
        {"resident_read_bytes",resident_bytes},{"resident_read_calls",resident_chunks},
        {"requested_cpu_participants",cpu_participants},
        {"layer_read_bytes",list(r.layer_read_bytes)},{"layer_read_calls",list(r.layer_read_calls)},
        {"layer_native_weight_admitted",list(r.layer_admitted_bytes)},{"layer_native_weight_buffer",list(r.layer_buffer_bytes)},
        {"layer_native_weight_released",list(r.layer_released_bytes)},{"layer_graph_and_retire_us",list(r.layer_compute_wall_us)},
        {"layer_live_footprint_before",list(r.layer_live_footprint_before)},
        {"layer_live_footprint_published",list(r.layer_live_footprint_published)},
        {"layer_live_footprint_after_graph",list(r.layer_live_footprint_after_graph)},
        {"layer_live_footprint_after_release",list(r.layer_live_footprint_after_release)},
        {"layer_device_free_before",list(r.layer_device_free_before)},
        {"layer_device_free_after_publish",list(r.layer_device_free_after_publish)},
        {"layer_device_free_after_release",list(r.layer_device_free_after_release)},
        {"layer_pending_before",list(r.layer_pending_before)},{"layer_pending_after_publish",list(r.layer_pending_after_publish)},
        {"layer_pending_after_release",list(r.layer_pending_after_release)},
        {"layer_main_scheduler_target_bytes",list(r.layer_main_scheduler_target_bytes)},
        {"layer_main_scheduler_cpu_bytes",list(r.layer_main_scheduler_cpu_bytes)},
        {"layer_expert_reads",list(r.layer_expert_reads)},{"layer_expert_read_bytes",list(r.layer_expert_read_bytes)},
        {"device_total_bytes",r.device_total_bytes},{"peak_live_weight_buffer_bytes",r.peak_live_weight_buffer_bytes},
        {"peak_device_workspace_bytes",r.peak_device_workspace_bytes},
        {"expert_calls",r.expert_calls},{"expert_reads",r.expert_reads},{"expert_read_bytes",r.expert_read_bytes},
        {"process_lifetime_peak_bytes",after.lifetime_peak_footprint},
        {"performance_scored",false},{"video_latent",vid},{"audio_latent",aud}};
    std::ofstream proof(dir/"full-step-owner-receipt.json",std::ios::out);
    require(bool(proof<<result.dump(2)<<"\n")&&bool(proof.flush()),"cannot write full native rolling receipt");
    std::puts("MAGI2_ROLLING_WAVE2_FULL40_NATIVE_PASS full_latents=1 resident_reads=10674696448 resident_calls=3542 owner_drained=1 expert_calls=36 scored=0");
    return 0;
}

namespace {
constexpr uint64_t resident_window_native_footprint_cap=magi2_private_lowram::own_cap;
int owner_fd(const char * key) {
    const auto * v=std::getenv(key);
    require(v && *v,"exact native resident window owner environment is missing");
    char * end=nullptr;
    errno=0;
    const long n=std::strtol(v,&end,10);
    require(!errno && end && !*end && n>=3 && n<=65535,"invalid native resident window owner descriptor");
    return int(n);
}
bool footprint_fits(uint64_t bytes) { return bytes<=resident_window_native_footprint_cap; }
int validate_capture_owner() {
    const int owner=owner_fd("INFERSSD_TEST_WAVE2_FULL40_OWNER_FD");
    struct stat p{};
    const auto pr=fcntl(owner,F_GETFL);
    require(pr>=0 && (pr&O_ACCMODE)==O_RDONLY && fstat(owner,&p)==0 && S_ISFIFO(p.st_mode),
        "native L3 owner channel is not a readable pipe");
    return owner;
}
void watch_capture_owner(int owner) {
    uint64_t bytes=0;
    require(ssd::host::native::process_use(bytes) && footprint_fits(bytes),
        "unreadable/over-cap native resident window owned-process footprint");
    std::thread([owner] {
        pollfd liveness{owner,POLLIN|POLLHUP|POLLERR,0};
        for (;;) {
            const auto poll_status=poll(&liveness,1,250);
            if (poll_status<0 && errno==EINTR) continue;
            if (poll_status!=0) {
                constexpr char m[]="MAGI2_RESIDENT_WINDOW_STOP owner lost or invalid\n";
                (void)write(STDERR_FILENO,m,sizeof(m)-1);
                std::_Exit(78);
            }
            uint64_t bytes=0;
            if (!ssd::host::native::process_use(bytes) || !footprint_fits(bytes)) {
                constexpr char m[]="MAGI2_RESIDENT_WINDOW_STOP unreadable/over-cap self footprint\n";
                (void)write(STDERR_FILENO,m,sizeof(m)-1);
                std::_Exit(77);
            }
        }
    }).detach();
}
} // namespace
#endif

int main(int argc, char ** argv) {
    try {
#if defined(__APPLE__) && defined(LLAMA_MAGI2_TEST_SCHEMA)
        if (argc==2 && !std::strcmp(argv[1],"--window-owner-guard-math")) {
            require(footprint_fits(resident_window_native_footprint_cap-1) && footprint_fits(magi2_private_lowram::own_cap) &&
                !footprint_fits(resident_window_native_footprint_cap+1),"resident owner guard boundary mismatch");
            std::printf("MAGI2_RESIDENT_WINDOW_OWNER_TEST_PASS no_device=1 cap=%llu\n",
                static_cast<unsigned long long>(resident_window_native_footprint_cap));
            return 0;
        }
        if (argc==2 && !std::strcmp(argv[1],"--window-owner-disconnect-test")) {
            watch_capture_owner(validate_capture_owner());
            std::puts("MAGI2_RESIDENT_WINDOW_OWNER_SYNTHETIC_READY no_device=1");
            std::fflush(stdout);
            std::this_thread::sleep_for(std::chrono::seconds(3));
            return 79;
        }
#endif
        if (argc >= 2 && !std::strcmp(argv[1], "--resident-window-width2-full40")) {
#if defined(__APPLE__) && defined(LLAMA_MAGI2_TEST_SCHEMA)
            const bool actual = (argc == 7 || (argc == 8 && (!std::strcmp(argv[7], "0") || !std::strcmp(argv[7], "1")))) &&
                !std::strcmp(argv[3], "MTL0");
            require(actual, "only the exact physical MTL0 full40 rolling resident owner scope may be exercised");
            const auto * dbg = std::getenv("INFERSSD_DEBUG");
            require(dbg && !std::strcmp(dbg, "main_intervals") && !std::getenv("GGML_PROFILE") &&
                !std::filesystem::exists(argv[4]), "native resident candidate requires no profile and fresh trace");
            watch_capture_owner(validate_capture_owner());
            const int status = run_resident_window_full40(argv[2], argv[3], argv[4], argv[5], argv[6],
                argc == 8 && !std::strcmp(argv[7], "1"));
            const auto footprint = process_usage_now();
            require(footprint.observed && footprint_fits(footprint.lifetime_peak_footprint),
                "terminal resident lifetime footprint unreadable or over cap");
            std::printf("MAGI2_RESIDENT_WINDOW_NATIVE_OWNER_CLOSED cap=%llu peak=%llu\n",
                static_cast<unsigned long long>(resident_window_native_footprint_cap),
                static_cast<unsigned long long>(footprint.lifetime_peak_footprint));
            return status;
#else
            throw std::runtime_error("fixed-work replay requires the macOS shared SSD store");
#endif
        }
        if (argc == 13 && std::string(argv[1]) == "--denoise-native-conditioned-av") {
            const auto condition = read_native_conditioning(argv[9]);
            const auto raw_model = read_metadata(fs::u8path(argv[2]), 16u << 20);
            require(sha_hex(raw_model.data(), raw_model.size()) ==
                "1ae1259f181e33df1237331a57d7372487b5623757d280918c145f1d7420177c",
                "native conditioned smoke requires the pinned original denoiser index");
            return run_denoise_smoke(argv[2], argv[3], argv[4], std::stoi(argv[10]), std::stoi(argv[11]), -1,
                true, {argv[5], argv[7], argv[6], argv[8]}, &condition, std::stoi(argv[12]));
        }
        if (argc == 7 && std::string(argv[1]) == "--denoise-video-smoke") {
            return run_denoise_smoke(argv[2], argv[3], argv[4], 16, 16, -1, true, {argv[5], argv[6], nullptr, nullptr});
        }
        if (argc == 9 && std::string(argv[1]) == "--denoise-av-smoke") {
            return run_denoise_smoke(argv[2], argv[3], argv[4], 16, 16, -1, true, {argv[5], argv[7], argv[6], argv[8]});
        }
        if (argc == 7 && std::string(argv[1]) == "--denoise-replay") {
            return run_denoise_replay(argv[2], argv[3], argv[4], argv[5], argv[6]);
        }
        if (argc >= 7 && argc <= 9 && std::string(argv[1]) == "--denoise-smoke") {
            const int stop = argc >= 8 ? std::stoi(argv[7]) : -1;
            const int fused = argc == 9 ? std::stoi(argv[8]) : 1;
            require(stop >= -1 && stop <= 39 && (fused == 0 || fused == 1), "invalid layer/HC probe");
            return run_denoise_smoke(argv[2], argv[3], argv[4], std::stoi(argv[5]), std::stoi(argv[6]), stop, fused != 0);
        }
        require(sha_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "native replay SHA-256 test vector");
        char msg[256]{};
        size_t v = 0, a = 0;
        require(llama_magi2_preview_latent_sizes(448, 256, &v, &a, msg, sizeof(msg)) && v == 688128 && a == 16000,
            "public Preview geometry for official workload changed");
        require(!llama_magi2_preview_latent_sizes(0, 0, &v, &a, msg, sizeof(msg)) && msg[0],
            "public geometry did not reject an invalid shape");
#if defined(LLAMA_MAGI2_TEST_SCHEMA)
        const llama_magi2::preview_t2v_layout direct_layout(16, 16, 2, 1);
        std::vector<float> direct_v(size_t(direct_layout.video_rows()*48)), direct_a(size_t(direct_layout.audio_rows()*64));
        std::vector<float> api_v(direct_v.size()), api_a(direct_a.size());
        llama_magi2::initialize_preview_noise(direct_layout, 42, direct_v.data(), direct_v.size(), direct_a.data(), direct_a.size());
        require(llama_magi2_preview_initialize_noise(16, 16, 42, {api_v.data(), api_v.size()},
            {api_a.data(), api_a.size()}, msg, sizeof(msg)), msg);
        require(api_v == direct_v && api_a == direct_a, "public vs direct fixture changed initial latents");
        const auto & schema = llama_magi2_preview_tensor_schema();
        require(schema.experts.size() == 108 && schema.resident.size() == 1227, "Preview geometry changed");
        require(schema.resident_bytes == 10674696448ull, "Preview resident byte total changed");
        size_t f32 = 0, bf16 = 0, ema = 0;
        std::set<std::string> names;
        for (const auto & tensor : schema.experts) {
            require(names.insert(tensor.name).second && tensor.experts == 3072, "expert declaration");
        }
        for (const auto & tensor : schema.resident) {
            require(names.insert(tensor.name).second, "resident/expert name collision");
            if (!tensor.preferred_if_same_shape.empty()) {
                require(tensor.preferred_if_same_shape == tensor.name + "_ema", "unexpected EMA replacement");
                ++ema;
            }
            if (tensor.dtype == "F32") { ++f32; }
            else if (tensor.dtype == "BF16") { ++bf16; }
            else { throw std::runtime_error("unsupported Preview resident dtype"); }
        }
        require(f32 == 883 && bf16 == 344 && ema == 36, "Preview resident dtype count changed");
        require(names.count("block.layers.2.mlp.moe_mlp.gate") &&
                names.count("block.layers.37.mlp.moe_mlp.router.expert_bias"), "resident router missing");
        std::puts("MAGI2_PREVIEW_SCHEMA_PASS resident_tensors=1227 resident_bytes=10674696448 expert_tensors=108 ema_aliases=36");
        if (argc == 2) {
            // Opt-in original checkpoint check: headers and logical expert metadata
            // only, no model/session execution, buffers, GPU or weights materialized.
            auto model = llama_magi2_preview_model::open(argv[1]);
            require(!model->materialized() && model->resident("pre_adapter.video_embedder.weight") == nullptr,
                    "metadata open materialized resident payload");
            const auto layout = ssd::store::expert_layout::build(model->routed_layers(), model->source());
            const auto & abi = *layout.abi();
            require(abi.n_layers == 36 && abi.experts == 3072 && abi.latent == 256 &&
                    abi.hidden == 1280 && abi.formats[0].output_inner_roles == 7, "real Preview expert layout");
            std::puts("MAGI2_PREVIEW_MANIFEST_PASS 36_routed_layers=1 metadata_only=1");

            // Use the normal immutable settings and context owner, then resolve
            // two small actual resident tensors through that very same index.
            char error[512] = {};
            std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> options(
                llama_ssd_options_create(nullptr, nullptr, 0, nullptr, error, sizeof(error)), llama_ssd_options_free);
            require(bool(options), error);
            auto runtime = model->make_runtime(*options);
            require(runtime->sources.userdata == model->source().userdata, "context opened a second source");
            {
                llama_ssd_executor_group group;
                model->bind_experts(*runtime, group, 1);
                require(group.executors.size() == 1 && group.by_layer.at(2) == group.by_layer.at(37),
                        "routed layers did not share one runtime");
            }
            // The source remains owned by the existing context, including after
            // the metadata model object is released (no graph/executor survives it).
            model.reset();
            auto read_hash = [&](const char * name, size_t bytes) {
                std::vector<unsigned char> raw(bytes);
                require(runtime->source_owner->read_resident(name, bytes, 0, raw.data(), raw.size()),
                        "actual checkpoint resident read failed after lifetime transfer");
                uint64_t hash = 1469598103934665603ull;
                for (auto byte : raw) { hash = (hash ^ byte) * 1099511628211ull; }
                return hash;
            };
            const auto bands = read_hash("pre_adapter.rope.bands", 16 * sizeof(float));
            const auto bias = read_hash("block.layers.10.mlp.moe_mlp.router.expert_bias", 3072 * sizeof(float));
            std::printf("MAGI2_PREVIEW_RESIDENT_SAMPLE_PASS bytes=12352 bands_fnv=%016llx ema_bias_fnv=%016llx\n",
                (unsigned long long)bands, (unsigned long long)bias);
        } else {
            require(argc == 1, "usage: test-magi2-preview-model [model.safetensors.index.json]");
        }
#else
        require(argc == 1, "usage: test-magi2-preview-model [--denoise-smoke manifest device trace width height [stop_layer [fused_hc]]]");
#endif
    } catch (const std::exception & e) {
        std::fprintf(stderr, "MAGI2_PREVIEW_FAILED: %s\n", e.what());
        return 1;
    }
}
