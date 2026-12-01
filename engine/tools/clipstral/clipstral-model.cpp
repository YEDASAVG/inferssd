// Clipstral's text, image, and video encoders from Mistral's Apache-2.0 checkpoint
// and reference graph (revision 4d0e936674cff0439f1727058fcf98fc15066090).
#include "clipstral-model.h"
#include "clipstral-tokenizer.h"

#include "ggml-cpu.h"
#include "ggml.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace clipstral {
namespace {

constexpr int text_width = 1792;
constexpr int text_layers = 14;
constexpr int text_ff_width = 4864;
constexpr int vocab_size = 131072;
constexpr int eos_id = 2;
constexpr int max_text_tokens = 512;
constexpr int visual_width = 1024;
constexpr int visual_layers = 24;
constexpr int visual_ff_width = 4096;
constexpr int temporal_layers = 4;
constexpr int head_width = 128;
constexpr int patch = 14;
constexpr int merge = 2;
constexpr int max_image_edge = 448;
constexpr int max_video_edge = 224;
constexpr int max_video_frames = 16;
constexpr float norm_eps = 1e-5f;
constexpr uint64_t checkpoint_bytes = 2483290508;
constexpr float fp16_max = 65504.0f;

using json = nlohmann::json;
using context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

context allocate(size_t bytes) {
    context result(ggml_init({bytes, nullptr, false}), ggml_free);
    if (!result) {
        throw std::runtime_error("Could not allocate Clipstral CPU memory.");
    }
    return result;
}

class checkpoint {
public:
    explicit checkpoint(const std::filesystem::path & path)
        : tensors_(nullptr, ggml_free) {
        std::ifstream source(path, std::ios::binary | std::ios::ate);
        if (!source || source.tellg() != static_cast<std::streamoff>(checkpoint_bytes)) {
            throw std::runtime_error("Clipstral requires the complete pinned model.safetensors file.");
        }
        source.seekg(0);
        std::array<uint8_t, 8> header_size_bytes{};
        source.read(reinterpret_cast<char *>(header_size_bytes.data()), header_size_bytes.size());
        uint64_t header_size = 0;
        for (size_t i = 0; i < header_size_bytes.size(); ++i) {
            header_size |= uint64_t(header_size_bytes[i]) << (i * 8);
        }
        if (!source || header_size == 0 || header_size > 1024 * 1024) {
            throw std::runtime_error("Invalid Clipstral checkpoint header.");
        }
        std::string header(static_cast<size_t>(header_size), '\0');
        source.read(header.data(), static_cast<std::streamsize>(header.size()));
        if (!source) {
            throw std::runtime_error("Could not read the Clipstral checkpoint header.");
        }
        const auto index = json::parse(header);
        const uint64_t payload = header_size_bytes.size() + header_size;
        if (!index.is_object() || index.size() < 418 || index.size() > 419) {
            throw std::runtime_error("Invalid Clipstral checkpoint index.");
        }

        // Model files are read once into CPU memory. No mapping, direct I/O, or disk-backed tensor storage.
        tensors_ = allocate(static_cast<size_t>(checkpoint_bytes) + 2 * 1024 * 1024);
        uint64_t accounted = 0;
        std::vector<std::array<uint64_t, 2>> ranges;
        ranges.reserve(index.size());
        std::vector<ggml_bf16_t> raw(65536);
        std::vector<float> converted(raw.size());
        for (const auto & entry : index.items()) {
            if (entry.key() == "__metadata__") {
                continue;
            }
            const auto & item = entry.value();
            const auto offsets = item.at("data_offsets").get<std::array<uint64_t, 2>>();
            if (offsets[1] < offsets[0] || offsets[1] > checkpoint_bytes - payload) {
                throw std::runtime_error("Invalid Clipstral tensor offsets.");
            }
            ranges.push_back(offsets);
            const uint64_t size = offsets[1] - offsets[0];
            accounted += size;
            if (accounted > checkpoint_bytes - payload) {
                throw std::runtime_error("Clipstral tensor data exceeds the checkpoint size.");
            }
            if (entry.key() == "logit_scale") {
                // The scale is used for training logits, while retrieval uses normalized vectors.
                continue;
            }
            if (item.at("dtype") != "BF16") {
                throw std::runtime_error("Clipstral expects BF16 checkpoint tensors.");
            }
            const auto shape = item.at("shape").get<std::vector<int64_t>>();
            int64_t columns = 0;
            int64_t rows = 0;
            if (shape.size() == 1) {
                columns = shape[0];
                rows = 1;
            } else if (shape.size() == 2) {
                columns = shape[1];
                rows = shape[0];
            } else if (entry.key() == "vision_model.patch_conv.weight" &&
                       shape == std::vector<int64_t>{visual_width, 3, patch, patch}) {
                columns = 3 * patch * patch;
                rows = visual_width;
            }
            if (columns < 1 || columns > vocab_size || rows < 1 || rows > vocab_size ||
                uint64_t(columns) * uint64_t(rows) * sizeof(ggml_bf16_t) != size) {
                throw std::runtime_error("Invalid Clipstral checkpoint tensor dimensions.");
            }

            source.seekg(static_cast<std::streamoff>(payload + offsets[0]));
            const bool matrix = shape.size() != 1;
            // FP16 matrices use faster CPU kernels on older hosts. Keep norms and biases in F32.
            auto * tensor = matrix
                ? ggml_new_tensor_2d(tensors_.get(), GGML_TYPE_F16, columns, rows)
                : ggml_new_tensor_1d(tensors_.get(), GGML_TYPE_F32, columns);
            const size_t elements = static_cast<size_t>(columns * rows);
            for (size_t offset = 0; offset < elements;) {
                const size_t count = std::min(raw.size(), elements - offset);
                source.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(count * sizeof(raw[0])));
                if (!source) {
                    throw std::runtime_error("Could not read the Clipstral checkpoint tensors.");
                }
                ggml_bf16_to_fp32_row(raw.data(), converted.data(), count);
                if (!std::all_of(converted.begin(), converted.begin() + count, [matrix](float value) {
                    return std::isfinite(value) && (!matrix || std::abs(value) <= fp16_max);
                })) {
                    throw std::runtime_error("Clipstral checkpoint contains a nonfinite or out-of-range weight: " + entry.key());
                }
                if (matrix) {
                    ggml_fp32_to_fp16_row(converted.data(), static_cast<ggml_fp16_t *>(tensor->data) + offset, count);
                } else {
                    std::copy_n(converted.data(), count, static_cast<float *>(tensor->data) + offset);
                }
                offset += count;
            }
            ggml_set_name(tensor, entry.key().c_str());
        }
        std::sort(ranges.begin(), ranges.end());
        uint64_t end = 0;
        for (const auto & range : ranges) {
            if (range[0] != end) {
                throw std::runtime_error("Clipstral checkpoint contains overlapping or missing tensor data.");
            }
            end = range[1];
        }
        if (end != checkpoint_bytes - payload) {
            throw std::runtime_error("Clipstral checkpoint tensor data is incomplete.");
        }
    }

    ggml_tensor * at(const std::string & name, int64_t columns, int64_t rows = 1) const {
        auto * tensor = ggml_get_tensor(tensors_.get(), name.c_str());
        if (!tensor || tensor->ne[0] != columns || tensor->ne[1] != rows ||
            tensor->ne[2] != 1 || tensor->ne[3] != 1) {
            throw std::runtime_error("Missing or incorrectly shaped Clipstral tensor: " + name);
        }
        return tensor;
    }

private:
    context tensors_;
};

void compute(ggml_context * ctx, ggml_tensor * result, int threads) {
    auto * graph = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(graph, result);
    if (ggml_graph_compute_with_ctx(ctx, graph, threads) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("Clipstral CPU computation failed.");
    }
}

std::vector<float> values(const ggml_tensor * tensor) {
    const auto * data = static_cast<const float *>(tensor->data);
    return {data, data + ggml_nelements(tensor)};
}

std::vector<float> normalize(ggml_tensor * tensor) {
    auto result = values(tensor);
    double squared_norm = 0;
    for (float value : result) {
        squared_norm += double(value) * value;
    }
    if (!std::isfinite(squared_norm) || squared_norm <= 0) {
        throw std::runtime_error("Clipstral produced an invalid embedding.");
    }
    const float inverse_norm = static_cast<float>(1.0 / std::sqrt(squared_norm));
    for (auto & value : result) {
        value *= inverse_norm;
    }
    return result;
}

ggml_tensor * input_matrix(ggml_context * ctx, int columns, int rows, const std::vector<float> & values) {
    auto * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, columns, rows);
    std::memcpy(tensor->data, values.data(), values.size() * sizeof(float));
    return tensor;
}

struct rotary {
    std::vector<float> cosine;
    std::vector<float> sine;
};

rotary spatial_positions(int height, int width) {
    constexpr int half = head_width / 2;
    const auto count = static_cast<size_t>(height) * width * half;
    rotary result{std::vector<float>(count), std::vector<float>(count)};
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const size_t base = static_cast<size_t>(row * width + col) * half;
            for (int i = 0; i < half; ++i) {
                const bool column = i >= half / 2;
                const int frequency = 2 * (i % (half / 2)) + int(column);
                const float phase = float(column ? col : row) / std::pow(10000.0f, 2.0f * frequency / head_width);
                result.cosine[base + i] = std::cos(phase);
                result.sine[base + i] = std::sin(phase);
            }
        }
    }
    return result;
}

rotary temporal_positions(int frames, int height, int width) {
    constexpr int half = head_width / 2;
    constexpr std::array<int, 3> counts = {half - 2 * (half / 3), half / 3, half / 3};
    const auto total = static_cast<size_t>(frames) * height * width * half;
    rotary result{std::vector<float>(total), std::vector<float>(total)};
    size_t cursor = 0;
    for (int frame = 0; frame < frames; ++frame) {
        for (int row = 0; row < height; ++row) {
            for (int col = 0; col < width; ++col) {
                const std::array<int, 3> positions{frame, row, col};
                for (size_t axis = 0; axis < counts.size(); ++axis) {
                    for (int i = 0; i < counts[axis]; ++i) {
                        const float phase = float(positions[axis]) / std::pow(10000.0f, float(i) / counts[axis]);
                        result.cosine[cursor] = std::cos(phase);
                        result.sine[cursor] = std::sin(phase);
                        ++cursor;
                    }
                }
            }
        }
    }
    return result;
}

struct rotary_inputs {
    ggml_tensor * cosine;
    ggml_tensor * sine;
};

rotary_inputs load_positions(ggml_context * ctx, const rotary & positions, int tokens, bool interleaved) {
    constexpr int half = head_width / 2;
    // Spatial phases apply to adjacent pairs; temporal phases apply across two head halves.
    auto * cosine = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, interleaved ? 1 : half,
            interleaved ? half : 1, interleaved ? 1 : tokens, interleaved ? tokens : 1);
    auto * sine = ggml_dup_tensor(ctx, cosine);
    std::memcpy(cosine->data, positions.cosine.data(), ggml_nbytes(cosine));
    std::memcpy(sine->data, positions.sine.data(), ggml_nbytes(sine));
    return {cosine, sine};
}

ggml_tensor * rotate(ggml_context * ctx, ggml_tensor * input, rotary_inputs phases, bool interleaved) {
    constexpr int half = head_width / 2;
    const auto heads = input->ne[1];
    const auto tokens = input->ne[2];
    ggml_tensor * real;
    ggml_tensor * imag;
    if (interleaved) {
        auto * shape = ggml_reshape_4d(ctx, input, 2, half, heads, tokens);
        real = ggml_view_4d(ctx, shape, 1, half, heads, tokens, shape->nb[1], shape->nb[2], shape->nb[3], 0);
        imag = ggml_view_4d(ctx, shape, 1, half, heads, tokens, shape->nb[1], shape->nb[2], shape->nb[3], shape->nb[0]);
    } else {
        real = ggml_view_3d(ctx, input, half, heads, tokens, input->nb[1], input->nb[2], 0);
        imag = ggml_view_3d(ctx, input, half, heads, tokens, input->nb[1], input->nb[2], half * input->nb[0]);
    }
    auto * left = ggml_sub(ctx, ggml_mul(ctx, real, phases.cosine), ggml_mul(ctx, imag, phases.sine));
    auto * right = ggml_add(ctx, ggml_mul(ctx, real, phases.sine), ggml_mul(ctx, imag, phases.cosine));
    return ggml_reshape_3d(ctx, ggml_concat(ctx, left, right, 0), head_width, heads, tokens);
}

void validate_image(const image & input, int max_edge) {
    if (input.width < 1 || input.height < 1 || input.width > max_edge || input.height > max_edge ||
        input.width % (patch * merge) || input.height % (patch * merge) ||
        input.pixels.size() != static_cast<size_t>(input.width) * input.height * 3) {
        throw std::runtime_error("Invalid normalized Clipstral image dimensions.");
    }
}

} // namespace

struct model::impl {
    checkpoint weights;
    tokenizer vocab;
    const int threads;

    impl(const std::filesystem::path & path, int thread_count)
        : weights(path), vocab(path.parent_path() / "tokenizer.json"), threads(std::clamp(thread_count, 1, 32)) {}

    ggml_tensor * rms(ggml_context * ctx, ggml_tensor * input, const std::string & name, int width) const {
        return ggml_mul(ctx, ggml_rms_norm(ctx, input, norm_eps), weights.at(name, width));
    }

    ggml_tensor * linear(ggml_context * ctx, ggml_tensor * input, const std::string & name,
                         int columns, int rows, bool bias = false) const {
        auto * result = ggml_mul_mat(ctx, weights.at(name + ".weight", columns, rows), input);
        return bias ? ggml_add(ctx, result, weights.at(name + ".bias", rows)) : result;
    }

    ggml_tensor * layer_norm(ggml_context * ctx, ggml_tensor * input, const std::string & name) const {
        auto * normalized = ggml_norm(ctx, input, norm_eps);
        normalized = ggml_mul(ctx, normalized, weights.at(name + ".weight", visual_width));
        return ggml_add(ctx, normalized, weights.at(name + ".bias", visual_width));
    }

    ggml_tensor * swiglu(ggml_context * ctx, ggml_tensor * input, const std::string & prefix,
                          int width, int ff_width) const {
        auto * gate = linear(ctx, input, prefix + "mlp.gate_proj", width, ff_width);
        auto * up = linear(ctx, input, prefix + "mlp.up_proj", width, ff_width);
        return linear(ctx, ggml_mul(ctx, ggml_silu(ctx, gate), up), prefix + "mlp.down_proj", ff_width, width);
    }

    ggml_tensor * attention(ggml_context * ctx, ggml_tensor * input, const std::string & prefix, int width,
                            ggml_tensor * text_pos, rotary_inputs phases = {}, bool temporal = false) const {
        const auto tokens = input->ne[1];
        const auto project = [&](const char * part) {
            auto * value = linear(ctx, input, prefix + part, width, width, temporal);
            return ggml_reshape_3d(ctx, value, head_width, width / head_width, tokens);
        };
        auto * q = project("q_proj");
        auto * k = project("k_proj");
        auto * v = project("v_proj");
        if (text_pos) {
            const auto rope = [&](ggml_tensor * value) {
                return ggml_rope_ext(ctx, value, text_pos, nullptr, head_width, GGML_ROPE_TYPE_NORMAL,
                        0, 1e6f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            };
            q = rope(q);
            k = rope(k);
        } else {
            q = rotate(ctx, q, phases, !temporal);
            k = rotate(ctx, k, phases, !temporal);
        }
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);

        ggml_tensor * combined;
        const float scale = 1.0f / std::sqrt(float(head_width));
        if (text_pos) {
            v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
            auto * logits = ggml_scale(ctx, ggml_mul_mat(ctx, k, q), scale);
            auto * scores = ggml_soft_max(ctx, ggml_diag_mask_inf(ctx, logits, 0));
            auto * heads = ggml_permute(ctx, ggml_mul_mat(ctx, v, scores), 0, 2, 1, 3);
            combined = ggml_cont_2d(ctx, heads, width, tokens);
        } else {
            // Use flash attention to keep the visual and temporal workspace linear in token count.
            v = ggml_permute(ctx, v, 0, 2, 1, 3);
            auto * heads = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(heads, GGML_PREC_F32);
            combined = ggml_reshape_2d(ctx, heads, width, tokens);
        }
        return linear(ctx, combined, prefix + (temporal ? "out_proj" : "o_proj"), width, width, temporal);
    }

    std::vector<float> text(std::string_view input) const {
        auto ids = vocab.encode(input);
        const auto end = std::find(ids.begin(), ids.end(), eos_id);
        if (end == ids.end() || end - ids.begin() >= max_text_tokens) {
            throw std::runtime_error("Clipstral text queries are limited to 512 tokens.");
        }
        ids.erase(end + 1, ids.end());
        const int tokens = static_cast<int>(ids.size());
        auto ctx = allocate((8 + static_cast<size_t>(tokens) / 2) * 1024 * 1024);
        auto * index = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, tokens);
        std::copy(ids.begin(), ids.end(), static_cast<int32_t *>(index->data));
        auto * embedding = ggml_get_rows(ctx.get(), weights.at("text_model.embed_tokens.weight", text_width, vocab_size), index);
        compute(ctx.get(), embedding, threads);
        auto hidden = values(embedding);
        for (int i = 0; i < text_layers; ++i) {
            ggml_reset(ctx.get());
            const auto prefix = "text_model.layers." + std::to_string(i) + '.';
            auto * state = input_matrix(ctx.get(), text_width, tokens, hidden);
            auto * position = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, tokens);
            auto * pos_data = static_cast<int32_t *>(position->data);
            std::iota(pos_data, pos_data + tokens, 0);
            auto * norm = rms(ctx.get(), state, prefix + "input_layernorm.weight", text_width);
            auto * residual = ggml_add(ctx.get(), state,
                    attention(ctx.get(), norm, prefix + "self_attn.", text_width, position));
            norm = rms(ctx.get(), residual, prefix + "post_attention_layernorm.weight", text_width);
            auto * result = ggml_add(ctx.get(), residual, swiglu(ctx.get(), norm, prefix, text_width, text_ff_width));
            compute(ctx.get(), result, threads);
            hidden = values(result);
        }
        ggml_reset(ctx.get());
        auto * last = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, text_width);
        std::copy(hidden.end() - text_width, hidden.end(), static_cast<float *>(last->data));
        auto * norm = rms(ctx.get(), last, "text_model.norm.weight", text_width);
        auto * output = linear(ctx.get(), norm, "text_model.text_projection", text_width, visual_width);
        compute(ctx.get(), output, threads);
        return normalize(output);
    }

    std::vector<float> patches(const image & input) const {
        constexpr int patch_values = 3 * patch * patch;
        const int h = input.height / patch;
        const int w = input.width / patch;
        const int num_patches = h * w;
        auto ctx = allocate((16 + static_cast<size_t>(num_patches) / 5) * 1024 * 1024);
        auto * raw = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, patch_values, num_patches);
        auto * dst = static_cast<float *>(raw->data);
        for (int row = 0; row < h; ++row) {
            for (int col = 0; col < w; ++col) {
                for (int channel = 0; channel < 3; ++channel) {
                    for (int y = 0; y < patch; ++y) {
                        const auto offset = (channel * input.height + row * patch + y) * input.width + col * patch;
                        std::copy_n(input.pixels.data() + offset, patch, dst);
                        dst += patch;
                    }
                }
            }
        }
        auto * projected = linear(ctx.get(), raw, "vision_model.patch_conv", patch_values, visual_width);
        auto * embedded = rms(ctx.get(), projected, "vision_model.ln_pre.weight", visual_width);
        compute(ctx.get(), embedded, threads);
        auto hidden = values(embedded);

        const auto rotary = spatial_positions(h, w);
        for (int i = 0; i < visual_layers; ++i) {
            ggml_reset(ctx.get());
            const auto prefix = "vision_model.layers." + std::to_string(i) + '.';
            auto * state = input_matrix(ctx.get(), visual_width, num_patches, hidden);
            auto * norm = rms(ctx.get(), state, prefix + "input_layernorm.weight", visual_width);
            auto * residual = ggml_add(ctx.get(), state, attention(ctx.get(), norm, prefix + "self_attn.", visual_width,
                    nullptr, load_positions(ctx.get(), rotary, num_patches, true)));
            norm = rms(ctx.get(), residual, prefix + "post_attention_layernorm.weight", visual_width);
            auto * result = ggml_add(ctx.get(), residual, swiglu(ctx.get(), norm, prefix, visual_width, visual_ff_width));
            compute(ctx.get(), result, threads);
            hidden = values(result);
        }

        ggml_reset(ctx.get());
        auto * matrix = input_matrix(ctx.get(), visual_width, num_patches, hidden);
        auto * before_merge = rms(ctx.get(), matrix, "vision_model.pre_mm_projector_norm.weight", visual_width);
        compute(ctx.get(), before_merge, threads);
        auto * packed = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, visual_width * merge * merge,
                num_patches / (merge * merge));
        const auto * features = static_cast<const float *>(before_merge->data);
        dst = static_cast<float *>(packed->data);
        // The official patch merger flattens each 2x2 group in channel, row, column order.
        for (int row = 0; row < h; row += merge) {
            for (int col = 0; col < w; col += merge) {
                for (int channel = 0; channel < visual_width; ++channel) {
                    for (int y = 0; y < merge; ++y) {
                        for (int x = 0; x < merge; ++x) {
                            *dst++ = features[((row + y) * w + col + x) * visual_width + channel];
                        }
                    }
                }
            }
        }
        auto * output = linear(ctx.get(), packed, "vision_model.patch_merger.merging_layer",
                visual_width * merge * merge, visual_width);
        compute(ctx.get(), output, threads);
        return values(output);
    }

    std::vector<float> pool(const std::vector<float> & hidden) const {
        const int tokens = static_cast<int>(hidden.size() / visual_width);
        auto ctx = allocate((8 + static_cast<size_t>(tokens) / 12) * 1024 * 1024);
        auto * input = input_matrix(ctx.get(), visual_width, tokens, hidden);
        auto * norm = rms(ctx.get(), input, "vision_model.contrastive_pre_norm.weight", visual_width);
        compute(ctx.get(), norm, threads);

        auto * pooled = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, visual_width);
        auto * result = static_cast<float *>(pooled->data);
        std::fill_n(result, visual_width, -std::numeric_limits<float>::infinity());
        const auto * features = static_cast<const float *>(norm->data);
        for (int row = 0; row < tokens; ++row) {
            for (int channel = 0; channel < visual_width; ++channel) {
                result[channel] = std::max(result[channel], features[row * visual_width + channel]);
            }
        }
        auto * output = linear(ctx.get(), pooled, "vision_model.visual_projection", visual_width, visual_width);
        compute(ctx.get(), output, threads);
        return normalize(output);
    }

    std::vector<float> video(const std::vector<image> & frames) const {
        if (frames.empty() || frames.size() > max_video_frames) {
            throw std::runtime_error("Clipstral video input requires one to sixteen frames.");
        }
        const int w = frames.front().width;
        const int h = frames.front().height;
        for (const auto & frame : frames) {
            validate_image(frame, max_video_edge);
            if (frame.width != w || frame.height != h) {
                throw std::runtime_error("Clipstral requires frames of a common size.");
            }
        }
        const int rows = h / (patch * merge);
        const int columns = w / (patch * merge);
        const int tokens = static_cast<int>(frames.size()) * rows * columns;
        std::vector<float> hidden;
        hidden.reserve(static_cast<size_t>(tokens) * visual_width);
        for (const auto & frame : frames) {
            auto frame_tokens = patches(frame);
            hidden.insert(hidden.end(), frame_tokens.begin(), frame_tokens.end());
        }
        const auto rotary = temporal_positions(static_cast<int>(frames.size()), rows, columns);
        auto ctx = allocate((16 + static_cast<size_t>(tokens) / 5) * 1024 * 1024);
        for (int i = 0; i < temporal_layers; ++i) {
            ggml_reset(ctx.get());
            const auto prefix = "temporal_encoder.blocks." + std::to_string(i) + '.';
            auto * state = input_matrix(ctx.get(), visual_width, tokens, hidden);
            auto * norm = layer_norm(ctx.get(), state, prefix + "norm1");
            auto * residual = ggml_add(ctx.get(), state, attention(ctx.get(), norm, prefix, visual_width,
                    nullptr, load_positions(ctx.get(), rotary, tokens, false), true));
            norm = layer_norm(ctx.get(), residual, prefix + "norm2");
            auto * fc = linear(ctx.get(), norm, prefix + "mlp.c_fc", visual_width, visual_ff_width, true);
            auto * down = linear(ctx.get(), ggml_gelu_erf(ctx.get(), fc), prefix + "mlp.c_proj", visual_ff_width, visual_width, true);
            auto * result = ggml_add(ctx.get(), residual, down);
            if (i + 1 == temporal_layers) {
                result = layer_norm(ctx.get(), result, "temporal_encoder.norm");
            }
            compute(ctx.get(), result, threads);
            hidden = values(result);
        }
        return pool(hidden);
    }
};

model::model(const std::filesystem::path & weights, int threads)
    : impl_(std::make_unique<impl>(weights, threads)) {}
model::~model() = default;

std::vector<float> model::encode_text(std::string_view text) {
    return impl_->text(text);
}

std::vector<float> model::encode_image(const image & input) {
    validate_image(input, max_image_edge);
    return impl_->pool(impl_->patches(input));
}

std::vector<float> model::encode_video(const std::vector<image> & frames) {
    return impl_->video(frames);
}

} // namespace clipstral
