#include "clipstral-media.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>

#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "../../vendor/stb/stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace clipstral {
namespace {

constexpr size_t max_pixels = 24'000'000;
constexpr size_t max_image_bytes = 40 * 1024 * 1024;
constexpr size_t max_video_bytes = 512 * 1024 * 1024;
constexpr int image_size = 448;
constexpr int patch_grid = 28;
constexpr std::array<float, 3> mean = { 0.48145466f, 0.4578275f, 0.40821073f };
constexpr std::array<float, 3> stddev = { 0.26862954f, 0.26130258f, 0.27577711f };

struct weight {
    int source;
    float value;
};

using resize_axis = std::vector<std::vector<weight>>;

resize_axis weights(int input, int output, bool downsample) {
    resize_axis result(output);
    const double inverse_scale = double(output) / input;
    const double scale = 1.0 / inverse_scale;
    if (downsample) {
        for (int target = 0; target < output; ++target) {
            const double left = target * scale;
            const double right = std::min((target + 1) * scale, double(input));
            for (int source = int(std::floor(left)); source < int(std::ceil(right)); ++source) {
                const double overlap = std::min(right, double(source + 1)) - std::max(left, double(source));
                if (overlap > 0.001) {
                    result[target].push_back({ source, float(overlap / (right - left)) });
                }
            }
        }
        return result;
    }
    // OpenCV INTER_AREA uses this two-pixel interpolation if either dimension grows.
    for (int target = 0; target < output; ++target) {
        const int source = std::min(int(std::floor(target * scale)), input - 1);
        const float fraction = float((target + 1) - (source + 1) * inverse_scale);
        const float blend = fraction > 0 && source + 1 < input ? fraction - std::floor(fraction) : 0;
        result[target].push_back({ source, 1 - blend });
        if (blend > 0) {
            result[target].push_back({ source + 1, blend });
        }
    }
    return result;
}

} // namespace

namespace media_detail {

void check_dimensions(size_t width, size_t height) {
    if (!width || !height || width > max_pixels / height) {
        throw std::runtime_error("Media frame exceeds the supported pixel size");
    }
}

image preprocess(pixel_view pixels, int size) {
    check_dimensions(pixels.width, pixels.height);
    if (pixels.data == nullptr || pixels.channels < 3) {
        throw std::runtime_error("Media decoder returned invalid pixels");
    }
    std::ptrdiff_t step_x = pixels.channels;
    std::ptrdiff_t step_y = pixels.stride;
    if (pixels.rotation == 90) {
        pixels.data += (pixels.height - 1) * step_y;
        std::swap(pixels.width, pixels.height);
        std::swap(step_x, step_y);
        step_x = -step_x;
    } else if (pixels.rotation == 180) {
        pixels.data += (pixels.height - 1) * step_y + (pixels.width - 1) * step_x;
        step_x = -step_x;
        step_y = -step_y;
    } else if (pixels.rotation == 270) {
        pixels.data += (pixels.width - 1) * step_x;
        std::swap(pixels.width, pixels.height);
        std::swap(step_x, step_y);
        step_y = -step_y;
    }
    const double scale = double(size) / std::max(pixels.width, pixels.height);
    const auto rounded_side = [scale](int side) {
        const int rounded = std::max(int(std::nearbyint(side * scale)), 1);
        return ((rounded - 1) / patch_grid + 1) * patch_grid;
    };
    const int width = rounded_side(pixels.width);
    const int height = rounded_side(pixels.height);
    const bool downsample = width <= pixels.width && height <= pixels.height;
    const auto horizontal = weights(pixels.width, width, downsample);
    const auto vertical = weights(pixels.height, height, downsample);
    const size_t plane = size_t(width) * height;
    image result{ width, height, std::vector<float>(3 * plane) };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            std::array<float, 3> value{};
            for (const auto & wy : vertical[y]) {
                const auto * row = pixels.data + wy.source * step_y;
                std::array<float, 3> horizontal_value{};
                for (const auto & wx : horizontal[x]) {
                    const auto * pixel = row + wx.source * step_x;
                    for (int channel = 0; channel < 3; ++channel) {
                        horizontal_value[channel] += wx.value * (pixel[channel] / 255.0f);
                    }
                }
                for (int channel = 0; channel < 3; ++channel) {
                    value[channel] += wy.value * horizontal_value[channel];
                }
            }
            for (int channel = 0; channel < 3; ++channel) {
                const float rgb = value[pixels.bgr ? 2 - channel : channel];
                result.pixels[channel * plane + y * width + x] = (rgb - mean[channel]) / stddev[channel];
            }
        }
    }
    return result;
}

void check_video_container(const std::filesystem::path & path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto bytes = file.tellg();
    if (bytes < 16 || bytes > std::streamoff(max_video_bytes)) {
        throw std::runtime_error("Video exceeds the supported file size or could not be read");
    }
    std::array<uint8_t, 16> header{};
    file.seekg(0);
    file.read(reinterpret_cast<char *>(header.data()), header.size());
    const auto tag = [&header](int offset, const char * pattern) {
        return std::memcmp(header.data() + offset, pattern, 4) == 0;
    };
    const bool quicktime = tag(4, "ftyp") || tag(4, "wide") || tag(4, "mdat") || tag(4, "moov") || tag(4, "free");
    const bool avi = tag(0, "RIFF") && tag(8, "AVI ");
    const bool matroska = tag(0, "\x1a\x45\xdf\xa3");
    if (!file || !(quicktime || avi || matroska)) {
        throw std::runtime_error("Unsupported video container");
    }
}

std::array<double, frame_count> frame_times(double start, double end, double duration, double fps) {
    if (!std::isfinite(duration) || duration <= 0 || !std::isfinite(start) || !std::isfinite(end) ||
            start < 0 || start >= duration || end <= start) {
        throw std::runtime_error("Invalid time range for video");
    }
    end = std::min(end, duration);
    std::array<double, frame_count> times;
    if (std::isfinite(fps) && fps >= 0.01 && fps <= 1000) {
        const double first = std::ceil(start * fps - 1e-6);
        double stop = end * fps;
        // Container edit times may be rounded to milliseconds while the video frames use a finer clock.
        if (end == duration && std::abs(stop - std::round(stop)) < 0.1) {
            stop = std::round(stop);
        }
        const double last = std::ceil(stop - 1e-6) - 1;
        if (last >= first) {
            for (int index = 0; index < frame_count; ++index) {
                times[index] = std::nearbyint(first + (last - first) * index / (frame_count - 1)) / fps;
            }
            return times;
        }
    }
    const double last = std::max(start, end - std::min(0.04, (end - start) / frame_count));
    for (int index = 0; index < frame_count; ++index) {
        times[index] = start + (last - start) * index / (frame_count - 1);
    }
    return times;
}

} // namespace media_detail

image decode_image(const std::filesystem::path & path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto bytes = file.tellg();
    if (bytes <= 0 || bytes > std::streamoff(max_image_bytes)) {
        throw std::runtime_error("Image exceeds the supported file size or could not be read");
    }
    std::vector<uint8_t> contents(static_cast<size_t>(bytes));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(contents.data()), bytes)) {
        throw std::runtime_error("Could not read the image");
    }
    int width, height, channels;
    const int length = int(contents.size());
    if (stbi_info_from_memory(contents.data(), length, &width, &height, &channels)) {
        media_detail::check_dimensions(width, height);
        // Request three channels directly so transparent colours are preserved as in Pillow's RGB conversion.
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
                stbi_load_from_memory(contents.data(), length, &width, &height, &channels, 3), stbi_image_free);
        if (pixels) {
            return media_detail::preprocess({ pixels.get(), width, height, 3 * width, 3, false }, image_size);
        }
    }
    return media_detail::decode_platform_image(contents);
}

} // namespace clipstral
