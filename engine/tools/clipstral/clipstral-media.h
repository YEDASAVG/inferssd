#pragma once

#include "clipstral-model.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace clipstral {

image decode_image(const std::filesystem::path & path);
double video_duration(const std::filesystem::path & path);
std::vector<image> decode_video(const std::filesystem::path & path, double start, double end);

namespace media_detail {

constexpr int frame_count = 16;
constexpr int video_size = 224;

struct pixel_view {
    const uint8_t * data;
    int width;
    int height;
    std::ptrdiff_t stride;
    int channels;
    bool bgr;
    int rotation = 0;
};

void check_dimensions(size_t width, size_t height);
image preprocess(pixel_view pixels, int size);
image decode_platform_image(const std::vector<uint8_t> & bytes);
void check_video_container(const std::filesystem::path & path);
std::array<double, frame_count> frame_times(double start, double end, double duration, double fps);

} // namespace media_detail
} // namespace clipstral
