#pragma once

#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace clipstral {

struct image {
    int width;
    int height;
    // Normalized RGB, with one contiguous plane per channel.
    std::vector<float> pixels;
};

class model {
public:
    // Loads the pinned Mistral checkpoint and adjacent tokenizer.json into host memory.
    model(const std::filesystem::path & weights, int threads);
    ~model();

    std::vector<float> encode_text(std::string_view text);
    std::vector<float> encode_image(const image & input);
    std::vector<float> encode_video(const std::vector<image> & frames);

private:
    struct impl;
    std::unique_ptr<impl> impl_;
};

} // namespace clipstral
