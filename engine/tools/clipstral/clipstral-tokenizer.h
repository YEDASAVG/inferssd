#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace clipstral {

class tokenizer {
public:
    explicit tokenizer(const std::filesystem::path & file);
    ~tokenizer();

    std::vector<int32_t> encode(std::string_view text) const;

private:
    struct impl;
    std::unique_ptr<impl> impl_;
};

} // namespace clipstral
