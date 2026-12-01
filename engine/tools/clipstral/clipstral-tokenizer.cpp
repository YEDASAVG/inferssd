#include "clipstral-tokenizer.h"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace clipstral {
namespace {

using json = nlohmann::json;
constexpr int32_t bos_id = 1;
constexpr int32_t eos_id = 2;
constexpr size_t text_bytes = 4096;
// General_Category memberships in the two word alternatives of the pinned regex.
constexpr uint8_t letter = 1;
constexpr uint8_t upper_word = 2; // Lu, Lt, Lm, Lo, M
constexpr uint8_t lower_word = 4; // Ll, Lm, Lo, M
constexpr uint8_t number = 8;
constexpr std::pair<uint32_t, uint8_t> categories[] = {
#include "clipstral-unicode.inc"
};

uint32_t codepoint(std::string_view text, size_t & offset) {
    const auto first = static_cast<uint8_t>(text[offset++]);
    if (first < 0x80) {
        return first;
    }
    const int tails = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
    if (first < 0xc2 || first >= 0xf5 || offset + tails > text.size()) {
        throw std::runtime_error("Clipstral text is not valid UTF-8.");
    }
    uint32_t result = first & (0x7f >> (tails + 1));
    for (int i = 0; i < tails; ++i) {
        const auto byte = static_cast<uint8_t>(text[offset++]);
        if ((byte & 0xc0) != 0x80) {
            throw std::runtime_error("Clipstral text is not valid UTF-8.");
        }
        result = (result << 6) | (byte & 0x3f);
    }
    constexpr uint32_t first_valid[] = {0, 0x80, 0x800, 0x10000};
    if (result < first_valid[tails] || result > 0x10ffff || (result >= 0xd800 && result <= 0xdfff)) {
        throw std::runtime_error("Clipstral text is not valid UTF-8.");
    }
    return result;
}

struct character {
    uint32_t value;
    uint8_t category;
    size_t offset;

    bool whitespace() const {
        return (value >= 9 && value <= 13) || value == 32 || value == 0x85 ||
            value == 0xa0 || value == 0x1680 || (value >= 0x2000 && value <= 0x200a) ||
            value == 0x2028 || value == 0x2029 || value == 0x202f || value == 0x205f || value == 0x3000;
    }

    bool newline() const { return value == '\r' || value == '\n'; }
    bool nonword() const { return !(category & (letter | number)); }
};

std::vector<character> characters(std::string_view text) {
    std::vector<character> result;
    for (size_t offset = 0; offset < text.size();) {
        const size_t start = offset;
        const uint32_t value = codepoint(text, offset);
        const auto index = std::upper_bound(std::begin(categories), std::end(categories), value,
                [](uint32_t cp, const auto & range) { return cp < range.first; });
        result.push_back({value, (index - 1)->second, start});
    }
    return result;
}

size_t word_match(const std::vector<character> & text, size_t from, bool require_lower) {
    size_t after_upper = from;
    while (after_upper < text.size() && (text[after_upper].category & upper_word)) {
        ++after_upper;
    }
    if (!require_lower && after_upper == from) {
        return from;
    }
    if (require_lower) {
        // The first alternative needs a lower-class character, potentially the last
        // character already consumed by the greedy upper-class repetition.
        while (after_upper == text.size() || !(text[after_upper].category & lower_word)) {
            if (after_upper == from) {
                return from;
            }
            --after_upper;
        }
    }
    while (after_upper < text.size() && (text[after_upper].category & lower_word)) {
        ++after_upper;
    }
    return after_upper;
}

size_t piece_end(const std::vector<character> & text, size_t from) {
    const auto first = text[from];
    const bool may_prefix = first.nonword() && !first.newline();
    for (bool require_lower : {true, false}) {
        if (may_prefix && from + 1 < text.size()) {
            const auto end = word_match(text, from + 1, require_lower);
            if (end > from + 1) {
                return end;
            }
        }
        const auto end = word_match(text, from, require_lower);
        if (end > from) {
            return end;
        }
    }
    if (first.category & number) {
        return from + 1;
    }

    // Optional ASCII space, punctuation run, and its newline/slash suffix.
    size_t end = from + (first.value == ' ');
    const size_t punctuation = end;
    while (end < text.size() && text[end].nonword() && !text[end].whitespace()) {
        ++end;
    }
    if (end > punctuation) {
        while (end < text.size() && (text[end].newline() || text[end].value == '/')) {
            ++end;
        }
        return end;
    }

    size_t last_newline = 0;
    end = from;
    while (end < text.size() && text[end].whitespace()) {
        if (text[end].newline()) {
            last_newline = end + 1;
        }
        ++end;
    }
    if (last_newline) {
        return last_newline;
    }
    // At an internal whitespace run, the negative lookahead leaves the last
    // space available as the optional prefix of the following piece.
    if (end < text.size() && end > from + 1) {
        return end - 1;
    }
    return std::max(from + 1, end);
}

std::array<int, 512> byte_alphabet() {
    std::array<int, 512> result;
    result.fill(-1);
    int extra = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        result[visible ? byte : extra++] = byte;
    }
    return result;
}

std::string decode_piece(std::string_view text, const std::array<int, 512> & alphabet) {
    std::string result;
    result.reserve(text.size());
    for (size_t offset = 0; offset < text.size();) {
        const auto value = codepoint(text, offset);
        if (value >= alphabet.size() || alphabet[value] < 0) {
            throw std::runtime_error("Invalid Clipstral byte-level vocabulary.");
        }
        result.push_back(static_cast<char>(alphabet[value]));
    }
    return result;
}

uint64_t pair_key(int32_t left, int32_t right) {
    return (uint64_t(left) << 32) | uint32_t(right);
}

} // namespace

struct tokenizer::impl {
    struct merge {
        size_t rank;
        int32_t token;
    };

    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<uint64_t, merge> merges;
    std::array<int32_t, 256> bytes{};
    std::array<std::vector<std::pair<std::string, int32_t>>, 256> special;

    explicit impl(const std::filesystem::path & file) {
        std::ifstream source(file, std::ios::binary | std::ios::ate);
        if (!source || source.tellg() > 32 * 1024 * 1024) {
            throw std::runtime_error("Could not load the pinned Clipstral tokenizer.");
        }
        source.seekg(0);
        const auto config = json::parse(source);
        const auto & model = config.at("model");
        const auto & pieces = model.at("vocab");
        const auto & pairs = model.at("merges");
        if (model.at("type") != "BPE" || !model.at("ignore_merges").get<bool>() ||
            pieces.size() != 131072 || pairs.size() != 269443) {
            throw std::runtime_error("Unexpected Clipstral tokenizer configuration.");
        }
        const auto alphabet = byte_alphabet();
        vocab.reserve(pieces.size());
        for (const auto & item : pieces.items()) {
            const auto id = item.value().get<int32_t>();
            if (id < 0 || static_cast<size_t>(id) >= pieces.size()) {
                throw std::runtime_error("Invalid Clipstral vocabulary token ID.");
            }
            vocab.emplace(decode_piece(item.key(), alphabet), id);
        }
        for (size_t byte = 0; byte < bytes.size(); ++byte) {
            bytes[byte] = vocab.at(std::string(1, static_cast<char>(byte)));
        }
        merges.reserve(pairs.size());
        for (size_t rank = 0; rank < pairs.size(); ++rank) {
            const auto & pair = pairs[rank];
            const auto left = decode_piece(pair.at(0).get<std::string>(), alphabet);
            const auto right = decode_piece(pair.at(1).get<std::string>(), alphabet);
            merges.emplace(pair_key(vocab.at(left), vocab.at(right)), merge{rank, vocab.at(left + right)});
        }
        for (const auto & token : config.at("added_tokens")) {
            const auto text = token.at("content").get<std::string>();
            const auto id = token.at("id").get<int32_t>();
            if (text.empty() || id < 0 || static_cast<size_t>(id) >= pieces.size() ||
                token.at("single_word") == true || token.at("lstrip") == true ||
                token.at("rstrip") == true || token.at("normalized") == true || token.at("special") != true) {
                throw std::runtime_error("Unexpected Clipstral added-token configuration.");
            }
            special[static_cast<uint8_t>(text.front())].emplace_back(text, id);
        }
        for (auto & list : special) {
            std::sort(list.begin(), list.end(), [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
        }
    }

    void append_piece(std::string_view text, std::vector<int32_t> & into) const {
        const auto literal = vocab.find(std::string(text));
        if (literal != vocab.end()) {
            into.push_back(literal->second);
            return;
        }
        std::vector<int32_t> parts;
        parts.reserve(text.size());
        for (const auto byte : text) {
            parts.push_back(bytes[static_cast<uint8_t>(byte)]);
        }
        for (;;) {
            size_t index = 0;
            merge best{std::numeric_limits<size_t>::max(), 0};
            for (size_t i = 1; i < parts.size(); ++i) {
                const auto candidate = merges.find(pair_key(parts[i - 1], parts[i]));
                if (candidate != merges.end() && candidate->second.rank < best.rank) {
                    best = candidate->second;
                    index = i;
                }
            }
            if (!index) {
                break;
            }
            parts[index - 1] = best.token;
            parts.erase(parts.begin() + index);
        }
        into.insert(into.end(), parts.begin(), parts.end());
    }

    void append_text(std::string_view text, std::vector<int32_t> & into) const {
        const auto points = characters(text);
        for (size_t from = 0; from < points.size();) {
            const size_t end = piece_end(points, from);
            const size_t end_byte = end < points.size() ? points[end].offset : text.size();
            append_piece(text.substr(points[from].offset, end_byte - points[from].offset), into);
            from = end;
        }
    }

    std::vector<int32_t> encode(std::string_view input) const {
        if (input.size() > text_bytes) {
            throw std::runtime_error("Clipstral text queries are limited to 4,096 UTF-8 bytes.");
        }
        std::vector<int32_t> output{bos_id};
        size_t from = 0;
        for (size_t i = 0; i < input.size();) {
            const auto & candidates = special[static_cast<uint8_t>(input[i])];
            const auto item = std::find_if(candidates.begin(), candidates.end(), [&](const auto & candidate) {
                return input.substr(i, candidate.first.size()) == candidate.first;
            });
            if (item == candidates.end()) {
                ++i;
                continue;
            }
            append_text(input.substr(from, i - from), output);
            output.push_back(item->second);
            i += item->first.size();
            from = i;
        }
        append_text(input.substr(from), output);
        output.push_back(eos_id);
        return output;
    }
};

tokenizer::tokenizer(const std::filesystem::path & file) : impl_(std::make_unique<impl>(file)) {}
tokenizer::~tokenizer() = default;

std::vector<int32_t> tokenizer::encode(std::string_view text) const {
    return impl_->encode(text);
}

} // namespace clipstral
