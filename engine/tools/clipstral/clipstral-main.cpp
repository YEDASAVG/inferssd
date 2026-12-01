#include "clipstral-media.h"
#include "clipstral-model.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;
using vector = std::vector<float>;

constexpr auto model_id = "mistralai/Mistral-Multimodal-Embed-1B";
constexpr auto cache_version = "clipstral/2@4d0e936674cff0439f1727058fcf98fc15066090:f16:448:224:16";
constexpr auto dimensions = 1024;
constexpr auto clip_seconds = 30.0;
constexpr int max_entries = 2500;
constexpr int max_files = 64;
constexpr int max_video_clips = 8;
constexpr int max_new_clips = 12;
constexpr size_t max_request = 65536;

struct request_error : std::runtime_error { using std::runtime_error::runtime_error; };

std::string utf8(const fs::path & path) { return path.generic_u8string(); }

std::string lower_ascii(std::string value) {
    for (auto & c : value) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return value;
}

bool hidden_or_sensitive(const fs::path & component) {
    const auto name = lower_ascii(utf8(component));
    return name.empty() || name.front() == '.' || name == "library" || name == "appdata"
        || name == "keychains" || name == "cookies" || name == "node_modules";
}

bool link_or_hidden(const fs::path & path) {
    if (fs::is_symlink(fs::symlink_status(path))) return true;
#ifdef _WIN32
    const auto attributes = GetFileAttributesW(path.c_str());
    if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_HIDDEN))) return true;
#else
    struct stat info{};
    if (lstat(path.c_str(), &info) == 0 && (info.st_flags & UF_HIDDEN)) return true;
#endif
    return false;
}

enum class kind { none, image, video, all };

kind classify(const fs::path & path) {
    const auto ext = lower_ascii(utf8(path.extension()));
    if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".webp" || ext == ".bmp"
        || ext == ".gif" || ext == ".tif" || ext == ".tiff" || ext == ".heic" || ext == ".heif") return kind::image;
    if (ext == ".mp4" || ext == ".mov" || ext == ".m4v" || ext == ".mkv" || ext == ".webm" || ext == ".avi") return kind::video;
    return kind::none;
}

const char * kind_name(kind type) { return type == kind::image ? "image" : "video"; }

fs::path read_path(const json & request, const char * name, bool absolute) {
    const auto value = request.at(name).get<std::string>();
    const auto path = fs::u8path(value);
    if (value.empty() || value.find('\0') != std::string::npos || path.is_absolute() != absolute
        || (!absolute && path.has_root_path())) throw request_error("Invalid media search path.");
    return path;
}

fs::path inside(const fs::path & root, const fs::path & relative) {
    auto path = root;
    for (const auto & component : relative) {
        if (component == ".") continue;
        if (hidden_or_sensitive(component)) throw request_error("Media search is limited to ordinary files in the working folder.");
        path /= component;
        if (link_or_hidden(path)) throw request_error("Media search skips links and hidden files.");
    }
    return path;
}

void send(const json & value) { std::cout << value.dump(-1, ' ', true) << '\n' << std::flush; }

struct segment {
    double start = 0;
    double end = 0;
    vector embedding;
};

bool valid_embedding(const vector & values) {
    return values.size() == dimensions && std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); });
}

std::string fingerprint(const fs::path & path) {
#ifdef _WIN32
    const auto handle = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle == INVALID_HANDLE_VALUE) throw request_error("Cannot read media file attributes.");
    BY_HANDLE_FILE_INFORMATION id{};
    FILE_BASIC_INFO times{};
    const bool ok = GetFileInformationByHandle(handle, &id)
        && GetFileInformationByHandleEx(handle, FileBasicInfo, &times, sizeof(times));
    CloseHandle(handle);
    if (!ok || (id.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY))) {
        throw request_error("Cannot read media file attributes.");
    }
    return std::to_string(id.dwVolumeSerialNumber) + ":" + std::to_string(id.nFileIndexHigh) + ":"
        + std::to_string(id.nFileIndexLow) + ":" + std::to_string(id.nFileSizeHigh) + ":" + std::to_string(id.nFileSizeLow)
        + ":" + std::to_string(times.LastWriteTime.QuadPart) + ":" + std::to_string(times.ChangeTime.QuadPart);
#else
    struct stat info{};
    if (lstat(path.c_str(), &info) != 0 || !S_ISREG(info.st_mode)) throw request_error("Cannot read media file attributes.");
    return std::to_string(info.st_dev) + ":" + std::to_string(info.st_ino) + ":" + std::to_string(info.st_size)
        + ":" + std::to_string(info.st_mtimespec.tv_sec) + ":" + std::to_string(info.st_mtimespec.tv_nsec)
        + ":" + std::to_string(info.st_ctimespec.tv_sec) + ":" + std::to_string(info.st_ctimespec.tv_nsec);
#endif
}

fs::path cache_key(const fs::path & directory, const std::string & source) {
    uint64_t key = 14695981039346656037ULL;
    for (unsigned char c : source) key = (key ^ c) * 1099511628211ULL;
    return directory / (std::to_string(key) + ".json");
}

struct encoded_file {
    std::vector<segment> segments;
    bool truncated = false;
};

std::optional<encoded_file> read_cache(const fs::path & receipt, const std::string & source, const std::string & stamp) {
    try {
        if (!fs::is_regular_file(receipt) || fs::file_size(receipt) > 512 * 1024 || link_or_hidden(receipt)) return std::nullopt;
        std::ifstream input(receipt, std::ios::binary);
        const auto value = json::parse(input);
        if (value.at("version") != cache_version || value.at("source") != source || value.at("stamp") != stamp) return std::nullopt;
        encoded_file encoded;
        encoded.truncated = value.at("truncated").get<bool>();
        for (const auto & item : value.at("segments")) {
            segment decoded{item.at("start").get<double>(), item.at("end").get<double>(), item.at("embedding").get<vector>()};
            if (!valid_embedding(decoded.embedding) || !std::isfinite(decoded.start) || !std::isfinite(decoded.end)
                || decoded.start < 0 || decoded.end < decoded.start || encoded.segments.size() >= max_video_clips) return std::nullopt;
            encoded.segments.push_back(std::move(decoded));
        }
        if (!encoded.segments.empty()) return encoded;
    } catch (...) {}
    return std::nullopt;
}

void write_cache(const fs::path & receipt, const std::string & source, const std::string & stamp, const encoded_file & encoded) {
    auto temporary = receipt;
    temporary += "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".tmp";
    std::error_code ignored;
    try {
        fs::create_directories(receipt.parent_path());
        json segments = json::array();
        for (const auto & item : encoded.segments) segments.push_back({{"start", item.start}, {"end", item.end}, {"embedding", item.embedding}});
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        output << json{{"version", cache_version}, {"source", source}, {"stamp", stamp},
                       {"truncated", encoded.truncated}, {"segments", std::move(segments)}}.dump(-1, ' ', true);
        output.close();
        if (output) fs::rename(temporary, receipt, ignored);
    } catch (...) {}
    fs::remove(temporary, ignored);
}

encoded_file encode(clipstral::model & model, const fs::path & path, const fs::path & cache, kind type, int & budget, bool first_only) {
    const auto source = utf8(path);
    const auto stamp = fingerprint(path);
    const auto receipt = cache_key(cache, source);
    if (auto saved = read_cache(receipt, source, stamp)) return std::move(*saved);
    encoded_file encoded;
    bool cacheable = type == kind::image;
    if (type == kind::image) {
        encoded.segments.push_back({0, 0, model.encode_image(clipstral::decode_image(path))});
    } else {
        const auto duration = clipstral::video_duration(path);
        if (!std::isfinite(duration) || duration <= 0 || duration > 86400 * 7) throw request_error("Invalid video duration.");
        const int total = static_cast<int>(std::ceil(duration / clip_seconds));
        const int count = first_only ? 1 : std::min({total, budget, max_video_clips});
        encoded.truncated = count < total;
        cacheable = !first_only && count == std::min(total, max_video_clips);
        for (int i = 0; i < count; ++i) {
            const int slot = count > 1 && count < total ? i * (total - 1) / (count - 1) : i;
            const auto start = slot * clip_seconds;
            const auto end = std::min(duration, start + clip_seconds);
            if (!first_only) --budget;
            encoded.segments.push_back({start, end, model.encode_video(clipstral::decode_video(path, start, end))});
        }
    }
    for (const auto & item : encoded.segments) if (!valid_embedding(item.embedding)) throw request_error("Invalid media embedding.");
    if (fingerprint(path) != stamp) throw request_error("Media changed while it was being read.");
    if (!encoded.segments.empty() && cacheable) write_cache(receipt, source, stamp, encoded);
    return encoded;
}

json search(const json & request) {
    const auto weights = read_path(request, "model", true);
    const auto cache = read_path(request, "cache", true);
    const auto input_root = read_path(request, "root", true);
    if (link_or_hidden(input_root)) throw request_error("Choose an ordinary working folder for media search.");
    const auto root = fs::canonical(input_root);
    for (const auto & component : root.relative_path()) {
        if (hidden_or_sensitive(component)) throw request_error("Choose an ordinary working folder for media search.");
    }
    const auto relative = read_path(request, "directory", false);
    const auto directory = inside(root, relative);
    if (!fs::is_directory(directory)) throw request_error("The requested media folder is unavailable.");
    const auto filter = request.value("kind", std::string("all"));
    const auto wanted = filter == "image" ? kind::image : filter == "video" ? kind::video : filter == "all" ? kind::all : kind::none;
    const auto limit = request.value("limit", 6);
    if (wanted == kind::none || limit < 1 || limit > 10) throw request_error("Invalid media search options.");
    const auto query = request.value("query", std::string());
    const auto reference = request.contains("reference") ? inside(root, read_path(request, "reference", false)) : fs::path();
    if (query.empty() == reference.empty() || query.size() > 4000) throw request_error("Provide one description or one reference media file.");
    if (!reference.empty() && (!fs::is_regular_file(reference) || classify(reference) == kind::none)) throw request_error("The reference is not a supported media file.");

    send({{"progress", "Loading the local Clipstral model…"}});
    clipstral::model model(weights, std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 8));
    int budget = max_new_clips;
    vector query_embedding;
    if (reference.empty()) query_embedding = model.encode_text(query);
    else {
        auto encoded = encode(model, reference, cache, classify(reference), budget, true);
        if (encoded.segments.empty()) throw request_error("Could not encode the reference media.");
        query_embedding = std::move(encoded.segments.front().embedding);
    }
    if (!valid_embedding(query_embedding)) throw request_error("Could not encode the search query.");

    struct match { std::string path; kind type; double score, start, end; };
    std::vector<match> found;
    int entries = 0, scanned = 0, skipped = 0;
    bool truncated = false;
    const auto options = fs::directory_options::skip_permission_denied;
    send({{"progress", "Searching the working folder…"}});
    std::error_code traversal_error;
    for (auto iter = fs::recursive_directory_iterator(directory, options, traversal_error);
         !traversal_error && iter != fs::recursive_directory_iterator(); iter.increment(traversal_error)) {
        const auto & entry = *iter;
        if (++entries > max_entries) { truncated = true; break; }
        try {
            if (hidden_or_sensitive(entry.path().filename()) || link_or_hidden(entry.path())) { iter.disable_recursion_pending(); continue; }
            if (iter.depth() >= 12) { iter.disable_recursion_pending(); if (entry.is_directory()) truncated = true; }
            if (!entry.is_regular_file()) continue;
            const auto type = classify(entry.path());
            if (type == kind::none || (wanted != kind::all && wanted != type)) continue;
            std::error_code identity_error;
            if (!reference.empty() && fs::equivalent(reference, entry.path(), identity_error)) continue;
            if (scanned >= max_files) { truncated = true; break; }
            ++scanned;
            const auto path = entry.path().lexically_relative(root);
            const auto encoded = encode(model, inside(root, path), cache, type, budget, false);
            truncated |= encoded.truncated;
            if (encoded.segments.empty()) { ++skipped; continue; }
            for (const auto & item : encoded.segments) {
                double cosine = 0;
                for (size_t i = 0; i < query_embedding.size(); ++i) cosine += static_cast<double>(item.embedding[i]) * query_embedding[i];
                found.push_back({utf8(path), type, std::clamp(cosine, -1.0, 1.0), item.start, item.end});
            }
        } catch (const std::exception &) { ++skipped; iter.disable_recursion_pending(); }
    }
    truncated |= bool(traversal_error);
    std::sort(found.begin(), found.end(), [](const auto & a, const auto & b) {
        return a.score != b.score ? a.score > b.score : std::tie(a.path, a.start) < std::tie(b.path, b.start);
    });
    json matches = json::array();
    for (size_t i = 0; i < found.size() && i < static_cast<size_t>(limit); ++i) {
        const auto & item = found[i];
        json result{{"path", item.path}, {"kind", kind_name(item.type)}, {"score", item.score}};
        if (item.type == kind::video) { result["start"] = item.start; result["end"] = item.end; }
        matches.push_back(std::move(result));
    }
    return {{"model", model_id}, {"matches", std::move(matches)}, {"scanned", scanned}, {"skipped", skipped}, {"truncated", truncated}};
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--protocol") {
        std::cout << "inferssd-clipstral/1\n";
        return 0;
    }
    if (argc != 2 || std::string(argv[1]) != "--search") return 2;
    try {
        std::string input;
        char character = '\0';
        while (std::cin.get(character) && character != '\n' && input.size() < max_request) input += character;
        if (input.empty() || input.size() >= max_request) throw request_error("Invalid media search request.");
        send(search(json::parse(input)));
    } catch (const request_error & error) {
        send({{"error", error.what()}});
    } catch (const std::exception &) {
        send({{"error", "Clipstral could not complete the local media search. Check the downloaded model and chosen working folder."}});
    }
}
