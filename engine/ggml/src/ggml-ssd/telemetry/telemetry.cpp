// SPDX-License-Identifier: Apache-2.0
#include "telemetry.h"

#include "../settings/json.h"
#include "../settings/settings.h"

#include <fcntl.h>
#if defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    include <windows.h>
#    include <io.h>
#    include <sys/stat.h>
#else
#    include <unistd.h>
#endif

#include <cerrno>
#include <cstring>

namespace ssd {
namespace telemetry {

namespace {
// Exclusive, non-inheritable creation of the owned JSONL file.
int open_exclusive(const std::string & path) {
#if defined(_WIN32)
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, nullptr, 0);
    if (n <= 0) {
        errno = EINVAL;
        return -1;
    }
    std::wstring wide(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, wide.data(), n);
    return _wopen(wide.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY | _O_NOINHERIT, _S_IREAD | _S_IWRITE);
#else
    return ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
#endif
}

void close_fd(int fd) {
#if defined(_WIN32)
    _close(fd);
#else
    ::close(fd);
#endif
}

std::FILE * stream_of(int fd) {
#if defined(_WIN32)
    return _fdopen(fd, "wb");
#else
    return fdopen(fd, "w");
#endif
}
} // namespace

result<std::unique_ptr<writer>> writer::open(const std::string & path) noexcept {
    // The fd and FILE must have exactly one owner even while constructing an
    // error result or allocating the writer. In particular fdopen failure must
    // never leave a closed descriptor available for a catch block to close again.
    struct file_owner {
        int         fd     = -1;
        std::FILE * stream = nullptr;

        ~file_owner() {
            if (stream) {
                std::fclose(stream);
            } else if (fd >= 0) {
                close_fd(fd);
            }
        }
    } owned;

    try {
        owned.fd = open_exclusive(path);
        if (owned.fd < 0) {
            return { nullptr, status::io, path + ": " + std::strerror(errno) };
        }
        owned.stream = stream_of(owned.fd);
        if (!owned.stream) {
            const int code = errno;
            return { nullptr, status::io, path + ": " + std::strerror(code) };
        }
        owned.fd = -1;
        std::unique_ptr<writer> out(new writer(owned.stream));
        owned.stream = nullptr;
        return { std::move(out), status::ok, {} };
    } catch (const std::bad_alloc &) {
        return { nullptr, status::resource, "oom" };
    }
}

writer::~writer() {
    if (stream_) {
        std::fclose(stream_);
    }
}

result<void> writer::event(const std::string & name, const std::string & payload) noexcept {
    try {
        if (name.compare(0, 4, "ssd.") != 0 || name.size() == 4 || name.back() == '.') {
            return { status::invalid, "telemetry event must start with ssd. and name an event" };
        }
        for (char c : name) {
            if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_')) {
                return { status::invalid, "invalid telemetry event name" };
            }
        }
        if (name.find("..") != std::string::npos) {
            return { status::invalid, "empty telemetry event name segment" };
        }
        const auto parsed = json::parse(payload);
        if (!parsed) {
            return { parsed.code, parsed.error };
        }
        if (parsed.value.type != 'o') {
            return { status::invalid, "telemetry payload must be an object" };
        }
        for (const char * key : { "v", "ev", "seq" }) {
            if (parsed.value.object.count(key)) {
                return { status::invalid, std::string("reserved telemetry field ") + key };
            }
        }
        const size_t                begin = payload.find('{'), end = payload.find_last_of('}');
        const std::string           body = payload.substr(begin + 1, end - begin - 1);
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_) {
            return { status::io, "telemetry stream previously failed" };
        }
        const std::string line = "{\"v\":1,\"ev\":" + json::quote(name) + ",\"seq\":" + std::to_string(sequence_) +
                                 (parsed.value.object.empty() ? "" : "," + body) + "}\n";
        // One mutex protects a complete line and its sequence. Flush errors are
        // reported while the runtime still owns the writer and can fail its arm.
        if (private_spool_) {
            if (line.size() > private_spool_capacity_ - private_spool_size_) {
                failed_ = true;
                return { status::resource, "private telemetry spool exhausted; no mid-run write" };
            }
            std::memcpy(private_spool_.get() + private_spool_size_, line.data(), line.size());
            private_spool_size_ += line.size();
        } else if (std::fwrite(line.data(), 1, line.size(), stream_) != line.size() || std::fflush(stream_) != 0) {
            failed_ = true;
            return { status::io, "telemetry write/flush failed" };
        }
        ++sequence_;
        return {};
    } catch (const std::bad_alloc &) {
        return { status::resource, "oom" };
    } catch (const std::exception & error) {
        return { status::invalid, error.what() };
    }
}

result<void> writer::settings(const ssd::settings::snapshot & values) noexcept {
    const auto payload = values.json();
    if (!payload) {
        return { payload.code, payload.error };
    }
    return event("ssd.settings", payload.value);
}

result<void> writer::start_private_spool(
        std::unique_ptr<char[]> buffer, size_t capacity) noexcept {
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_ || private_spool_started_ || !buffer || !capacity || !stream_) {
            return { status::invalid, "invalid private telemetry spool start" };
        }
        private_spool_ = std::move(buffer);
        private_spool_capacity_ = capacity;
        private_spool_started_ = true;
        return {};
    } catch (const std::exception & e) {
        return { status::io, e.what() };
    }
}

result<void> writer::commit_private_spool_after_drain() noexcept {
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_ || !private_spool_ || !stream_) {
            return { status::invalid, "invalid private telemetry spool terminal commit" };
        }
        if ((private_spool_size_ &&
                std::fwrite(private_spool_.get(), 1, private_spool_size_, stream_) != private_spool_size_) ||
                std::fflush(stream_) != 0) {
            failed_ = true;
            return { status::io, "private telemetry spool commit/flush failed" };
        }
        private_spool_.reset();
        private_spool_capacity_ = private_spool_size_ = 0;
        return {};
    } catch (const std::exception & e) {
        return { status::io, e.what() };
    }
}

result<void> writer::check_provider_startup() noexcept {
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_ || !stream_ || std::ferror(stream_)) {
            return { status::io, "telemetry stream previously failed" };
        }
        if (private_spool_) {
            // The stream was checked on ordinary writes before an owned spool
            // began. Only the explicit checked terminal drain may write it now.
            if (!private_spool_started_ || private_spool_size_ >= private_spool_capacity_) {
                return { status::resource, "private telemetry spool unavailable at provider startup" };
            }
            return {};
        }
        if (std::fflush(stream_) != 0) {
            failed_ = true;
            return { status::io, "telemetry flush failed" };
        }
        return {};
    } catch (const std::exception & error) {
        return { status::io, error.what() };
    }
}

result<void> writer::flush() noexcept {
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_) {
            return { status::io, "telemetry stream previously failed" };
        }
        if (private_spool_) {
            return { status::invalid, "private telemetry flush requires native terminal drain" };
        }
        if (std::fflush(stream_) != 0) {
            failed_ = true;
            return { status::io, "telemetry flush failed" };
        }
        return {};
    } catch (const std::exception & error) {
        return { status::io, error.what() };
    }
}

}  // namespace telemetry
}  // namespace ssd
