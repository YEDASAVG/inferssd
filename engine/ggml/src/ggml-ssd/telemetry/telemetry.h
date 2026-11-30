// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../settings/result.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>

namespace ssd {
namespace clock_closure { struct same_run_holder; }
namespace settings {
class snapshot;
}
}  // namespace ssd

namespace ssd {
namespace telemetry {

// An owned writer per runtime/context, never a mutable global. Destruction flushes
// and closes after its users/threads have been joined by the context owner.
class writer {
  public:
    [[nodiscard]] static result<std::unique_ptr<writer>> open(const std::string & path) noexcept;
    ~writer();
    writer(const writer &)                               = delete;
    writer &                   operator=(const writer &) = delete;
    [[nodiscard]] result<void> settings(const ssd::settings::snapshot & values) noexcept;
    // payload is one complete JSON object (validated before publication).
    [[nodiscard]] result<void> event(const std::string & name, const std::string & payload) noexcept;
    [[nodiscard]] result<void> flush() noexcept;
    // Initializing a native provider checks writer health, not terminal storage.
    // A checked active private spool must never cause a disk flush at provider startup.
    [[nodiscard]] result<void> check_provider_startup() noexcept;
    // Private full-denoise fixture only. Caller has already admitted this fixed
    // allocation. Capture failure or destruction discards an uncommitted spool.
    [[nodiscard]] result<void> start_private_spool(
        std::unique_ptr<char[]> buffer, size_t capacity) noexcept;
    [[nodiscard]] result<void> commit_private_spool_after_drain() noexcept;
  private:
    explicit writer(std::FILE * stream) : stream_(stream) {}

    std::FILE * stream_ = nullptr;
    std::mutex  mutex_;
    uint64_t    sequence_ = 0;
    bool        failed_   = false;
    std::unique_ptr<char[]> private_spool_;
    size_t private_spool_capacity_ = 0;
    size_t private_spool_size_ = 0;
    bool private_spool_started_ = false;
};

struct debug_channels {
    bool        trace = false, profile = false, mrc = false, ledger = false, main_intervals = false;
    std::string trace_dir;
    std::shared_ptr<clock_closure::same_run_holder> same_run;
};

// Sole optional environment reads in the new core. Channels affect observations only.
[[nodiscard]] result<debug_channels> read_debug_environment() noexcept;

}  // namespace telemetry
}  // namespace ssd
