// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ssd::resident {

// An ownership boundary, not a cache, allocator or scheduler. The existing
// runtime/control owner serializes all calls. A producer may complete late;
// deliver that completion on the same control path. This class never reads
// assets, dispatches work, chooses a slot or takes an allocation ticket.
// Fixed resident sets (e.g. model adapters) remain separately owned.
struct key {
    uint64_t request = 0;
    uint64_t step = 0;
    uint64_t group = 0; // caller's immutable logical weight group
    bool operator==(const key & b) const noexcept {
        return request == b.request && step == b.step && group == b.group;
    }
};

struct load_ticket {
    const void * window = nullptr;
    const void * source = nullptr; // same retained shared source identity
    uint64_t owner_epoch = 0;       // caller supplies non-reused owner identity
    size_t slot = 0;
    uint64_t generation = 0;
    key item{};
};

struct pin_ticket {
    load_ticket load{};
    uint64_t serial = 0;
};

// Only the existing consumer/producer may acknowledge actual finality.
// A timeout, cancellation request, or an unconfirmed fence is not finality.
enum class completion { unknown, confirmed_finished, confirmed_not_submitted };
inline bool final(completion c) noexcept {
    return c == completion::confirmed_finished || c == completion::confirmed_not_submitted;
}

enum class publication { refused, ready, discarded };
enum class slot_state { empty, producing, producer_retiring, ready, retiring, releasing };

template <class Owner> class window {
public:
    using owner_ptr = std::unique_ptr<Owner>;
    // Hooks are for the existing shared memory-change observation only.
    // The window destroys its unique owner itself, between these callbacks.
    // They must not reenter, change scheduling, or take another ownership.
    using before_release_fn = void (*)(void *, const Owner &) noexcept;
    using after_release_fn = void (*)(void *) noexcept;
    struct pin_view {
        pin_ticket ticket;
        const Owner * owner; // borrowed until that exact pin is acknowledged
    };

    // Caller retains source for this lifetime and must not recycle its owner
    // epoch while any old ticket might still arrive (even at a reused address).
    window(size_t slots, uint64_t owner_epoch, const void * source,
            before_release_fn before, after_release_fn after, void * release_ctx)
        : slots_(slots), owner_epoch_(owner_epoch), source_(source),
          before_(before), after_(after), release_ctx_(release_ctx) {
        if (!slots || !owner_epoch || !source || !before || !after) {
            throw std::invalid_argument("resident window ownership contract");
        }
    }
    window(const window &) = delete;
    window & operator=(const window &) = delete;
    window(window &&) = delete;
    window & operator=(window &&) = delete;

    ~window() {
        // Never let ordinary RAII free a still-borrowed tensor set or lose a
        // producer ticket. The control owner must drain explicitly. This is a
        // fail-stop contract, not a driver cancellation or a leak workaround.
        if (!drained()) { std::terminate(); }
    }

    bool begin_request(uint64_t request) noexcept {
        if (request_ || !request || request <= last_request_ || !drained()) { return false; }
        request_ = last_request_ = request;
        closing_ = false;
        return true;
    }

    // Claims an explicitly chosen empty slot. Nothing is allocated here. The
    // producer uses the existing verified source index and admitted resident
    // set materializer, then signals one exact result when it is quiescent.
    // Shape, placement, bytes and ordering remain prerequisites checked there;
    // a ticket is an identity, not proof of budget admission or backend finality.
    std::optional<load_ticket> begin(size_t slot, key item) noexcept {
        if (closing_ || !request_ || item.request != request_ || slot >= slots_.size() ||
                slots_[slot].state != slot_state::empty || generation_ == max_id) { return std::nullopt; }
        for (const auto & s : slots_) {
            if (s.state != slot_state::empty && s.item == item) { return std::nullopt; }
        }
        auto & s = slots_[slot];
        s.item = item;
        s.generation = ++generation_;
        s.state = slot_state::producing;
        return load_ticket{this, source_, owner_epoch_, slot, s.generation, item};
    }

    // Readiness checks for the serialized native handoff. A stale receipt
    // cannot commit its budget or reset a newer graph.
    bool accepts_producer(const load_ticket & token) noexcept {
        const auto * s = current(token);
        return s && (s->state == slot_state::producing || s->state == slot_state::producer_retiring);
    }

    bool holds_pin(const pin_ticket & token) noexcept {
        const auto * s = current(token.load);
        return s && token.serial && (s->state == slot_state::ready || s->state == slot_state::retiring) &&
                s->pins.find(token.serial) != s->pins.end();
    }

    // Transfers a completed, admitted, fully materialized owner. Refusal
    // never moves or destroys the caller's value (including stale tokens).
    // A valid late producer completion of a cancelled slot is discarded only
    // after confirmed completion, never exposed to consumers.
    publication publish(const load_ticket & token, owner_ptr & produced, completion c) noexcept {
        auto * s = current(token);
        if (!s || !produced || c != completion::confirmed_finished ||
                (s->state != slot_state::producing && s->state != slot_state::producer_retiring)) {
            return publication::refused;
        }
        s->owner = std::move(produced);
        if (closing_ || s->state == slot_state::producer_retiring) {
            release_slot(*s);
            return publication::discarded;
        }
        s->state = slot_state::ready;
        return publication::ready;
    }

    // A producer that will not publish must still acknowledge its checked
    // finality. A partial owner (if any) moves only on a matching ticket.
    // Unknown/in-flight failure retains both the slot and caller's value.
    bool producer_failed(const load_ticket & token, owner_ptr & partial, completion c) noexcept {
        auto * s = current(token);
        if (!s || !final(c) ||
                (s->state != slot_state::producing && s->state != slot_state::producer_retiring)) {
            return false;
        }
        s->owner = std::move(partial);
        release_slot(*s);
        return true;
    }

    std::optional<pin_view> pin(const load_ticket & token) {
        auto * s = current(token);
        if (!s || closing_ || s->state != slot_state::ready || !s->owner || pin_serial_ == max_id) {
            return std::nullopt;
        }
        const uint64_t serial = pin_serial_ + 1;
        if (!s->pins.insert(serial).second) { throw std::logic_error("resident pin serial"); }
        pin_serial_ = serial;
        return pin_view{pin_ticket{token, serial}, s->owner.get()};
    }

    // Explicit release acknowledgement, never automatically inferred from an
    // abandoned pin or request cancellation. Duplicate or stale acks fail.
    bool unpin(const pin_ticket & ticket, completion c) noexcept {
        auto * s = current(ticket.load);
        if (!s || !final(c) || !ticket.serial ||
                (s->state != slot_state::ready && s->state != slot_state::retiring)) { return false; }
        auto it = s->pins.find(ticket.serial);
        if (it == s->pins.end()) { return false; }
        s->pins.erase(it);
        if (s->state == slot_state::retiring && s->pins.empty()) { release_slot(*s); }
        return true;
    }

    // No automatic eviction or next-group choice. The caller explicitly
    // retires the current generation; a later consumer/producer ack drains it.
    bool retire(const load_ticket & token) noexcept {
        auto * s = current(token);
        if (!s) { return false; }
        return retire_slot(*s);
    }

    // Close/cancel stop new claims and pins for this request. They cannot
    // release a busy producer or consumer and never create an implicit ack.
    bool cancel_request(uint64_t request) noexcept {
        if (!request_ || request != request_) { return false; }
        closing_ = true;
        for (auto & s : slots_) { (void) retire_slot(s); }
        return true;
    }

    bool finish_request(uint64_t request) noexcept {
        if (!request_ || request != request_) { return false; }
        if (!closing_) { (void) cancel_request(request); }
        if (!drained()) { return false; }
        request_ = 0;
        closing_ = false;
        return true;
    }

    bool drained() const noexcept {
        for (const auto & s : slots_) {
            if (s.state != slot_state::empty || s.owner || !s.pins.empty()) { return false; }
        }
        return true;
    }

    std::optional<slot_state> state(size_t slot) const noexcept {
        if (slot >= slots_.size()) { return std::nullopt; }
        return slots_[slot].state;
    }

    size_t pin_count(size_t slot) const noexcept {
        return slot < slots_.size() ? slots_[slot].pins.size() : 0;
    }

private:
    static constexpr uint64_t max_id = std::numeric_limits<uint64_t>::max();
    struct slot {
        slot_state state = slot_state::empty;
        key item{};
        uint64_t generation = 0;
        owner_ptr owner{};
        std::set<uint64_t> pins;
    };
    std::vector<slot> slots_;
    uint64_t owner_epoch_;
    const void * source_;
    before_release_fn before_;
    after_release_fn after_;
    void * release_ctx_;
    uint64_t generation_ = 0, pin_serial_ = 0, request_ = 0, last_request_ = 0;
    bool closing_ = false;

    slot * current(const load_ticket & token) noexcept {
        if (token.window != this || token.source != source_ || token.owner_epoch != owner_epoch_ ||
                !token.generation || token.slot >= slots_.size()) { return nullptr; }
        auto & s = slots_[token.slot];
        if (s.state == slot_state::empty || s.state == slot_state::releasing ||
                s.generation != token.generation || !(s.item == token.item)) { return nullptr; }
        return &s;
    }

    bool retire_slot(slot & s) noexcept {
        switch (s.state) {
            case slot_state::producing:
                s.state = slot_state::producer_retiring;
                return true;
            case slot_state::ready:
                s.state = slot_state::retiring;
                if (s.pins.empty()) { release_slot(s); }
                return true;
            case slot_state::producer_retiring:
            case slot_state::retiring:
                return true;
            default:
                return false;
        }
    }

    void release_slot(slot & s) noexcept {
        if (!s.pins.empty()) { std::terminate(); }
        s.state = slot_state::releasing;
        if (s.owner) {
            before_(release_ctx_, *s.owner);
            s.owner.reset();
            after_(release_ctx_);
        }
        // The unique owner was destroyed and the shared memory observer has
        // returned before a caller may reclaim this explicit slot.
        s.generation = 0;
        s.item = {};
        s.state = slot_state::empty;
    }
};

} // namespace ssd::resident
