// Inspect private metadata without creating workers, a GPU context or a payload
// arena. Real file identities exercise version rejection and RAM lease vetoes.
#include "ggml-ssd/host/expert-cache.h"
#include "test-resources.h"
#include <algorithm>
#include <stdexcept>
#include <vector>
using sink_cache = ssd::host::expert_cache;
using sink_request = ssd::host::expert_request;
// A hand-made cache's slots: every layer's `stride` bytes, each role `role` bytes, the entries laid out as geometry does.
static void lay_out(sink_cache & c, size_t stride, size_t role) {
    c.stride = stride;
    for (auto & l : c.layers) { l.stride = stride; std::fill(l.role_bytes, l.role_bytes + 3, role); }
    c.layout_slots();
}
int main() {
    // As llama_backend_init does: on Windows ggml_time_us divides by the timer frequency this records.
    ggml_time_init();
    try {
    int checks = 0;
    auto require = [&](bool ok) { ++checks; if (!ok) throw std::runtime_error("cache lease assertion"); };
    const std::string path = test_resources::temp_file("ssd-cache-lease");
    const int fd = ssd::platform::open_buffered(path.c_str()); require(fd >= 0);
    ssd::host::expert_cache_options configuration;
    configuration.require_shared = false; configuration.cache_policy = "lru";
    sink_cache cache(configuration); sink_cache::layer layer; layer.id = 1; layer.count = 1;
    cache.layers.push_back(layer); cache.entries.resize(1); lay_out(cache, 12288, 4096);
    sink_request r; r.id = 5;
    auto & e = cache.entries[0]; e.id = 5; e.valid = e.resident = e.enabled = true;
    for (int role = 0; role < 3; ++role) {
        r.role[role] = {fd,uint64_t(role)*4096,4096}; e.source[role] = sink_cache::key(r.role[role]);
    }
    cache.stats.valid_bytes = cache.stats.committed_bytes = cache.stride;
    cache.acquire_lease(0,r); require(e.leases == 1);
    e.protected_now = true; cache.release_lease(0); require(!e.protected_now && !e.leases && e.valid);
    {
        // A read-ahead slot comes from an entry its pass is not likely to use (keep), the older one first otherwise;
        // a load-time preload takes only an empty slot, and none while decode runs.
        sink_cache c(configuration); sink_cache::layer l; l.id = 1; l.count = 2;
        c.layers.push_back(l); c.entries.resize(2); lay_out(c, 12288, 4096); c.stats.budget_bytes = 1; c.prefill_read = true;
        std::vector<char> arena(2 * c.stride); c.arena = arena.data();
        for (int i = 0; i < 2; ++i) {
            auto & x = c.entries[size_t(i)]; x.id = 5 + i; x.valid = x.resident = x.enabled = true; x.last_touch = uint64_t(i + 1);
        }
        c.stats.valid_bytes = 2 * c.stride;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(8 + role)*4096,4096}; }
        std::vector<uint8_t> keep(16, 0); keep[5] = 1;
        require(c.prefetch_reserve(1, 9, n.role) == 0);
        c.prefetch_done(0, c.generation, false);
        c.entries[0].id = 5; c.entries[0].valid = true; c.stats.valid_bytes += c.stride;
        require(c.prefetch_reserve(1, 9, n.role, &keep) == 1 && c.entries[0].valid && c.entries[1].inflight);
        c.prefetch_done(1, c.generation, true, false);
        require(c.entries[1].valid && c.entries[1].id == 9 && !c.entries[1].prefetched);
        require(c.preload_reserve(1, 11, n.role) == -1);
        c.entries[0].valid = false; c.stats.valid_bytes -= c.stride;
        c.active = true; require(c.preload_reserve(1, 11, n.role) == -1); c.active = false;
        require(c.preload_reserve(1, 11, n.role) == 0 && c.entries[0].inflight);
        c.prefetch_done(0, c.generation, false);
        // A copy of an expert the GPU tier holds (tier_held) is a backup: a read-ahead takes its slot before any other
        // entry's, even one older, and even where the pass is likely to use the expert (the tier serves it).
        c.entries[0].id = 5; c.entries[0].valid = true; c.entries[0].last_touch = 1; c.stats.valid_bytes += c.stride;
        c.entries[1].last_touch = 2;
        c.tier_held = [](void *, int32_t layer, const int32_t * experts, int count, uint8_t * held) {
            for (int i = 0; i < count; ++i) { held[i] = layer == 1 && experts[i] == 9; } };
        keep[9] = 1;
        require(c.prefetch_reserve(1, 12, n.role, &keep) == 1 && c.entries[0].valid && c.entries[1].inflight);
        c.prefetch_done(1, c.generation, false);
        // A prefill read-ahead's slot keeps its entry until a read into it is issued: one never issued comes back as it
        // was, with its bytes counted again and no eviction; an issued one evicts it once.
        c.tier_held = nullptr;
        c.entries[1].id = 6; c.entries[1].valid = true; c.entries[1].last_touch = 3; c.stats.valid_bytes += c.stride;
        const auto before = c.stats.valid_bytes, evictions = c.stats.evictions;
        sink_cache::prefetch_prior prior;
        const int slot = c.prefetch_reserve(1, 13, n.role, nullptr, &prior);
        require(slot >= 0 && prior.valid && c.entries[size_t(slot)].inflight && !c.entries[size_t(slot)].valid &&
                c.stats.evictions == evictions);
        const int32_t held = prior.id;
        c.prefetch_restore(slot, c.generation, prior);
        require(!c.entries[size_t(slot)].inflight && c.entries[size_t(slot)].valid && c.entries[size_t(slot)].id == held &&
                c.stats.valid_bytes == before && c.stats.evictions == evictions);
        require(c.prefetch_reserve(1, 13, n.role, nullptr, &prior) == slot);
        c.prefetch_issued(prior);
        c.prefetch_done(slot, c.generation, true, false);
        require(c.entries[size_t(slot)].valid && c.entries[size_t(slot)].id == 13 && c.stats.evictions == evictions + 1 &&
                c.stats.valid_bytes == before);
        c.arena = nullptr; // the test's own buffer
    }
    {
        // A slot lent to a later layer (prefetch_borrow) and never read into goes back to its own layer as it was.
        sink_cache c(configuration); c.prefill_read = true; c.stats.budget_bytes = 1;
        for (int id = 1; id <= 2; ++id) { sink_cache::layer l; l.id = id; l.begin = size_t(id - 1); l.count = 1; c.layers.push_back(l); }
        c.entries.resize(2); lay_out(c, 12288, 4096);
        std::vector<char> arena(2 * c.stride); c.arena = arena.data();
        auto & own = c.entries[0]; own.id = 4; own.layer_index = 0; own.valid = own.resident = own.enabled = true;
        c.entries[1].layer_index = 1; c.entries[1].resident = c.entries[1].enabled = true;
        c.entries[1].id = 7; c.entries[1].valid = true;
        c.stats.valid_bytes = 2 * c.stride;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(20 + role)*4096,4096}; }
        sink_cache::prefetch_prior prior;
        require(c.lendable(2, 2).order == std::vector<size_t>({ 0 }) && c.lendable(2, 2).costless == 1);
        require(c.prefetch_borrow(0, 2, 9, n.role, &prior) == 0 && own.lent && own.layer_index == 1 && c.lent.size() == 1);
        c.prefetch_restore(0, c.generation, prior);
        require(!own.lent && c.lent.empty() && own.layer_index == 0 && own.id == 4 && own.valid &&
                c.stats.valid_bytes == 2 * c.stride && !c.stats.evictions);
        c.arena = nullptr;
    }
    {
        // Four layers of two slots, the call for layer 2 planning layer 3's read-ahead: it may borrow no slot of either
        // layer, an empty slot first (layer 4's), then the coldest entry of the finished layer 1, then layer 4's, which
        // the pass has yet to reach, however old, the one slot whose entry the pass may still read. A lent slot is
        // lendable no more. Of layer 1's entries a call names one: what its read-ahead read for it aside, it used one.
        sink_cache c(configuration); c.prefill_read = true; c.stats.budget_bytes = 1;
        for (int id = 1; id <= 4; ++id) {
            sink_cache::layer l; l.id = id; l.begin = size_t(2 * (id - 1)); l.count = 2; c.layers.push_back(l);
        }
        c.entries.resize(8); lay_out(c, 12288, 4096);
        std::vector<char> arena(8 * c.stride); c.arena = arena.data();
        for (size_t i = 0; i < 8; ++i) {
            auto & x = c.entries[i];
            x.layer_index = i / 2; x.id = int32_t(20 + i); x.valid = x.resident = x.enabled = true;
            x.last_touch = 100 - i; // a later layer's entries are older
        }
        c.entries[7].valid = false; c.entries[7].id = -1;
        c.stats.valid_bytes = 7 * c.stride;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(40 + role)*4096,4096}; }
        std::vector<uint8_t> requested(64, 0); requested[20] = 1;
        require(c.retained_use(1, requested, {}) == std::pair<uint64_t, uint64_t>(2, 1));
        require(c.retained_use(1, requested, { 0 }) == std::pair<uint64_t, uint64_t>(1, 0));
        const auto lent = c.lendable(3, 2);
        const auto & order = lent.order;
        require(order == std::vector<size_t>({ 7, 1, 0, 6 }) && lent.costless == 3);
        for (size_t k = 0; k < order.size(); ++k) {
            sink_cache::prefetch_prior prior;
            require(c.prefetch_borrow(order[k], 3, int32_t(30 + k), n.role, &prior) == int(order[k]));
            require(c.prefetch_borrow(order[k], 3, int32_t(40 + k), n.role, &prior) == -1);
        }
        require(c.lent.size() == 4 && c.lendable(3, 2).order.empty());
        for (size_t i = 2; i < 6; ++i) { require(!c.entries[i].lent && !c.entries[i].inflight && c.entries[i].valid); }
        c.arena = nullptr;
    }
    {
        // A guard's shrink for room: a layer whose slots past its share are busy leaves the rest to the others' coldest
        // idle slots, and every busy slot stays.
        sink_cache c(configuration); c.partial_reclaim = true;
        for (int id = 1; id <= 2; ++id) {
            sink_cache::layer l; l.id = id; l.begin = size_t(4 * (id - 1)); l.count = 4; c.layers.push_back(l);
        }
        c.entries.resize(8); lay_out(c, 3 * c.page_size, c.page_size);
        for (size_t i = 0; i < 8; ++i) {
            auto & x = c.entries[i]; x.enabled = true; x.layer_index = i / 4; x.id = int32_t(i % 4); x.last_touch = i + 1;
        }
        c.stats.enabled_bytes = 8 * c.stride;
        for (size_t i = 1; i < 4; ++i) { c.entries[i].leases = 1; } // layer 1: one idle slot of four
        require(c.shrink_to(4, true, "test", false) == 4);
        require(c.entries[1].enabled && c.entries[2].enabled && c.entries[3].enabled && !c.entries[0].enabled);
        size_t second = 0;
        for (size_t i = 4; i < 8; ++i) { second += c.entries[i].enabled; }
        require(second == 1 && c.entries[7].enabled); // the coldest of layer 2 went, its warmest stayed
        // a strict shrink (a phase boundary) keeps each layer to its share and refuses a busy one
        c.enable_to(8);
        c.entries[0].leases = 1;
        bool refused = false;
        try { c.shrink_to(4, false, "test", true); } catch (const std::runtime_error &) { refused = true; }
        require(refused);
    }
    {
        // Layers whose experts differ in size (a quantization's mix) each get slots of their own size: a budget of two
        // slots a layer holds two of each, laid out one layer after the other, each slot's roles where its layer puts
        // them, and the bytes held count each slot's own size. A read-ahead borrows another layer's slot only when it
        // holds the borrower's expert.
        ssd::host::expert_cache_options uniform = configuration;
        uniform.cache_allocation = "uniform";
        sink_cache c(uniform); c.prefill_read = true;
        const int32_t ids[] = { 1, 2 };
        const uint64_t reads[] = { 4096, 4096, 4096, 8192, 8192, 8192 };
        c.configure(2 * 12288 + 2 * 24576, ids, 2, 4, reads, 16, true);
        require(c.geometry(1) && c.entries.size() == 4 && c.stride == 24576);
        require(c.layers[0].stride == 12288 && c.layers[1].stride == 24576 && c.layers[1].begin == 2 && c.layers[1].count == 2);
        require(c.offsets == std::vector<uint64_t>({ 0, 12288, 24576, 49152, 73728 }) && c.stats.capacity_bytes == 73728);
        std::vector<char> arena(size_t(c.offsets.back())); c.arena = arena.data();
        c.entries[2].layer_index = 1;
        require(c.data(2, 2) == arena.data() + 24576 + 2 * 8192 && c.data(1, 1) == arena.data() + 12288 + 4096);
        for (size_t i = 0; i < 4; ++i) {
            auto & x = c.entries[i]; x.layer_index = i / 2; x.id = int32_t(i); x.valid = x.resident = x.enabled = true;
        }
        c.stats.valid_bytes = 73728;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(60 + role)*4096,4096}; }
        require(c.lendable(1, 1).order.empty() == false && c.lendable(2, 2).order.empty());
        require(c.prefetch_borrow(0, 2, 9, n.role) == -1);
        sink_cache::prefetch_prior prior;
        require(c.prefetch_borrow(3, 1, 9, n.role, &prior) == 3 && c.entries[3].layer_index == 0 &&
                c.stats.valid_bytes == 73728 - 24576);
        require(c.data(3, 1) == arena.data() + 49152 + 4096);
        c.prefetch_restore(3, c.generation, prior);
        require(c.entries[3].layer_index == 1 && c.stats.valid_bytes == 73728);
        c.arena = nullptr;
        // one slot of each more does not fit: the budget's slots are four
        sink_cache d(uniform);
        d.configure(2 * 12288 + 2 * 24576 + 24575, ids, 2, 4, reads, 16, true);
        require(d.geometry(1) && d.entries.size() == 5 && d.layers[0].count == 3 && d.layers[1].count == 2 &&
                d.stats.capacity_bytes == 3 * 12288 + 2 * 24576);
    }
    ssd::platform::close_fd(fd); test_resources::remove_file(path); std::printf("CACHE_LEASE_PASS assertions=%d payload_allocated=0\n",checks); return 0;
} catch (const std::exception & e) { std::fprintf(stderr,"CACHE_LEASE_FAIL: %s\n",e.what()); return 1; } }
