#pragma once

#include "llama.h"
#include "llama-io.h"

#include <map>
#include <memory>
#include <functional>
#include <stdexcept>
#include <string>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_state_format_reader;
class llama_io_read_i;

// The saved state is valid, but the live cache cannot currently admit it.
struct llama_state_capacity_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct llama_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;

    // use full-size SWA cache
    bool swa_full;
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool llama_memory_status_is_fail(llama_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - llama_kv_cache_context
//   - llama_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is llama_memory_i::apply()
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // Precompute metadata transaction. Capturing may allocate but cannot
    // publish cells; cancellation after apply must not allocate. Tensor/state
    // writes are excluded: discard the undo immediately before async submit.
    // Every memory type implements it: a ubatch whose graph gets no memory is
    // undone and its batch split again (prefill_refit) on every model, and only
    // what is saved differs by memory type. save_precompute returns false only
    // for a context with no ubatches, which applies nothing to undo.
    virtual bool save_precompute() = 0;
    virtual bool restore_precompute() noexcept = 0;
    virtual void discard_precompute() noexcept = 0;

    [[nodiscard]] bool apply_precompute() {
        precompute_state = state::untouched;
        precompute_saved = save_precompute();
        precompute_state = state::applied;
        return apply();
    }
    [[nodiscard]] bool cancel_precompute() noexcept {
        if (precompute_state == state::untouched || precompute_state == state::restored) {
            discard_precompute();
            return true;
        }
        if (precompute_state == state::applied && precompute_saved) {
            precompute_state = restore_precompute() ? state::restored : state::failed;
            return precompute_state == state::restored;
        }
        return false;
    }
    void submit_precompute() noexcept {
        precompute_state = state::submitted;
        discard_precompute();
    }
    bool precompute_submitted() const noexcept { return precompute_state == state::submitted; }
    bool precompute_rollback_failed() const noexcept { return precompute_state == state::failed; }

    // get the current ubatch
    virtual const llama_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual llama_memory_status get_status() const = 0;

private:
    enum class state { untouched, applied, restored, submitted, failed };
    state precompute_state = state::untouched;
    bool precompute_saved = false;
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct llama_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the llama_memory_context_i::get_status() for the result
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // the memory an MTP draft step decodes into (llama_decode_mtp): the cache of the MTP head's block alone, which
    // the step's rows may enter without the model's other states moving; nullptr where there is none
    virtual llama_memory_i * get_mem_mtp() { return nullptr; }

    // like init_full(), but the worst case only has to cover the first n_ctx_reserve positions;
    // a module whose graph does not grow with the filled context keeps the full reserve
    virtual llama_memory_context_ptr init_reserve(uint32_t n_ctx_reserve) {
        (void) n_ctx_reserve;
        return init_full();
    }

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LLAMA_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;

    //
    // ops
    //

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    //
    // cells allocated as they are used (llama_kv_cache)
    //

    // Asked before the cache allocates more memory: room for `host_bytes` of host memory and `device_bytes` of device
    // memory, then `allocate`, which fails when a device has no memory left. False refuses, and the batch that needed
    // the cells fails. Without one, the cells are just allocated.
    using commit_cb = std::function<bool(size_t host_bytes, size_t device_bytes, bool restoring, const std::function<bool()> & allocate)>;
    virtual void set_commit(const commit_cb & commit) { (void) commit; }

    // Use the chosen resident boundary from context fitting. Synchronize before
    // rebinding storage, with true for a spill and false for resident restoration.
    virtual bool set_kv_spill(const std::string & directory, uint32_t resident_cells,
                              const std::function<void(bool)> & synchronize) {
        (void) directory;
        (void) resident_cells;
        (void) synchronize;
        return false;
    }
    virtual std::map<ggml_backend_dev_t, size_t> kv_stage_bytes() const { return {}; }
    // whether set_kv_spill can move the memory's growing cells to the SSD: context fitting admits a context past
    // memory only for a memory that can (a cache without it keeps the context that fits memory)
    virtual bool can_spill() const { return false; }

    // whether the memory allocates its cells as they are used (or would, sized without allocating: no_alloc), so that
    // a larger context costs memory only once it is filled
    virtual bool get_can_grow() const { return false; }

    // whether n_tokens more tokens than the memory holds now need cells it has not allocated yet
    virtual bool cells_short(uint32_t n_tokens) const { (void) n_tokens; return false; }

    // allocates the cells for n_tokens more tokens than the memory holds now; false when there is no memory for them
    virtual bool reserve_cells(uint32_t n_tokens) { (void) n_tokens; return true; }

    // as reserve_cells, at a request's start: the cells past those, which hold nothing, are given back as well
    virtual bool fit_cells(uint32_t n_tokens) { return reserve_cells(n_tokens); }

    // changes whenever the cells the memory has allocated change: graphs reserved before were sized for the old ones
    virtual uint32_t get_generation() const { return 0; }

    //
    // state write/read
    //

    // Read only the native layout fields; never reserve cells, decode, or transfer tensors.
    virtual void state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const = 0;
    // Reserve all required backing storage before replacing any sequence membership or tensor data.
    virtual void state_admit(const llama_state_rows & rows, llama_seq_id dest) = 0;

    virtual void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const = 0;
    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;

    // The state a sequence had after its first n_tokens tokens, saved after more of it has been processed, in the
    // format of state_write(). A memory that can rebuild such an earlier state lets a caller checkpoint a prompt
    // without stopping its batch there. Earlier states are possible at multiples of state_write_at_align() (0: none)
    // where state_can_write_at() holds; n_tokens == seq_pos_max(seq_id) + 1 is the current state.
    virtual uint32_t state_write_at_align() const {
        return 0;
    }

    virtual bool state_can_write_at(llama_seq_id seq_id, llama_pos n_tokens) const {
        return seq_id >= 0 && n_tokens == seq_pos_max(seq_id) + 1;
    }

    // A memory that cannot rebuild an earlier state can keep the one the next batch goes past when asked before it:
    // the state after the sequence's first n_tokens tokens, which state_can_write_at() and state_write_at() then
    // take. One at a time; false when the memory cannot (see llama_state_seq_keep_at).
    virtual bool state_keep_at(llama_seq_id seq_id, llama_pos n_tokens) {
        GGML_UNUSED(seq_id);
        GGML_UNUSED(n_tokens);
        return false;
    }

    virtual void state_write_at(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos n_tokens) const {
        if (!state_can_write_at(seq_id, n_tokens)) {
            throw std::runtime_error("the memory cannot save this earlier state of the sequence");
        }
        state_write(io, seq_id, flags);
    }

    // The first position the state written at n_tokens holds once restored: the sequence can be truncated to any
    // position from there on.  By default a state resumes only after its last position.
    virtual llama_pos state_pos_min_at(llama_seq_id seq_id, llama_pos n_tokens) const {
        GGML_UNUSED(seq_id);
        return n_tokens - 1;
    }
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i>;
