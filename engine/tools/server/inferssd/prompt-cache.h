// SPDX-License-Identifier: MIT
#pragma once

#include "../server-common.h"
#include "../server-ssd-reservation.h"
#include "common.h"
#include "llama.h"
#include "platform/file.h"

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

// Host memory for the bytes of a state or a checkpoint: tens or hundreds of MiB, read back from the device or copied
// whole. A plain vector zeroes them first, which faults in every 4 KiB page: 38 ms of the 43 ms that reading back a
// 62.8 MiB checkpoint took on an RTX 5090, where the copy itself takes 5 ms. These are not zeroed (whatever fills them
// writes them all). A block of at least 2 MiB freed is kept for the next of its size: a request drops the checkpoints
// of the slot's last prompt and takes new ones of the same size, which then go into pages that are there already
// instead of fresh ones the kernel faults in and zeroes. The server releases what is left once no slot is processing.
// On Linux such a block is a mapping of its own with transparent huge pages advised, for the first one of a size.
void * server_state_bytes_allocate(size_t bytes);
void   server_state_bytes_free(void * p, size_t bytes) noexcept;
// releases the blocks kept for reuse; returns their bytes
size_t server_state_bytes_release() noexcept;
// A thread whose freed blocks go back to the system instead of waiting for reuse (the writer of
// server_prompt_cache::fill_kept, which frees its states while the server sleeps).
void   server_state_bytes_no_reuse_on_this_thread() noexcept;
// Host memory for bytes of a state: the blocks kept for reuse are memory the server can give back, so a reservation
// the budget refuses is tried again once they are released.
server_ssd_reservation server_state_reserve(llama_context * ctx, size_t bytes);

template <typename T>
struct server_state_allocator {
    using value_type = T;

    server_state_allocator() noexcept = default;
    template <typename U>
    server_state_allocator(const server_state_allocator<U> &) noexcept {}

    T * allocate(size_t n) {
        return static_cast<T *>(server_state_bytes_allocate(n * sizeof(T)));
    }
    void deallocate(T * p, size_t n) noexcept {
        server_state_bytes_free(p, n * sizeof(T));
    }
    // default initialization: a resize leaves the bytes as they are
    template <typename U>
    void construct(U * p) noexcept(std::is_nothrow_default_constructible<U>::value) {
        ::new (static_cast<void *>(p)) U;
    }
    template <typename U, typename... Args>
    void construct(U * p, Args &&... args) {
        ::new (static_cast<void *>(p)) U(std::forward<Args>(args)...);
    }
};

template <typename T, typename U>
bool operator==(const server_state_allocator<T> &, const server_state_allocator<U> &) noexcept { return true; }
template <typename T, typename U>
bool operator!=(const server_state_allocator<T> &, const server_state_allocator<U> &) noexcept { return false; }

using server_state_bytes = std::vector<uint8_t, server_state_allocator<uint8_t>>;

// A request the server is reading, rendering or answering: the prompt cache adds a kept checkpoint to a file
// (server_prompt_cache::fill_kept) only while there is none and no slot is processing. Each response of the HTTP
// routes holds one.
struct server_request_in_flight {
    static bool any() noexcept;
    server_request_in_flight() noexcept;
    ~server_request_in_flight();
    server_request_in_flight(const server_request_in_flight &)             = delete;
    server_request_in_flight & operator=(const server_request_in_flight &) = delete;
};

struct server_prompt_checkpoint {
    llama_pos pos_min;
    llama_pos pos_max;

    int64_t n_tokens;

    server_state_bytes data;

    // a checkpoint of a prompt the cache keeps on disk has its data in the prompt's file instead
    size_t file_offset = 0;
    size_t file_size   = 0;

    // A slot's checkpoint at a state the memory kept inside a batch (llama_state_seq_keep_at). It has no data while
    // the memory holds it (in_memory()), and gets them when the slot restores it, from the memory while the memory
    // still has it (llama_state_seq_can_save_at). A save leaves it out, so that it writes what it writes without the
    // memory's kept state; the file of a prefix the slot keeps gets it afterwards, while the server is idle
    // (server_prompt_cache::fill_kept).
    bool kept = false;

    bool in_memory() const {
        return kept && data.empty();
    }

    size_t size() const {
        return data.empty() ? file_size : data.size();
    }

    bool empty() const {
        return size() == 0;
    }

    void clear() {
        pos_min = 0;
        pos_max = 0;
        n_tokens = 0;
        data.clear();
        file_offset = 0;
        file_size   = 0;
        kept        = false;
    }
};

struct server_prompt {
    server_tokens tokens;

    server_state_bytes data;

    std::list<server_prompt_checkpoint> checkpoints;

    // a prompt the cache keeps on disk: its state and its checkpoints' data are in this file instead
    std::string file;
    size_t      file_data_offset = 0;
    size_t      file_data_size   = 0;

    // how many of the tokens every state of this prompt's conversation starts with: the prefix other conversations
    // share (the leading system messages and tools) and the user messages before the first reply; 0 if unknown
    // (not a chat prompt, no system message, or a prompt as the cache found it on disk)
    int64_t n_conversation = 0;

    // a prefix cache (server_prompt_cache::use_prefix_dir): made by another server for this model, read from its
    // file and never written, removed or counted against the cache's limits
    bool read_only = false;
    // a prefix cache without provenance whose size is a published file's, until its content is hashed: when a request
    // first restores it (server_prompt_cache::verify_published)
    bool unverified = false;

    // After a context shift moved rows of the state, or a reused chunk did (n_cache_reuse): the first tokens whose rows
    // are where they were computed, -1 when none moved. A moved row depends on tokens the state no longer holds, so
    // the state is saved nowhere, and a later prompt reuses no more of it than these tokens.
    int64_t n_in_place = -1;

    // whether every row is where its tokens computed it
    bool rows_in_place() const {
        return n_in_place < 0 || n_in_place >= n_tokens();
    }

    // Empty for the base model. No key means the slot's state cannot be shared.
    std::optional<std::string> adapter_key = std::string();
    std::optional<ssd::platform::file_identity> prefix_identity;

    size_t size() const {
        size_t res = file.empty() ? data.size() : file_data_size;

        for (const auto & checkpoint : checkpoints) {
            res += checkpoint.size();
        }

        return res;
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            data,
            checkpoints,
            file,
            file_data_offset,
            file_data_size,
            n_conversation,
            read_only,
            unverified,
            n_in_place,
            adapter_key,
            prefix_identity,
        };
    }
};

// For a state that cannot be rolled back: how many tokens of `tokens_new` a prompt lets a slot skip, restoring its
// whole state (when that is a prefix of tokens_new) or else its last checkpoint inside the common prefix, always
// leaving a token of tokens_new to process for the logits; -1 if neither fits. *checkpoint is the checkpoint to
// restore, nullptr for the whole state.
int64_t server_prompt_reuse_full(
        const server_prompt              & prompt,
        const server_tokens              & tokens_new,
        const server_prompt_checkpoint ** checkpoint);

// The places of a prompt where the server keeps a state for later prompts (oaicompat_chat_params_parse): the end of
// the shared prefix (the leading system messages and the tools, which every conversation with the app's setup starts
// with) and of the context prefix (with the user's context too: the second system message of a Responses request, or
// the environment Claude's apps send, up to the date that ends it or else the user's words), whose states go to the
// prompt cache, and the branch points inside them, where the prompt of another user or setup is likely to part from
// this one (where a group of tools ends, where the data in the user's context starts), which the slot keeps
// checkpoints at when the memory can save an earlier state after a batch (a memory that cannot, a recurrent one, keeps
// those in the user's context inside the batch when it can: llama_state_seq_keep_at), and the states kept in the
// prompt cache carry. 0 for none.
struct server_prompt_points {
    int64_t              n_shared  = 0;
    int64_t              n_context = 0;
    std::vector<int64_t> branch;         // sorted, each inside the shared or the context prefix
    std::vector<int64_t> context_branch; // those of branch in the user's context (where its data starts), sorted

    // every point, sorted
    std::vector<int64_t> all() const {
        std::vector<int64_t> out = branch;
        for (const int64_t n : { n_shared, n_context }) {
            if (n > 0) {
                out.push_back(n);
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    // whether n is a point, rounded down to a multiple of align (the positions a memory can save an earlier state at)
    bool has(int64_t n, int64_t align = 1) const {
        const auto at = [&](int64_t p) { return p > 0 && p - p % std::max<int64_t>(1, align) == n; };
        return at(n_shared) || at(n_context) || std::any_of(branch.begin(), branch.end(), at);
    }

    // whether the state at n, rounded as above, goes to the prompt cache
    bool kept(int64_t n, int64_t align = 1) const {
        const auto at = [&](int64_t p) { return p > 0 && p - p % std::max<int64_t>(1, align) == n; };
        return at(n_shared) || at(n_context);
    }

    // the first branch point in the user's context in (n0, n1), the tokens of a batch past its first: where a memory
    // that cannot save an earlier state keeps one inside the batch; 0 for none
    int64_t context_branch_in(int64_t n0, int64_t n1) const {
        for (const int64_t n : context_branch) {
            if (n > n0 && n < n1) {
                return n;
            }
        }
        return 0;
    }

    // The prompt's tokens [n_before, replaced_end) became others, delta more (server_tokens_reuse_text): a point after
    // them moves with them, one inside them is lost.
    void replaced(int64_t n_before, int64_t replaced_end, int64_t delta) {
        const auto move = [&](int64_t & n) {
            if (n >= replaced_end) {
                n += delta;
            } else if (n > n_before) {
                n = 0;
            }
        };
        move(n_shared);
        move(n_context);
        for (auto * points : { &branch, &context_branch }) {
            for (int64_t & n : *points) {
                move(n);
            }
            points->erase(std::remove(points->begin(), points->end(), 0), points->end());
        }
    }
};

// Whether the state a slot holds goes to the prompt cache before a new prompt that shares n_common of its n_state
// tokens takes the slot, so that its conversation can go on from it later: when the new prompt keeps less than half of
// it (f_keep, upstream's rule), and for a state that cannot be rolled back whenever the new prompt parts from it. Such
// a state is kept only up to its end and its checkpoints, so the new prompt keeps none of its tail; another
// conversation behind the same system prompt and tools keeps more than half and would let it go.
inline bool server_prompt_save_before_switch(float f_keep, common_context_seq_rm_type seq_rm_type, int64_t n_common,
                                             int64_t n_state) {
    return f_keep < 0.5f || (seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL && n_common < n_state);
}

// For a memory that is checkpointed only between batches: whether a prompt batch stops after n_done of the prompt's
// n_prompt tokens, so that a checkpoint can be taken there. It stops at the end of the shared and of the context prefix
// and 4 tokens before the end of the prompt (the generation prompt may be rendered differently in the next turn). It
// does not stop at the branch points: each stop reads the model's weights once more, a cost every new prompt pays for
// a state that serves only some later ones; a memory that can save an earlier state keeps them after the batch, and a
// recurrent one keeps those in the user's context inside it when it can (llama_state_seq_keep_at).
inline bool server_prompt_batch_stops(int64_t n_done, int64_t n_prompt, const server_prompt_points & points,
                                      int64_t n_batch, bool building_profile = false) {
    const int64_t n_end = n_prompt - std::min<int64_t>(n_batch, 4);
    if (n_done == n_end) {
        return true;
    }
    // Only the offline producer pays for a pass ending at each interior branch. The partial
    // states then accompany the full shared prefix in its existing on-disk file.
    return n_done >= 64 && n_done < n_end &&
        (points.kept(n_done) || (building_profile && std::binary_search(points.branch.begin(), points.branch.end(), n_done)));
}

// For a memory that saves an earlier state after the batch that went past it (llama_state_seq_at_align): whether the
// batch ends after n_in_batch of its tokens, once it holds one of the prompt's points (past_point). Such a state is
// there only while the batch's last ubatch is the one that went past it: a sliding window gives the cells the state
// needs to the positions of a later ubatch. So a batch that holds a point ends with the ubatch that holds it.
inline bool server_prompt_batch_ends_for_point(bool past_point, int64_t n_in_batch, int64_t n_ubatch) {
    return past_point && n_ubatch > 0 && n_in_batch % n_ubatch == 0;
}

// The checkpoint that goes to make room by count for a new one after n_new tokens, when the slot keeps at most n_max
// checkpoints that are not at one of the prompt's points: the oldest of those, while they are n_max, and none when the
// new one is at a point. The checkpoints at points are as many as the points, and they serve the prompts that part
// there, so they are kept, within the memory limit like the others. end() when none goes.
inline std::list<server_prompt_checkpoint>::iterator server_prompt_checkpoint_over_count(
        std::list<server_prompt_checkpoint> & checkpoints, const server_prompt_points & points, int64_t align,
        int64_t n_new, int32_t n_max) {
    if (points.has(n_new, align)) {
        return checkpoints.end();
    }
    const auto ordinary = [&](const server_prompt_checkpoint & cp) { return !points.has(cp.n_tokens, align); };
    if (std::count_if(checkpoints.begin(), checkpoints.end(), ordinary) < n_max) {
        return checkpoints.end();
    }
    return std::find_if(checkpoints.begin(), checkpoints.end(), ordinary);
}

// Whether `prompt` is a newer state of the conversation that the cached prompt `old` is a state of, and takes its
// place in the prompt cache. The two are states of one conversation when they share the conversation's opening
// (prompt.n_conversation tokens): the system messages, the tools and the user messages before the first reply. A
// conversation that only starts behind the same system messages and tools parts from the prompt before that, and
// the shared prefix kept for all of them is shorter than it. The newer state replaces only one that is not longer:
// a short request made beside a long conversation, with the same opening, leaves the long state in place.
inline bool server_prompt_supersedes(const server_prompt & prompt, const server_prompt & old) {
    const int64_t n = prompt.n_conversation;
    if (prompt.adapter_key != old.adapter_key || n <= 0 || n >= prompt.n_tokens() || old.n_tokens() > prompt.n_tokens()) {
        return false;
    }
    return (int64_t) old.tokens.get_common_prefix(prompt.tokens) >= n;
}

inline const server_prompt_checkpoint * server_prompt_find_checkpoint_before_pos(
        const server_prompt & prompt,
        llama_pos             p0) {
    for (auto it = prompt.checkpoints.rbegin(); it != prompt.checkpoints.rend(); ++it) {
        if (it->pos_max < p0 && it->n_tokens >= 0 && (size_t) it->n_tokens <= prompt.tokens.size()) {
            return &*it;
        }
    }

    return nullptr;
}

// a file of the published prefix caches, by size and SHA-256 (lowercase hex)
struct server_prompt_published_file {
    uint64_t     size;
    const char * sha256;
};

// The published prefix caches from before the provenance markers (prompt-cache-legacy.inc): their writers did not
// say which settings computed them, and they serve as files of the model's own settings.
const std::vector<server_prompt_published_file> & server_prompt_published_files();

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }
    // completes the file it is adding a kept checkpoint to (fill_kept)
    ~server_prompt_cache();

    // Keep the prompts in files under `dir` instead of in memory. They outlive the server: prompts saved by a server
    // with the same fingerprint (model file, settings, build) are found again on start. Files of other fingerprints
    // are other servers' that may share the directory, and stay, uncounted; those of another build whose fingerprint
    // starts with `configuration` (this server's model and settings, empty for none), and files no server reads, are
    // removed. Loading a prompt leaves its file in place, so a shared prefix serves every conversation that starts
    // with it.
    void use_dir(const std::string & dir, const std::string & fingerprint, const std::string & configuration = "");

    bool on_disk() const {
        return !dir.empty();
    }

    // Also restore from the prefix caches in `dir`: cached prompts that another server made for this model and that
    // came with it (a download), each the state after the shared prefix of an app's requests: files of that server's
    // prompt cache on disk, whose fingerprint is `fingerprint` (the model, not where it is) and the build that saved
    // them, any build. The cache only reads them: it
    // neither removes them nor counts them against its limits, and it reads the directory again when the directory
    // changes, so a file put there while the server runs serves the next request.
    void use_prefix_dir(const std::string & dir, const std::string & fingerprint);

    // Read-only estimate for a new base-model request. Use the same admitted
    // entries and rollback/checkpoint rules as the subsequent slot restore.
    size_t reusable_tokens(const server_tokens & tokens, common_context_seq_rm_type seq_rm_type);

    std::list<server_prompt> states; // least recently used first

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit (memory only)
    size_t limit_tokens = 0;

    std::string dir;
    int dir_lock = -1;
    int configuration_lock = -1;
    std::string tmp_extension = ".tmp"; // only the owner cleans up its unfinished checkpoint rewrites
    std::string fingerprint;

    std::string prefix_dir;
    std::string prefix_fingerprint;
    // the prefix caches it takes without a provenance marker
    const std::vector<server_prompt_published_file> * published = &server_prompt_published_files();

    // of the cache's own states, not the prefix caches
    size_t size() const;

    size_t n_tokens() const;

    // Save the slot's state for `prompt`, with the prompt's checkpoints, unless the cache can already restore it.
    // The older states of the same conversation go (server_prompt_supersedes): a conversation whose history is
    // rendered or sent differently from one turn to the next leaves states that no later prompt extends.
    // The state is the current one (current = true) or the one the sequence had after prompt.tokens, which needs a
    // memory that can save an earlier state (llama_state_seq_can_save_at). A checkpoint at a state the memory kept is
    // left out; the file of a prefix the slot keeps (with_kept) gets it later, while the server is idle (fill_kept).
    void save(
            const server_prompt        & prompt,
            bool                         current,
            llama_context              * ctx,
            int32_t                      id_slot,
            common_context_seq_rm_type   seq_rm_type,
            bool                         with_kept = false);

    // Load into the slot the cached state that lets it skip the most of `tokens_new`, if that is more than
    // `n_reuse_slot`, the number of tokens the slot can already reuse.
    bool load(
            server_prompt              & prompt,
            const server_tokens        & tokens_new,
            int64_t                      n_reuse_slot,
            llama_context              * ctx,
            int32_t                      id_slot,
            common_context_seq_rm_type   seq_rm_type);

    void update();

    // A file of a prefix the slot keeps is saved as any other, without the checkpoint at the state the memory kept;
    // the file can get it afterwards. Once the slot's request is done, this takes that state from the memory (a
    // checkpoint the slot already took into host memory is copied at the save), and a writer thread, only while the
    // server is idle (set_idle), writes the file with the checkpoint under another name and syncs it. If the cache
    // still has the file as it saved it, the writer gives the new file its name, the index takes its layout and size,
    // and the cache drops what its limits no longer hold, as after any save; the state goes with the writer's work.
    // One state waits for the writer: a newer one takes the place of one it has not added. A state the memory no
    // longer has (an operation changed the sequence before it) is not added, and the file stays as saved in every
    // case but the last step. Call it for a slot once its request is done or before the slot takes another task, and
    // for every slot (id_slot -1) before asking the memory to keep another state.
    void fill_kept(llama_context * ctx, int32_t id_slot);

    // whether no slot is processing: the writer of fill_kept works only while none is and no request is in flight
    // (server_request_in_flight); a stopping cache completes its file
    void set_idle(bool idle);

private:
    struct kept_file {
        server_prompt      entry;           // the file as the cache saved it
        ssd::platform::file_identity version; // and which file that is (server_prompt_same_file)
        int32_t            id_slot  = -1;
        server_prompt_checkpoint checkpoint; // the kept state's place (pos_min, pos_max, n_tokens)
        size_t             size   = 0;
        server_state_bytes data;            // the state, taken from the memory
        std::string        tmp;             // the file with the checkpoint, so far
        bool               taken     = false; // data holds the state
        bool               abandoned = false; // a newer state took its place, or the cache removed the file
    };
    std::list<kept_file>    kept_files;     // the writer erases one once it is done with it
    std::mutex              kept_mutex;     // after index_mutex, where both are taken
    std::condition_variable kept_cv;
    std::thread             kept_writer;
    bool                    kept_stop  = false;
    bool                    kept_idle  = true;
    uint64_t                kept_count = 0;
    // the index (states) and its limits: the public calls and the writer's last step take it
    mutable std::recursive_mutex index_mutex;
    void write_kept();     // the writer thread
    bool add_kept(kept_file & kept, std::unique_lock<std::mutex> & lock); // the writer's work on one file

    friend struct server_prompt_cache_testing; // Explicit metadata-only unit fixture; no production admission shortcut.
    // the cached prompt that lets the slot skip the most of tokens_new, if more than n_reuse_slot (end() if none),
    // with the checkpoint it starts from (nullptr for its whole state) and the tokens it lets the slot skip
    std::list<server_prompt>::iterator best_to_load(const server_prompt & prompt, const server_tokens & tokens_new,
                                                    int64_t n_reuse_slot, common_context_seq_rm_type seq_rm_type,
                                                    const server_prompt_checkpoint ** checkpoint, int64_t * n_tokens,
                                                    const std::vector<const server_prompt *> & refused = {});
    enum class take_result { restored, stale_index, restore_failed, resource_refused };
    // A stale index has not changed the sequence. A failed restore may have overwritten it.
    take_result take(std::list<server_prompt>::iterator it_best, const server_prompt_checkpoint * checkpoint_best,
              int64_t n_tokens_best, server_prompt & prompt, llama_context * ctx, int32_t id_slot);
    void remove_obsolete(const server_prompt & prompt, common_context_seq_rm_type seq_rm_type);
    // removes the states `prompt` supersedes, except `saved`, the cache's own entry of it
    void remove_superseded(const server_prompt & prompt, const server_prompt * saved);
    bool contains(const server_prompt & prompt, common_context_seq_rm_type seq_rm_type);
    void remove(std::list<server_prompt>::iterator it);
    // Whether the prefix cache `it`, open as `f`, is a published file, by its SHA-256, once a version: a file that is
    // not goes as unusable.
    bool verify_published(std::list<server_prompt>::iterator it, FILE * f);
    size_t n_published_hashes = 0; // the files verify_published hashed
    // reads the prefix cache directory again if it changed since the last read
    void scan_prefix_dir();
    int64_t prefix_dir_time = -1;
    // Present file versions that failed header validation or native restore. A replacement is tried again.
    std::unordered_map<std::string, ssd::platform::file_identity> prefix_unusable;
};

// The model's identity in a prefix cache's fingerprint: the size and the header (metadata and tensor list) of each
// file it loads from, the files of a split model included. Neither the path nor the time of a file is in it.
std::string server_model_files_identity(const std::vector<std::string> & paths);

// The settings a state's values depend on besides the model's files and its adapters, as a hash: the GGUF metadata
// the server overrides, its RoPE and YaRN settings, its attention type, its control vectors, a quantized KV cache's
// rows stored without their rotation (LLAMA_ATTN_ROT_DISABLE), and for a model with long and short RoPE factors the
// ones its context selects (rope_factors_long, llama_rope_factors_long). Empty when none is set and the factors do
// not depend on the context, so the states of servers that run such a model as its files describe it, prefix caches
// among them, keep their fingerprint.
std::string server_prompt_settings_identity(const common_params & params, int32_t rope_factors_long = -1);
std::string server_adapter_file_identity(const std::string & path);
std::optional<std::string> server_prompt_adapter_key(const std::vector<std::string> & identities,
        const std::vector<common_adapter_lora_info> & adapters);
