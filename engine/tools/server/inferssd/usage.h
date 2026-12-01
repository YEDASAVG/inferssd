// SPDX-License-Identifier: Apache-2.0
#pragma once

// Usage events for the host that runs the server: a request_received line when an inference request reaches its
// route, prompt_progress lines while a slot reads its prompt, and at most one usage_finalized line when it ends; and
// lines for the server's own state, from loading the model to stopping. INFERSSD_USAGE_DIR selects the directory;
// without it nothing is written. The format is described in docs/usage-events.md.
//
// The server log names each request's ID where the request starts and where a slot takes one of its tasks, so
// a record here and the log lines of the same request can be read together.

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

enum server_usage_outcome {
    SERVER_USAGE_FAILED,
    SERVER_USAGE_CANCELLED,
    SERVER_USAGE_COMPLETED,
};

struct server_usage_log;

// What a request says of itself: the route it came to and, from its headers, who sent it.
struct server_usage_caller {
    std::string route;
    // From the request's API key, by which a host tells apart the tools it points at the server: the name in a
    // key inferssd-<name>, or the first 10 characters of any other key. Empty without a key.
    std::string client;
    // The User-Agent header, printable ASCII, cut to 120 characters; empty without one.
    std::string user_agent;

    static server_usage_caller from_request(const std::string & route, const std::map<std::string, std::string> & headers);
};

// One HTTP request. The route and each of its tasks hold a reference; usage_finalized is written when the last
// reference goes, or earlier by finish() when the server stops.
struct server_usage_request {
    server_usage_request(std::shared_ptr<server_usage_log> log, std::string request_id);
    ~server_usage_request();

    server_usage_request(const server_usage_request &)             = delete;
    server_usage_request & operator=(const server_usage_request &) = delete;

    // the counts of one task that reached a slot
    void add(int64_t input_tokens, int64_t output_tokens);
    // what one task's prompt and output took: the prompt tokens its slot already held, and the milliseconds
    // spent on the rest of the prompt and on the output
    void add_work(int64_t cached_tokens, double prompt_ms, double output_ms);
    void set_outcome(server_usage_outcome outcome);
    // the server cut the prompt to fit the context
    void set_truncated();
    // the HTTP status the request was answered with; the last one set stands
    void set_status(int status);
    // how far a slot has read the prompt of one of the request's tasks: of prompt_tokens, the cached_tokens it
    // already held and read_tokens it holds now, cached ones included
    void prompt_progress(int64_t prompt_tokens, int64_t cached_tokens, int64_t read_tokens);
    // why the request failed, in the words its response gives; the first reason is kept
    void set_error(const std::string & message);
    const std::string & id() const { return request_id; }
    // write usage_finalized unless it is already written
    void finish();

  private:
    std::shared_ptr<server_usage_log> log;
    std::string                       request_id;
    std::atomic<int64_t>              input_tokens{ 0 };
    std::atomic<int64_t>              output_tokens{ 0 };
    std::atomic<int64_t>              cached_tokens{ 0 };
    // microseconds, so that they add up as integers
    std::atomic<int64_t>              prompt_us{ 0 };
    std::atomic<int64_t>              output_us{ 0 };
    std::mutex                        error_mutex;
    std::string                       error;
    std::atomic<int>                  outcome{ SERVER_USAGE_FAILED };
    std::atomic<bool>                 truncated{ false };
    std::atomic<int>                  status{ 0 };
    std::atomic<bool>                 finished{ false };
};

using server_usage_request_ptr = std::shared_ptr<server_usage_request>;

struct server_usage_log : std::enable_shared_from_this<server_usage_log> {
    // the log INFERSSD_USAGE_DIR selects, or nullptr when it is unset or its file cannot be opened
    static std::shared_ptr<server_usage_log> from_environment();

    ~server_usage_log();

    // write request_received for a new request
    server_usage_request_ptr begin(const server_usage_caller & caller);

    // finish every request still open; the server calls this after its loop has stopped
    void finish_open();

    // the server's own state: it began to load the model; it answers, with the context it loaded the model with,
    // the model's trained context and the context the launch asked for (0 when it left it to the server); it
    // could not load the model, and why (the first error the engine logged while loading); it is stopping
    void server_loading();
    void server_ready(int64_t context, int64_t trained_context, int64_t requested_context);
    void server_failed(const std::string & error);
    void server_stopping();

  private:
    friend struct server_usage_request;

    server_usage_log(int fd, std::filesystem::path path);

    // what usage_finalized reports besides the request's ID
    struct final_usage {
        server_usage_outcome outcome;
        int64_t              input_tokens;
        int64_t              output_tokens;
        int64_t              cached_tokens;
        int64_t              prompt_us;
        int64_t              output_us;
        bool                 truncated;
        int                  status;
        std::string          error;
    };

    void request_received_locked(const std::string & request_id, const server_usage_caller & caller);
    void usage_finalized(const std::string & request_id, const final_usage & usage);
    void prompt_progress(const std::string & request_id, int64_t prompt_tokens, int64_t cached_tokens,
                         int64_t read_tokens);
    void forget(const server_usage_request * request);
    // append one complete line; the caller holds mutex
    void write_locked(std::string line);

    std::mutex            mutex;
    int                   fd;
    std::filesystem::path path;
    std::string           run_id;
    uint64_t              seq    = 0;
    bool                  failed = false;

    std::unordered_map<const server_usage_request *, std::weak_ptr<server_usage_request>> open;
};
