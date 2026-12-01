// SPDX-License-Identifier: Apache-2.0
// A usage event says which route a request came to and who sent it, how far its prompt has been read, and why it
// failed, and the server's own state, from loading the model to stopping, so a host can show what the server does
// without reading the server log. The caller is known by its API key: a name the host gave it, written
// inferssd-<name>, or the first 10 characters of any other key, which may be a secret. Writes the events of a few
// requests to a temporary directory and reads them back; no model is loaded.
#include "inferssd/usage.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static void require(bool ok, const std::string & message) {
    if (!ok) { throw std::runtime_error(message); }
}

static server_usage_caller caller(const std::map<std::string, std::string> & headers) {
    return server_usage_caller::from_request("/v1/responses", headers);
}

static void test_caller() {
    require(caller({}).route == "/v1/responses", "the route is kept");
    require(caller({}).client.empty() && caller({}).user_agent.empty(), "no headers give no caller");
    require(caller({ { "Authorization", "Bearer inferssd-codex" } }).client == "codex", "a bearer key names the caller");
    require(caller({ { "authorization", "Bearer inferssd-claude-desktop" } }).client == "claude-desktop", "the header's case does not matter");
    require(caller({ { "x-api-key", "inferssd-my_tool2" } }).client == "my_tool2", "X-Api-Key names the caller too");
    require(caller({ { "Authorization", "Bearer inferssd-a" }, { "X-Api-Key", "inferssd-b" } }).client == "a", "Authorization comes first");
    // any other key may be a secret: its first 10 characters name the caller, and no more is kept
    require(caller({ { "Authorization", "Bearer sk-proj-abcdef0123456789" } }).client == "sk-proj-ab", "another key is cut to 10");
    require(caller({ { "Authorization", "Bearer inferssd" } }).client == "inferssd", "the bare prefix is a key of its own");
    require(caller({ { "Authorization", "Bearer inferssd-" } }).client == "inferssd-", "the prefix with no name too");
    require(caller({ { "X-Api-Key", "My Tool" } }).client == "My Tool", "a short key need not look like a name");
    require(caller({ { "Authorization", "Bearer inferssd-" + std::string(200, 'k') } }).client.size() == 64, "a long name is cut to 64");
    require(caller({ { "Authorization", "Bearer a\tb\x01" "c" } }).client == "abc", "only printable ASCII is kept");
    require(caller({ { "User-Agent", "codex_cli_rs/0.169.0 (Mac OS 26.2; arm64)" } }).user_agent == "codex_cli_rs/0.169.0 (Mac OS 26.2; arm64)",
            "the User-Agent is kept");
    require(caller({ { "user-agent", std::string(300, 'a') } }).user_agent.size() == 120, "a long User-Agent is cut");
    require(caller({ { "User-Agent", "a\tb\xc3\xa9\x01" "c" } }).user_agent == "abc", "only printable ASCII is kept");
}

static std::vector<json> events(const std::filesystem::path & directory) {
    std::ifstream      in(directory / "usage-events.jsonl", std::ios::binary);
    std::vector<json>  result;
    for (std::string line; std::getline(in, line);) {
        result.push_back(json::parse(line));
    }
    return result;
}

static void test_events() {
    const auto directory = std::filesystem::temp_directory_path() / ("inferssd-usage-test-" + std::to_string(std::rand()));
    std::filesystem::remove_all(directory);
#if defined(_WIN32)
    _wputenv_s(L"INFERSSD_USAGE_DIR", directory.c_str());
#else
    setenv("INFERSSD_USAGE_DIR", directory.c_str(), 1);
#endif
    const auto log = server_usage_log::from_environment();
    require(log != nullptr, "the log opens in a new directory");
    log->server_loading();
    log->server_ready(65536, 262144, 0);
    {
        // completed: how far its prompt was read, its counts, what the slot already held and the times
        auto request = log->begin(server_usage_caller::from_request(
            "/v1/responses", { { "Authorization", "Bearer inferssd-codex" }, { "User-Agent", "codex_cli_rs/0.169.0" } }));
        require(request->id().rfind("req-", 0) == 0, "a request has an ID");
        request->prompt_progress(812, 700, 700);
        request->prompt_progress(812, 700, 812);
        request->add(812, 28);
        request->add_work(700, 1234.9, 2000.2);
        request->set_outcome(SERVER_USAGE_COMPLETED);
        request->set_status(200);
    }
    {
        // failed before it ran, from a caller with no key: the first reason is the one kept
        auto request = log->begin(server_usage_caller::from_request("/v1/chat/completions", {}));
        request->set_error("image input is not supported");
        request->set_error("a later reason");
    }
    {
        // cut to fit the context
        auto request = log->begin(server_usage_caller::from_request("/v1/messages", {}));
        request->set_truncated();
        request->set_outcome(SERVER_USAGE_COMPLETED);
    }
    log->server_stopping();
    log->server_failed("llama_init_from_model: failed to initialize the context: \xe5\x86\x85 out of memory");
    const auto lines = events(directory);
    std::filesystem::remove_all(directory);
    require(lines.size() == 12, "the server's state and three requests write twelve events");
    // every record is numbered in the file's order within its run
    const std::string run = lines[0].at("event_id").get<std::string>().substr(0, 16);
    for (size_t i = 0; i < lines.size(); ++i) {
        require(lines[i].at("event_id") == run + ":" + std::to_string(i + 1), "events are numbered in order: " + lines[i].dump());
        require(lines[i].contains("occurred_at"), "every event has its time");
    }
    require(lines[0].at("type") == "server_loading" && lines[0].size() == 3, "loading: " + lines[0].dump());
    require(lines[1].at("type") == "server_ready" && lines[1].at("context") == 65536 && lines[1].at("trained_context") == 262144 &&
            lines[1].at("requested_context") == 0, "ready, with the context: " + lines[1].dump());
    require(lines[2].dump() == json({ { "event_id", lines[2].at("event_id") }, { "type", "request_received" },
                                      { "request_id", lines[2].at("request_id") }, { "occurred_at", lines[2].at("occurred_at") },
                                      { "route", "/v1/responses" }, { "client", "codex" }, { "user_agent", "codex_cli_rs/0.169.0" } }).dump(),
            "request_received names the route and the caller: " + lines[2].dump());
    require(lines[3].at("type") == "prompt_progress" && lines[3].at("request_id") == lines[2].at("request_id") &&
            lines[3].at("prompt_tokens") == 812 && lines[3].at("cached_tokens") == 700 && lines[3].at("read_tokens") == 700,
            "the slot starts on the prompt with what it held: " + lines[3].dump());
    require(lines[4].at("type") == "prompt_progress" && lines[4].at("read_tokens") == 812, "the whole prompt is read: " + lines[4].dump());
    require(lines[5].at("request_id") == lines[2].at("request_id") && lines[5].at("type") == "usage_finalized", "the events pair");
    require(lines[5].at("input_tokens") == 812 && lines[5].at("output_tokens") == 28 && lines[5].at("token_count") == 840, "counts");
    require(lines[5].at("cached_tokens") == 700 && lines[5].at("prompt_ms") == 1234 && lines[5].at("output_ms") == 2000, "work");
    require(lines[5].at("outcome") == "completed" && !lines[5].contains("error") && lines[5].at("truncated") == false,
            "a completed request has no error and was not cut: " + lines[5].dump());
    require(lines[5].at("status") == 200, "the status it was answered with: " + lines[5].dump());
    require(!lines[7].contains("status"), "a request with no answer recorded has no status: " + lines[7].dump());
    require(lines[6].at("route") == "/v1/chat/completions" && !lines[6].contains("client") && !lines[6].contains("user_agent"),
            "an unnamed caller leaves the fields out: " + lines[6].dump());
    require(lines[7].at("outcome") == "failed" && lines[7].at("error") == "image input is not supported", "the first reason is kept");
    require(lines[7].at("cached_tokens") == 0 && lines[7].at("prompt_ms") == 0 && lines[7].at("output_ms") == 0, "nothing ran");
    require(lines[9].at("type") == "usage_finalized" && lines[9].at("truncated") == true, "a cut prompt: " + lines[9].dump());
    require(lines[10].at("type") == "server_stopping" && lines[10].size() == 3, "stopping: " + lines[10].dump());
    require(lines[11].at("type") == "server_failed" &&
            lines[11].at("error") == "llama_init_from_model: failed to initialize the context:  out of memory",
            "a failed load says why, in printable ASCII: " + lines[11].dump());
}

int main(int argc, char **) {
    try {
        require(argc == 1, "usage: test-server-usage-events");
        test_caller();
        test_events();
        std::puts("usage events: PASS (no model loaded)");
    } catch (const std::exception & e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
