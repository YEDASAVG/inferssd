// SPDX-License-Identifier: Apache-2.0
// The prompt cache keeps one state per conversation: a state saved for a conversation replaces the earlier states
// of the same conversation, also the ones it does not extend (the history was rendered or sent differently, a reply
// was generated again). Two prompts are states of one conversation when they share its opening: the system messages,
// the tools and the user messages before the first reply. Conversations that share only the system messages and the
// tools, and the shared prefix kept for all of them, are left alone. Runs on token lists and on the server's own
// chat request step; no model is loaded.
#include "server-chat.h"
#include "inferssd/agent-prefix.h"
#include <filesystem>
#include <fstream>
#include <chrono>
#include "server-common.h"
#include "server-task.h"
#include "inferssd/identifiers.h"
#include "server-prompt-cache-fixture.h"
#include "chat.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const std::string & message) {
    if (!ok) { throw std::runtime_error(message); }
}

static const common_context_seq_rm_type FULL = COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

// Tokens 1..4 are the system message and the tools; a conversation opens with two more.
static server_prompt make_prompt(std::vector<llama_token> tokens, int64_t n_conversation) {
    server_prompt prompt;
    prompt.tokens         = server_tokens(tokens, false);
    prompt.n_conversation = n_conversation;
    return prompt;
}

static bool cached(const server_prompt_cache & cache, const std::vector<llama_token> & tokens) {
    for (const auto & state : cache.states) {
        if (state.tokens.get_tokens() == tokens) {
            return true;
        }
    }
    return false;
}

static void test_supersedes() {
    const server_prompt state = make_prompt({ 1, 2, 3, 4, 5, 6, 20, 21, 22, 23 }, 6);

    require(server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4, 5, 6, 10, 11, 12 }, 0)),
            "a state replaces an earlier state of its conversation that it does not extend");
    require(server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4, 5, 6, 20, 21 }, 0)),
            "a state replaces an earlier state of its conversation that it extends");
    require(server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4, 5, 6, 10, 11, 12, 13 }, 0)),
            "a state replaces a state of its conversation of the same length");

    require(!server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4 }, 0)),
            "the shared prefix is not a state of the conversation");
    require(!server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4, 7, 8, 30, 31 }, 0)),
            "a conversation that shares only the system messages and tools is another conversation");
    require(!server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4, 5, 9, 30, 31 }, 0)),
            "a conversation that parts inside the opening user message is another conversation");
    require(!server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14 }, 0)),
            "a longer state of the conversation stays");
    require(!server_prompt_supersedes(make_prompt({ 1, 2, 3, 4, 5, 6, 20, 21, 22, 23 }, 0),
                                      make_prompt({ 1, 2, 3, 4, 5, 6, 10, 11, 12 }, 6)),
            "a state whose opening is unknown replaces nothing");
    require(!server_prompt_supersedes(make_prompt({ 1, 2, 3, 4, 5, 6 }, 6), make_prompt({ 1, 2, 3, 4, 5, 6 }, 0)),
            "a state that ends with its opening replaces nothing");
}

static void test_memory_cache() {
    server_prompt_cache cache(0, 0);

    const auto add = [&](std::vector<llama_token> tokens, int64_t n_conversation) {
        return server_prompt_cache_testing::alloc_metadata(cache, make_prompt(tokens, n_conversation), 8, FULL) != nullptr;
    };

    require(add({ 1, 2, 3, 4 }, 0), "the shared prefix is cached");
    require(cache.reusable_tokens(server_prompt{}, server_tokens({1, 2, 3, 4, 5}, false), 0, FULL, nullptr) == 4,
            "a whole prefix can pay for a longer profiled rendering");
    require(cache.reusable_tokens(server_prompt{}, server_tokens({1, 2, 9, 4, 5}, false), 0, FULL, nullptr) == 0,
            "matching leading tokens alone do not pay for a glossary without a restorable checkpoint");
    require(add({ 1, 2, 3, 4, 5, 6, 10, 11, 12 }, 6), "the first conversation is cached");
    require(add({ 1, 2, 3, 4, 7, 8, 30, 31, 32 }, 6), "the second conversation is cached");
    require(cache.states.size() == 3, "two conversations behind one shared prefix do not replace each other");

    // the first conversation again, its history rendered differently after the opening
    require(add({ 1, 2, 3, 4, 5, 6, 20, 21, 22, 23 }, 6), "the newer state is cached");
    require(cache.states.size() == 3, "the newer state replaces the earlier one");
    require(!cached(cache, { 1, 2, 3, 4, 5, 6, 10, 11, 12 }), "the earlier state of the conversation is gone");
    require(cached(cache, { 1, 2, 3, 4 }), "the shared prefix stays");
    require(cached(cache, { 1, 2, 3, 4, 7, 8, 30, 31, 32 }), "the other conversation stays");

    // a state without a known opening (a raw completion) that runs along a conversation removes nothing
    require(add({ 1, 2, 3, 4, 7, 8, 40, 41, 42, 43 }, 0), "a prompt with no known opening is cached");
    require(cache.states.size() == 4, "a prompt with no known opening replaces nothing");
}

struct temp_dir {
    std::filesystem::path path;

    temp_dir() {
        path = std::filesystem::temp_directory_path() /
            ("inferssd-prompt-cache-test-" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(path);
    }

    ~temp_dir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    std::string file(const std::string & name) const {
        const std::string res = (path / name).string();
        std::ofstream(res, std::ios::binary) << "state";
        return res;
    }
};

static void test_disk_cache() {
    const temp_dir dir;
    server_prompt_cache cache(0, 0);

    const auto add = [&](const server_prompt & prompt, const std::string & file) {
        return server_prompt_cache_testing::add_file_metadata(cache, prompt, file, 5, FULL) != nullptr;
    };
    const auto exists = [](const std::string & file) { return std::filesystem::exists(file); };

    const std::string f_prefix = dir.file("prefix.prompt");
    const std::string f_a1     = dir.file("a1.prompt");
    const std::string f_a2     = dir.file("a2.prompt");
    const std::string f_a3     = dir.file("a3.prompt");
    const std::string f_a4     = dir.file("a4.prompt");
    const std::string f_b1     = dir.file("b1.prompt");
    const std::string f_b2     = dir.file("b2.prompt");

    require(add(make_prompt({ 1, 2, 3, 4 }, 0), f_prefix), "the shared prefix is cached");

    // a state with checkpoints in its file: they go with the file, and with nothing else
    server_prompt a1 = make_prompt({ 1, 2, 3, 4, 5, 6, 10, 11, 12 }, 6);
    server_prompt_checkpoint checkpoint = {};
    checkpoint.pos_min  = 3;
    checkpoint.pos_max  = 3;
    checkpoint.n_tokens = 4;
    checkpoint.data     = { 1, 2, 3, 4 };
    a1.checkpoints.push_back(checkpoint);
    require(add(a1, f_a1), "the first conversation is cached");

    server_prompt b1 = make_prompt({ 1, 2, 3, 4, 7, 8, 30, 31, 32 }, 6);
    b1.checkpoints.push_back(checkpoint);
    require(add(b1, f_b1), "the second conversation is cached");
    require(cache.states.size() == 3 && exists(f_a1) && exists(f_b1) && exists(f_prefix),
            "two conversations behind one shared prefix do not replace each other");

    // the first conversation again, parting from its earlier state after the opening
    require(add(make_prompt({ 1, 2, 3, 4, 5, 6, 20, 21, 22, 23 }, 6), f_a2), "the newer state is cached");
    require(cache.states.size() == 3, "the newer state replaces the earlier one");
    require(!exists(f_a1), "the earlier state's file is removed");
    require(exists(f_a2) && exists(f_b1) && exists(f_prefix), "the other files stay");
    require(cache.states.front().file == f_prefix && cache.states.back().file == f_a2, "the newest state is last");

    // the next turn extends it: the state it extends goes too, the shared prefix it also extends does not
    require(add(make_prompt({ 1, 2, 3, 4, 5, 6, 20, 21, 22, 23, 24, 25 }, 6), f_a3), "the extended state is cached");
    require(cache.states.size() == 3 && !exists(f_a2) && exists(f_a3) && exists(f_prefix),
            "a state replaces the state of its conversation that it extends");

    // a shorter state of the conversation (a short request beside it, a reply generated again) leaves the longer
    require(add(make_prompt({ 1, 2, 3, 4, 5, 6, 50, 51 }, 6), f_a4), "the shorter state is cached");
    require(cache.states.size() == 4 && exists(f_a3) && exists(f_a4), "a shorter state replaces nothing");

    // once the conversation outgrows both, both go
    const std::string f_a5 = dir.file("a5.prompt");
    require(add(make_prompt({ 1, 2, 3, 4, 5, 6, 50, 51, 52, 53, 54, 55, 56 }, 6), f_a5), "the longest state is cached");
    require(cache.states.size() == 3 && !exists(f_a3) && !exists(f_a4) && exists(f_a5),
            "the longest state replaces every earlier state of the conversation");

    // the other conversation moves on; the first one is untouched
    require(add(make_prompt({ 1, 2, 3, 4, 7, 8, 60, 61, 62, 63 }, 6), f_b2), "the second conversation is cached again");
    require(cache.states.size() == 3 && !exists(f_b1) && exists(f_b2) && exists(f_a5) && exists(f_prefix),
            "each conversation keeps its newest state");
}

// The chat request step reports where the shared prefix and the conversation's opening end in the prompt.
static void test_chat_request_reports_the_opening() {
    server_chat_params opt{};
    opt.use_jinja          = true;
    opt.prefill_assistant  = true;
    opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.force_pure_content = true;
    opt.tmpls              = common_chat_templates_init(/* model= */ nullptr,
            "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");

    const auto parse = [&](const char * messages) {
        json body = json::parse(std::string(R"({"messages": )") + messages + "}");
        std::vector<raw_buffer> files;
        return oaicompat_chat_params_parse(body, opt, files);
    };
    const auto prefix = [](const json & params, const char * key) {
        return params.at("prompt").get<std::string>().substr(0, json_value(params, key, (size_t) 0));
    };

    const std::string system = "<|im_start|>system\nBe brief.<|im_end|>\n";
    const std::string first  = "<|im_start|>user\nWhat is two plus two?<|im_end|>\n";

    const json one_turn = parse(R"([{"role": "system", "content": "Be brief."},
                                    {"role": "user", "content": "What is two plus two?"}])");
    require(prefix(one_turn, "shared_prefix_chars") == system, "the shared prefix ends after the system message");
    require(prefix(one_turn, "conversation_prefix_chars") == system + first,
            "the opening ends after the first user message");

    const json later = parse(R"([{"role": "system", "content": "Be brief."},
                                 {"role": "user", "content": "What is two plus two?"},
                                 {"role": "assistant", "content": "Four."},
                                 {"role": "user", "content": "And three plus three?"}])");
    require(prefix(later, "conversation_prefix_chars") == system + first,
            "a later turn of the conversation has the same opening");

    const json two_users = parse(R"([{"role": "system", "content": "Be brief."},
                                     {"role": "user", "content": "The folder is /work."},
                                     {"role": "user", "content": "What is two plus two?"},
                                     {"role": "assistant", "content": "Four."},
                                     {"role": "user", "content": "And three plus three?"}])");
    require(prefix(two_users, "conversation_prefix_chars") ==
            system + "<|im_start|>user\nThe folder is /work.<|im_end|>\n" + first,
            "the opening holds every user message before the first reply");

    const json no_system = parse(R"([{"role": "user", "content": "What is two plus two?"}])");
    require(!no_system.contains("shared_prefix_chars") && !no_system.contains("conversation_prefix_chars"),
            "a chat without a system message reports neither");

    // A Responses request whose second system message holds the user's context (SERVER_USER_CONTEXT_SYSTEM_MESSAGE):
    // the shared prefix is the app's system message alone, the context prefix both, the opening still holds both.
    const auto parse_with_context = [&](const server_chat_params & params) {
        json body = json::parse(R"({"messages": [{"role": "system", "content": "Be brief.\nAnswer in English.\n"},
                                                 {"role": "system", "content": "The folder is /work."},
                                                 {"role": "user", "content": "What is two plus two?"}]})");
        body[SERVER_USER_CONTEXT_SYSTEM_MESSAGE] = true;
        std::vector<raw_buffer> files;
        return oaicompat_chat_params_parse(body, params, files);
    };
    const json separate = parse_with_context(opt);
    const std::string app     = "<|im_start|>system\nBe brief.\nAnswer in English.\n<|im_end|>\n";
    const std::string context = "<|im_start|>system\nThe folder is /work.<|im_end|>\n";
    require(prefix(separate, "shared_prefix_chars") == app, "the shared prefix ends after the app's system message");
    require(prefix(separate, "context_prefix_chars") == app + context, "the context prefix ends after the user's context");
    require(prefix(separate, "conversation_prefix_chars") == app + context + first, "the opening holds the user's context");
    require(!parse(R"([{"role": "system", "content": "Be brief."}, {"role": "system", "content": "And kind."},
                       {"role": "user", "content": "Hi."}])").contains("context_prefix_chars"),
            "leading system messages that the request does not mark have no context prefix");
    require(!separate.contains(SERVER_USER_CONTEXT_SYSTEM_MESSAGE), "the request field is not passed on");

    // a template that merges the leading system messages into one turn and trims their texts: the shared prefix ends
    // at the start of the app text's last line, where tokenizers start a token; the context prefix after the turn
    server_chat_params merged{};
    merged.use_jinja          = opt.use_jinja;
    merged.prefill_assistant  = opt.prefill_assistant;
    merged.reasoning_format   = opt.reasoning_format;
    merged.force_pure_content = opt.force_pure_content;
    merged.tmpls              = common_chat_templates_init(/* model= */ nullptr,
            "<|im_start|>system\n{% for message in messages %}{% if message.role == 'system' %}{% if not loop.first %}{{ '\\n' }}{% endif %}"
            "{{ message.content | trim }}{% endif %}{% endfor %}<|im_end|>\n{% for message in messages %}{% if message.role != 'system' %}"
            "<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    const json one_turn_system = parse_with_context(merged);
    require(prefix(one_turn_system, "shared_prefix_chars") == "<|im_start|>system\nBe brief.\n",
            "the shared prefix of a merged system turn ends at the start of the app text's last line");
    require(prefix(one_turn_system, "context_prefix_chars") ==
            "<|im_start|>system\nBe brief.\nAnswer in English.\nThe folder is /work.<|im_end|>\n",
            "the context prefix of a merged system turn ends with the turn");
}

// The environment block Claude Code and the Claude desktop app send as a system message after the user's first
// words, trimmed from what they send: it goes into the first user message ahead of the words, after the system
// reminders that open it, so a new conversation of the same setup shares everything up to the date that ends the block,
// where the server keeps a state, and on the same day up to the words.
static void test_claude_environment_opens_the_conversation() {
    const std::string reminder = "<system-reminder>\nAttribution for git commits.\n</system-reminder>\n";
    const std::string code_env =
        "# Environment\nYou have been invoked in the following environment: \n"
        " - Primary working directory: /work/project\n - Plugins: /opt/.codex/plugins/cache/tools/run/26.1123.11515/bin\n"
        " - Platform: linux\n\nToday's date is 2026-11-25.";
    const std::string desktop_env =
        "<system-reminder>\n# Environment\nYou have been invoked in the following environment: \n"
        " - Primary working directory: /private/var/empty\n</system-reminder>\n\n"
        "<system-reminder>\nToday's date is 2026-11-24.\n</system-reminder>";
    const json system = json::array({{{"type", "text"}, {"text", "You are Claude Code, Anthropic's official CLI for Claude."}},
                                      {{"type", "text"}, {"text", "Plugins are in /opt/.codex/plugins/cache/tools/run/26.1123.11515/bin."}}});
    const auto text = [](const std::string & t) { return json{{"type", "text"}, {"text", t}}; };
    const auto code_messages = [&](const std::string & words, const std::string & env = "") {
        return json::array({
            {{"role", "user"}, {"content", json::array({text(reminder), text(words)})}},
            {{"role", "system"}, {"content", json::array({{{"type", "text"}, {"text", env.empty() ? code_env : env},
                                                           {"cache_control", {{"type", "ephemeral"}}}}})}},
        });
    };
    const auto convert = [&](const json & messages) {
        return server_chat_convert_anthropic_to_oai({{"system", system}, {"messages", messages}, {"max_tokens", 16}});
    };
    const auto context_chars = [](const json & chat) { return json_value(chat, SERVER_FIRST_USER_CONTEXT_CHARS, (size_t) 0); };

    // Claude Code: the block goes after the reminder, ahead of the words, with a blank line
    const json code = convert(code_messages("hi"));
    require(code.at("messages").size() == 2 &&
                code.at("messages").at(1) == json({{"role", "user"},
                                                   {"content", json::array({text(reminder), text(code_env + "\n\nhi")})}}),
            "the environment opens the first user message: " + code.at("messages").dump());
    const std::string date = "Today's date is ";
    require(context_chars(code) == reminder.size() + code_env.find(date),
            "the request says how long the context is, up to the date that ends the block");

    // the Claude desktop app: a string in a reminder, a message without reminders; the words keep their fields
    const json cache_control = {{"type", "ephemeral"}, {"ttl", "1h"}};
    const json desktop = convert(json::array({
        {{"role", "user"}, {"content", json::array({{{"type", "text"}, {"text", "hi"}, {"cache_control", cache_control}}})}},
        {{"role", "system"}, {"content", desktop_env}},
    }));
    require(desktop.at("messages").at(1).at("content") ==
                json::array({{{"type", "text"}, {"text", desktop_env + "\n\nhi"}, {"cache_control", cache_control}}}) &&
                context_chars(desktop) == desktop_env.find(date),
            "the desktop app's environment: " + desktop.dump());
    const json words_string = convert(json::array({{{"role", "user"}, {"content", "hi"}},
                                                   {{"role", "system"}, {"content", desktop_env}}}));
    require(words_string.at("messages").at(1).at("content") == desktop_env + "\n\nhi", "words sent as a string");

    // a later turn: the environment opens the conversation as in its first request; a later system message becomes a
    // user message where it stands, as before
    json later_messages = code_messages("hi");
    later_messages.push_back({{"role", "assistant"}, {"content", "Hello."}});
    later_messages.push_back({{"role", "user"}, {"content", "Thanks."}});
    later_messages.push_back({{"role", "system"}, {"content", "<system-reminder>\nLater.\n</system-reminder>"}});
    const json later = convert(later_messages);
    require(later.at("messages").at(1) == code.at("messages").at(1) && later.at("messages").size() == 5 &&
                later.at("messages").at(4) == json({{"role", "user"}, {"content", "<system-reminder>\nLater.\n</system-reminder>"}}),
            "a later turn: " + later.at("messages").dump());

    // requests without that shape convert as before: an environment after a reply, another system message there
    const json after_reply = convert(json::array({{{"role", "user"}, {"content", "hi"}},
                                                  {{"role", "assistant"}, {"content", "Hello."}},
                                                  {{"role", "system"}, {"content", desktop_env}}}));
    require(after_reply.at("messages").at(3) == json({{"role", "user"}, {"content", desktop_env}}) &&
                context_chars(after_reply) == 0,
            "an environment after a reply is demoted where it stands: " + after_reply.dump());
    const json other = convert(json::array({{{"role", "user"}, {"content", "hi"}},
                                            {{"role", "system"}, {"content", "<system-reminder>\nOther.\n</system-reminder>"}}}));
    require(other.at("messages") == json::array({{{"role", "system"}, {"content", system[0].at("text").get<std::string>() +
                                                                                   system[1].at("text").get<std::string>()}},
                                                 {{"role", "user"}, {"content", "hi"}},
                                                 {{"role", "user"}, {"content", "<system-reminder>\nOther.\n</system-reminder>"}}}) &&
                context_chars(other) == 0,
            "another system message after the words is demoted where it stands: " + other.dump());

    // rendered, two conversations of the same setup share the prompt up to where the words start, where the server
    // keeps the context prefix, though a plugin's version folder is shorter in the prompt (0.0.0) than as sent; also
    // with a template that trims each text part
    for (const char * tmpl : {
             "{% for message in messages %}<|im_start|>{{ message.role }}\n{% if message.content is string %}"
             "{{ message.content }}{% else %}{% for part in message.content %}{{ part.text }}{% endfor %}{% endif %}"
             "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
             "{% for message in messages %}<|im_start|>{{ message.role }}\n{% if message.content is string %}"
             "{{ message.content | trim }}{% else %}{% for part in message.content %}{{ part.text | trim }}{% endfor %}"
             "{% endif %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}" }) {
        server_chat_params opt{};
        opt.use_jinja          = true;
        opt.prefill_assistant  = true;
        opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
        opt.tmpls = common_chat_templates_init(/* model= */ nullptr, tmpl);
        const auto parse = [&](json chat) {
            std::vector<raw_buffer> files;
            const json params = oaicompat_chat_params_parse(chat, opt, files);
            require(!params.contains(SERVER_FIRST_USER_CONTEXT_CHARS), "the request field is not passed on");
            return params;
        };
        const json a = parse(code);
        const json b = parse(convert(code_messages("What is in this folder?")));
        const std::string pa = a.at("prompt").get<std::string>();
        const std::string pb = b.at("prompt").get<std::string>();
        const size_t at = json_value(a, "context_prefix_chars", (size_t) 0);
        require(pa.find("/run/0.0.0/bin\n") != std::string::npos, "the stand-in: " + pa);
        require(at > json_value(a, "shared_prefix_chars", (size_t) 0) && at == json_value(b, "context_prefix_chars", (size_t) 0) &&
                    pa.compare(0, at, pb, 0, at) == 0,
                std::string("both conversations share the context prefix: ") + tmpl + "\n" + a.dump());
        require(pa.compare(at - 2, 2 + date.size(), "\n\n" + date) == 0,
                "the context prefix ends where the date starts: " + pa.substr(at - 20));
        require(json_value(a, "conversation_prefix_chars", (size_t) 0) > at, "the opening holds the words");

        // a conversation of another day shares the context prefix too
        std::string later_env = code_env;
        later_env.replace(later_env.find("2026-11-25"), 10, "2026-11-26");
        const json c = parse(convert(code_messages("hi", later_env)));
        require(json_value(c, "context_prefix_chars", (size_t) 0) == at &&
                    c.at("prompt").get<std::string>().compare(0, at, pa, 0, at) == 0,
                "another day shares the context prefix: " + c.dump());

        // a block without the date keeps the context prefix where the words start
        const std::string undated_env = code_env.substr(0, code_env.find("\n\n" + date));
        const json undated_chat = convert(code_messages("hi", undated_env));
        require(context_chars(undated_chat) == reminder.size() + undated_env.size() + 2,
                "a block without the date: " + undated_chat.dump());
        const json u = parse(undated_chat);
        const std::string pu = u.at("prompt").get<std::string>();
        const size_t u_at = json_value(u, "context_prefix_chars", (size_t) 0);
        require(u_at > 0 && pu.compare(u_at - 2, 4, "\n\nhi") == 0,
                "the context prefix of a block without the date ends where the words start: " + pu);
        require(!parse(other).contains("context_prefix_chars"), "a request without the environment has no context prefix");
    }
}

// The environment of two Claude Code users of one system with other project folders and other editions of the system,
// on other days, renders the same up to the date that ends it, where the server keeps the context prefix: the working
// directory has its stand-in, the OS Version line the system's fixed text, and what the model writes in the stand-in
// folder goes back to the user's.
static void test_claude_environment_of_two_users() {
    const auto convert = [](const std::string & cwd, const std::string & os, const std::string & words,
                            const std::string & day) {
        const std::string env = "# Environment\nYou have been invoked in the following environment: \n"
                                " - Primary working directory: " + cwd + "\n - Is a git repository: false\n"
                                " - Platform: win32\n - Shell: bash\n - OS Version: " + os +
                                "\n\nToday's date is 2026-11-" + day + ".";
        return server_chat_convert_anthropic_to_oai({
            {"system", json::array({{{"type", "text"},
                                     {"text", "You are Claude Code, Anthropic's official CLI for Claude."}}})},
            {"messages", json::array({{{"role", "user"}, {"content", words}}, {{"role", "system"}, {"content", env}}})},
            {"max_tokens", 16}});
    };
    const json a = convert("/work/app", "Windows 11 Home China 10.0.26200", "hi", "27");
    const json b = convert("/srv/site", "Windows 11 Pro for Workstations 10.0.26100", "Create notes.txt.", "28");
    const std::string a_text = a.at("messages").at(1).at("content").get<std::string>();
    const std::string fixed = " - OS Version: Windows 11 Pro 10.0.26200\n";
    require(a_text.find(fixed) != std::string::npos &&
                b.at("messages").at(1).at("content").get<std::string>().find(fixed) != std::string::npos,
            "the system's fixed text: " + a_text);
    require(json_value(a, SERVER_FIRST_USER_CONTEXT_CHARS, (size_t) 0) == a_text.find("Today's date is "),
            "the context's characters count the fixed text");

    server_chat_params opt{};
    opt.use_jinja          = true;
    opt.prefill_assistant  = true;
    opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.tmpls = common_chat_templates_init(/* model= */ nullptr,
            "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    const auto parse = [&](json chat) {
        std::vector<raw_buffer> files;
        return oaicompat_chat_params_parse(chat, opt, files);
    };
    const json pa = parse(a), pb = parse(b);
    const std::string prompt_a = pa.at("prompt").get<std::string>(), prompt_b = pb.at("prompt").get<std::string>();
    const server_identifier_env & env = server_identifier_env::current();
    const std::string project = env.home_stand_in + (env.windows ? "\\" : "/") + "project";
    const size_t at = json_value(pa, "context_prefix_chars", (size_t) 0);
    require(prompt_a.find(" - Primary working directory: " + project + "\n") != std::string::npos,
            "the working directory's stand-in: " + prompt_a);
    require(at > 0 && at == json_value(pb, "context_prefix_chars", (size_t) 0) &&
                prompt_a.compare(0, at, prompt_b, 0, at) == 0 && prompt_a.compare(at, 16, "Today's date is ") == 0,
            "both users' prompts are the same up to the date: " + prompt_a + " | " + prompt_b);
    const server_identifier_map map = server_identifier_map::from_json(pa.at("prompt_identifiers"));
    require(map.to_identifiers("Wrote " + project + "/notes.txt", false) == "Wrote /work/app/notes.txt",
            "the model's path goes back to the user's folder");
}

// The layout of a request for reuse: the tools of MCP servers after the app's own tools, by server; a state kept
// where each group of tools ends and where the data at the end of the user's context starts, or would start.
static void test_chat_request_reports_branch_points() {
    server_chat_params opt{};
    opt.use_jinja          = true;
    opt.prefill_assistant  = true;
    opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.force_pure_content = true;
    // the first system message with the tools in one turn, as Gemma 4 renders them, then the other messages
    opt.tmpls = common_chat_templates_init(/* model= */ nullptr,
            "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}"
            "{% if loop.first and tools %}{% for tool in tools %}<tool>{{ tool.function.name }}</tool>{% endfor %}{% endif %}"
            "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    const auto tool = [](const char * name) {
        return json{{"type", "function"}, {"function", {{"name", name}, {"description", "d"},
                                                        {"parameters", {{"type", "object"}}}}}};
    };
    const auto parse = [&](json body) {
        std::vector<raw_buffer> files;
        return oaicompat_chat_params_parse(body, opt, files);
    };
    const auto points_of = [](const json & params, const char * key) {
        std::vector<std::string> out;
        const std::string prompt = params.at("prompt").get<std::string>();
        for (const auto & p : json_value(params, key, json::array())) {
            out.push_back(prompt.substr(0, p.get<size_t>()));
        }
        return out;
    };
    const auto points = [&](const json & params) { return points_of(params, "branch_points_chars"); };
    // the points in the user's context, apart from the tools' (server_prompt_points::context_branch)
    const auto context_points = [&](const json & params) { return points_of(params, "context_branch_points_chars"); };

    json body = {
        {"messages", json::array({{{"role", "system"}, {"content", "App."}},
                                  {{"role", "user"}, {"content", "Hi."}}})},
        {"tools", json::array({tool("mcp__web::fetch"), tool("read"), tool("mcp__docs__search"), tool("write"),
                               tool("mcp__web::open")})},
    };
    const json params = parse(body);
    const std::string system = "<|im_start|>system\nApp.";
    require(params.at("prompt").get<std::string>().rfind(system + "<tool>read</tool><tool>write</tool>"
                "<tool>mcp__docs__search</tool><tool>mcp__web::fetch</tool><tool>mcp__web::open</tool><|im_end|>\n", 0) == 0,
            "the app's tools come first, then each MCP server's in the order of their names: " +
                params.at("prompt").get<std::string>());
    const std::vector<std::string> tools_points = points(params);
    require(tools_points.size() == 3, "a point where each group of tools ends");
    require(context_points(params).empty(), "none of them in the user's context");
    // where the renders part, here one byte into the next tag; the server keeps the state of the whole tokens before
    require(tools_points[0] == system + "<tool>read</tool><tool>write</tool><", "after the app's tools: " + tools_points[0]);
    require(tools_points[1] == system + "<tool>read</tool><tool>write</tool><tool>mcp__docs__search</tool><",
            "after the first server's: " + tools_points[1]);
    require(tools_points[2] == system + "<tool>read</tool><tool>write</tool><tool>mcp__docs__search</tool>"
                "<tool>mcp__web::fetch</tool><tool>mcp__web::open</tool><",
            "after the last tool, where another would go: " + tools_points[2]);

    // the custom tools that the conversion of a Responses request names (SERVER_CUSTOM_TOOLS) come last, after the
    // MCP servers' tools, so a state is kept before them; the field stays in the request
    json with_custom = body;
    with_custom["tools"] = json::array({tool("functions::exec"), tool("read"), tool("mcp__web::fetch"), tool("write")});
    with_custom[SERVER_CUSTOM_TOOLS] = json::array({"functions::exec"});
    const json custom_params = parse(with_custom);
    const std::string own_and_web = system + "<tool>read</tool><tool>write</tool><tool>mcp__web::fetch</tool>";
    require(custom_params.at("prompt").get<std::string>().rfind(own_and_web + "<tool>functions::exec</tool><|im_end|>\n", 0) == 0,
            "the custom tools come after the MCP servers' tools: " + custom_params.at("prompt").get<std::string>());
    require(points(custom_params) == std::vector<std::string>({ system + "<tool>read</tool><tool>write</tool><",
                                                                own_and_web + "<", own_and_web + "<tool>functions::exec</tool><" }),
            "a point where the MCP servers' tools end, before the custom tools: " + json(points(custom_params)).dump());
    require(custom_params.at(SERVER_CUSTOM_TOOLS) == json::array({"functions::exec"}), "the field is passed on");
    with_custom.erase(SERVER_CUSTOM_TOOLS);
    require(parse(with_custom).at("prompt").get<std::string>().rfind(
                system + "<tool>functions::exec</tool><tool>read</tool><tool>write</tool><tool>mcp__web::fetch</tool>", 0) == 0,
            "without the field the tool is one of the app's own");

    // An external MCP can be offered directly or by the exec description. Even an alphabetically first
    // server goes after the app's exec block. Both the old and new render expose the same checkpoint.
    json desktop = body;
    desktop["tools"] = json::array({tool("read"), tool("mcp__cua_repl::js"), tool("mcp__codex_app__about")});
    desktop[SERVER_CODE_MODE] = {{"exec", "functions::exec"}, {"tools", {{"mcp__codex_app__about", false}}}};
    desktop[SERVER_DESKTOP_PROFILE] = true;
    const auto stock = parse(desktop);
    desktop["tools"].insert(desktop["tools"].begin(), tool("mcp__aaa::lookup"));
    desktop["tools"].push_back(tool("mcp__zzz__search"));
    desktop[SERVER_CODE_MODE]["tools"]["mcp__zzz__search"] = false;
    const auto extended = parse(desktop);
    const std::string boundary = system + "<tool>read</tool><tool>mcp__cua_repl::js</tool><tool>mcp__codex_app__about</tool><";
    const auto stock_points = points(stock), extended_points = points(extended);
    require(std::find(stock_points.begin(), stock_points.end(), boundary) != stock_points.end() &&
            std::find(extended_points.begin(), extended_points.end(), boundary) != extended_points.end(),
            "the stock and extended Code Mode tool lists share their final app-tool checkpoint");
    require(extended.at("prompt").get<std::string>().rfind(boundary + "tool>mcp__aaa::lookup</tool><tool>mcp__zzz__search</tool>", 0) == 0,
            "standalone and exec-declared MCP tools follow the complete public tool block");

    desktop.erase(SERVER_DESKTOP_PROFILE);
    require(parse(desktop).at("prompt").get<std::string>().rfind(system + "<tool>read</tool><tool>mcp__aaa::lookup</tool>", 0) == 0,
            "generic Code Mode retains the stock order without a matched Desktop profile");

    // a Responses request's user context with the approved commands at its end
    const std::string data = "\n\n## Approved command prefixes\n- [\"git\", \"status\"]";
    json with_data = {
        {"messages", json::array({{{"role", "system"}, {"content", "App."}},
                                  {{"role", "system"}, {"content", "<permissions instructions>\nAsk.\n</permissions instructions>" + data}},
                                  {{"role", "user"}, {"content", "Hi."}}})},
    };
    with_data[SERVER_USER_CONTEXT_SYSTEM_MESSAGE] = true;
    with_data[SERVER_USER_CONTEXT_DATA_CHARS]     = data.size();
    const json data_params = parse(with_data);
    const std::string context = "<|im_start|>system\nApp.<|im_end|>\n<|im_start|>system\n<permissions instructions>\nAsk.\n</permissions instructions>";
    require(points(data_params) == std::vector<std::string>({ context }), "a point where the data starts");
    require(context_points(data_params) == std::vector<std::string>({ context }), "in the user's context");
    require(!data_params.contains(SERVER_USER_CONTEXT_DATA_CHARS), "the request field is not passed on");

    // data that names the folder of a plugin's version, which the model sees as 0.0.0 (inferssd/identifiers.h): the
    // data is shorter in the prompt than as sent, and the point is still where it starts
    const std::string plugin_data =
        "\n\n## Approved command prefixes\n- [\"/opt/.codex/plugins/cache/tools/run/26.1123.11515/bin/run\"]";
    json with_plugin = with_data;
    with_plugin["messages"][1]["content"] = "<permissions instructions>\nAsk.\n</permissions instructions>" + plugin_data;
    with_plugin[SERVER_USER_CONTEXT_DATA_CHARS] = plugin_data.size();
    const json plugin_params = parse(with_plugin);
    require(plugin_params.at("prompt").get<std::string>().find("/run/0.0.0/bin/run") != std::string::npos,
            "the stand-in is in the prompt: " + plugin_params.at("prompt").get<std::string>());
    require(points(plugin_params) == std::vector<std::string>({ context }),
            "the point is where the data starts: " + (points(plugin_params).empty() ? "" : points(plugin_params)[0]));

    json no_data = with_data;
    no_data["messages"][1]["content"] = "<permissions instructions>\nAsk.\n</permissions instructions>";
    no_data.erase(SERVER_USER_CONTEXT_DATA_CHARS);
    require(points(parse(no_data)) == std::vector<std::string>({ context }),
            "a point where the data would start, so that a later context with data finds it");
}

// The conversion of a Responses request moves the data the user adds to over time to the end of the user's context
// and replaces the sub-agent tool's model list.
static void test_responses_request_layout() {
    const std::string permissions = "<permissions instructions>\nApproval policy is `granular`.\n- `skill_approval`";
    const std::string approved    = "\n\n## Approved command prefixes\nThe following prefix rules have already been approved: - [\"git\", \"status\"]";
    const std::string roots       = "\n The writable roots are `/private/tmp`.\n</permissions instructions>";
    const std::string deferred    = "<tools>\nDeferred tool namespaces:\n- mcp__node_repl\n</tools>";
    const std::string mode        = "<collaboration_mode># Collaboration Mode: Default</collaboration_mode>";
    const std::string models      = "Available model overrides (optional; inherited parent model is preferred):\n"
                                    "- `gpt-6.2-sol`: Fast. Reasoning efforts: low (default), high.\n"
                                    "- `gpt-6.1-sol`: Previous. Reasoning efforts: low (default).\n";
    const json body = {
        {"model", "m"},
        {"input", json::array({
            {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", "You are Codex."}}})}},
            {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", permissions + approved + roots}},
                                                             {{"type", "input_text"}, {"text", deferred}},
                                                             {{"type", "input_text"}, {"text", mode}}})}},
            {{"role", "user"}, {"content", "hi"}},
        })},
        {"tools", json::array({{{"type", "namespace"}, {"name", "multi_agent_v1"}, {"description", "Sub-agents."},
                                {"tools", json::array({{{"type", "function"}, {"name", "spawn_agent"},
                                                        {"description", "Spawns an agent.\n\n" + models + "\nDo not spawn unless asked."},
                                                        {"parameters", {{"type", "object"}}}}})}}})},
    };
    const json chat = server_chat_convert_responses_to_chatcmpl(body);
    const std::string context = chat.at("messages").at(1).at("content").get<std::string>();
    const std::string moved   = approved.substr(2) + "\n\n" + deferred;
    require(context == permissions + roots + "\n\n" + mode + "\n\n" + moved,
            "the approved commands and the deferred tools go to the end of the context: " + context);
    require(json_value(chat, SERVER_USER_CONTEXT_DATA_CHARS, (size_t) 0) == moved.size() + 2,
            "the request says how long the data at the end is");
    require(chat.at("tools").at(0).at("function").at("description").get<std::string>() ==
                "Sub-agents.\nSpawns an agent.\n\nModel overrides: none; the new agent runs on the parent's model.\n"
                "\nDo not spawn unless asked.",
            "the model list becomes one sentence: " + chat.at("tools").at(0).at("function").at("description").get<std::string>());
}

// The ChatGPT desktop app's app context in its detail modes, trimmed from what the app sends: Prose adds the sections
// Non-technical UI and Writing blocks to what Commands sends. They go to the end of the user's context, so a request
// of either mode renders the same up to where the data starts, and the server keeps a state there.
static void test_chatgpt_detail_modes_share_the_context() {
    const std::string head =
        "<app-context>\n# Codex desktop context\n"
        "- You are running inside the Codex (desktop) app, which allows some additional features not available in the "
        "CLI alone:\n\n"
        "### Thread Coordination\n"
        "- Only use `create_thread` when the user explicitly asks to create a new thread.\n";
    const std::string non_technical =
        "### Non-technical UI\n"
        "- The user has requested a non-technical UI.\n"
        "- However, if the user asks for detail or it would help the user debug, you can still decide to dive into "
        "technical details.";
    const std::string comments =
        "### Inline Code Comments\n"
        "- Keep line ranges tight; end defaults to start.\n"
        "</app-context>";
    const std::string writing =
        "### Writing blocks\n\n"
        "- A writing block contains a finished, reusable writing artifact that the user can copy, edit, or use outside "
        "this conversation.\n"
        "- Use this syntax for non-email drafts:\n\n"
        ":::writing{variant=\"<variant>\" id=\"<id>\" title=\"<title>\"}\n<content>\n:::\n\n"
        "- If distinct tone or style choices would materially help the user, put two or three alternatives in one "
        "writing block and start every alternative with a line in this exact form:\n\n"
        "---tone <label>\n<alternative content>\n\n"
        "- Keep any explanation outside the writing block and do not mention this formatting contract to the user.";
    const std::string projectless =
        "### Projectless Chat\n"
        "Do not write directly in the home directory unless the user explicitly asks.";
    const std::string commands = head + "\n" + comments + "\n\n" + projectless;
    const std::string prose    = head + "\n" + non_technical + "\n\n" + comments + "\n\n" + writing + "\n\n" + projectless;
    const std::string permissions = "<permissions instructions>\nApproval policy is `never`.\n</permissions instructions>";
    const std::string deferred    = "<tools>\nDeferred tool namespaces:\n- mcp__node_repl\n</tools>";

    const auto convert = [&](const std::string & app_context, const std::string & last) {
        json parts = json::array({{{"type", "input_text"}, {"text", app_context}},
                                  {{"type", "input_text"}, {"text", permissions}}});
        if (!last.empty()) {
            parts.push_back({{"type", "input_text"}, {"text", last}});
        }
        return server_chat_convert_responses_to_chatcmpl({
            {"model", "m"},
            {"input", json::array({
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", "You are Codex."}}})}},
                {{"role", "developer"}, {"content", parts}},
                {{"role", "user"}, {"content", "hi"}},
            })},
        });
    };
    const auto context_of = [](const json & chat) { return chat.at("messages").at(1).at("content").get<std::string>(); };
    const auto data_of    = [](const json & chat) { return json_value(chat, SERVER_USER_CONTEXT_DATA_CHARS, (size_t) 0); };

    const json chat_commands = convert(commands, deferred);
    const json chat_prose    = convert(prose, deferred);
    const std::string rest   = commands + "\n\n" + permissions;
    require(context_of(chat_commands) == rest + "\n\n" + deferred,
            "a context without the sections stays as sent: " + context_of(chat_commands));
    const std::string moved = non_technical + "\n\n" + writing + "\n\n" + deferred;
    require(context_of(chat_prose) == rest + "\n\n" + moved,
            "the sections go to the end of the context, before the deferred tools: " + context_of(chat_prose));
    require(data_of(chat_prose) == moved.size() + 2, "the sections are data");

    // either section alone, and no other data
    const json only_non_technical = convert(head + "\n" + non_technical + "\n\n" + comments + "\n\n" + projectless, "");
    require(context_of(only_non_technical) == rest + "\n\n" + non_technical && data_of(only_non_technical) == non_technical.size() + 2,
            "Non-technical UI alone: " + context_of(only_non_technical));
    const json last_section = convert(head + "\n" + comments + "\n\n" + writing, "");
    require(context_of(last_section) == head + "\n" + comments + "\n\n" + permissions + "\n\n" + writing,
            "a section that ends the text: " + context_of(last_section));

    // the headings in another part stay
    const json elsewhere = convert(commands, "<skills_instructions>\n\n### Writing blocks\nA skill.\n</skills_instructions>");
    require(context_of(elsewhere) == rest + "\n\n<skills_instructions>\n\n### Writing blocks\nA skill.\n</skills_instructions>" &&
                data_of(elsewhere) == 0,
            "a heading outside the app context stays: " + context_of(elsewhere));

    // rendered, both modes share the prompt up to the state the server keeps where the data starts
    server_chat_params opt{};
    opt.use_jinja          = true;
    opt.prefill_assistant  = true;
    opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.force_pure_content = true;
    opt.tmpls = common_chat_templates_init(/* model= */ nullptr,
            "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    const auto render = [&](json chat) {
        std::vector<raw_buffer> files;
        const json params = oaicompat_chat_params_parse(chat, opt, files);
        const std::string prompt = params.at("prompt").get<std::string>();
        const json points = json_value(params, "branch_points_chars", json::array());
        require(points.size() == 1, "a point where the data starts: " + params.dump());
        return std::make_pair(prompt, points.at(0).get<size_t>());
    };
    const auto [prompt_commands, at_commands] = render(chat_commands);
    const auto [prompt_prose, at_prose]       = render(chat_prose);
    require(at_commands == at_prose && prompt_commands.compare(0, at_commands, prompt_prose, 0, at_prose) == 0,
            "both modes render the same up to the data: " + prompt_commands.substr(0, at_commands) + " | " +
                prompt_prose.substr(0, at_prose));
    require(prompt_prose.compare(at_prose, 2 + non_technical.size(), "\n\n" + non_technical) == 0,
            "and part where the data starts: " + prompt_prose.substr(at_prose));
}

// A Messages client returns a tool input as an object, losing the generated JSON formatting.
static void test_claude_billing_replay(json request, const std::string & directory) {
    const std::string header = request.at("system")[0].at("text");
    request["system"][0]["text"] = header + " cch=a5145;";
    const auto first = server_agent_request(request, true, directory);
    const auto & key = first.at(SERVER_SOURCE_HISTORY).get_binary();

    common_chat_msg generated;
    generated.role = "assistant";
    generated.reasoning_content = "Check the requested notes first.";
    generated.tool_calls.push_back({"inspect", R"({ "file" : "notes.md" })", "read-notes"});
    server_turn_memory_record(generated, std::string(key.begin(), key.end()));

    auto & turns = request.at("messages");
    turns.push_back({{"role", "assistant"}, {"content", json::array({
        {{"type", "tool_use"}, {"id", "read-notes"}, {"name", "inspect"}, {"input", {{"file", "notes.md"}}}}
    })}});
    turns.push_back({{"role", "user"}, {"content", json::array({
        {{"type", "tool_result"}, {"tool_use_id", "read-notes"}, {"content", "done"}}
    })}});
    request["system"][0]["text"] = header + " cch=b6216;";
    for (const auto & pack : {std::string(), directory}) {
        const auto body = server_agent_request(request, true, pack);
        const auto & messages = body.at("messages");
        const auto assistant = std::find_if(messages.begin(), messages.end(), [](const auto & msg) {
            return msg.value("role", "") == "assistant";
        });
        require(assistant != messages.end() && assistant->value("reasoning_content", "") == generated.reasoning_content &&
                assistant->at("tool_calls")[0].at("function").at("arguments") == generated.tool_calls[0].arguments,
                "Claude's billing nonce can rotate between a generated and a replayed tool turn with or without its pack");
    }
}

static void test_windows_agent_profiles() {
    if (!server_identifier_env::current().windows) {
        return;
    }
    const auto dir = std::filesystem::temp_directory_path() /
        ("inferssd-agent-profile-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(dir);
    struct cleanup {
        std::filesystem::path path;
        ~cleanup() { std::error_code ec; std::filesystem::remove_all(path, ec); }
    } remove{dir};
    const std::string base = "You are a coding agent running in the Codex CLI. Follow these test instructions.";
    const std::string skill = "- example: Use the public example to inspect local files.";
    const std::string private_skill = "- example: Only inspect red files for the current account.";
    const std::string approval = "## Approved command prefixes\n- git status";
    const std::string perms = "<permissions instructions>\nRead only.\n\n" + approval + "\n</permissions instructions>";
    const json profile = {{"version", 1}, {"app", "codex"}, {"base", {base}}, {"context", {skill}}};
    const auto make_request = [&](const std::string & desc, const std::string & policy) {
        return json{{"instructions",base},{"input",json::array({
            {{"role","developer"},{"content","<skills_instructions>\n"+desc+" (file: r1/example/SKILL.md)\n</skills_instructions>"}},
            {{"role","developer"},{"content",policy}},{{"role","user"},{"content","hi"}}
        })}};
    };
    auto invalid = profile;
    invalid["version"] = 1.0;
    std::ofstream(dir / "windows-codex-prefix.json") << invalid.dump();
    const auto request = make_request(skill, perms);
    const auto native = server_agent_request(request, false, {});
    require(server_agent_request(request, false, dir.u8string()) == native,
            "a non-integer profile version uses the native layout");
    std::ofstream(dir / "windows-codex-prefix.json") << profile.dump();
    const auto a = server_agent_request(make_request(skill,perms),false,dir.u8string());
    require(a.at(SERVER_SOURCE_HISTORY) == native.at(SERVER_SOURCE_HISTORY),
            "the native and profiled Codex CLI paths share the same client-visible history");
    common_chat_msg read;
    read.role = "assistant";
    read.reasoning_content = "Check the requested file first.";
    read.tool_calls.push_back({"inspect", "{ \"file\": \"notes.md\" }", "cli-history"});
    const auto & key = a.at(SERVER_SOURCE_HISTORY).get_binary();
    server_turn_memory_record(read, std::string(key.begin(), key.end()));
    auto continuation = request;
    continuation["input"].push_back({{"type","function_call"},{"name","inspect"},{"arguments","{\"file\":\"notes.md\"}"},{"call_id","cli-history"}});
    continuation["input"].push_back({{"type","function_call_output"},{"call_id","cli-history"},{"output","done"}});
    for (const auto & directory : {std::string(), dir.u8string()}) {
        const auto converted = server_agent_request(continuation, false, directory);
        const auto & turns = converted.at("messages");
        const auto assistant = std::find_if(turns.begin(), turns.end(), [](const auto & turn) {
            return turn.value("role", "") == "assistant";
        });
        require(assistant != turns.end() && assistant->value("reasoning_content", "") == read.reasoning_content &&
                assistant->at("tool_calls")[0].at("function").at("arguments") == read.tool_calls[0].arguments,
                "Codex CLI restores the generated tool turn with and without its pack");
    }
    const auto b = server_agent_request(make_request(private_skill,perms),false,dir.u8string());
    require(a.value(SERVER_AGENT_PREFIX_APP,std::string())=="codex" && a["messages"][0]==b["messages"][0],
            "the stock passages are shared across users");
    require(b["messages"][1]["content"].get<std::string>().find(private_skill)!=std::string::npos &&
            a["messages"][1]["content"].get<std::string>().find(skill)==std::string::npos, "only an exact description is referenced");
    auto changed = perms;
    changed.insert(changed.find("\n</permissions"),"\n- git diff");
    const auto c = server_agent_request(make_request(skill,changed),false,dir.u8string());
    auto before_data = [](const json & q) {
        const auto text = q.at("messages")[1].at("content").get<std::string>();
        const auto suffix = q.at(SERVER_USER_CONTEXT_DATA_CHARS).get<size_t>();
        return text.substr(0,text.size()-suffix);
    };
    require(before_data(a)==before_data(c), "adding approval data preserves its checkpoint");
    auto unrelated = make_request(skill,perms);
    unrelated["instructions"]="Unrelated local model instructions.";
    require(server_agent_request(unrelated,false,dir.u8string())==server_chat_convert_responses_to_chatcmpl(unrelated),
            "other clients keep their native prompt");
    const std::string sdk = "You are a Claude agent, built on Anthropic's Claude Agent SDK.";
    const std::string instruction = "You are an agent working with the user toward their goals.";
    std::ofstream(dir/"windows-claude-code-prefix.json") << json{{"version",1},{"app","claude-code"},
        {"base",{instruction}},{"context",{skill}}}.dump();
    const json claude = {{"system",json::array({{{"type","text"},{"text","x-anthropic-billing-header: cc_entrypoint=sdk-cli;"}},{{"type","text"},{"text",sdk}},{{"type","text"},{"text",instruction}}})},
        {"messages",json::array({{{"role","user"},{"content","say hi"}},{{"role","system"},
        {"content","# Environment\n"+private_skill}}})}};
    const auto cc = server_agent_request(claude,true,dir.u8string());
    require(cc.value(SERVER_AGENT_PREFIX_APP,std::string())=="claude-code" &&
            cc["messages"].dump().find(private_skill)!=std::string::npos, "Claude retains custom instructions");
    auto modern = claude;
    const json limit_schema = {{"$schema","https://json-schema.org/draft/2020-12/schema"},{"type","object"},{"properties",{
        {"query",{{"type","string"},{"description","Query to find deferred tools. Use \"select:<tool_name>\" for direct selection, or keywords to search."}}},
        {"max_results",{{"type","number"},{"default",5},{"description","Maximum number of results to return (default: 5)"}}}}},
        {"required",json::array({"query"})},{"additionalProperties",false}};
    modern["tools"] = json::array({{{"name","ToolSearch"},{"description",
        "Fetches full schema definitions for deferred tools so they can be called."},{"input_schema",limit_schema}}});
    auto older = modern;
    older["tools"][0]["input_schema"]["required"].push_back("max_results");
    require(server_agent_request(modern,true,dir.u8string())==server_agent_request(older,true,dir.u8string()),
            "both ToolSearch declarations accept the explicit result limit");
    auto nullable = modern;
    auto & schema = nullable["tools"][0]["input_schema"];
    schema["properties"]["max_results"]["type"] = json::array({"number","null"});
    require(server_agent_request(nullable,true,dir.u8string())["tools"][0]["function"]["parameters"] == schema,
            "a nullable limit on a same-name tool preserves the supplied schema");
    modern["tools"][0]["name"]="mcp__test__ToolSearch";
    const auto custom=server_agent_request(modern,true,dir.u8string());
    require(custom["tools"][0]["function"]["parameters"]==limit_schema,"keep the complete plugin tool schema");
    const std::string custom_rule = "Always use metric units for this project.";
    auto personalized = claude;
    personalized["system"].push_back({{"type","text"},{"text",custom_rule}});
    for (const char * name : {"openai-gpt-oss-120b.jinja", "Qwen-Qwen2.5-7B-Instruct.jinja", "google-gemma-4-31B-it.jinja"}) {
        std::ifstream file(std::filesystem::path(INFERSSD_TEST_TEMPLATES) / name);
        require(file.good(), std::string("open shipped template ") + name);
        const std::string tmpl{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        server_chat_params opt{};
        opt.use_jinja = true;
        opt.tmpls = common_chat_templates_init(nullptr, tmpl);
        std::vector<raw_buffer> files;
        bool profiled = false;
        const auto rendered = server_agent_chat_params(personalized, true, dir.u8string(), opt, files, profiled);
        require(rendered.at("prompt").get<std::string>().find(custom_rule) != std::string::npos,
                std::string(name) + " retains the active instruction in the rendered prompt");
        require(profiled == (std::string(name) != "openai-gpt-oss-120b.jinja"),
                std::string(name) + " selects the compatible layout");
    }
    {
        // This template keeps the first paragraph of the initial system turn. The native turn
        // fits, but a profiled turn loses the dictionary entries after its introduction.
        server_chat_params opt{};
        opt.use_jinja = true;
        opt.tmpls = common_chat_templates_init(nullptr,
            "{% for m in messages %}{{ m.role }}: {{ m.content.split('\\n\\n')[0] if loop.first else m.content }}\n{% endfor %}");
        std::vector<raw_buffer> files;
        bool profiled = false;
        const auto parsed = server_agent_chat_params(personalized, true, dir.u8string(), opt, files, profiled);
        require(!profiled && parsed.at("prompt").get<std::string>().find(instruction) != std::string::npos,
                "keep the native instruction when the template drops its glossary definition");
    }
    std::ofstream(dir/"windows-desktop-profile.json") << json{{"version",1},{"passages",json::array({
        {{"field","instructions"},{"text",base}}})}}.dump();
    auto chatgpt = make_request(skill,perms);
    chatgpt["input"].insert(chatgpt["input"].begin(), json{{"role","developer"},
        {"content","<app-context>\n# Codex desktop context\n</app-context>"}});
    const auto desk = server_agent_request(chatgpt,false,dir.u8string());
    require(desk.value(SERVER_DESKTOP_PROFILE,false) && !desk.contains(SERVER_AGENT_PREFIX_APP),
            "co-installed Codex CLI and Desktop profiles select the desktop glossary for the Code app context");
    require(server_agent_request(make_request(skill,perms),false,dir.u8string()) == a,
            "the desktop glossary leaves CLI requests on the CLI profile");
    auto desktop = claude;
    desktop["system"][0]["text"] = "x-anthropic-billing-header: cc_entrypoint=claude-desktop-3p;";
    desktop["system"][1]["text"] = "You are Claude Code, Anthropic's official CLI for Claude, running within the Claude Agent SDK.";
    std::ofstream(dir/"windows-claude-desktop-prefix.json") << json{{"version",1},{"app","claude-desktop"},
        {"base",{instruction}},{"context",{skill}}}.dump();
    require(server_agent_request(desktop,true,dir.u8string()).value(SERVER_AGENT_PREFIX_APP,std::string())=="claude-desktop",
            "the Code tab selects its own installed profile");
    test_claude_billing_replay(claude, dir.u8string());
    test_claude_billing_replay(desktop, dir.u8string());

    auto other_sdk = claude;
    const std::string other_header = "x-anthropic-billing-header: cc_version=2.1.328.ce7; cc_entrypoint=cli;";
    other_sdk["system"][0]["text"] = other_header;
    for (const auto & pack : {std::string(), dir.u8string()}) {
        const auto ordinary = server_agent_request(other_sdk, true, pack);
        require(!ordinary.contains(SERVER_SOURCE_HISTORY) && !ordinary.contains(SERVER_AGENT_PREFIX_APP) &&
                ordinary.at("messages")[0].at("content") == other_header + sdk + instruction,
                "the ordinary SDK's cli entrypoint preserves its system and uses the normal parser's turn history");
    }
    const std::string rows = "### Available skills\n- addon-1: Locate item 1.\n- addon-2: Locate item 2.\n"
        "- addon-3: Locate item 3.\n- addon-4: Locate item 4.\n- addon-7: Send item 7 elsewhere.";
    auto family = server_agent_request(make_request(rows,perms),false,dir.u8string());
    require(family.dump().find("1..4 inclusive")!=std::string::npos && family.dump().find("Send item 7 elsewhere.")!=std::string::npos,
            "compact contiguous sibling descriptions while retaining a distinct description");
}

// Codex's skills: the user's own skill roots and their skills go to the end of the user's context, so a user with
// skills of their own shares the context with one without up to there; Codex's system skills and the OpenAI plugins
// the apps bundle stay, numbered as for a user without skills of their own.
static void test_responses_user_skills_move() {
    const std::string head = "<skills_instructions>\n## Skills\nA skill is a set of local instructions.\n";
    const auto skills = [&](const std::vector<std::pair<std::string, std::string>> & roots,
                            const std::vector<std::string> & lines) {
        std::string t = head + "### Skill roots\n";
        for (const auto & [label, path] : roots) {
            t += "- `" + label + "` = `" + path + "`\n";
        }
        t += "### Available skills\n";
        for (const auto & line : lines) {
            t += line + "\n";
        }
        return t + "</skills_instructions>";
    };
    const std::string permissions = "<permissions instructions>\nApproval policy is `never`.\n</permissions instructions>";
    const auto convert = [&](const std::string & skills_text) {
        return server_chat_convert_responses_to_chatcmpl({
            {"model", "m"},
            {"input", json::array({
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", "You are Codex."}}})}},
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", skills_text}},
                                                                 {{"type", "input_text"}, {"text", permissions}}})}},
                {{"role", "user"}, {"content", "hi"}},
            })},
        });
    };
    const auto context_of = [](const json & chat) { return chat.at("messages").at(1).at("content").get<std::string>(); };
    const auto data_of    = [](const json & chat) { return json_value(chat, SERVER_USER_CONTEXT_DATA_CHARS, (size_t) 0); };

    // macOS: Codex lists the user's root first
    const std::string sys  = "/Users/infer/.codex/skills/.system";
    const std::string own  = "/Users/infer/.codex/skills";
    const std::string none = skills({ { "r0", sys } }, { "- imagegen: Images. (file: r0/imagegen/SKILL.md)",
                                                         "- skill-creator: Skills. (file: r0/skill-creator/SKILL.md)" });
    const std::string with = skills({ { "r0", own }, { "r1", sys } },
                                    { "- imagegen: Images. (file: r1/imagegen/SKILL.md)",
                                      "- skill-creator: Skills. (file: r1/skill-creator/SKILL.md)",
                                      "- release-notes: Notes. (file: r0/release-notes/SKILL.md)" });
    const json chat_none = convert(none);
    const json chat_with = convert(with);
    require(context_of(chat_none) == none + "\n\n" + permissions && data_of(chat_none) == 0,
            "a user without skills of their own: as sent: " + context_of(chat_none));
    const std::string moved =
        "<skills_instructions>\n## More skills\nThe user also installed the skills below. Use them exactly like the "
        "skills above: when a task matches one, read its SKILL.md first. Their short paths expand with these roots.\n"
        "### Skill roots\n- `r1` = `" + own + "`\n### Available skills\n"
        "- release-notes: Notes. (file: r1/release-notes/SKILL.md)\n</skills_instructions>";
    require(context_of(chat_with) == none + "\n\n" + permissions + "\n\n" + moved,
            "the user's skills go to the end, the system skills stay as a user without any has them: " +
                context_of(chat_with));
    require(data_of(chat_with) == moved.size() + 2, "they are data");

    // Windows with the ChatGPT desktop app: its OpenAI plugins stay with the system skills
    const std::string wsys = "C:/Users/infer/.codex/skills/.system", bundled = "C:/Users/infer/.codex/plugins/cache/openai-bundled";
    const std::string wown = "C:/Users/infer/.codex/skills";
    const json chat_win = convert(skills({ { "r0", wown }, { "r1", wsys }, { "r2", bundled } },
                                         { "- imagegen: Images. (file: r1/imagegen/SKILL.md)",
                                           "- pdf:pdf: PDFs. (file: r2/pdf/1.0.0/skills/pdf/SKILL.md)",
                                           "- notes: Notes. (file: r0/notes/SKILL.md)" }));
    const std::string win_kept = skills({ { "r0", wsys }, { "r1", bundled } },
                                        { "- imagegen: Images. (file: r0/imagegen/SKILL.md)",
                                          "- pdf:pdf: PDFs. (file: r1/pdf/1.0.0/skills/pdf/SKILL.md)" });
    require(context_of(chat_win).rfind(win_kept + "\n\n" + permissions + "\n\n<skills_instructions>", 0) == 0 &&
                context_of(chat_win).find("- `r2` = `" + wown + "`\n### Available skills\n- notes: Notes. (file: r2/notes/SKILL.md)\n") !=
                    std::string::npos,
            "the plugins stay, the user's root is r2: " + context_of(chat_win));

    // only the user's own roots, or a table Codex does not write so: as sent
    const std::string only_own = skills({ { "r0", own } }, { "- notes: Notes. (file: r0/notes/SKILL.md)" });
    require(context_of(convert(only_own)) == only_own + "\n\n" + permissions, "no shared root: as sent");
    std::string odd = with;
    odd.replace(odd.find("- `r0`"), 6, "* `r0`");
    require(context_of(convert(odd)) == odd + "\n\n" + permissions, "another layout: as sent");
}

int main() {
    try {
        test_windows_agent_profiles();
        test_supersedes();
        test_memory_cache();
        test_disk_cache();
        test_chat_request_reports_the_opening();
        test_claude_environment_opens_the_conversation();
        test_claude_environment_of_two_users();
        test_chat_request_reports_branch_points();
        test_responses_request_layout();
        test_chatgpt_detail_modes_share_the_context();
        test_responses_user_skills_move();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }

    return 0;
}
