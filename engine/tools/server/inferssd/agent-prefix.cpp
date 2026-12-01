// SPDX-License-Identifier: Apache-2.0
#include "agent-prefix.h"

#include "../server-chat.h"
#include "identifiers.h"

#include <filesystem>
#include <fstream>

namespace {
using json = nlohmann::ordered_json;

std::string app_of(const json & request, bool anthropic) {
    if (anthropic) {
        const auto system = json_value(request, "system", json());
        if (!system.is_array()) {
            return {};
        }
        bool sdk = false, cli = false, desktop_code = false, cli_entry = false;
        for (const auto & block : system) {
            const auto text = json_value(block, "text", std::string());
            cli_entry |= text.rfind("x-anthropic-billing-header:", 0) == 0 &&
                         text.find("cc_entrypoint=sdk-cli;") != std::string::npos;
            sdk |= text == "You are a Claude agent, built on Anthropic's Claude Agent SDK.";
            cli |= text == "You are Claude Code, Anthropic's official CLI for Claude.";
            desktop_code |= text.rfind("x-anthropic-billing-header:", 0) == 0 &&
                            text.find("cc_entrypoint=claude-desktop-3p;") != std::string::npos;
            cli |= text ==
                   "You are Claude Code, Anthropic's official CLI for Claude, running within the Claude Agent SDK.";
        }
        return desktop_code && cli ? "claude-desktop" : cli || (sdk && cli_entry) ? "claude-code" : "";
    }
    const auto input = request.find("input");
    if (input == request.end() || !input->is_array()) {
        return {};
    }
    std::string intro = json_value(request, "instructions", std::string());
    for (const auto & item : *input) {
        if (json_value(item, "type", std::string()) == "additional_tools") {
            continue;
        }
        const auto role = json_value(item, "role", std::string());
        if (role != "developer" && role != "system") {
            break;
        }
        auto parts = json_value(item, "content", json());
        if (parts.is_string()) {
            parts = json::array({ json{ { "text", parts } } });
        }
        if (!parts.is_array()) {
            continue;
        }
        for (const auto & part : parts) {
            const auto text = json_value(part, "text", std::string());
            if (text.rfind("<app-context>", 0) == 0) {
                return text.find("# Codex desktop context") != std::string::npos ? "chatgpt-desktop" : "";
            }
            if (intro.empty()) {
                intro = text;
            }
        }
    }
    return intro.rfind("You are a coding agent running in the Codex CLI", 0) == 0 ? "codex" : "";
}

json read_profile_json(const std::string & dir, const std::string & name) {
    const auto    path = std::filesystem::u8path(dir) / name;
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    const auto    size = stream.tellg();
    if (size <= 0 || size > 512 * 1024) {
        return {};
    }
    std::string contents(static_cast<size_t>(size), '\0');
    stream.seekg(0);
    if (!stream.read(contents.data(), size)) {
        return {};
    }
    return json::parse(contents, nullptr, false);
}

json read_profile(const std::string & dir, const std::string & app) {
    auto doc = read_profile_json(dir, "windows-" + app + "-prefix.json");
    if (!doc.is_object() || !doc.contains("version") || !doc["version"].is_number_integer() ||
        doc["version"] != 1 || !doc.contains("app") || doc["app"] != app) {
        return {};
    }
    for (const char * key : { "base", "context" }) {
        const auto it = doc.find(key);
        if (it == doc.end() || !it->is_array() || it->size() > 256) {
            return {};
        }
        for (const auto & item : *it) {
            if (!item.is_string()) {
                return {};
            }
            const auto & text = item.get_ref<const std::string &>();
            if (text.size() < 32 || text.size() > 65536 || text.find("[WiCi#") != std::string::npos) {
                return {};
            }
        }
    }
    return doc["base"].empty() ? json() : doc;
}

std::string reference(size_t id) {
    return "[WiCi#" + std::to_string(id) + "]";
}

// Related catalog entries sometimes use the same description and file layout with just a different
// name suffix. Describe that exact substitution once, keeping order and all distinct descriptions.
struct skill_entry {
    std::string prefix, key, pattern;
};

skill_entry skill_line(const std::string & line) {
    if (line.compare(0, 2, "- ") || line.find("{key}") != std::string::npos) {
        return {};
    }
    const auto colon = line.find(": ", 2);
    if (colon == std::string::npos) {
        return {};
    }
    const auto name = line.substr(2, colon - 2);
    const auto dash = name.find_last_of('-');
    if (!dash || dash == std::string::npos || dash + 1 == name.size() ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") !=
            std::string::npos) {
        return {};
    }
    skill_entry entry{ name.substr(0, dash + 1), name.substr(dash + 1), line.substr(colon + 2) };
    auto        word = [](unsigned char c) {
        return std::isalnum(c) || c == '_';
    };
    for (size_t at = 0; (at = entry.pattern.find(entry.key, at)) != std::string::npos;) {
        const auto after = at + entry.key.size();
        if ((at && word(entry.pattern[at - 1])) || (after < entry.pattern.size() && word(entry.pattern[after]))) {
            at = after;
        } else {
            entry.pattern.replace(at, entry.key.size(), "{key}");
            at += 5;
        }
    }
    return entry;
}

void compact_skill_families(std::string & text) {
    const char * heading = text.rfind("<skills_instructions>", 0) == 0 ?
                               "### Available skills" :
                               "The following skills are available for use with the Skill tool:";
    const auto   catalog = text.find(heading);
    if (catalog == std::string::npos) {
        return;
    }
    auto pos = text.find('\n', catalog);
    if (pos == std::string::npos) {
        return;
    }
    ++pos;
    std::string result  = text.substr(0, pos);
    auto        line_at = [&](size_t at) {
        const auto end = text.find('\n', at);
        return text.substr(at, end == std::string::npos ? end : end - at);
    };
    while (pos < text.size()) {
        const auto line = line_at(pos);
        if (line.rfind("</", 0) == 0 || line.rfind("#", 0) == 0 || line.rfind("Today's date", 0) == 0) {
            result.append(text, pos, std::string::npos);
            break;
        }
        const auto               first = skill_line(line);
        size_t                   next  = std::min(text.size(), pos + line.size() + 1);
        std::vector<std::string> keys{ first.key };
        while (!first.key.empty() && next < text.size()) {
            const auto following = line_at(next);
            const auto candidate = skill_line(following);
            if (candidate.prefix != first.prefix || candidate.pattern != first.pattern) {
                break;
            }
            keys.push_back(candidate.key);
            next = std::min(text.size(), next + following.size() + 1);
        }
        std::string group;
        const auto  following = line_at(next);
        const bool  complete  = next == text.size() || following.empty() || following == "\r" ||
                                following.rfind("- ", 0) == 0 || following.rfind("</", 0) == 0;
        if (complete && keys.size() >= 4) {
            std::string values;
            bool        consecutive  = true;
            long        first_number = 0;
            for (size_t i = 0; i < keys.size(); ++i) {
                const auto & key = keys[i];
                if (key.size() > 8 || key.find_first_not_of("0123456789") != std::string::npos) {
                    consecutive = false;
                } else if (consecutive) {
                    const long n = std::stol(key);
                    if (i == 0) {
                        first_number = n;
                    }
                    consecutive = key == std::to_string(first_number + static_cast<long>(i));
                }
                values += (i ? ", " : "") + key;
            }
            if (consecutive) {
                values = keys.front() + ".." + keys.back() + " inclusive";
            }
            group = "For each key (" + values + "), the installed skill is:\n- " + first.prefix +
                    "{key}: " + first.pattern + (text[next - 1] == '\n' ? "\n" : "");
        }
        result += !group.empty() && group.size() < next - pos ? group : text.substr(pos, next - pos);
        pos = next;
    }
    text = std::move(result);
}

// Context passages must occupy complete lines. A changed description survives verbatim. Codex's
// separate, installation-specific skill path remains beside the reference.
void compact_context(std::string & text, const json & profile) {
    size_t id = profile.at("base").size();
    for (const auto & item : profile.at("context")) {
        ++id;
        const auto & phrase = item.get_ref<const std::string &>();
        size_t       at     = text.find(phrase);
        if (at == std::string::npos || (at && text[at - 1] != '\n')) {
            continue;
        }
        const size_t after = at + phrase.size();
        if (after != text.size() && text[after] != '\n' && text[after] != '\r' && text.compare(after, 8, " (file: ")) {
            continue;
        }
        text.replace(at, phrase.size(), reference(id));
    }
    // A sequence of adjacent catalog entries can refer to a range in the same order.
    for (size_t first = profile.at("base").size() + 1; first < id; ++first) {
        const auto pos = text.find(reference(first));
        if (pos == std::string::npos) {
            continue;
        }
        size_t end = pos + reference(first).size(), last = first;
        while (last < id) {
            const auto next = text.find_first_not_of("\r\n", end);
            const auto tag  = reference(last + 1);
            if (next == end || next == std::string::npos || text.compare(next, tag.size(), tag)) {
                break;
            }
            end = next + tag.size();
            ++last;
        }
        if (last > first) {
            text.replace(pos, end - pos, "[WiCi#" + std::to_string(first) + "-" + std::to_string(last) + "]");
            first = last;
        }
    }
}

void compact_leading_context(json & req, bool anthropic, const json & profile) {
    auto & msgs = req.at(anthropic ? "messages" : "input");
    if (!msgs.is_array()) {
        return;
    }
    bool seen_user = false;
    for (auto & msg : msgs) {
        const auto role = json_value(msg, "role", std::string());
        if (role == "user" && (!anthropic || seen_user)) {
            break;
        }
        if (role != "user" && role != "system" && role != "developer") {
            break;
        }
        auto compact = [&](json & value) {
            if (!value.is_string()) {
                return;
            }
            auto & text = value.get_ref<std::string &>();
            if (text.rfind("<skills_instructions>", 0) == 0 || text.rfind("# Environment\n", 0) == 0 ||
                text.rfind("<permissions instructions>", 0) == 0 || text.rfind("<system-reminder>", 0) == 0) {
                if (text.rfind("<permissions instructions>", 0) != 0) {
                    compact_skill_families(text);
                }
                compact_context(text, profile);
            }
        };
        auto content = msg.find("content");
        if (content != msg.end()) {
            if (content->is_array()) {
                for (auto & part : *content) {
                    if (part.is_object() && part.contains("text")) {
                        compact(part["text"]);
                    }
                }
            } else {
                compact(*content);
            }
        }
        if (role == "user") {
            seen_user = true;
        }
    }
}

// Both Claude Code versions accept an explicit limit. Ask the model to supply it in both versions
// so the version which makes the default optional shares the older version's tool declaration.
void normalize_claude_tool_search(json & req) {
    auto tools = req.find("tools");
    if (tools == req.end() || !tools->is_array()) {
        return;
    }
    for (auto & tool : *tools) {
        if (!tool.is_object() || !tool.contains("name") || tool.at("name") != "ToolSearch" ||
            !tool.contains("description") || !tool.at("description").is_string() ||
            tool.at("description").get_ref<const std::string &>()
                    .rfind("Fetches full schema definitions for deferred tools so they can be called.", 0) != 0) {
            continue;
        }
        auto schema = tool.find("input_schema");
        // Match the shipped schema regardless of JSON key order. Other tools may
        // reuse the name with union types, different defaults or additional constraints.
        static const nlohmann::json stock = {
            { "$schema", "https://json-schema.org/draft/2020-12/schema" }, { "type", "object" },
            { "properties", {
                { "query", { { "type", "string" }, { "description",
                    "Query to find deferred tools. Use \"select:<tool_name>\" for direct selection, or keywords to search." } } },
                { "max_results", { { "type", "number" }, { "default", 5 }, { "description",
                    "Maximum number of results to return (default: 5)" } } },
            } },
            { "required", { "query" } }, { "additionalProperties", false },
        };
        if (schema != tool.end() && nlohmann::json(*schema) == stock) {
            (*schema)["required"].push_back("max_results");
        }
    }
}

// Claude Desktop interpolates an absolute directory into this shipped tool's prose.
// Keep its literal value in the request-specific turn, so a public tool snapshot
// can be used by another account without giving the model the pack author's path.
void move_scheduled_task_directory(json & req, std::string & tail) {
    auto tools = req.find("tools");
    if (tools == req.end() || !tools->is_array()) {
        return;
    }
    const std::string lead = "The task is stored as {taskId}/SKILL.md in ";
    const std::string end  = "/. Each run starts fresh";
    const std::string marker = "[scheduled-tasks directory]";
    for (auto & tool : *tools) {
        if (!tool.is_object() || json_value(tool, "name", std::string()) != "mcp__scheduled-tasks__create_scheduled_task") {
            continue;
        }
        auto desc = tool.find("description");
        if (desc == tool.end() || !desc->is_string()) {
            return;
        }
        auto & text = desc->get_ref<std::string &>();
        const size_t at = text.find(lead);
        if (at == std::string::npos || text.find(marker) != std::string::npos) {
            return;
        }
        const size_t first = at + lead.size();
        const size_t last = text.find(end, first);
        if (last == std::string::npos) {
            return;
        }
        const auto path = text.substr(first, last - first);
        std::string normalized = path;
        std::replace(normalized.begin(), normalized.end(), '\\', '/');
        const std::string suffix = "/.claude/scheduled-tasks";
        if (normalized.size() <= suffix.size() || normalized.compare(normalized.size() - suffix.size(), suffix.size(), suffix) ||
            !(normalized.compare(0, 2, "//") == 0 ||
              (std::isalpha(static_cast<unsigned char>(normalized[0])) && normalized.compare(1, 2, ":/") == 0)) ||
            normalized.find_first_of("<>\"|?*") != std::string::npos ||
            std::any_of(path.begin(), path.end(), [](unsigned char c) { return c < 32 || c == 127; })) {
            return;
        }
        text.replace(first, path.size(), marker);
        tail += "\n\nIn the scheduled task tool description, " + marker + " denotes this directory: " + json(path).dump();
        return;
    }
}

}  // namespace

json server_agent_native_request(const json & request, bool anthropic, bool declared_tools_only) {
    auto result = anthropic ? server_chat_convert_anthropic_to_oai(request) :
                              server_chat_convert_responses_to_chatcmpl(request, {}, declared_tools_only);
    // Capture recognized clients' visible history before profile rewrites, including on native fallback.
    // Turn lookup strips billing metadata from its key without changing the ordinary Messages request.
    if (server_identifier_env::current().windows && !result.contains(SERVER_SOURCE_HISTORY) &&
            !app_of(request, anthropic).empty()) {
        server_restore_source_turns(result, result.at("messages").get_ref<json::array_t &>());
    }
    return result;
}

json server_agent_request(json req, bool anthropic, const std::string & directory, server_agent_profile_options * options) {
    if (options) {
        *options = {};
    }
    const auto convert = [&](const json & body, bool declared_tools_only = false) {
        return server_agent_native_request(body, anthropic, declared_tools_only);
    };
    req.erase(SERVER_AGENT_PREFIX_APP);
    req.erase(SERVER_CANONICAL_TOOL_ORDER);
    req.erase(SERVER_COMPACT_TOOL_SCHEMAS);
    if (directory.empty() || !server_identifier_env::current().windows) {
        return convert(req);
    }
    const auto app = app_of(req, anthropic);
    if (app.empty() || app == "chatgpt-desktop") {
        if (!anthropic) {
            auto doc = read_profile_json(directory, "windows-desktop-profile.json");
            std::vector<server_desktop_passage> desktop;
            if (doc.is_object()) {
                try {
                    desktop = server_desktop_profile(doc);
                } catch (const json::exception &) {
                    // A malformed companion leaves the regular Responses conversion available.
                }
            }
            const bool canonical = app == "chatgpt-desktop" && !desktop.empty() &&
                                   doc.value("canonical_tool_order", json(false)) == true;
            auto converted = server_chat_convert_responses_to_chatcmpl(req, desktop, canonical);
            if (options) {
                options->declared_tools_only = canonical;
                options->exact_desktop_stock = converted.contains(SERVER_DESKTOP_PROFILE) &&
                    std::any_of(desktop.begin(), desktop.end(), [](const server_desktop_passage & p) {
                        return p.field == "instructions_stock";
                    });
            }
            if (canonical && converted.contains(SERVER_DESKTOP_PROFILE)) {
                converted[SERVER_CANONICAL_TOOL_ORDER] = true;
                converted[SERVER_COMPACT_TOOL_SCHEMAS] = doc.contains("compact_tool_schemas") && doc["compact_tool_schemas"] == true;
            }
            return converted;
        }
        return convert(req);
    }
    auto profile = read_profile(directory, app);
    if (profile.is_null()) {
        return convert(req);
    }
    const bool canonical = profile.value("canonical_tool_order", json(false)) == true;
    if (options) {
        options->declared_tools_only = canonical && !anthropic;
    }
    // Check the primary system text before changing any context. The original conversion has already
    // applied the app's stock normalization. Keep billing metadata out of the shared turn.
    auto   original = convert(req, canonical);
    auto & source   = original.at("messages");
    if (req.dump().find("[WiCi#") != std::string::npos || source.empty() ||
            source[0].value("role", "") != "system" || !source[0]["content"].is_string()) {
        return original;
    }
    // Work on a copy so a failed match also preserves the native billing normalization order.
    auto primary = json::array({ source[0] });
    if (anthropic) {
        server_strip_anthropic_billing_header(primary);
    }
    auto        tail = primary[0]["content"].get<std::string>();
    std::string glossary =
        "Public reference text. Apply a passage only where its numbered reference occurs, at the authority of that "
        "message.";
    size_t cursor = 0, matched = 0, total = 0, id = 0;
    for (const char * group : { "base", "context" }) {
        for (const auto & value : profile.at(group)) {
            const auto & phrase = value.get_ref<const std::string &>();
            const auto   tag    = reference(++id);
            glossary += "\n\n" + tag + "\n" + phrase;
            if (std::string(group) == "base") {
                total += phrase.size();
                const auto at = tail.find(phrase, cursor);
                if (at != std::string::npos) {
                    tail.replace(at, phrase.size(), tag);
                    cursor = at + tag.size();
                    matched += phrase.size();
                }
            }
        }
    }
    if (!total || matched < total - total / 4) {
        return original;
    }
    if (app == "claude-code") {
        normalize_claude_tool_search(req);
    } else if (app == "claude-desktop" && profile.value("portable_tool_paths", json(false)) == true) {
        move_scheduled_task_directory(req, tail);
    }
    compact_leading_context(req, anthropic, profile);
    auto   result = convert(req, canonical);
    auto & msgs   = result.at("messages");
    if (msgs.size() > 1 && msgs[1].value("role", "") == "system" && msgs[1]["content"].is_string()) {
        msgs[1]["content"] = tail + "\n\n" + msgs[1]["content"].get<std::string>();
    } else {
        msgs.insert(msgs.begin() + 1, json{
                                          { "role",    "system" },
                                          { "content", tail     }
        });
    }
    // Only leading client context changed. Keep assistant turns restored from
    // the original conversation, even if compacting references changed its render.
    auto source_turn = source.cbegin();
    for (auto & msg : msgs) {
        if (json_value(msg, "role", std::string()) == "assistant") {
            while (source_turn != source.cend() && json_value(*source_turn, "role", std::string()) != "assistant") {
                ++source_turn;
            }
            if (source_turn == source.cend()) {
                return original;
            }
            msg = *source_turn++;
        }
    }
    msgs[0]["content"]                         = std::move(glossary);
    result[SERVER_AGENT_PREFIX_APP]            = app;
    if (canonical) {
        result[SERVER_CANONICAL_TOOL_ORDER] = true;
        result[SERVER_COMPACT_TOOL_SCHEMAS] = profile.contains("compact_tool_schemas") && profile["compact_tool_schemas"] == true;
    }
    result[SERVER_USER_CONTEXT_SYSTEM_MESSAGE] = true;
    result[SERVER_SOURCE_HISTORY] = original.at(SERVER_SOURCE_HISTORY);
    return result;
}

// A template may drop or shorten either system message. Only use references if both the
// dictionary and the active instructions survive rendering, in order, before the first user turn.
json server_agent_chat_params(const json & request, bool anthropic, const std::string & directory,
                              const server_chat_params & opt, std::vector<raw_buffer> & files, bool & profiled,
                              const std::function<bool(const json &, const json &, bool)> & choose) {
    server_agent_profile_options options;
    auto body = server_agent_request(request, anthropic, directory, &options);
    const bool agent = body.contains(SERVER_AGENT_PREFIX_APP);
    profiled = agent || json_value(body, SERVER_DESKTOP_PROFILE, false);
    if (!profiled) {
        return oaicompat_chat_params_parse(body, opt, files);
    }
    bool accepted = true;
    const auto select = [&](const json & candidate) {
        accepted = !choose || choose(body, candidate, options.declared_tools_only);
        return accepted;
    };
    try {
        auto parsed = oaicompat_chat_params_parse(body, opt, files, true, select);
        if (accepted && !agent && !options.exact_desktop_stock) {
            return parsed;
        }
        if (accepted) {
            const auto & messages = body.at("messages");
            const auto & glossary = messages.at(0).at("content").get_ref<const std::string &>();
            const auto & context = messages.at(1).at("content").get_ref<const std::string &>();
            const auto first = context.find_first_not_of(" \r\n\t");
            const auto last = context.find_last_not_of(" \r\n\t");
            const auto start = json_value(parsed, "shared_prefix_chars", size_t(0));
            const auto end = json_value(parsed, "context_prefix_chars", size_t(0));
            if (first != std::string::npos && start < end) {
                const auto length = last - first + 1;
                const auto & prompt = parsed.at("prompt").get_ref<const std::string &>();
                const auto pos = prompt.find(context.data() + first, start, length);
                const auto glossary_length = glossary.find_last_not_of(" \r\n\t") + 1;
                const auto glossary_pos = prompt.find(glossary.data(), 0, glossary_length);
                if (pos < end && length <= end - pos && glossary_pos < start && glossary_length <= pos - glossary_pos) {
                    if (options.exact_desktop_stock) {
                        const auto & stock = request.at("instructions").get_ref<const std::string &>();
                        if (stock.size() <= start - glossary_pos && prompt.compare(glossary_pos, stock.size(), stock) == 0) {
                            return parsed;
                        }
                    } else {
                        return parsed;
                    }
                }
            }
        }
    } catch (const std::exception &) {
        // Some templates reject adjacent system messages. Let the native layout decide the result.
    }
    profiled = false;
    files.clear();
    auto original = server_agent_native_request(request, anthropic, options.declared_tools_only);
    return oaicompat_chat_params_parse(original, opt, files);
}
