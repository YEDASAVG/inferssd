#include "server-chat.h"
#include "server-common.h"
#include "inferssd/app-versions.h"
#include "inferssd/code-mode.h"
#include "inferssd/identifiers.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <map>
#include <optional>
#include <sstream>
#include <unordered_set>

// The text of a Responses tool output: a string as is, or the text parts of an array joined by newlines.
static std::string responses_output_text(const json & output) {
    if (output.is_string()) {
        return output.get<std::string>();
    }
    std::string text;
    for (const json & part : output) {
        const std::string type = json_value(part, "type", std::string());
        if (!text.empty()) {
            text += "\n";
        }
        text += type == "input_text" || type == "output_text" ? json_value(part, "text", std::string())
                                                              : "[Unsupported " + type + "]";
    }
    return text;
}

// The texts of the parts of a system or developer message that holds only text; empty parts are left out.
static std::optional<std::vector<std::string>> responses_system_parts(const json & message) {
    const std::string role = json_value(message, "role", std::string());
    if (role != "system" && role != "developer") {
        return std::nullopt;
    }
    const json content = json_value(message, "content", json());
    if (content.is_string()) {
        const std::string text = content.get<std::string>();
        return text.empty() ? std::vector<std::string>() : std::vector<std::string>{ text };
    }
    if (!content.is_array()) {
        return std::nullopt;
    }
    std::vector<std::string> parts;
    for (const json & part : content) {
        if (json_value(part, "type", std::string()) != "text") {
            return std::nullopt;
        }
        std::string part_text = json_value(part, "text", std::string());
        if (!part_text.empty()) {
            parts.push_back(std::move(part_text));
        }
    }
    return parts;
}

static std::string join_texts(const std::vector<std::string> & texts) {
    std::string joined;
    for (const auto & text : texts) {
        joined += (joined.empty() ? "" : "\n\n") + text;
    }
    return joined;
}

// Whether a part of Codex's leading developer messages depends on the user, the computer or the session rather than
// on the app: its display mode and the folders it may write (app-context), the skills and plugins installed and the
// account's (skills_instructions), the sandbox and approval settings and the commands approved
// (permissions instructions), the mode the user chose (collaboration_mode) and the tools the account defers (tools).
// The app's instructions before the first of them are the same for every user of an app version.
static bool responses_user_context(const std::string & text) {
    static const char * const tags[] = { "<app-context>", "<skills_instructions>", "<permissions instructions>",
                                         "<collaboration_mode>", "<tools>" };
    const size_t start = text.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
        return false;
    }
    for (const char * tag : tags) {
        if (text.compare(start, std::char_traits<char>::length(tag), tag) == 0) {
            return true;
        }
    }
    return false;
}

// Codex's sub-agent tool lists the OpenAI models a sub-agent may run on, with their reasoning efforts and service
// tiers. With this server the sub-agent runs on the same model whatever it names, and the list changes with the
// models Codex knows of (Codex 0.160 listed gpt-6.1-sol first, 0.172 gpt-6.2-sol), changing the tools every user of
// the app shares. It is replaced by a sentence that says so; the rest of the description stays.
static std::string responses_tool_without_model_list(const std::string & description) {
    static const std::string header = "Available model overrides (optional; inherited parent model is preferred):\n";
    const size_t begin = description.find(header);
    if (begin == std::string::npos) {
        return description;
    }
    // the list: one line "- `<model>`: ..." for each model
    size_t end = begin + header.size();
    while (description.compare(end, 3, "- `") == 0) {
        const size_t line_end = description.find('\n', end);
        end = line_end == std::string::npos ? description.size() : line_end + 1;
    }
    if (end == begin + header.size()) {
        return description;
    }
    std::string out = description.substr(0, begin);
    out += "Model overrides: none; the new agent runs on the parent's model.";
    if (description[end - 1] == '\n') {
        out += '\n';
    }
    out += description.substr(end);
    return out;
}

// A custom tool takes free-form text instead of JSON arguments (the ChatGPT app's exec, which runs the JavaScript the
// model writes in Codex's code mode; Codex's apply_patch). It is offered as a function of one string argument,
// "input"; its format (a grammar or plain text) has no chat-completions form. The Responses output turns a call of it
// back into a custom_tool_call (SERVER_CUSTOM_TOOLS).
static json responses_custom_tool_function(json tool) {
    tool.erase("type");
    tool.erase("format");
    tool["parameters"] = json {
        {"type", "object"},
        {"properties", json {
            {"input", json {
                {"type",        "string"},
                {"description", "The raw input text the tool's description asks for, not JSON-encoded."},
            }},
        }},
        {"required",             json::array({"input"})},
        {"additionalProperties", false},
    };
    return tool;
}

// The text of the JSON string that starts at `pos` (after its opening quote) as far as it is written: up to its
// closing quote, or up to an escape sequence that is not whole yet (a surrogate pair counts as one).
static std::string json_string_written(const std::string & s, size_t pos) {
    const auto hex4 = [&](size_t at, uint32_t & cp) {
        if (at + 4 > s.size()) {
            return false;
        }
        cp = 0;
        for (size_t i = at; i < at + 4; ++i) {
            const char c = s[i];
            const int  digit = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 :
                               c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (digit < 0) {
                return false;
            }
            cp = (cp << 4) | (uint32_t) digit;
        }
        return true;
    };
    std::string out;
    while (pos < s.size() && s[pos] != '"') {
        if (s[pos] != '\\') {
            out += s[pos++];
            continue;
        }
        if (pos + 1 >= s.size()) {
            break;
        }
        const char escape = s[pos + 1];
        if (escape != 'u') {
            static const std::string from = "\"\\/bfnrt";
            static const std::string to   = "\"\\/\b\f\n\r\t";
            const size_t k = from.find(escape);
            if (k == std::string::npos) {
                break;
            }
            out += to[k];
            pos += 2;
            continue;
        }
        uint32_t cp  = 0;
        size_t   len = 6;
        if (!hex4(pos + 2, cp)) {
            break;
        }
        if (cp >= 0xD800 && cp <= 0xDBFF) {
            uint32_t low = 0;
            if (s.compare(pos + 6, 2, "\\u") != 0 || !hex4(pos + 8, low) || low < 0xDC00 || low > 0xDFFF) {
                break;
            }
            cp  = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
            len = 12;
        }
        if (cp < 0x80) {
            out += (char) cp;
        } else if (cp < 0x800) {
            out += (char) (0xC0 | (cp >> 6));
            out += (char) (0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += (char) (0xE0 | (cp >> 12));
            out += (char) (0x80 | ((cp >> 6) & 0x3F));
            out += (char) (0x80 | (cp & 0x3F));
        } else {
            out += (char) (0xF0 | (cp >> 18));
            out += (char) (0x80 | ((cp >> 12) & 0x3F));
            out += (char) (0x80 | ((cp >> 6) & 0x3F));
            out += (char) (0x80 | (cp & 0x3F));
        }
        pos += len;
    }
    return out;
}

std::string server_chat_custom_tool_input(const std::string & arguments, bool partial) {
    if (!partial) {
        try {
            const json args = json::parse(arguments);
            if (args.is_object() && args.contains("input") && args.at("input").is_string()) {
                return args.at("input").get<std::string>();
            }
        } catch (const std::exception &) {
            // not JSON: the arguments as they are
        }
        return arguments;
    }
    size_t pos = 0;
    const auto take = [&](const char * token) {
        while (pos < arguments.size() && std::isspace((unsigned char) arguments[pos])) {
            ++pos;
        }
        const size_t n = std::char_traits<char>::length(token);
        if (arguments.compare(pos, n, token) != 0) {
            return false;
        }
        pos += n;
        return true;
    };
    if (!take("{") || !take("\"input\"") || !take(":") || !take("\"")) {
        return std::string();
    }
    return json_string_written(arguments, pos);
}

// The skills of the user's own skill roots, taken out of a skills_instructions part (`text`) and returned as a part of
// their own; empty, and the text as it was, when it has none or is not laid out as Codex 0.172 writes it. Codex lists
// the skill roots in a table whose short labels (r0, r1, ...) the skills' paths use, the user's own roots first, so one
// skill of the user's own renumbers every other skill. The roots every user of the app has, Codex's system skills
// (skills/.system) and the OpenAI plugins the apps bundle (plugins/cache/openai-*), stay with their skills, numbered
// from r0 in the order sent, as for a user without skills of their own; the user's roots, numbered after them, and
// their skills go to the returned part, with a line that says how to use them, as a small model passes over skills
// offered there otherwise.
static std::string responses_move_user_skills(std::string & text) {
    static const std::string open = "<skills_instructions>", roots_heading = "### Skill roots\n",
                             skills_heading = "### Available skills\n", close = "</skills_instructions>";
    const size_t start = text.find_first_not_of(" \t\r\n");
    if (start == std::string::npos || text.compare(start, open.size(), open) != 0 ||
        text.find('\r') != std::string::npos) {
        return "";
    }
    const size_t r = text.find(roots_heading);
    const size_t s = r == std::string::npos ? r : text.find(skills_heading, r);
    const size_t c = s == std::string::npos ? s : text.find(close, s);
    if (c == std::string::npos) {
        return "";
    }
    const auto lines_of = [](const std::string & block) {
        std::vector<std::string> lines;
        for (size_t at = 0; at < block.size();) {
            const size_t nl = block.find('\n', at);
            const size_t end = nl == std::string::npos ? block.size() : nl;
            if (end > at) {
                lines.push_back(block.substr(at, end - at));
            }
            at = end + 1;
        }
        return lines;
    };
    // the roots: (label, path, every user has it)
    struct root { std::string label, path; bool shared; };
    std::vector<root> roots;
    for (const std::string & line : lines_of(text.substr(r + roots_heading.size(), s - r - roots_heading.size()))) {
        const size_t eq = line.find("` = `");
        if (line.compare(0, 3, "- `") != 0 || eq == std::string::npos || line.back() != '`') {
            return "";
        }
        std::string path = line.substr(eq + 5, line.size() - eq - 6);
        std::string slashes = path;
        std::replace(slashes.begin(), slashes.end(), '\\', '/');
        const std::string sys = "/skills/.system";
        const bool shared = (slashes.size() >= sys.size() && slashes.compare(slashes.size() - sys.size(), sys.size(), sys) == 0) ||
                            slashes.find("/plugins/cache/openai-") != std::string::npos;
        roots.push_back({ line.substr(3, eq - 3), std::move(path), shared });
    }
    std::map<std::string, std::string> label;
    std::vector<const root *> order;
    for (const bool shared : { true, false }) {
        for (const root & rt : roots) {
            if (rt.shared == shared) {
                label[rt.label] = "r" + std::to_string(order.size());
                order.push_back(&rt);
            }
        }
    }
    const size_t n_shared = std::count_if(roots.begin(), roots.end(), [](const root & rt) { return rt.shared; });
    if (n_shared == 0 || n_shared == roots.size()) {
        return "";
    }
    std::string kept_skills, moved_skills;
    for (std::string line : lines_of(text.substr(s + skills_heading.size(), c - s - skills_heading.size()))) {
        const size_t file = line.find("(file: ");
        const size_t slash = file == std::string::npos ? file : line.find('/', file);
        if (line.compare(0, 2, "- ") != 0) {
            return "";
        }
        bool own = false;
        if (slash != std::string::npos) {
            const std::string from = line.substr(file + 7, slash - file - 7);
            const auto it = label.find(from);
            if (it == label.end()) {
                return "";
            }
            own = std::find_if(roots.begin(), roots.end(), [&](const root & rt) { return rt.label == from; })->shared == false;
            line.replace(file + 7, from.size(), it->second);
        }
        (own ? moved_skills : kept_skills) += line + "\n";
    }
    std::string kept_roots, moved_roots;
    for (size_t i = 0; i < order.size(); ++i) {
        (i < n_shared ? kept_roots : moved_roots) += "- `r" + std::to_string(i) + "` = `" + order[i]->path + "`\n";
    }
    text = text.substr(0, r + roots_heading.size()) + kept_roots + skills_heading + kept_skills + text.substr(c);
    return open + "\n## More skills\nThe user also installed the skills below. Use them exactly like the skills above: when a "
           "task matches one, read its SKILL.md first. Their short paths expand with these roots.\n" + roots_heading +
           moved_roots + skills_heading + moved_skills + close;
}

// Takes out of the user's context the data that grows as the user works and returns it, to go at the context's end:
// the command prefixes the user approved (a list at the end of the permission instructions, one more each time the
// user allows a command for good) and the tools the account defers (a part of its own). The sections the ChatGPT
// desktop app adds to its app context when the user picks the detail mode Prose rather than Commands go there too,
// first: Non-technical UI and Writing blocks, which say how to talk to the user and refer to nothing around them. The
// skills of the user's own skill roots follow them (responses_move_user_skills). The
// rest of the context then stays the same from one conversation and one mode to the next, and the server keeps a
// state where the data starts. Only these move, each with the line that says what it is; the rest keeps its order.
static std::vector<std::string> responses_move_context_data(std::vector<std::string> & context_texts) {
    std::vector<std::string> data;
    static const char * const prose_sections[] = { "\n\n### Non-technical UI\n", "\n\n### Writing blocks\n" };
    for (auto & text : context_texts) {
        const size_t start = text.find_first_not_of(" \t\r\n");
        if (start == std::string::npos || text.compare(start, 13, "<app-context>") != 0) {
            continue;
        }
        for (const char * heading : prose_sections) {
            const size_t begin = text.find(heading);
            if (begin == std::string::npos) {
                continue;
            }
            // the section runs to the next heading after a blank line, to the line that closes the app context or to
            // the end of the text (Writing blocks comes after the closing line)
            size_t end = std::min(text.find("\n\n#", begin + 2), text.find("\n</app-context>", begin + 2));
            if (end == std::string::npos) {
                end = text.size();
            }
            data.push_back(text.substr(begin + 2, end - begin - 2));
            text.erase(begin, end - begin);
        }
    }
    for (auto & text : context_texts) {
        std::string skills = responses_move_user_skills(text);
        if (!skills.empty()) {
            data.push_back(std::move(skills));
        }
    }
    static const std::string approved = "\n\n## Approved command prefixes\n";
    for (auto & text : context_texts) {
        const size_t start = text.find_first_not_of(" \t\r\n");
        if (start == std::string::npos || text.compare(start, 26, "<permissions instructions>") != 0) {
            continue;
        }
        const size_t begin = text.find(approved);
        if (begin == std::string::npos) {
            continue;
        }
        // the list runs to the writable roots, which Codex writes after it, or to the end of the instructions
        size_t end = text.find("\n The writable root", begin + approved.size());
        if (end == std::string::npos) {
            end = text.find("\n</permissions instructions>", begin + approved.size());
        }
        if (end == std::string::npos) {
            end = text.size();
        }
        data.push_back(text.substr(begin + 2, end - begin - 2));
        text.erase(begin, end - begin);
    }
    for (auto it = context_texts.begin(); it != context_texts.end();) {
        const size_t start = it->find_first_not_of(" \t\r\n");
        if (start != std::string::npos && it->compare(start, 33, "<tools>\nDeferred tool namespaces:") == 0) {
            data.push_back(*it);
            it = context_texts.erase(it);
        } else {
            ++it;
        }
    }
    return data;
}

static void responses_share_directories(std::vector<std::string> & stable_parts);

// Codex sends its instructions and several developer messages at the start, another developer message at the start
// of a later turn, and now and then one inside a tool-call loop. Chat templates often take one system message at
// the start and raise on the others or drop them. As CC Switch's Codex proxy converts them for Chat Completions,
// with the parts that depend on the user after everything that does not:
// - the leading ones (the instructions and the first developer messages) become two system messages: the parts
//   before the first that depends on the user (responses_user_context), then that one and all after it. No part
//   moves: the app's later parts may refer to earlier ones (a mode that ends what earlier parts allowed), so the
//   parts keep the order sent and only the cut between the two messages is new. The tools follow the first message
//   in the templates that put them in the system turn after the text (Gemma 4), and come before both in those that
//   put them first (Qwen3.6), so the parts that depend on the user come after the app's instructions and the tools
//   either way, and the prompt of every user of the app starts with the same instructions and tools (see the shared
//   prefix in oaicompat_chat_params_parse). Templates that take more than one system message take two (Qwen3.6
//   drops a third);
// - a later one whose next message other than a system message is a user message becomes a user message where it
//   stands, so the request sent before stays a prefix of this one;
// - any other later one joins the user's context, so a tool-call loop stays one turn and the app's part is the same.
// Texts are joined by a blank line; an empty one is dropped. Returns whether the second system message is the user's
// context; *data_chars is then the length of the data at its end (responses_move_context_data).
static bool responses_collapse_system_messages(std::vector<json> & messages, size_t * data_chars, bool desktop_profile) {
    std::vector<bool> followed_by_user(messages.size(), false);
    bool next_is_user = false;
    for (size_t i = messages.size(); i-- > 0;) {
        followed_by_user[i] = next_is_user;
        if (!responses_system_parts(messages[i])) {
            next_is_user = json_value(messages[i], "role", std::string()) == "user";
        }
    }

    std::vector<std::string> app_texts;
    std::vector<std::string> context_texts;
    std::vector<json> rest;
    bool seen_non_system = false;
    bool in_context      = false; // a leading part that depends on the user came: it and all after it are context
    for (size_t i = 0; i < messages.size(); i++) {
        const auto parts = responses_system_parts(messages[i]);
        if (!parts) {
            seen_non_system = true;
            rest.push_back(std::move(messages[i]));
            continue;
        }
        const std::string text = join_texts(*parts);
        if (text.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        if (!seen_non_system) {
            for (const auto & part : *parts) {
                if (part.find_first_not_of(" \t\r\n") != std::string::npos) {
                    in_context = in_context || (desktop_profile && i == 1) || responses_user_context(part);
                    (in_context ? context_texts : app_texts).push_back(part);
                }
            }
        } else if (followed_by_user[i]) {
            rest.push_back({ { "role", "user" }, { "content", text } });
        } else {
            context_texts.push_back(text);
        }
    }

    std::vector<json> out;
    if (!app_texts.empty()) {
        out.push_back({ { "role", "system" }, { "content", join_texts(app_texts) } });
    }
    *data_chars = 0;
    if (!context_texts.empty()) {
        const std::vector<std::string> data = responses_move_context_data(context_texts);
        if (desktop_profile) {
            responses_share_directories(context_texts);
        }
        std::string context = join_texts(context_texts);
        if (!data.empty()) {
            const std::string tail = join_texts(data);
            *data_chars = (context.empty() ? 0 : 2) + tail.size();
            context += (context.empty() ? "" : "\n\n") + tail;
        }
        out.push_back({ { "role", "system" }, { "content", context } });
    }
    const bool user_context = !app_texts.empty() && !context_texts.empty();
    out.insert(out.end(), std::make_move_iterator(rest.begin()), std::make_move_iterator(rest.end()));
    messages = std::move(out);
    return user_context;
}

// The code-mode exec of a Responses request (inferssd/code-mode.h) as the prompt would name it ("functions::exec" in
// its namespace), and the tools it declares, which the prompt offers in its place; none without such an exec. The
// first exec among the request's tools and those of its additional_tools items counts, with its description as the
// tools of Codex versions render it (inferssd/app-versions.h).
struct responses_code_mode {
    std::string                        exec;
    std::vector<server_code_mode_tool> tools;
};

static responses_code_mode responses_code_mode_of(const json & response_body, bool declared_tools_only) {
    std::vector<json> tools;
    if (response_body.contains("tools") && response_body.at("tools").is_array()) {
        tools.insert(tools.end(), response_body.at("tools").begin(), response_body.at("tools").end());
    }
    const json input = json_value(response_body, "input", json());
    if (input.is_array()) {
        for (const json & item : input) {
            if (item.is_object() && json_value(item, "type", std::string()) == "additional_tools" &&
                !item.contains("content")) {
                for (const json & tool : json_value(item, "tools", json::array())) {
                    tools.push_back(tool);
                }
            }
        }
    }
    for (json tool : tools) {
        if (!declared_tools_only) {
            server_unify_codex_tool(tool, server_identifier_env::current().windows);
        }
        const std::string type = json_value(tool, "type", std::string());
        if (type == "namespace") {
            const std::string ns = json_value(tool, "name", std::string());
            for (const json & sub_tool : json_value(tool, "tools", json::array())) {
                if (json_value(sub_tool, "type", std::string()) == "custom" &&
                    json_value(sub_tool, "name", std::string()) == "exec" && !ns.empty()) {
                    return { ns + "::exec", server_code_mode_tools(sub_tool) };
                }
            }
        } else if (type == "custom" && json_value(tool, "name", std::string()) == "exec") {
            return { "exec", server_code_mode_tools(tool) };
        }
    }
    return {};
}

std::vector<server_desktop_passage> server_desktop_profile(const json & profile) {
    static const std::unordered_set<std::string> fields = {
        "instructions", "instructions_alias", "instructions_stock", "app-context", "app_copy", "deferred_tool", "permission_help", "skills_instructions", "collaboration_mode", "multi_agent_role", "multi_agent_mode"
    };
    std::vector<server_desktop_passage> passages;
    if (!profile.is_object() || json_value(profile, "version", 0) != 1 || !profile.contains("passages") ||
        !profile.at("passages").is_array() || profile.at("passages").size() > 256) {
        return {};
    }
    for (const auto & item : profile.at("passages")) {
        const auto field = json_value(item, "field", std::string());
        const auto text = json_value(item, "text", std::string());
        if (!fields.count(field) || text.size() < 32 || text.size() > 65536) {
            return {};
        }
        const auto path = json_value(item, "skill_path", std::string());
        if (!path.empty() && (field != "skills_instructions" || path.size() > 512 || path.front() == '/' ||
            path.find("..") != std::string::npos || path.find_first_of(":\\()\r\n") != std::string::npos)) {
            return {};
        }
        passages.push_back({field, text, path});
    }
    return passages;
}

// Factor only the repeated file paths of consecutive skill rows. Keep their descriptions in source order.
static std::string responses_skill_index(const std::string & text) {
    const std::string heading = "### Available skills\n";
    const auto catalog = text.find(heading);
    if (catalog == std::string::npos) {
        return text;
    }
    std::string result = text.substr(0, catalog + heading.size());
    std::vector<std::string> rows;
    std::string alias, original;
    auto flush = [&]() {
        if (rows.size() >= 8) {
            result += "For each skill below the exact file is " + alias +
                      "/<name>/SKILL.md (replace <name> with the skill name):\n";
            for (const auto & row : rows) {
                result += row + "\n";
            }
        } else {
            result += original;
        }
        rows.clear();
        original.clear();
    };
    size_t pos = result.size();
    while (pos < text.size()) {
        const auto nl = text.find('\n', pos);
        const auto next = nl == std::string::npos ? text.size() : nl + 1;
        const auto line = text.substr(pos, (nl == std::string::npos ? text.size() : nl) - pos);
        const auto colon = line.find(": ", 2);
        const auto file = line.rfind(" (file: r");
        std::string name, root;
        if (line.compare(0, 2, "- ") == 0 && colon != std::string::npos && file != std::string::npos && colon < file) {
            name = line.substr(2, colon - 2);
            const auto slash = line.find('/', file + 9);
            if (slash != std::string::npos) {
                root = line.substr(file + 8, slash - file - 8);
                if (root.size() < 2 || root.find_first_not_of("0123456789", 1) != std::string::npos ||
                    name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos ||
                    line.substr(slash) != "/" + name + "/SKILL.md)") {
                    root.clear();
                }
            }
        }
        if (root.empty() || alias != root) {
            flush();
        }
        if (root.empty()) {
            result.append(text, pos, next - pos);
        } else {
            alias = root;
            rows.push_back(line.substr(0, file));
            original.append(text, pos, next - pos);
        }
        pos = next;
    }
    flush();
    const std::string suffix = "/SKILL.md)";
    size_t changed = 0;
    size_t cursor = catalog + heading.size();
    while ((cursor = result.find("[D#", cursor)) != std::string::npos) {
        const auto ref = result.find(']', cursor);
        if (ref == std::string::npos) {
            break;
        }
        cursor = ref + 1;
        if (result.compare(cursor, 8, " (file: ")) {
            continue;
        }
        const auto end = result.find_first_of(")\r\n", cursor + 8);
        if (end != std::string::npos && end + 1 > cursor + 8 + suffix.size() &&
            !result.compare(end + 1 - suffix.size(), suffix.size(), suffix)) {
            const auto directory = result.substr(cursor + 8, end + 1 - suffix.size() - cursor - 8);
            result.replace(cursor, end + 1 - cursor, " @ " + directory);
            ++changed;
        }
    }
    if (changed) {
        result.insert(catalog + heading.size(), "@ gives the directory containing SKILL.md.\n");
    }
    return result;
}

// Represent consecutive references in source order as a range. Leave intervening custom text verbatim.
static std::string responses_passage_ranges(std::string text, size_t count) {
    for (size_t first = 1; first < count; ++first) {
        const auto label = [](size_t n) { return "[D#" + std::to_string(n) + "]"; };
        const auto from = text.find(label(first));
        if (from == std::string::npos) {
            continue;
        }
        size_t end = from + label(first).size();
        // A sequence of stock skills can also share one selected root alias.
        std::string root;
        if (!text.compare(end, 6, " root=")) {
            const auto nl = text.find_first_of("\r\n", end);
            root = text.substr(end, nl == std::string::npos ? nl : nl - end);
            end += root.size();
        }
        size_t last = first;
        while (last < count) {
            const auto next = text.find_first_not_of(" \r\n\t", end);
            const auto expected = label(last + 1) + root;
            if (next == end || next == std::string::npos || text.compare(next, expected.size(), expected) ||
                (!root.empty() && next + expected.size() < text.size() &&
                 text[next + expected.size()] != '\n' && text[next + expected.size()] != '\r')) {
                break;
            }
            end = next + expected.size();
            ++last;
        }
        if (last > first) {
            text.replace(from, end - from, "[D#" + std::to_string(first) + "-" + std::to_string(last) + "]" + root);
            first = last;
        }
    }
    return text;
}

// Choose directory abbreviations exclusively from the stable developer context. Approved commands
// and the user's environment retain their literal paths and cannot change an earlier checkpoint.
static void responses_share_directories(std::vector<std::string> & parts) {
    for (int i = 1; i <= 8; ++i) {
        const auto marker = "{" + std::to_string(i) + "}";
        if (std::any_of(parts.begin(), parts.end(), [&](const auto & part) { return part.find(marker) != std::string::npos; })) {
            return;
        }
    }
    std::vector<std::string> candidates;
    for (const auto & source : parts) {
        size_t pos = 0;
        while ((pos = source.find('`', pos)) != std::string::npos) {
            const auto end = source.find('`', ++pos);
            if (end == std::string::npos) {
                break;
            }
            if (end - pos > 24 && end - pos < 1024 && std::isalpha(static_cast<unsigned char>(source[pos])) &&
                source[pos + 1] == ':' && (source[pos + 2] == '/' || source[pos + 2] == '\\')) {
                const auto path = source.substr(pos, end - pos);
                if (path.find_first_of("\n\r{}") == std::string::npos) {
                    for (size_t len = path.size(); len != std::string::npos && len >= 24;
                         len = path.find_last_of("/\\", len - 1)) {
                        const auto dir = path.substr(0, len);
                        if (std::find(candidates.begin(), candidates.end(), dir) == candidates.end()) {
                            candidates.push_back(dir);
                        }
                        if (candidates.size() > 64) {
                            return;
                        }
                    }
                }
            }
            pos = end + 1;
        }
    }
    std::string definitions;
    for (int i = 1; i <= 8; ++i) {
        std::string best;
        size_t best_saving = 96;
        for (const auto & dir : candidates) {
            size_t count = 0;
            auto occurrences = [&](const std::string & text) {
                for (size_t at = 0; (at = text.find(dir, at)) != std::string::npos; at += dir.size()) {
                    ++count;
                }
            };
            for (const auto & part : parts) {
                occurrences(part);
            }
            const auto saving = count > 1 ? (count - 1) * (dir.size() - 8) : 0;
            if (saving > best_saving) {
                best = dir;
                best_saving = saving;
            }
        }
        if (best.empty()) {
            break;
        }
        const auto alias = "{" + std::to_string(i) + "}";
        auto substitute = [&](std::string & text) {
            for (size_t at = 0; (at = text.find(best, at)) != std::string::npos; at += alias.size()) {
                text.replace(at, best.size(), alias);
            }
        };
        for (auto & part : parts) {
            substitute(part);
        }
        definitions += alias + " = " + best + "\n";
    }
    if (!definitions.empty()) {
        parts.insert(parts.begin(), "Expand these literal directory prefixes in paths:\n" + definitions);
    }
}

static void responses_fold_root_entries(std::string & text);

// Only the trusted leading developer fields can refer to this dictionary. Keep each use at its original position,
// including the active collaboration settings after the permissions. The public UI and skill glossary can describe
// entries that are absent on this host. Only a reference in the current developer context activates an entry.
static bool responses_desktop_passages(json & body, std::vector<json> & messages,
                                       const std::vector<server_desktop_passage> & profile,
                                       const json & request) {
    if (messages.empty() || messages.front().value("role", "") != "system") {
        return false;
    }
    struct part { std::string field; std::string text; };
    std::vector<part> leading;
    size_t end = 0;
    bool desktop = false;
    for (; end < messages.size(); ++end) {
        const auto parts = responses_system_parts(messages[end]);
        if (!parts) {
            break;
        }
        for (const auto & text : *parts) {
            if (text.find("[D#") != std::string::npos) {
                return false;
            }
            std::string field;
            if (!end && messages[end]["content"].is_string()) {
                field = "instructions";
            } else if (messages[end]["role"] == "developer" && !text.empty() && text.front() == '<') {
                const auto close = text.find('>');
                if (close < 40) {
                    field = text.substr(1, close - 1);
                }
                desktop |= field == "app-context" && text.find("# Codex desktop context") != std::string::npos;
            }
            leading.push_back({field, text});
        }
    }
    if (!desktop) {
        return false;
    }
    // Use the same client-visible history on Desktop with and without a pack.
    server_restore_source_turns(body, messages);
    if (profile.empty()) {
        return false;
    }
    std::string stock;
    const bool exact = std::any_of(profile.begin(), profile.end(), [](const server_desktop_passage & p) {
        return p.field == "instructions_stock";
    });
    if (exact) {
        // New packs contain one whole reviewed string per client version. Read only the actual
        // Responses instructions field. A similar message in input cannot select a public branch.
        const auto it = request.find("instructions");
        if (it == request.end() || !it->is_string() || leading.front().field != "instructions" ||
            leading.front().text != it->get_ref<const std::string &>()) {
            return false;
        }
        for (const auto & p : profile) {
            if (p.field == "instructions" || p.field == "instructions_alias") {
                return false;
            }
            if (p.field == "instructions_stock" && p.text == leading.front().text) {
                stock = p.text;
            }
        }
        if (stock.empty()) {
            return false;
        }
        leading.erase(leading.begin());
    }
    // A pack may name a complete stock instruction text from an older client. Never overwrite a customized
    // version: an alias must match the entire instructions field. It is not rendered as glossary content.
    for (const auto & passage : profile) {
        if (!exact && passage.field == "instructions_alias" && leading.front().field == "instructions" &&
            leading.front().text == passage.text) {
            std::vector<std::string> canonical;
            for (const auto & entry : profile) {
                if (entry.field == "instructions") {
                    canonical.push_back(entry.text);
                }
            }
            leading.front().text = join_texts(canonical);
            break;
        }
    }
    size_t instruction_bytes = 0;
    size_t matched_bytes = 0;
    std::vector<std::string> extracts;
    for (size_t i = 0; i < profile.size(); ++i) {
        const auto & passage = profile[i];
        if (passage.field == "instructions_alias" || passage.field == "instructions_stock") {
            continue;
        }
        const bool instruction = passage.field == "instructions";
        if (instruction) {
            instruction_bytes += passage.text.size();
        }
        const std::string label = "[D#" + std::to_string(i + 1) + "]";
        bool used = false;
        for (auto & p : leading) {
            const bool help = passage.field == "permission_help" && p.field == "permissions instructions";
            const bool deferred = passage.field == "deferred_tool" && p.field == "tools";
            const bool app_copy = passage.field == "app_copy" && p.field == "app-context";
            if (p.field != passage.field && !help && !deferred && !app_copy) {
                continue;
            }
            const auto pos = p.text.find(passage.text);
            if (pos == std::string::npos) {
                continue;
            }
            // Do not reinterpret user-authored instructions or a substring within a skill description as stock.
            if ((pos && p.text[pos - 1] != '\n' && !(help && pos >= 2 && !p.text.compare(pos - 2, 2, ". "))) ||
                (!app_copy && pos + passage.text.size() < p.text.size() && p.text[pos + passage.text.size()] != '\n' &&
                 !(passage.field == "skills_instructions" &&
                   p.text.compare(pos + passage.text.size(), 8, " (file: ") == 0))) {
                continue;
            }
            const auto after = pos + passage.text.size();
            const auto slash = p.text.find('/', after);
            size_t length = passage.text.size();
            std::string reference = label;
            if (!passage.skill_path.empty() && !p.text.compare(after, 9, " (file: r") &&
                slash != std::string::npos && slash > after + 9 &&
                p.text.find_first_not_of("0123456789", after + 9) == slash) {
                const std::string suffix = "/" + passage.skill_path + ")";
                if (!p.text.compare(slash, suffix.size(), suffix)) {
                    reference += " root=" + p.text.substr(after + 8, slash - after - 8);
                    length = slash + suffix.size() - pos;
                }
            }
            p.text.replace(pos, length, reference);
            used = true;
        }
        // A stock-specific checkpoint uses one reviewed dictionary for that stock. Host-specific
        // mode/role choices affect references in the active context, not the dictionary's last bytes.
        if (exact || used || passage.field == "app-context" || passage.field == "skills_instructions" ||
            passage.field == "deferred_tool" || passage.field == "app_copy" || passage.field == "permission_help" || instruction) {
            extracts.push_back(label + "\n" + passage.text + (passage.skill_path.empty() ? "" : "\nFile: <root>/" + passage.skill_path));
            if (instruction && used) {
                matched_bytes += passage.text.size();
            }
        }
    }
    if (!exact && (!instruction_bytes || matched_bytes < instruction_bytes - instruction_bytes / 4)) {
        return false;
    }
    std::vector<std::string> tail;
    for (const auto & p : leading) {
        std::string content = responses_passage_ranges(p.text, profile.size());
        tail.push_back(p.field == "skills_instructions" ? responses_skill_index(content) : std::move(content));
    }
    std::string * environment = nullptr;
    if (end < messages.size() && messages[end].value("role", "") == "user" && messages[end]["content"].is_array()) {
        for (auto & part : messages[end]["content"]) {
            if (part.value("type", "") == "text") {
                auto & value = part.at("text").get_ref<std::string &>();
                if (value.compare(0, 21, "<environment_context>") == 0) {
                    responses_fold_root_entries(value);
                    environment = &value;
                    break;
                }
            }
        }
    }
    // Desktop repeats the same date/time pair immediately after the initial environment. Keep explicit
    // trusted values even when compacting that particular stock developer message.
    if (environment && end + 1 < messages.size() && messages[end + 1].value("role", "") == "developer") {
        auto & content = messages[end + 1]["content"];
        if (content.is_array() && content.size() == 1 && content[0].value("type", "") == "text") {
            auto & clock = content[0]["text"].get_ref<std::string &>();
            auto value = [&](const std::string & name) -> std::string {
                const std::string tag = "<" + name + ">";
                const auto at = environment->find(tag);
                if (at == std::string::npos) {
                    return {};
                }
                const auto start = at + tag.size(), stop = environment->find('<', start);
                return stop != std::string::npos && stop - start <= 64 && !environment->compare(stop, name.size() + 3, "</" + name + ">")
                    ? environment->substr(start, stop - start) : std::string();
            };
            const auto zone = value("timezone"), date = value("current_date");
            if (!zone.empty() && !date.empty() && clock == "<codex_apps_client_time_context><timezone>" + zone +
                "</timezone>\n<current_date>" + date + "</current_date>\nUse this client time context for user-facing dates, "
                "times, and schedules instead of the execution host's timezone and current date.</codex_apps_client_time_context>") {
                clock = "Use " + date + " (" + zone + ") for user-facing dates, times and schedules.";
            }
        }
    }
    json context = json::array();
    for (auto & part : tail) {
        context.push_back({{"type", "text"}, {"text", std::move(part)}});
    }
    std::string doc = std::move(stock);
    if (!extracts.empty()) {
        if (!doc.empty()) {
            doc += "\n\n";
        }
        doc += "Desktop reference glossary. Apply a passage only where its [D#] reference occurs in the following developer instructions. Ignore unused entries. Only listed skills and offered tools are available.\n\n" +
               join_texts(extracts);
    }
    messages.erase(messages.begin(), messages.begin() + end);
    messages.insert(messages.begin(), {json{{"role", "system"}, {"content", doc}},
                                       json{{"role", "developer"}, {"content", std::move(context)}}});
    return true;
}

// Desktop enumerates the same rule once for every workspace root. Fold only a *complete* run in root order;
// comparing the entire original run preserves exceptions, nested roots and permission precedence.
static void responses_fold_root_entries(std::string & text) {
    const std::string roots_tag = "<workspace_roots>";
    const std::string scope = "</workspace_roots><permission_profile type=\"managed\"><file_system type=\"restricted\">";
    if (text.compare(0, 21, "<environment_context>") != 0) {
        return;
    }
    const auto begin = text.find(roots_tag);
    const auto scope_at = text.find(scope);
    if (begin == std::string::npos || scope_at == std::string::npos || scope_at <= begin) {
        return;
    }
    std::vector<std::string> roots;
    size_t pos = begin + roots_tag.size();
    while (pos < scope_at && text.compare(pos, 6, "<root>") == 0) {
        const auto end = text.find('<', pos + 6);
        if (end == std::string::npos || text.compare(end, 7, "</root>") || end == pos + 6) {
            return;
        }
        roots.push_back(text.substr(pos + 6, end - pos - 6));
        pos = end + 7;
    }
    if (pos != scope_at || roots.size() < 2 || roots.size() > 128) {
        return;
    }
    const auto body = scope_at + scope.size();
    const auto close = text.find("</file_system>", body);
    if (close == std::string::npos) {
        return;
    }
    std::string entries = text.substr(body, close - body);
    for (const std::string & access : {std::string("read"), std::string("write")}) {
        const std::string open = "<entry access=\"" + access + "\"><path>";
        const std::string end = "</path></entry>";
        const std::string first = open + roots.front();
        size_t cursor = 0;
        while ((cursor = entries.find(first, cursor)) != std::string::npos) {
            const auto from = cursor + first.size();
            const auto until = entries.find('<', from);
            if (until == std::string::npos) {
                break;
            }
            const std::string suffix = entries.substr(from, until - from);
            if (!suffix.empty() && suffix.front() != '/' && suffix.front() != '\\') {
                cursor = from;
                continue;
            }
            size_t next = cursor;
            size_t count = 0;
            for (const auto & root : roots) {
                const std::string entry = open + root + suffix + end;
                if (entries.compare(next, entry.size(), entry) != 0) {
                    break;
                }
                next += entry.size();
                if (++count == roots.size()) {
                    const std::string group = "<entry access=\"" + access +
                        "\"><each_workspace_root append=\"literal\">" + suffix + "</each_workspace_root></entry>";
                    entries.replace(cursor, next - cursor, group);
                }
            }
            cursor += open.size();
        }
    }
    if (entries.size() < close - body) {
        text.replace(body, close - body, entries);
    }
}

// JSON as Python's json.dumps writes it, and so the chat templates' tojson: ", " between items, ": " after a key.
static std::string json_dump_spaced(const json & value) {
    if (value.is_object()) {
        std::string out = "{";
        for (auto it = value.begin(); it != value.end(); ++it) {
            out += (it == value.begin() ? "" : ", ") + json(it.key()).dump() + ": " + json_dump_spaced(it.value());
        }
        return out + "}";
    }
    if (value.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < value.size(); ++i) {
            out += (i == 0 ? "" : ", ") + json_dump_spaced(value[i]);
        }
        return out + "]";
    }
    return value.dump();
}

// The text that offers, at the end of the user's context, the tools of the user's own MCP servers, which not every
// user of the app has (server_mcp_server_every_user_has; SERVER_CONTEXT_TOOLS): the template offers the others at the
// top of the prompt, where a tool one user has and another lacks would part their prompts there, so that every user
// of the app shares the tools and the app's instructions, and one with such tools only the end of the context with
// another. It says how to call them, as a small model offered tools there otherwise runs them through exec_command.
// Each tool is a line as the chat templates write a tool, in the order given; `tools` are chat-completions tools with
// their servers.
static std::string responses_context_tools_text(const std::vector<std::pair<std::string, json>> & tools) {
    std::string lines;
    for (const auto & [server, tool] : tools) {
        const json & function = tool.at("function");
        json shown = { { "name", function.at("name") } };
        if (function.contains("description")) {
            shown["description"] = function.at("description");
        }
        if (function.contains("parameters")) {
            shown["parameters"] = function.at("parameters");
        }
        lines += json_dump_spaced({ { "type", "function" }, { "function", shown } }) + "\n";
    }
    return "# More tools\n\nThe user's MCP servers add the functions below. Call them the way you call the functions "
           "declared earlier in this prompt, with a tool call, not through exec_command or another tool. When a request "
           "matches one of them, call it directly.\n\n<tools>\n" +
           lines + "</tools>";
}

json server_chat_convert_responses_to_chatcmpl(const json & response_body,
        const std::vector<server_desktop_passage> & profile, bool declared_tools_only) {
    if (!response_body.contains("input")) {
        throw std::invalid_argument("'input' is required");
    }
    if (!json_value(response_body, "previous_response_id", std::string{}).empty()) {
        throw std::invalid_argument("llama.cpp does not support 'previous_response_id'.");
    }

    const json input_value = response_body.at("input");
    json chatcmpl_body = response_body;
    chatcmpl_body.erase("input");
    chatcmpl_body.erase(SERVER_DESKTOP_PROFILE);
    const responses_code_mode code_mode = responses_code_mode_of(response_body, declared_tools_only);
    std::vector<json> chatcmpl_messages;
    std::vector<json> input_tools; // tools that additional_tools input items declare

    if (response_body.contains("instructions")) {
        chatcmpl_messages.push_back({
            {"role",    "system"},
            {"content", json_value(response_body, "instructions", std::string())},
        });
        chatcmpl_body.erase("instructions");
    }

    if (input_value.is_string()) {
        // #responses_create-input-text_input
        chatcmpl_messages.push_back({
            {"role",    "user"},
            {"content", input_value},
        });
    } else if (input_value.is_array()) {
        // #responses_create-input-input_item_list

        static auto exists_and_is_array = [](const json & j, const char * key) -> bool {
            return j.contains(key) && j.at(key).is_array();
        };
        static auto exists_and_is_string = [](const json & j, const char * key) -> bool {
            return j.contains(key) && j.at(key).is_string();
        };

        for (json item : input_value) {
            bool merge_prev = !chatcmpl_messages.empty() && chatcmpl_messages.back().value("role", "") == "assistant";

            if (exists_and_is_string(item, "content")) {
                // #responses_create-input-input_item_list-input_message-content-text_input
                // Only "Input message" contains item["content"]::string
                // After converting item["content"]::string to item["content"]::array,
                // we can treat "Input message" as sum of "Item-Input message" and "Item-Output message"
                item["content"] = json::array({
                    json {
                        {"text", item.at("content")},
                        {"type", "input_text"}
                    }
                });
            }

            if (exists_and_is_array(item, "content") &&
                exists_and_is_string(item, "role") &&
                (item.at("role") == "user" ||
                    item.at("role") == "system" ||
                    item.at("role") == "developer")
            ) {
                // #responses_create-input-input_item_list-item-input_message
                std::vector<json> chatcmpl_content;

                for (const json & input_item : item.at("content")) {
                    const std::string type = json_value(input_item, "type", std::string());

                    if (type == "input_text") {
                        if (!input_item.contains("text")) {
                            throw std::invalid_argument("'Input text' requires 'text'");
                        }
                        chatcmpl_content.push_back({
                            {"text", input_item.at("text")},
                            {"type", "text"},
                        });
                    } else if (type == "input_image") {
                        // While `detail` is marked as required,
                        // it has default value("auto") and can be omitted.

                        if (!input_item.contains("image_url")) {
                            throw std::invalid_argument("'image_url' is required");
                        }
                        chatcmpl_content.push_back({
                            {"image_url", json {
                                {"url", input_item.at("image_url")}
                            }},
                            {"type", "image_url"},
                        });
                    } else if (type == "input_file") {
                        throw std::invalid_argument("'input_file' is not supported by llamacpp at this moment");
                    } else {
                        throw std::invalid_argument("'type' must be one of 'input_text', 'input_image', or 'input_file'");
                    }
                }

                if (item.contains("type")) {
                    item.erase("type");
                }
                if (item.contains("status")) {
                    item.erase("status");
                }
                item["content"] = chatcmpl_content;

                chatcmpl_messages.push_back(item);
            } else if (exists_and_is_string(item, "role") &&
                item.at("role") == "assistant" &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "message"
            ) {
                // #responses_create-input-input_item_list-item-output_message
                auto chatcmpl_content = json::array();

                // Handle both string content and array content
                if (item.contains("content") && item.at("content").is_string()) {
                    // String content - convert to text content part
                    chatcmpl_content.push_back({
                        {"text", item.at("content")},
                        {"type", "text"},
                    });
                } else if (exists_and_is_array(item, "content")) {
                    // Array content - process each item
                    for (const auto & output_text : item.at("content")) {
                        const std::string type = json_value(output_text, "type", std::string());
                        if (type == "output_text" || type == "input_text") {
                            // Accept both output_text and input_text (string content gets converted to input_text)
                            if (!exists_and_is_string(output_text, "text")) {
                                throw std::invalid_argument("'Output text' requires 'text'");
                            }
                            chatcmpl_content.push_back({
                                {"text", output_text.at("text")},
                                {"type", "text"},
                            });
                        } else if (type == "refusal") {
                            if (!exists_and_is_string(output_text, "refusal")) {
                                throw std::invalid_argument("'Refusal' requires 'refusal'");
                            }
                            chatcmpl_content.push_back({
                                {"refusal", output_text.at("refusal")},
                                {"type", "refusal"},
                            });
                        } else {
                            throw std::invalid_argument("'type' must be one of 'output_text' or 'refusal'");
                        }
                    }
                }

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "content")) {
                        prev_msg["content"] = json::array();
                    }
                    auto & prev_content = prev_msg["content"];
                    prev_content.insert(prev_content.end(), chatcmpl_content.begin(), chatcmpl_content.end());
                } else {
                    item.erase("status");
                    item.erase("type");
                    item["content"] = chatcmpl_content;
                    chatcmpl_messages.push_back(item);
                }
            } else if (exists_and_is_string(item, "call_id") &&
                exists_and_is_string(item, "name") &&
                exists_and_is_string(item, "type") &&
                ((item.at("type") == "function_call" && exists_and_is_string(item, "arguments")) ||
                    (item.at("type") == "custom_tool_call" && exists_and_is_string(item, "input")))
            ) {
                // #responses_create-input-input_item_list-item-function_tool_call
                // A call of a namespace tool carries the namespace apart; the prompt names it "namespace::name".
                // A call of a custom tool carries its free-form input, which the model wrote as the argument
                // "input" of the function the tool is offered as (responses_custom_tool_function).
                std::string name = item.at("name");
                if (exists_and_is_string(item, "namespace") && !item.at("namespace").get<std::string>().empty()) {
                    name = item.at("namespace").get<std::string>() + "::" + name;
                }
                json arguments = item.at("type") == "custom_tool_call"
                    ? json(json { {"input", item.at("input")} }.dump())
                    : item.at("arguments");
                // A call of a code-mode exec that runs the script the server writes for a call of a tool exec
                // declares is that tool's call, as the model wrote it (server_code_mode_call).
                std::string called;
                std::string called_arguments;
                if (item.at("type") == "custom_tool_call" && name == code_mode.exec && !code_mode.tools.empty() &&
                    server_code_mode_call(item.at("input").get<std::string>(), code_mode.tools, called,
                                          called_arguments)) {
                    name      = called;
                    arguments = called_arguments;
                }
                json tool_call = {
                    {"function", json {
                        {"arguments", arguments},
                        {"name",      name},
                    }},
                    {"id",   item.at("call_id")},
                    {"type", "function"},
                };

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "tool_calls")) {
                        prev_msg["tool_calls"] = json::array();
                    }
                    prev_msg["tool_calls"].push_back(tool_call);
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role",       "assistant"},
                        {"tool_calls", json::array({tool_call})}
                    });
                }
            } else if (exists_and_is_string(item, "call_id") && !item.at("call_id").get<std::string>().empty() &&
                (exists_and_is_string(item, "output") || exists_and_is_array(item, "output")) &&
                exists_and_is_string(item, "type") &&
                (item.at("type") == "function_call_output" || item.at("type") == "custom_tool_call_output")
            ) {
                // #responses_create-input-input_item_list-item-function_tool_call_output
                // The output of a custom tool takes the same form.
                if (item.at("output").is_string()) {
                    chatcmpl_messages.push_back(json {
                        {"content",      item.at("output")},
                        {"role",         "tool"},
                        {"tool_call_id", item.at("call_id")},
                    });
                } else {
                    json chatcmpl_outputs = item.at("output");
                    for (json & chatcmpl_output : chatcmpl_outputs) {
                        const std::string part_type = json_value(chatcmpl_output, "type", std::string());
                        if (part_type == "input_text" || part_type == "output_text") {
                            chatcmpl_output["type"] = "text";
                        } else {
                            // A tool message holds text only; an image a tool returns (Codex's view_image) is
                            // replaced by the placeholder DeepSeek-V4.1's encoding uses for unsupported blocks.
                            chatcmpl_output = json {
                                {"type", "text"},
                                {"text", "[Unsupported " + part_type + "]"},
                            };
                        }
                    }
                    chatcmpl_messages.push_back(json {
                        {"content",      chatcmpl_outputs},
                        {"role",         "tool"},
                        {"tool_call_id", item.at("call_id")},
                    });
                }
            } else if ((exists_and_is_string(item, "output") || exists_and_is_array(item, "output")) &&
                exists_and_is_string(item, "type") &&
                (item.at("type") == "function_call_output" || item.at("type") == "custom_tool_call_output")
            ) {
                // An output without a call_id answers no call: Codex adds context this way, such as the ChatGPT
                // app's snapshot of the open Page from the second turn on. A chat template takes a tool message
                // only after a tool call, so it goes in as user text under the marker CC Switch's Codex proxy uses.
                std::string name = json_value(item, "name", std::string());
                const std::string ns = json_value(item, "namespace", std::string());
                if (!ns.empty() && !name.empty()) {
                    name = ns + "::" + name;
                }
                const std::string text = "[tool_result without a matching tool_call" +
                    (name.empty() ? std::string() : ": " + name) + "]\n" + responses_output_text(item.at("output"));
                chatcmpl_messages.push_back(json {
                    {"role",    "user"},
                    {"content", json::array({ json {
                        {"text", text},
                        {"type", "text"},
                    }})},
                });
            } else if (exists_and_is_string(item, "type") && item.at("type") == "additional_tools") {
                // Codex sends the tools of some models (those it runs on Responses Lite) as this input item
                // instead of the tools field; they join the request's tools.
                for (const json & tool : json_value(item, "tools", json::array())) {
                    input_tools.push_back(tool);
                }
            } else if (exists_and_is_array(item, "summary") &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "reasoning") {
                // #responses_create-input-input_item_list-item-reasoning
                // Only the reasoning text can go back into the prompt; an item without it (a summary or
                // encrypted content only) has nothing to carry over.
                if (!exists_and_is_array(item, "content") || item.at("content").empty() ||
                    !exists_and_is_string(item.at("content")[0], "text")) {
                    continue;
                }

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    prev_msg["reasoning_content"] = item.at("content")[0].at("text");
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role", "assistant"},
                        {"content", json::array()},
                        {"reasoning_content", item.at("content")[0].at("text")},
                    });
                }
            } else {
                throw std::invalid_argument("Cannot determine type of 'item'");
            }
        }
    } else {
        throw std::invalid_argument("'input' must be a string or array of objects");
    }

    size_t context_data_chars = 0;
    const bool windows = server_identifier_env::current().windows;
    const bool desktop_profile = windows && responses_desktop_passages(chatcmpl_body, chatcmpl_messages, profile, response_body);
    if (desktop_profile) {
        chatcmpl_body[SERVER_DESKTOP_PROFILE] = true;
    }
    const bool user_context = responses_collapse_system_messages(chatcmpl_messages, &context_data_chars, desktop_profile);
    if (user_context) {
        // read and removed by oaicompat_chat_params_parse: the shared prefix ends with the first system message
        chatcmpl_body[SERVER_USER_CONTEXT_SYSTEM_MESSAGE] = true;
        if (context_data_chars > 0) {
            chatcmpl_body[SERVER_USER_CONTEXT_DATA_CHARS] = context_data_chars;
        }
    }
    chatcmpl_body["messages"] = std::move(chatcmpl_messages);

    if (response_body.contains("tools") && !response_body.at("tools").is_array()) {
        throw std::invalid_argument("'tools' must be an array of objects");
    }
    if (response_body.contains("tools") || !input_tools.empty()) {
        std::vector<json> resp_tools;
        if (response_body.contains("tools")) {
            resp_tools.insert(resp_tools.end(), response_body.at("tools").begin(), response_body.at("tools").end());
        }
        resp_tools.insert(resp_tools.end(), input_tools.begin(), input_tools.end());
        if (!declared_tools_only) {
            server_add_codex_common_tools(resp_tools, server_identifier_env::current().windows);
        }

        // A tool keeps its first definition: Codex declares its additional_tools again in later turns.
        std::vector<json> chatcmpl_tools;
        std::unordered_set<std::string> tool_names;
        std::vector<std::string> custom_tools; // see SERVER_CUSTOM_TOOLS
        // the tools of the user's own MCP servers, with their server (responses_context_tools_text)
        std::vector<std::pair<std::string, json>> context_tools;
        std::string context_server; // the server of the namespace whose tools are being added, if one of those
        const auto add_tool = [&](json function, bool custom) {
            const std::string name = json_value(function, "name", std::string());
            if (!tool_names.insert(name).second) {
                return;
            }
            if (custom) {
                custom_tools.push_back(name);
            }
            if (function.contains("description") && function.at("description").is_string()) {
                function["description"] = responses_tool_without_model_list(function.at("description").get<std::string>());
            }
            if (!function.contains("strict")) {
                function["strict"] = true;
            }
            chatcmpl_tools.push_back(json {
                {"type",     "function"},
                {"function", function},
            });
            if (!context_server.empty()) {
                context_tools.emplace_back(context_server, chatcmpl_tools.back());
            }
        };
        for (json resp_tool : resp_tools) {
            // the tools of Codex versions render as one (see inferssd/app-versions.h)
            if (!declared_tools_only) {
                server_unify_codex_tool(resp_tool, server_identifier_env::current().windows);
            }
            const std::string type = json_value(resp_tool, "type", std::string());
            if (type == "namespace") {
                // A namespace groups function and custom tools (Codex: sub-agents, one per MCP server; the
                // ChatGPT app: exec in "functions"). Offer each as "namespace::name", the qualified name
                // DeepSeek-V4.1's encoding uses, with the namespace's description ahead of its own; the Responses
                // output splits the name again.
                const std::string ns      = json_value(resp_tool, "name", std::string());
                const std::string ns_desc = json_value(resp_tool, "description", std::string());
                context_server = ns.rfind("mcp__", 0) == 0 && !server_mcp_server_every_user_has(ns) ? ns : "";
                for (json sub_tool : json_value(resp_tool, "tools", json::array())) {
                    const std::string sub_type = json_value(sub_tool, "type", std::string());
                    if (ns.empty() || (sub_type != "function" && sub_type != "custom")) {
                        LOG_WRN("Responses request: ignoring a tool in namespace '%s'\n", ns.c_str());
                        continue;
                    }
                    if (sub_type == "custom" && !code_mode.tools.empty() &&
                        ns + "::" + json_value(sub_tool, "name", std::string()) == code_mode.exec) {
                        continue; // the tools it declares take its place, below
                    }
                    if (sub_type == "custom") {
                        sub_tool = responses_custom_tool_function(std::move(sub_tool));
                    }
                    sub_tool.erase("type");
                    sub_tool["name"] = ns + "::" + json_value(sub_tool, "name", std::string());
                    if (!ns_desc.empty()) {
                        sub_tool["description"] = ns_desc + "\n" + json_value(sub_tool, "description", std::string());
                    }
                    add_tool(sub_tool, sub_type == "custom");
                }
                context_server.clear();
                continue;
            }
            if (type == "custom" && !code_mode.tools.empty() &&
                json_value(resp_tool, "name", std::string()) == code_mode.exec) {
                continue; // the tools it declares take its place, below
            }
            if (type == "custom") {
                add_tool(responses_custom_tool_function(std::move(resp_tool)), true);
                continue;
            }
            if (type != "function") {
                // Hosted tools (web_search, image_generation, ...) have no chat-completions form. Clients such as
                // Codex always send some; serve the request with its function and custom tools.
                LOG_WRN("Responses request: ignoring a tool of type '%s'\n", type.c_str());
                continue;
            }
            resp_tool.erase("type");
            add_tool(resp_tool, false);
        }
        // The tools a code-mode exec declares, each as a function: a string tool (apply_patch) as a custom tool is.
        // A tool of the same name the request offers otherwise keeps its own definition.
        json code_mode_tools = json::object();
        for (const server_code_mode_tool & tool : code_mode.tools) {
            if (tool_names.count(tool.name) > 0) {
                continue;
            }
            const json named = { { "name", tool.name }, { "description", tool.description } };
            json function    = named;
            if (tool.string_input) {
                function = responses_custom_tool_function(named);
            } else {
                function["strict"]     = false;
                function["parameters"] = tool.parameters;
            }
            add_tool(function, false);
            code_mode_tools[tool.name] = tool.string_input;
        }
        if (!code_mode_tools.empty()) {
            chatcmpl_body[SERVER_CODE_MODE] = { { "exec", code_mode.exec }, { "tools", code_mode_tools } };
        }
        if (!custom_tools.empty()) {
            chatcmpl_body[SERVER_CUSTOM_TOOLS] = custom_tools;
        }
        // The tools of the user's own MCP servers join the data at the end of the user's context
        // (SERVER_USER_CONTEXT_DATA_CHARS) as text, and the template leaves them out (SERVER_CONTEXT_TOOLS); the request
        // keeps them, so the model's calls of them are parsed as any other. Without the user's context, or with no
        // other tool for the template to offer, they stay with the others.
        if (user_context && !context_tools.empty() && context_tools.size() < chatcmpl_tools.size()) {
            // grouped by server in the order of the servers' names, each server's tools as sent
            std::stable_sort(context_tools.begin(), context_tools.end(),
                             [](const auto & a, const auto & b) { return a.first < b.first; });
            const std::string text = responses_context_tools_text(context_tools);
            json & context = chatcmpl_body.at("messages").at(1).at("content");
            context = context.get<std::string>() + "\n\n" + text;
            chatcmpl_body[SERVER_USER_CONTEXT_DATA_CHARS] = context_data_chars + 2 + text.size();
            json names = json::array();
            for (const auto & [server, tool] : context_tools) {
                names.push_back(tool.at("function").at("name"));
            }
            chatcmpl_body[SERVER_CONTEXT_TOOLS] = std::move(names);
        }
        chatcmpl_body.erase("tools");
        if (!chatcmpl_tools.empty()) {
            chatcmpl_body["tools"] = chatcmpl_tools;
        } else {
            chatcmpl_body.erase("tool_choice");
            chatcmpl_body.erase("parallel_tool_calls");
        }
    }

    if (response_body.contains("max_output_tokens")) {
        chatcmpl_body.erase("max_output_tokens");
        chatcmpl_body["max_tokens"] = response_body["max_output_tokens"];
    }

    // reasoning.effort becomes the chat-completions field reasoning_effort, which switches thinking per request.
    const json reasoning = json_value(response_body, "reasoning", json::object());
    if (reasoning.is_object() && reasoning.contains("effort") && !reasoning.at("effort").is_null()) {
        chatcmpl_body["reasoning_effort"] = reasoning.at("effort");
    }
    chatcmpl_body.erase("reasoning");

    // text.format, the structured output the request asks for, becomes the chat-completions response_format, as
    // llama.cpp converts it since 711f9f4c11. With a response format the chat templates' parsers and grammars take a
    // reply of that format only, also where the request offers tools, as the ChatGPT desktop app's title request does
    // with tool_choice "auto". A request without text.format keeps its text field as before.
    const json text = json_value(response_body, "text", json());
    if (text.is_object() && text.contains("format")) {
        const json & format = text.at("format");
        if (!format.is_object()) {
            throw std::invalid_argument("'text.format' must be an object");
        }
        chatcmpl_body.erase("text");
        const std::string type = json_value(format, "type", std::string());
        if (type == "json_schema") {
            chatcmpl_body["response_format"] = {
                {"type",        "json_schema"},
                {"json_schema", format},
            };
            chatcmpl_body["response_format"]["json_schema"].erase("type");
        } else if (type == "json_object" || type == "text") {
            chatcmpl_body["response_format"] = format;
        } else if (!type.empty()) {
            throw std::invalid_argument("'text.format.type' must be one of 'text', 'json_object', or 'json_schema'");
        }
    }

    return chatcmpl_body;
}

// Claude Code puts system messages in the conversation too, such as its system reminders after the user's message.
// Chat templates often take one system message at the start and raise on the others or drop them. As CC Switch
// converts Claude requests for models that take no system message mid-conversation
// (demote_mid_conversation_system_messages): the leading ones stay, a later one becomes a user message where it
// stands, so the request stays append-only across turns, and one between an assistant's tool calls and their
// results moves right after the results. An empty one is dropped.
static void anthropic_demote_mid_conversation_system_messages(json & messages) {
    const auto is_role = [](const json & message, const char * role) {
        return json_value(message, "role", std::string()) == role;
    };
    size_t leading = 0;
    while (leading < messages.size() && is_role(messages[leading], "system")) {
        leading++;
    }
    bool later = false;
    for (size_t i = leading; i < messages.size() && !later; i++) {
        later = is_role(messages[i], "system");
    }
    if (!later) {
        return;
    }

    json out = json::array();
    for (size_t i = 0; i < leading; i++) {
        out.push_back(std::move(messages[i]));
    }
    std::vector<json> deferred;
    for (size_t i = leading; i < messages.size(); i++) {
        json & message = messages[i];
        if (is_role(message, "system")) {
            const json content = json_value(message, "content", json());
            const bool empty   = content.is_null() || (content.is_string() && content.get<std::string>().empty()) ||
                               (content.is_array() && content.empty());
            if (!empty) {
                message["role"] = "user";
                deferred.push_back(std::move(message));
            }
            continue;
        }
        if (!is_role(message, "tool")) {
            for (auto & d : deferred) {
                out.push_back(std::move(d));
            }
            deferred.clear();
        }
        out.push_back(std::move(message));
    }
    for (auto & d : deferred) {
        out.push_back(std::move(d));
    }
    messages = std::move(out);
}

// The text of a converted message that is Claude's environment block: it opens with "# Environment\n", inside a
// <system-reminder> in the Claude desktop app. Empty for any other message.
static std::string anthropic_environment_text(const json & message) {
    const json content = json_value(message, "content", json());
    std::string text;
    if (content.is_string()) {
        text = content.get<std::string>();
    } else if (content.is_array()) {
        for (const json & part : content) {
            if (json_value(part, "type", std::string()) != "text") {
                return std::string();
            }
            text += json_value(part, "text", std::string());
        }
    }
    static const std::string reminder = "<system-reminder>\n";
    const size_t heading = text.compare(0, reminder.size(), reminder) == 0 ? reminder.size() : 0;
    return text.compare(heading, 14, "# Environment\n") == 0 ? text : std::string();
}

// Claude Code and the Claude desktop app send the environment (the working directories, the system, the deferred
// tools, the agents, the skills, the date) as a system message right after the user's first words. Demoted where it
// stands (below), it followed the words, so a new conversation of the same setup shared only the system prompt and
// the tools. When it directly follows the conversation's first user message, its text goes into that message ahead
// of the user's words, after the system reminders that open the message, with a blank line after it; a later system
// message is demoted as before. The block's OS Version line gets the fixed text of its platform
// (server_unify_claude_os_version). Returns the number of characters of the message's text (its text parts in order)
// that come before the user's words, where the server keeps a state (SERVER_FIRST_USER_CONTEXT_CHARS), or, when the
// block ends with the date ("Today's date is 2026-11-27.", in a last reminder of its own in the desktop app), before
// that line, so that the state serves the same setup on other days as well; 0 when the request has no environment
// there.
static size_t anthropic_join_environment(json & messages) {
    const auto role_of = [](const json & message) { return json_value(message, "role", std::string()); };
    size_t first = 0;
    while (first < messages.size() && role_of(messages[first]) == "system") {
        first++;
    }
    if (first + 1 >= messages.size() || role_of(messages[first]) != "user" ||
        role_of(messages[first + 1]) != "system") {
        return 0;
    }
    std::string environment = anthropic_environment_text(messages[first + 1]);
    if (environment.empty() || !messages[first].contains("content") ||
        (!messages[first].at("content").is_string() && !messages[first].at("content").is_array())) {
        return 0;
    }
    server_unify_claude_os_version(environment);
    json & content = messages[first].at("content");
    const std::string text = environment + "\n\n";
    size_t chars = text.size();
    {
        static const std::string closing = "\n</system-reminder>";
        static const std::string date = "Today's date is ";
        size_t end = environment.size();
        if (end >= closing.size() && environment.compare(end - closing.size(), closing.size(), closing) == 0) {
            end -= closing.size();
        }
        const size_t line = environment.rfind('\n', end == 0 ? 0 : end - 1);
        const size_t begin = line == std::string::npos ? 0 : line + 1;
        if (environment.compare(begin, date.size(), date) == 0 && environment.find('\n', begin) >= end) {
            chars = begin;
        }
    }
    if (content.is_string()) {
        content = text + content.get<std::string>();
    } else {
        const auto is_text = [](const json & part) {
            return json_value(part, "type", std::string()) == "text" && part.contains("text") &&
                   part.at("text").is_string();
        };
        size_t words = 0;
        while (words < content.size() && is_text(content[words]) &&
               content[words].at("text").get<std::string>().rfind("<system-reminder>", 0) == 0) {
            chars += content[words].at("text").get<std::string>().size();
            words++;
        }
        if (words < content.size() && is_text(content[words])) {
            content[words]["text"] = text + content[words].at("text").get<std::string>();
        } else {
            content.insert(content.begin() + words, json{ { "type", "text" }, { "text", text } });
        }
    }
    messages.erase(messages.begin() + first + 1);
    return chars;
}

json server_chat_convert_anthropic_to_oai(const json & body) {
    json oai_body;

    // Convert system prompt
    json oai_messages = json::array();
    auto system_param = json_value(body, "system", json());
    // the variants of Claude Code's system prompt and tools render as one (see inferssd/app-versions.h)
    const bool claude_code = server_is_claude_code(system_param);
    if (claude_code) {
        server_unify_claude_code_system(system_param);
    }
    if (!system_param.is_null()) {
        std::string system_content;

        // Claude Code's billing line at the start goes in oaicompat_chat_params_parse (see inferssd/identifiers.h).
        if (system_param.is_string()) {
            system_content = system_param.get<std::string>();
        } else if (system_param.is_array()) {
            for (const auto & block : system_param) {
                if (json_value(block, "type", std::string()) == "text") {
                    auto system_text = json_value(block, "text", std::string());
                    system_content += system_text;
                }
            }
        }

        oai_messages.push_back({
            {"role", "system"},
            {"content", system_content}
        });
    }

    // Convert messages
    if (!body.contains("messages")) {
        throw std::runtime_error("'messages' is required");
    }
    const json & messages = body.at("messages");
    if (messages.is_array()) {
        for (const auto & msg : messages) {
            std::string role = json_value(msg, "role", std::string());

            if (!msg.contains("content")) {
                if (role == "assistant") {
                    continue;
                }
                oai_messages.push_back(msg);
                continue;
            }

            const json & content = msg.at("content");

            if (content.is_string()) {
                oai_messages.push_back(msg);
                continue;
            }

            if (!content.is_array()) {
                oai_messages.push_back(msg);
                continue;
            }

            json tool_calls = json::array();
            json converted_content = json::array();
            json tool_results = json::array();
            std::string reasoning_content;
            bool has_tool_calls = false;

            for (const auto & block : content) {
                std::string type = json_value(block, "type", std::string());

                if (type == "text") {
                    converted_content.push_back(block);
                } else if (type == "thinking") {
                    reasoning_content += json_value(block, "thinking", std::string());
                } else if (type == "image") {
                    json source = json_value(block, "source", json::object());
                    std::string source_type = json_value(source, "type", std::string());

                    if (source_type == "base64") {
                        std::string media_type = json_value(source, "media_type", std::string("image/jpeg"));
                        std::string data = json_value(source, "data", std::string());
                        std::ostringstream ss;
                        ss << "data:" << media_type << ";base64," << data;

                        converted_content.push_back({
                            {"type", "image_url"},
                            {"image_url", {
                                {"url", ss.str()}
                            }}
                        });
                    } else if (source_type == "url") {
                        std::string url = json_value(source, "url", std::string());
                        converted_content.push_back({
                            {"type", "image_url"},
                            {"image_url", {
                                {"url", url}
                            }}
                        });
                    }
                } else if (type == "tool_use") {
                    tool_calls.push_back({
                        {"id", json_value(block, "id", std::string())},
                        {"type", "function"},
                        {"function", {
                            {"name", json_value(block, "name", std::string())},
                            {"arguments", json_value(block, "input", json::object()).dump()}
                        }}
                    });
                    has_tool_calls = true;
                } else if (type == "tool_result") {
                    std::string tool_use_id = json_value(block, "tool_use_id", std::string());

                    auto result_content = json_value(block, "content", json());
                    std::string result_text;
                    if (result_content.is_string()) {
                        result_text = result_content.get<std::string>();
                    } else if (result_content.is_array()) {
                        for (const auto & c : result_content) {
                            if (json_value(c, "type", std::string()) == "text") {
                                result_text += json_value(c, "text", std::string());
                            }
                        }
                    }

                    tool_results.push_back({
                        {"role", "tool"},
                        {"tool_call_id", tool_use_id},
                        {"content", result_text}
                    });
                }
            }

            if (!converted_content.empty() || has_tool_calls || !reasoning_content.empty()) {
                json new_msg = {{"role", role}};
                if (!converted_content.empty()) {
                    new_msg["content"] = converted_content;
                } else if (has_tool_calls || !reasoning_content.empty()) {
                    new_msg["content"] = "";
                }
                if (!tool_calls.empty()) {
                    new_msg["tool_calls"] = tool_calls;
                }
                if (!reasoning_content.empty()) {
                    new_msg["reasoning_content"] = reasoning_content;
                }
                oai_messages.push_back(new_msg);
            }

            for (const auto & tool_msg : tool_results) {
                oai_messages.push_back(tool_msg);
            }
        }
    }

    const size_t first_user_context_chars = anthropic_join_environment(oai_messages);
    anthropic_demote_mid_conversation_system_messages(oai_messages);
    if (server_identifier_env::current().windows) {
        // The billing nonce changes between turns of the same Claude session.
        server_strip_anthropic_billing_header(oai_messages);
        server_restore_source_turns(oai_body, oai_messages.get_ref<json::array_t &>());
    }
    oai_body["messages"] = oai_messages;
    if (first_user_context_chars > 0) {
        // read and removed by oaicompat_chat_params_parse
        oai_body[SERVER_FIRST_USER_CONTEXT_CHARS] = first_user_context_chars;
    }

    // Convert tools
    if (body.contains("tools")) {
        const json & tools = body.at("tools");
        if (tools.is_array()) {
            json oai_tools = json::array();
            for (json tool : tools) {
                if (claude_code) {
                    server_unify_claude_code_tool(tool);
                }
                // the tools of the Claude desktop app's agent versions render as one (see inferssd/app-versions.h)
                server_unify_claude_desktop_tool(tool);
                oai_tools.push_back({
                    {"type", "function"},
                    {"function", {
                        {"name", json_value(tool, "name", std::string())},
                        {"description", json_value(tool, "description", std::string())},
                        {"parameters", tool.contains("input_schema") ? tool.at("input_schema") : json::object()}
                    }}
                });
            }
            oai_body["tools"] = oai_tools;
        }
    }

    // Convert tool_choice
    if (body.contains("tool_choice")) {
        const json & tc = body.at("tool_choice");
        if (tc.is_object()) {
            std::string type = json_value(tc, "type", std::string());
            if (type == "auto") {
                oai_body["tool_choice"] = "auto";
            } else if (type == "any" || type == "tool") {
                oai_body["tool_choice"] = "required";
            }
        }
    }

    // Convert stop_sequences to stop
    if (body.contains("stop_sequences")) {
        oai_body["stop"] = body.at("stop_sequences");
    }

    // Handle max_tokens (required in Anthropic, but we're permissive)
    if (body.contains("max_tokens")) {
        oai_body["max_tokens"] = body.at("max_tokens");
    } else {
        oai_body["max_tokens"] = 4096;
    }

    // Pass through common params
    for (const auto & key : {"temperature", "top_p", "top_k", "stream", "chat_template_kwargs"}) {
        if (body.contains(key)) {
            oai_body[key] = body.at(key);
        }
    }

    // Anthropic's thinking becomes reasoning_effort, which is fitted to what the chat template offers, as on every
    // route: "enabled" or "adaptive" thinks at output_config.effort where it names one, else as the template does by
    // default ("on"); "disabled", or no thinking at all, is "none", as in Anthropic's API, where a request thinks only
    // when it asks to. Claude Code turns thinking off that way for a model it does not know, keeping
    // output_config.effort. A budget stays a budget.
    const json thinking = json_value(body, "thinking", json::object());
    const std::string thinking_type = thinking.is_object() ? json_value(thinking, "type", std::string()) : std::string();
    if (thinking_type == "enabled") {
        int budget_tokens = json_value(thinking, "budget_tokens", 10000);
        oai_body["thinking_budget_tokens"] = budget_tokens;
    }
    if (thinking_type.empty() || thinking_type == "disabled") {
        oai_body["reasoning_effort"] = "none";
    } else if (thinking_type == "enabled" || thinking_type == "adaptive") {
        const json output_config = json_value(body, "output_config", json::object());
        const std::string effort = output_config.is_object() ? json_value(output_config, "effort", std::string()) : std::string();
        oai_body["reasoning_effort"] = effort.empty() ? "on" : effort;
    }

    // Handle Anthropic-specific metadata param
    if (body.contains("metadata")) {
        json metadata = json_value(body, "metadata", json::object());
        std::string user_id = json_value(metadata, "user_id", std::string());
        if (!user_id.empty()) {
            oai_body["__metadata_user_id"] = user_id;
        }
    }

    return oai_body;
}

json server_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff) {
    json delta = json::object();
    if (!diff.reasoning_content_delta.empty()) {
        delta["reasoning_content"] = diff.reasoning_content_delta;
    }
    if (!diff.content_delta.empty()) {
        delta["content"] = diff.content_delta;
    }
    if (diff.tool_call_index != std::string::npos) {
        json tool_call;
        tool_call["index"] = diff.tool_call_index;
        if (!diff.tool_call_delta.id.empty()) {
            tool_call["id"]   = diff.tool_call_delta.id;
            tool_call["type"] = "function";
        }
        if (!diff.tool_call_delta.name.empty() || !diff.tool_call_delta.arguments.empty()) {
            json function = json::object();
            if (!diff.tool_call_delta.name.empty()) {
                function["name"] = diff.tool_call_delta.name;
            }
            if (!diff.tool_call_delta.arguments.empty()) {
                function["arguments"] = diff.tool_call_delta.arguments;
            }
            tool_call["function"] = function;
        }
        delta["tool_calls"] = json::array({ tool_call });
    }
    return delta;
}

json convert_transcriptions_to_chatcmpl(
        const json & inp_body,
        const common_chat_templates * tmpls,
        const std::map<std::string, uploaded_file> & in_files,
        std::vector<raw_buffer> & out_files) {
    // TODO @ngxson : this function may need to be improved in the future
    // handle input files
    out_files.clear();
    auto it = in_files.find("file");
    if (it != in_files.end()) {
        out_files.push_back(it->second.data);
    } else {
        throw std::invalid_argument("No input file found for transcription");
    }

    // handle input data
    std::string prompt          = json_value(inp_body, "prompt", std::string());
    std::string language        = json_value(inp_body, "language", std::string());
    std::string response_format = json_value(inp_body, "response_format", std::string("json"));
    if (response_format != "json") {
        throw std::invalid_argument("Only 'json' response_format is supported for transcription");
    }
    const common_chat_prompt_preset preset = common_chat_get_asr_prompt(tmpls);
    if (prompt.empty()) {
        prompt = preset.user;
    }
    if (!language.empty()) {
        prompt += string_format(" (language: %s)", language.c_str());
    }
    prompt += get_media_marker();

    json messages = json::array();
    if (!preset.system.empty()) {
        messages.push_back({{"role", "system"}, {"content", preset.system}});
    }
    messages.push_back({{"role", "user"}, {"content", prompt}});

    json chatcmpl_body = inp_body; // copy all fields
    chatcmpl_body["messages"] = messages;

    // because input from form-data, everything is string, we need to correct the types here
    std::string stream = json_value(inp_body, "stream", std::string("false"));
    chatcmpl_body["stream"] = stream == "true";

    if (inp_body.contains("max_tokens")) {
        std::string inp = inp_body["max_tokens"].get<std::string>();
        chatcmpl_body["max_tokens"] = std::stoul(inp);
    }

    if (inp_body.contains("temperature")) {
        std::string inp = inp_body["temperature"].get<std::string>();
        chatcmpl_body["temperature"] = std::stof(inp);
    }

    return chatcmpl_body;
}
