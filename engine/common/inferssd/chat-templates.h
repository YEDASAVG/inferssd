// SPDX-License-Identifier: MIT
#pragma once
#include "../chat.h"
#include "../chat-auto-parser.h"
#include <functional>
#include <optional>

namespace inferssd { namespace chat {
using json = nlohmann::ordered_json;
// Borrow the existing common helpers; no renderer/iterator copies or state.
using render = std::string (*)(const common_chat_template &, const autoparser::generation_params &,
    const std::optional<json> &, const std::optional<json> &, const std::optional<json> &,
    std::vector<llama_tokenize_input_span> *);
using for_each = void (*)(const json &, const std::function<void(const json &)> &);
using for_each_parameter = void (*)(const json &,
    const std::function<void(const std::string &, const json &, bool)> &);
struct services { render apply; for_each functions; for_each_parameter parameters; };
// Build an optional variant of the loaded GGUF tool template. Other callers retain the native template.
std::unique_ptr<common_chat_template> windows_agent_tool_template(const common_chat_template & native);
json compact_parameter_schema(const json & schema);
void configure_muse_caps(common_chat_template *, common_chat_template *);
// Template variables that keep a sent assistant message rendering the same whatever follows it; set before the
// launch's and the request's own kwargs, which override them.
void keep_history_stable(const std::string & source, json & extra_context);
common_chat_params deepseek(const common_chat_template &, const autoparser::generation_params &,
    bool v41, services);
common_chat_params muse(const common_chat_template &, const autoparser::generation_params &, services);
}} // namespace inferssd::chat
