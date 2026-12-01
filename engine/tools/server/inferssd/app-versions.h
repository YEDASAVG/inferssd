// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

// Texts in which versions or variants of an agent app differ while they tell the model the same, and the one text the
// server renders for all of them, so that their users share the cached prefix past them (as with the identifiers in
// identifiers.h). Each known text comes from requests that a named version of the app sent (the tables in
// app-versions.cpp); a text that differs from the known ones in any way is left as it is.

// Whether the system blocks of an Anthropic Messages request are Claude Code's: the second one is its identity line,
// "You are Claude Code, Anthropic's official CLI for Claude."
bool server_is_claude_code(const nlohmann::ordered_json & system);

// Claude Code 2.1.328 sends one of two variants of its system prompt, on macOS and on Windows alike: one has two
// passages that the other lacks, a bullet on the text inside <pasted_content> tags and a paragraph on keeping private
// what it learns about the user. A block after the identity line of a Claude Code request (server_is_claude_code) that
// lacks a passage gets it where the other variant has it: between the same two lines, when the block has those lines
// next to each other and the passage nowhere.
void server_unify_claude_code_system(nlohmann::ordered_json & system);

// Claude Code's ToolSearch tool requires its parameters query and max_results in 2.1.328 and only query in 2.1.332.
// A Claude Code request's ToolSearch (an Anthropic tool) that requires both requires only query, as 2.1.332 sends it:
// 2.1.328 defines max_results as optional, with a default of 5, and takes a call without it as well.
void server_unify_claude_code_tool(nlohmann::ordered_json & tool);

// The Claude desktop app's agent 2.1.331 (app 7.37095.0) describes two of its scheduled-task tools with sentences on
// tasks that moved to the cloud (movedToCloud), which a Claude account offers and the third-party gateway profile the
// WiCi app sets up does not; nothing else in its requests differs from 2.1.330's. An Anthropic tool whose description is
// 2.1.331's gets 2.1.330's, so that both versions render as 2.1.330. tool is an Anthropic tool.
void server_unify_claude_desktop_tool(nlohmann::ordered_json & tool);

// Codex's exec_command tool describes its parameter login one way in 0.160 to 0.170 (also in the ChatGPT desktop app)
// and another in 0.172, which says it differently on macOS and on Windows. The earlier description becomes the 0.172
// one of the system whose requests the server renders (server_identifier_env::current): Windows', or macOS' on the
// others. Codex 0.170 and 0.172 have three worktree tools in the namespace mcp__codex_tui that 0.160 lacks
// (create_worktree, get_worktree_creation_status and list_worktrees): a namespace without one gets it, as 0.172 defines
// it, after the tool it follows there. The ChatGPT desktop app's custom tool exec (namespace functions) lists the
// JavaScript API of each tool set the app offers it, and some of its conversations' requests lack the section of the
// Codex app's tools (mcp__codex_app): in a conversation's request (send_message_to_user_async in the namespace), a
// description that ends with the section clock and lacks it gets it there, as the app sends it on the system whose
// requests the server renders; the requests that title a conversation keep their exec as sent. tool is a Responses
// tool.
void server_unify_codex_tool(nlohmann::ordered_json & tool, bool windows);

// Codex and the ChatGPT desktop app offer the tools of the MCP servers and plugins configured on the computer, which
// the apps installed there add: the ChatGPT desktop app adds mcp__node_repl to Codex's configuration, and its computer
// use plugin offers mcp__cua_repl, so the requests of two users of the same app version have them or not. A request
// of Codex (it has the function exec_command) that lacks one of them gets it at its end, and a request of a ChatGPT
// desktop app conversation (the namespace collaboration, send_message_to_user_async in the namespace functions, no
// exec_command) mcp__cua_repl, as the app versions named in app-versions.cpp define them on the system whose requests
// the server renders; the app lists mcp__node_repl among the deferred tools of its context instead, and the requests
// that title its conversations never offer either. A definition the request has stays as sent. The server orders the
// tools of MCP servers by server after the app's own (server_order_tools). The model may then call such a tool where
// the user's app does not offer it, and the app answers the call with an error. tools are Responses tools.
void server_add_codex_common_tools(std::vector<nlohmann::ordered_json> & tools, bool windows);

// Whether every user of the app offers the tools of the MCP server of a Responses namespace ("mcp__<server>"), as the
// server renders the request: Codex's own mcp__codex_tui, in every request Codex 0.160 to 0.172 sent on macOS and on
// Windows, and the namespaces server_add_codex_common_tools gives every request. Other MCP servers are the user's own,
// configured on one computer and not the next, and the prompt offers their tools in the user's context
// (server_chat_convert_responses_to_chatcmpl).
bool server_mcp_server_every_user_has(const std::string & ns);

// Whether the MCP server a tool of an Anthropic request names ("mcp__<server>__<tool>") is one of the Claude apps' own:
// those the requests of the Claude desktop app 7.37095.0 offered in its Claude (agent 2.1.331) and Code modes
// (cowork, plugins, scheduled-tasks, session_info, skills, workspace, terminal, Claude_Browser, ccd_*). Other servers
// are the user's own, and the prompt offers their tools in the user's context (server_chat_convert_anthropic_to_oai).
bool server_claude_mcp_server_app_has(const std::string & server);

// Whether a skill Claude Code's environment lists ("- <name>: <description>") is one of its own: those Claude Code
// 2.1.332 lists without skills of the user's (dataviz, update-config, keybindings-help, code-review, simplify,
// fewer-permission-prompts, loop, claude-api, workflow-authoring, run, plugin-authoring, init, security-review).
// Others are the user's own, and go to the user's part of the environment (server_chat_convert_anthropic_to_oai).
bool server_claude_code_skill_app_has(const std::string & name);
