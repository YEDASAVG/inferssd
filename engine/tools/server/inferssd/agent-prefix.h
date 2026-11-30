// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../server-common.h"
#include <string>

// Facts about the request's trusted Windows client and installed companion, independent of which
// prompt layout ultimately fits. A newer stock can still use its own declared tools in native layout.
struct server_agent_profile_options {
    bool exact_desktop_stock = false;
    bool declared_tools_only = false;
};

nlohmann::ordered_json server_agent_request(nlohmann::ordered_json request,
                                            bool                   anthropic,
                                            const std::string &    directory,
                                            server_agent_profile_options * options = nullptr);

json server_agent_native_request(const json & request, bool anthropic, bool declared_tools_only);

json server_agent_chat_params(const json & request, bool anthropic, const std::string & directory,
                              const server_chat_params & opt, std::vector<raw_buffer> & files, bool & profiled,
                              const std::function<bool(const json &, const json &, bool declared_tools_only)> & choose = {});
