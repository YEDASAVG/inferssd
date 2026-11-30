// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../server-common.h"
#include <string>

// Apply an installed, publisher-reviewed Windows agent profile to a native request. Without a matching
// profile the result is exactly the regular Responses or Messages conversion.
nlohmann::ordered_json server_agent_request(nlohmann::ordered_json request,
                                            bool                   anthropic,
                                            const std::string &    directory,
                                            bool *                 verify_desktop_stock = nullptr);

json server_agent_chat_params(const json & request, bool anthropic, const std::string & directory,
                              const server_chat_params & opt, std::vector<raw_buffer> & files, bool & profiled,
                              const std::function<bool(const json &, const json &)> & choose = {});
