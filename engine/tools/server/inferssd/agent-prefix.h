// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nlohmann/json.hpp>
#include <string>

// Apply an installed, publisher-reviewed Windows agent profile to a native request. Without a matching
// profile the result is exactly the regular Responses or Messages conversion.
nlohmann::ordered_json server_agent_request(nlohmann::ordered_json request,
                                            bool                   anthropic,
                                            const std::string &    directory);
