cmake_minimum_required(VERSION 3.19...3.28)
project(InferSSD LANGUAGES C CXX)

# The sources are C++17: under C++20, std::filesystem::path::u8string() returns std::u8string.
# cxx_std_17 is only a minimum, so a compiler that defaults to C++20 (GCC 16) gets no -std flag.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Keep product build commands and output paths stable while the bundled engine
# retains its own source-relative layout and can also be built directly.
option(LLAMA_BUILD_COMMON "Build shared command-line support" ON)
option(LLAMA_BUILD_TOOLS "Build engine tools" ON)
option(LLAMA_BUILD_SERVER "Build the inference server" ON)
option(LLAMA_BUILD_TESTS "Build engine contract tests" ON)
option(LLAMA_BUILD_EXAMPLES "Build upstream examples" OFF)
option(LLAMA_TOOLS_INSTALL "Install the bundled engine tools" OFF)
option(LLAMA_TESTS_INSTALL "Install engine contract tests" OFF)
include(CTest)
add_subdirectory(engine)
