add_executable(inferssd-clipstral
    clipstral-main.cpp
    clipstral-media.cpp
    clipstral-model.cpp
    clipstral-tokenizer.cpp
)
target_compile_features(inferssd-clipstral PRIVATE cxx_std_17)
target_include_directories(inferssd-clipstral PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(inferssd-clipstral PRIVATE ggml Threads::Threads)

if(APPLE)
    target_sources(inferssd-clipstral PRIVATE clipstral-media-mac.mm)
    set_source_files_properties(clipstral-media-mac.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
    target_link_libraries(inferssd-clipstral PRIVATE
        "-framework Foundation" "-framework CoreFoundation" "-framework CoreGraphics"
        "-framework ImageIO" "-framework AVFoundation" "-framework CoreMedia" "-framework CoreVideo")
elseif(WIN32)
    target_sources(inferssd-clipstral PRIVATE clipstral-media-win.cpp)
    target_compile_definitions(inferssd-clipstral PRIVATE NOMINMAX)
    target_link_libraries(inferssd-clipstral PRIVATE windowscodecs ole32 mfplat mfreadwrite mfuuid propsys)
endif()

install(TARGETS inferssd-clipstral RUNTIME)

if(LLAMA_BUILD_TESTS AND TARGET inferssd-ci-tests)
    add_test(NAME clipstral_protocol COMMAND inferssd-clipstral --protocol)
    set_tests_properties(clipstral_protocol PROPERTIES PASS_REGULAR_EXPRESSION "inferssd-clipstral/1")
    inferssd_ci_test(inferssd-clipstral clipstral_protocol)
endif()
