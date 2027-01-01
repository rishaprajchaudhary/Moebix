cmake_minimum_required(VERSION 3.16)
project(ext_loop_moe_engine C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---------------------------------------------------------------------------
# Backend options. The engine auto-detects CUDA/Metal/Vulkan at runtime;
# enabling a backend here compiles it in. Keep GGML_OPENMP OFF on MSYS2/UCRT64
# unless libgomp is installed.
# ---------------------------------------------------------------------------
option(GGML_CUDA       "Build the ggml CUDA backend (needs CUDA toolkit)" OFF)
option(GGML_VULKAN     "Build the ggml Vulkan backend"                    OFF)
option(GGML_METAL      "Build the ggml Metal backend (macOS only)"        OFF)
option(GGML_HIP        "Build the ggml HIP/ROCm backend"                  OFF)
option(GGML_SYCL       "Build the ggml SYCL backend"                      OFF)
option(GGML_BACKEND_DL "Build ggml backends as dynamic plugins"           OFF)
option(GGML_OPENMP     "ggml OpenMP threading (requires libgomp runtime)" OFF)
option(GGML_BUILD_TESTS    "Build ggml tests" OFF)
option(GGML_BUILD_EXAMPLES "Build ggml examples" OFF)
set(EXT_LOOP_LLAMA_CPP_DIR "" CACHE PATH "Optional path to prebuilt llama.cpp dir (links ggml.dll + ggml-base.dll + ggml-cuda.dll)")

if(NOT EXT_LOOP_LLAMA_CPP_DIR)
    add_subdirectory(third_party/ggml)
endif()

file(GLOB_RECURSE ENGINE_SOURCES CONFIGURE_DEPENDS engine/src/*.cpp)

add_executable(ext_loop_engine ${ENGINE_SOURCES})
set_target_properties(ext_loop_engine PROPERTIES OUTPUT_NAME ext_loop_moe_engine)

target_include_directories(ext_loop_engine PRIVATE
    engine/include
    third_party/ggml/include)

target_compile_options(ext_loop_engine PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-O3 -fno-semantic-interposition -funroll-loops>
    $<$<CXX_COMPILER_ID:MSVC>:/O2>)

if(EXT_LOOP_LLAMA_CPP_DIR)
    message(STATUS "Linking against prebuilt llama.cpp GGML DLLs in: ${EXT_LOOP_LLAMA_CPP_DIR}")
    target_compile_definitions(ext_loop_engine PRIVATE
        EXT_LOOP_USE_DYNAMIC_GGML=1
        EXT_LOOP_BACKEND_SEARCH_DIR="${EXT_LOOP_LLAMA_CPP_DIR}")
    target_link_libraries(ext_loop_engine PRIVATE
        "${EXT_LOOP_LLAMA_CPP_DIR}/ggml.dll"
        "${EXT_LOOP_LLAMA_CPP_DIR}/ggml-base.dll")
    if(WIN32)
        add_custom_command(TARGET ext_loop_engine POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${EXT_LOOP_LLAMA_CPP_DIR}/ggml.dll"
                "${EXT_LOOP_LLAMA_CPP_DIR}/ggml-base.dll"
                "${EXT_LOOP_LLAMA_CPP_DIR}/libomp.dll"
                "$<TARGET_FILE_DIR:ext_loop_engine>"
            COMMENT "Copying ggml.dll, ggml-base.dll, and libomp.dll alongside ext_loop_moe_engine.exe")
    endif()
else()
    target_link_libraries(ext_loop_engine PRIVATE ggml)
endif()

if(WIN32)
    target_link_libraries(ext_loop_engine PRIVATE ws2_32)
endif()

if(MSVC)
    target_compile_definitions(ext_loop_engine PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()

if(GGML_CUDA AND WIN32)
    target_link_options(ext_loop_engine PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/STACK:16777216>)
endif()

install(TARGETS ext_loop_engine RUNTIME DESTINATION bin)
