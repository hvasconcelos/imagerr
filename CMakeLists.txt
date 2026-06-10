cmake_minimum_required(VERSION 3.24)
project(imagerr LANGUAGES CXX)

# --- Global build settings ---------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(NOT APPLE)
  message(FATAL_ERROR "imagerr targets Apple Silicon (MLX Metal backend) only.")
endif()

include(cmake/Dependencies.cmake)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

find_package(Threads REQUIRED)

# --- Build options -----------------------------------------------------------
# The product is libimagerr (the C ABI). The HTTP server and CLI are QA
# harnesses on the same engine, built by default for development/CI but excluded
# from the released library artifact.
option(IMAGERR_BUILD_SERVER "Build the OpenAI Images HTTP server harness" ON)
option(IMAGERR_BUILD_CLI "Build the CLI harness" ON)
option(IMAGERR_BUILD_SHARED "Build the libimagerr shared library (the product)" ON)
option(IMAGERR_ENABLE_HF_DOWNLOAD "Enable HuggingFace model download via libcurl" ON)
option(IMAGERR_ENABLE_SANITIZERS "Build core + tests with AddressSanitizer + UBSan" OFF)
if(IMAGERR_ENABLE_SANITIZERS)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

# --- Engine core (the library; lean — no HTTP) -------------------------------
# Static library holding the pipeline modules (core/, tokenizer/, text/, model/,
# vae/, scheduler/, image/, runtime/). The C ABI (src/capi) is compiled into the
# shared library and the test binary directly. Sources are added per milestone;
# every commit keeps this list building.
add_library(imagerr_core STATIC
  src/core/version.cpp
  src/core/config.cpp
  src/core/env.cpp
  src/core/logging.cpp
  src/core/weights.cpp
  src/core/model_source.cpp
  src/tokenizer/bpe.cpp
  src/tokenizer/tokenizer.cpp
  src/scheduler/flow_match.cpp
  src/text/qwen3_encoder.cpp
  src/model/rope4d.cpp
  src/model/dit.cpp
  src/vae/vae.cpp
  src/image/image_io.cpp
  src/runtime/pipeline.cpp
  src/runtime/engine.cpp
)
target_include_directories(imagerr_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
# stb headers are used only inside src/image/image_io.cpp, so they stay a
# PRIVATE include (never part of the public surface).
target_include_directories(imagerr_core PRIVATE ${stb_SOURCE_DIR})
target_link_libraries(imagerr_core PUBLIC mlx nlohmann_json::nlohmann_json Threads::Threads spdlog::spdlog)
target_compile_features(imagerr_core PUBLIC cxx_std_17)
# Position-independent so it can be folded into the shared library / bindings.
set_target_properties(imagerr_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(IMAGERR_ENABLE_HF_DOWNLOAD)
  find_package(CURL REQUIRED)  # system libcurl (macOS SDK): HuggingFace model downloads
  target_sources(imagerr_core PRIVATE src/core/hf_download.cpp)
  target_link_libraries(imagerr_core PRIVATE CURL::libcurl)  # client-only; no curl types in public headers
  target_compile_definitions(imagerr_core PRIVATE IMAGERR_ENABLE_HF_DOWNLOAD=1)
endif()

# --- libimagerr: the product (shared library exposing only the C ABI) --------
# Enabled once src/capi/imagerr.cpp lands (M8); gated on the source existing so
# earlier milestones build cleanly.
if(IMAGERR_BUILD_SHARED AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/capi/imagerr.cpp)
  add_library(imagerr_shared SHARED src/capi/imagerr.cpp)
  target_link_libraries(imagerr_shared PRIVATE imagerr_core)
  set_target_properties(imagerr_shared PROPERTIES
    OUTPUT_NAME imagerr
    VERSION 0.1.0
    SOVERSION 0)
  target_include_directories(imagerr_shared PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/capi>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

  install(TARGETS imagerr_shared LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(FILES src/capi/imagerr.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  configure_file(cmake/imagerr.pc.in
    ${CMAKE_CURRENT_BINARY_DIR}/imagerr.pc @ONLY)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/imagerr.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
endif()

# --- Server harness (cpp-httplib; not part of the product library) -----------
if(IMAGERR_BUILD_SERVER AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/apps/imagerr_server.cpp)
  add_executable(imagerr apps/imagerr_server.cpp)
  target_link_libraries(imagerr PRIVATE imagerr_core httplib::httplib)
endif()

# --- CLI harness (generate / edit / dump-weights) -----------------------------
if(IMAGERR_BUILD_CLI AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/apps/imagerr_cli.cpp)
  add_executable(imagerr-cli apps/imagerr_cli.cpp)
  target_link_libraries(imagerr-cli PRIVATE imagerr_core)
endif()

# --- Tests -------------------------------------------------------------------
enable_testing()
add_subdirectory(tests)
