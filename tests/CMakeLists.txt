# Aggregated test binary. Each module's *_test.cpp source is listed here; every
# TEST_CASE is registered with ctest via doctest_discover_tests.
include(doctest)

add_executable(pictor_tests
  doctest_main.cpp
  smoke_test.cpp
  core/config_test.cpp
  core/weights_test.cpp
  core/model_source_test.cpp
  core/hf_download_test.cpp
  core/quantize_test.cpp
  tokenizer/tokenizer_test.cpp
  scheduler/flow_match_test.cpp
  text/qwen3_encoder_test.cpp
  model/dit_test.cpp
  vae/vae_test.cpp
  runtime/pipeline_test.cpp
  # The C ABI is compiled directly into the test binary (it is otherwise only
  # in the shared library), so capi_test can drive the engine through pictor.h.
  ${CMAKE_SOURCE_DIR}/src/capi/pictor.cpp
  capi/capi_test.cpp
  support/debug_dump_test.cpp
)
target_include_directories(pictor_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pictor_tests PRIVATE doctest::doctest pictor_core)

# Resolve the local HF snapshot dir for integration tests (empty -> tests skip).
# The diffusers-layout klein repo is the only model pictor loads.
file(GLOB _pictor_klein_snapshots
  "$ENV{HOME}/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/*")
set(PICTOR_MODEL_DIR_KLEIN "")
if(_pictor_klein_snapshots)
  list(GET _pictor_klein_snapshots 0 PICTOR_MODEL_DIR_KLEIN)
endif()

target_compile_definitions(pictor_tests PRIVATE
  PICTOR_REF_FIXTURES_DIR="${CMAKE_SOURCE_DIR}/reference/fixtures_klein4b"
  PICTOR_MODEL_DIR_KLEIN="${PICTOR_MODEL_DIR_KLEIN}")

doctest_discover_tests(pictor_tests)
