# Aggregated test binary. Each module's *_test.cpp source is listed here; every
# TEST_CASE is registered with ctest via doctest_discover_tests.
include(doctest)

add_executable(imagerr_tests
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
  # in the shared library), so capi_test can drive the engine through imagerr.h.
  ${CMAKE_SOURCE_DIR}/src/capi/imagerr.cpp
  capi/capi_test.cpp
  support/debug_dump_test.cpp
)
target_include_directories(imagerr_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(imagerr_tests PRIVATE doctest::doctest imagerr_core)

# Resolve the local HF snapshot dir for integration tests (empty -> tests skip).
# The diffusers-layout klein repo is the only model imagerr loads.
file(GLOB _imagerr_klein_snapshots
  "$ENV{HOME}/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/*")
set(IMAGERR_MODEL_DIR_KLEIN "")
if(_imagerr_klein_snapshots)
  list(GET _imagerr_klein_snapshots 0 IMAGERR_MODEL_DIR_KLEIN)
endif()

target_compile_definitions(imagerr_tests PRIVATE
  IMAGERR_REF_FIXTURES_DIR="${CMAKE_SOURCE_DIR}/reference/fixtures_klein4b"
  IMAGERR_MODEL_DIR_KLEIN="${IMAGERR_MODEL_DIR_KLEIN}")

doctest_discover_tests(imagerr_tests)
