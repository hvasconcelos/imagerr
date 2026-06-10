// Model-spec resolution: pure helpers (no network).
#include <doctest/doctest.h>

#include "core/model_source.h"

using namespace imagerr;

TEST_CASE("model_source: repo id shape detection") {
  CHECK(looks_like_repo_id("black-forest-labs/FLUX.2-klein-4B"));
  CHECK(looks_like_repo_id("org/name-with_dots.1"));
  CHECK(!looks_like_repo_id(""));
  CHECK(!looks_like_repo_id("no-slash"));
  CHECK(!looks_like_repo_id("a/b/c"));
  CHECK(!looks_like_repo_id("/leading"));
  CHECK(!looks_like_repo_id("trailing/"));
  CHECK(!looks_like_repo_id("bad/cha rs"));
  CHECK(!looks_like_repo_id("/tmp"));  // existing path, not a repo id
}

TEST_CASE("model_source: is_model_dir wants model_index.json") {
  CHECK(!is_model_dir("/tmp"));
  CHECK(!is_model_dir("/nonexistent-imagerr-test"));
  const std::string dir = IMAGERR_MODEL_DIR_KLEIN;
  if (!dir.empty()) CHECK(is_model_dir(dir));
}

TEST_CASE("model_source: resolve_model_dir rejects junk") {
  CHECK_THROWS_AS(resolve_model_dir("definitely not a model ##"), std::runtime_error);
}
