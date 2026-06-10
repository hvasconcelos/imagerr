// C ABI: contract checks that need no model (error paths, ownership, version)
// plus a full generate through the ABI that self-skips without the model.
#include <doctest/doctest.h>

#include <cstring>
#include <fstream>
#include <string>

#include "capi/imagerr.h"
#include "support/reference.h"

TEST_CASE("capi: version and abi version") {
  CHECK(std::string(imagerr_version()) == "0.1.0");
  CHECK(imagerr_abi_version() == IMAGERR_ABI_VERSION);
}

TEST_CASE("capi: create with bad spec fails with a message") {
  char* err = nullptr;
  imagerr_engine* e = imagerr_engine_create("", nullptr, &err);
  CHECK(e == nullptr);
  REQUIRE(err != nullptr);
  imagerr_string_free(err);

  // A junk spec constructs (resolution happens on the worker) but never
  // becomes ready.
  err = nullptr;
  e = imagerr_engine_create("definitely not a model ##", nullptr, &err);
  REQUIRE(e != nullptr);
  CHECK(imagerr_engine_ready(e, &err) == 0);
  REQUIRE(err != nullptr);
  imagerr_string_free(err);
  imagerr_engine_free(e);
}

TEST_CASE("capi: generate validates arguments") {
  char* err = nullptr;
  unsigned char* pixels = nullptr;
  int w = 0, h = 0;
  CHECK(imagerr_generate(nullptr, "x", nullptr, nullptr, nullptr, &pixels, &w, &h, &err) != 0);
  REQUIRE(err != nullptr);
  imagerr_string_free(err);
}

TEST_CASE("capi: free functions accept NULL") {
  imagerr_string_free(nullptr);
  imagerr_pixels_free(nullptr);
  imagerr_engine_free(nullptr);
}

TEST_CASE("capi: end-to-end tiny generate (self-skips; slow)") {
  if (!imagerr::test::klein_model_ready()) return;
  const std::string dir = IMAGERR_MODEL_DIR_KLEIN;

  char* err = nullptr;
  imagerr_engine* e = imagerr_engine_create(dir.c_str(), nullptr, &err);
  REQUIRE(e != nullptr);
  REQUIRE(imagerr_engine_ready(e, &err) == 1);

  imagerr_gen_opts opts{};
  opts.width = 256;
  opts.height = 256;
  opts.steps = 1;  // smoke, not quality
  opts.seed = 0;

  int calls = 0;
  auto cb = [](int /*step*/, int /*total*/, void* user) {
    ++*static_cast<int*>(user);
    return 0;
  };

  unsigned char* pixels = nullptr;
  int w = 0, h = 0;
  const int rc = imagerr_generate(e, "a red cube", &opts, cb, &calls, &pixels, &w, &h, &err);
  if (rc != 0) {
    const std::string msg = err ? err : "no error message";
    imagerr_string_free(err);
    FAIL("imagerr_generate failed: " << msg);
  }
  REQUIRE(rc == 0);
  CHECK(w == 256);
  CHECK(h == 256);
  CHECK(calls == 1);
  REQUIRE(pixels != nullptr);
  imagerr_pixels_free(pixels);

  // Cancellation: callback returning non-zero aborts the job.
  auto cancel_cb = [](int, int, void*) { return 1; };
  err = nullptr;
  pixels = nullptr;
  CHECK(imagerr_generate(e, "a red cube", &opts, cancel_cb, nullptr, &pixels, &w, &h, &err) != 0);
  REQUIRE(err != nullptr);
  CHECK(std::string(err).find("cancel") != std::string::npos);
  imagerr_string_free(err);

  imagerr_engine_free(e);
}
