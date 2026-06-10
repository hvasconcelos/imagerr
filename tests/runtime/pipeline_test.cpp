// End-to-end pipeline gates: position-id builders (pure) + the fixture-noise
// denoise trajectory vs diffusers per-step latents.
#include <doctest/doctest.h>

#include <fstream>

#include "runtime/pipeline.h"
#include "support/reference.h"

using namespace imagerr;
namespace mx = mlx::core;

TEST_CASE("pipeline: position id builders") {
  mx::array lat = latent_ids(2, 3);
  CHECK(lat.shape() == mx::Shape{6, 4});
  mx::eval(lat);
  mx::array latc = mx::contiguous(lat);
  mx::eval(latc);
  const int32_t* v = latc.data<int32_t>();
  // Row-major (h, w): rows are (0,h,w,0).
  CHECK(v[0] == 0); CHECK(v[1] == 0); CHECK(v[2] == 0); CHECK(v[3] == 0);
  CHECK(v[5] == 0); CHECK(v[6] == 1);              // (0,0,1,0)
  CHECK(v[4 * 3 + 1] == 1); CHECK(v[4 * 3 + 2] == 0);  // (0,1,0,0)

  mx::array txt = text_ids(4);
  mx::eval(txt);
  mx::array txtc = mx::contiguous(txt);
  mx::eval(txtc);
  const int32_t* t = txtc.data<int32_t>();
  CHECK(t[3] == 0);
  CHECK(t[7] == 1);  // l increments
  CHECK(t[4] == 0);  // t stays 0

  mx::array ref = reference_ids(2, 2, 0);
  mx::array refc = mx::contiguous(ref);
  mx::eval(refc);
  CHECK(refc.data<int32_t>()[0] == 10);  // t = 10*(i+1)
  mx::array ref2c = mx::contiguous(reference_ids(2, 2, 1));
  mx::eval(ref2c);
  CHECK(ref2c.data<int32_t>()[0] == 20);
}

TEST_CASE("pipeline: ids match the diffusers fixtures (self-skips)") {
  if (!std::ifstream(imagerr::test::ref_path("img_ids.npy")).good()) return;

  mx::array expected_img = imagerr::test::load_npy("img_ids.npy");
  if (expected_img.ndim() == 3) {
    expected_img = mx::squeeze(
        mx::slice(expected_img, {0, 0, 0},
                  {1, expected_img.shape()[1], expected_img.shape()[2]}), 0);
  }
  const int S = expected_img.shape()[0];
  const int side = static_cast<int>(std::round(std::sqrt(static_cast<double>(S))));
  REQUIRE(side * side == S);  // the text->image fixture grid is square
  imagerr::test::assert_close(mx::astype(latent_ids(side, side), mx::float32),
                              mx::astype(expected_img, mx::float32), 0.0f, 0.0f);

  mx::array expected_txt = imagerr::test::load_npy("txt_ids.npy");
  if (expected_txt.ndim() == 3) {
    expected_txt = mx::squeeze(
        mx::slice(expected_txt, {0, 0, 0},
                  {1, expected_txt.shape()[1], expected_txt.shape()[2]}), 0);
  }
  imagerr::test::assert_close(mx::astype(text_ids(expected_txt.shape()[0]), mx::float32),
                              mx::astype(expected_txt, mx::float32), 0.0f, 0.0f);
}

TEST_CASE("pipeline: fixture-noise trajectory matches diffusers (self-skips)") {
  const std::string dir = IMAGERR_MODEL_DIR_KLEIN;
  if (dir.empty()) return;
  if (!std::ifstream(dir + "/transformer/diffusion_pytorch_model.safetensors").good()) return;
  if (!std::ifstream(imagerr::test::ref_path("latents_step3.npy")).good()) return;
  if (!std::ifstream(dir + "/text_encoder/model-00002-of-00002.safetensors").good()) return;

  Pipeline pipe = Pipeline::load(dir);

  mx::array init = imagerr::test::load_npy("init_latents.npy");
  const int S = init.shape()[1];
  const int side = static_cast<int>(std::round(std::sqrt(static_cast<double>(S))));
  REQUIRE(side * side == S);

  mx::array text_emb = imagerr::test::load_npy("text_emb.npy");

  GenerateOptions opts;
  opts.steps = 4;
  opts.init_latents = init;

  mx::array latents = pipe.denoise(text_emb, side, side, opts, {}, {});
  mx::eval(latents);

  // Per-step error grows with bf16 accumulation; gate the final state.
  imagerr::test::assert_close(latents, imagerr::test::load_npy("latents_step3.npy"), 1e-1f,
                              1e-1f);
}
