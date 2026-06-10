// Flux2 DiT: staged golden gates — rope4d first (the classic silent failure),
// then temb, per-block outputs, and the full step-0 velocity.
#include <doctest/doctest.h>

#include <fstream>

#include "core/config.h"
#include "core/weights.h"
#include "model/dit.h"
#include "model/rope4d.h"
#include "support/reference.h"

using namespace imagerr;
namespace mx = mlx::core;

namespace {
bool fixtures_ready() { return imagerr::test::has_fixture("dit_out_step0.npy"); }
bool model_ready() { return imagerr::test::klein_model_ready(); }

// txt/img ids fixtures are (B, S, 4); the rope builder wants (S, 4).
mx::array load_ids(const std::string& name) {
  mx::array ids = imagerr::test::load_npy(name);
  if (ids.ndim() == 3) {
    ids = mx::squeeze(mx::slice(ids, {0, 0, 0}, {1, ids.shape()[1], ids.shape()[2]}), 0);
  }
  return mx::astype(ids, mx::int32);
}
}  // namespace

TEST_CASE("rope4d: cos/sin tables match diffusers (self-skips)") {
  if (!fixtures_ready()) return;
  if (!imagerr::test::has_fixture("rope_cos.npy")) return;

  // The hooked Flux2PosEmbed call covers the image ids (or txt — shape tells).
  mx::array expected_cos = imagerr::test::load_npy("rope_cos.npy");
  mx::array img_ids = load_ids("img_ids.npy");
  mx::array txt_ids = load_ids("txt_ids.npy");
  mx::array ids = expected_cos.shape()[0] == img_ids.shape()[0] ? img_ids : txt_ids;

  auto [cos, sin] = rope4d_cos_sin(ids, {32, 32, 32, 32}, 2000.0f);
  imagerr::test::assert_close(cos, expected_cos, 1e-4f, 1e-4f);
  imagerr::test::assert_close(sin, imagerr::test::load_npy("rope_sin.npy"), 1e-4f, 1e-4f);
}

TEST_CASE("dit: temb, blocks and step-0 velocity match diffusers (self-skips)") {
  if (!fixtures_ready() || !model_ready()) return;

  const std::string dir = IMAGERR_MODEL_DIR_KLEIN;
  auto cfg = PipelineConfig::from_dir(dir);
  Flux2Dit dit(cfg.transformer, load_weights(dir + "/transformer"));

  mx::array hidden = imagerr::test::load_npy("init_latents.npy");
  mx::array text_emb = imagerr::test::load_npy("text_emb.npy");
  mx::array txt_ids = load_ids("txt_ids.npy");
  mx::array img_ids = load_ids("img_ids.npy");

  // timestep_step0.npy is the transformer's kwarg, which the pipeline already
  // divided by 1000 (sigma_0 = 1.0) — pass it through as-is.
  mx::array t0 = mx::astype(imagerr::test::load_npy("timestep_step0.npy"), mx::float32);
  mx::eval(t0);
  const float timestep_over_1000 = t0.item<float>();

  Flux2Dit::Trace trace;
  mx::array out = dit.forward(hidden, text_emb, timestep_over_1000, txt_ids, img_ids, &trace);
  mx::eval(out);

  // temb: one small MLP — tight elementwise gate (measured max 0.008).
  imagerr::test::assert_close(trace.temb, imagerr::test::load_npy("temb.npy"), 2e-2f, 2e-2f);

  // Per-block outputs: statistical gates (attention-sink outliers reach |x| in
  // the thousands where bf16 ulps defeat elementwise tolerances). Measured
  // baselines: corr 0.9999+, nmae 0.004-0.012.
  imagerr::test::assert_stats(trace.double_img[0],
                              imagerr::test::load_npy("double0_out1.npy"), 0.999f, 0.05f);
  imagerr::test::assert_stats(trace.double_txt[0],
                              imagerr::test::load_npy("double0_out0.npy"), 0.999f, 0.05f);
  imagerr::test::assert_stats(trace.double_img[4],
                              imagerr::test::load_npy("double4_out1.npy"), 0.999f, 0.05f);
  imagerr::test::assert_stats(trace.single[0], imagerr::test::load_npy("single0_out0.npy"),
                              0.999f, 0.05f);
  imagerr::test::assert_stats(trace.single[19], imagerr::test::load_npy("single19_out0.npy"),
                              0.995f, 0.08f);

  // The full velocity prediction for step 0 (measured corr 0.99997, nmae 0.006).
  imagerr::test::assert_stats(out, imagerr::test::load_npy("dit_out_step0.npy"), 0.999f, 0.05f);
}
