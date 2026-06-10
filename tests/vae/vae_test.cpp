// VAE: patchify round-trips (pure), decode/encode golden gates vs diffusers.
#include <doctest/doctest.h>

#include <fstream>

#include "core/config.h"
#include "core/weights.h"
#include "support/reference.h"
#include "vae/vae.h"

using namespace imagerr;
namespace mx = mlx::core;

TEST_CASE("vae: patchify/unpatchify round-trip and channel order") {
  // 1x1x4x4 ramp: patchify packs (c, ph, pw); patch (0,0) holds pixels
  // [(0,0),(0,1),(1,0),(1,1)] across the 4 channels.
  std::vector<float> data(16);
  for (int i = 0; i < 16; ++i) data[i] = static_cast<float>(i);
  mx::array z(data.data(), {1, 1, 4, 4});
  mx::array p = Vae::patchify(z);
  CHECK(p.shape() == mx::Shape{1, 4, 2, 2});
  mx::eval(p);
  mx::array pc = mx::contiguous(p);
  mx::eval(pc);
  const float* v = pc.data<float>();
  // channel 0 of patches = top-left pixel of each 2x2 block: 0, 2, 8, 10.
  CHECK(v[0] == 0.0f);
  CHECK(v[1] == 2.0f);
  CHECK(v[2] == 8.0f);
  CHECK(v[3] == 10.0f);
  // channel 1 = top-right pixels: 1, 3, 9, 11.
  CHECK(v[4] == 1.0f);

  mx::array back = Vae::unpatchify(p);
  imagerr::test::assert_close(back, z, 0.0f, 0.0f);
}

TEST_CASE("vae: decode matches diffusers (self-skips)") {
  if (!imagerr::test::klein_model_ready()) return;
  if (!imagerr::test::has_fixture("vae_decode.npy")) return;
  const std::string dir = IMAGERR_MODEL_DIR_KLEIN;

  auto cfg = PipelineConfig::from_dir(dir);
  LoadOptions opts;
  opts.cast_dtype = mx::float32;  // force_upcast
  Vae vae(cfg.vae, load_weights(dir + "/vae", opts));

  // Reconstruct the pre-decode latents the way the pipeline does: unpack the
  // final packed latents on the (16, 16) fixture grid, BN-denormalize,
  // unpatchify. (latents_unpacked.npy is the *decoder module* input, i.e.
  // post post_quant_conv — feeding it to decode() would apply pqc twice.)
  mx::array packed = mx::astype(imagerr::test::load_npy("latents_step3.npy"), mx::float32);
  const int side = 16;
  mx::array z = mx::transpose(
      mx::reshape(packed, {1, side, side, packed.shape()[2]}), {0, 3, 1, 2});
  z = Vae::unpatchify(vae.bn_denormalize(z));

  mx::array img = vae.decode(z);
  mx::eval(img);
  imagerr::test::assert_close(img, imagerr::test::load_npy("vae_decode.npy"), 3e-2f, 3e-2f);
}

TEST_CASE("vae: encode posterior mean matches diffusers (self-skips)") {
  if (!imagerr::test::klein_model_ready()) return;
  if (!imagerr::test::has_fixture("edit_ref_latents_mode.npy")) return;
  if (!imagerr::test::has_fixture("edit_vae_encode_input.npy")) return;
  const std::string dir = IMAGERR_MODEL_DIR_KLEIN;

  auto cfg = PipelineConfig::from_dir(dir);
  LoadOptions opts;
  opts.cast_dtype = mx::float32;
  Vae vae(cfg.vae, load_weights(dir + "/vae", opts));

  mx::array image = imagerr::test::load_npy("edit_vae_encode_input.npy");
  mx::array mean = vae.encode_mode(image);
  mx::eval(mean);
  // The torch reference encodes in bf16 (the pipeline's vae dtype) while this
  // engine encodes fp32 (force_upcast) — gate statistically like the other
  // deep stacks.
  imagerr::test::assert_stats(mean, imagerr::test::load_npy("edit_ref_latents_mode.npy"),
                              0.999f, 0.05f);
}
