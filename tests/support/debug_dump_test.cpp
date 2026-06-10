// Debug stage dump (developer tool, opt-in): IMAGERR_DEBUG_DUMP=/some/dir
// writes the C++ engine's stage outputs as .npy next to the diffusers
// fixtures so divergences can be analyzed offline (numpy) instead of through
// first-divergence assertions. Skipped unless the env var is set.
#include <doctest/doctest.h>

#include <cstdlib>
#include <string>

#include "core/config.h"
#include "core/weights.h"
#include "model/dit.h"
#include "runtime/pipeline.h"
#include "support/reference.h"
#include "text/qwen3_encoder.h"
#include "vae/vae.h"

using namespace imagerr;
namespace mx = mlx::core;

TEST_CASE("debug: dump cpp stage outputs (opt-in via IMAGERR_DEBUG_DUMP)") {
  const char* out_dir = std::getenv("IMAGERR_DEBUG_DUMP");
  if (!out_dir || !*out_dir) return;
  if (!imagerr::test::klein_model_ready()) return;
  if (!imagerr::test::has_fixture("chat_ids.npy")) return;
  const std::string dir = IMAGERR_MODEL_DIR_KLEIN;
  const std::string out(out_dir);

  auto cfg = PipelineConfig::from_dir(dir);

  // Text encoder taps.
  {
    Qwen3Encoder enc(cfg.text_encoder, load_weights(dir + "/text_encoder"));
    auto ids = imagerr::test::load_token_ids("chat_ids.npy");
    int n_real = static_cast<int>(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] == 151643) {
        n_real = static_cast<int>(i);
        break;
      }
    }
    auto tapped = enc.hidden_states(ids, n_real, {9, 18, 27});
    mx::save(out + "/cpp_text_h9.npy", mx::astype(tapped[0], mx::float32));
    mx::save(out + "/cpp_text_h18.npy", mx::astype(tapped[1], mx::float32));
    mx::save(out + "/cpp_text_h27.npy", mx::astype(tapped[2], mx::float32));
    mx::array emb = enc.encode(ids, n_real);
    mx::save(out + "/cpp_text_emb.npy", mx::astype(emb, mx::float32));
  }

  // DiT step-0 trace (with the *fixture* text embedding, isolating the DiT).
  {
    Flux2Dit dit(cfg.transformer, load_weights(dir + "/transformer"));
    mx::array hidden = imagerr::test::load_npy("init_latents.npy");
    mx::array text_emb = imagerr::test::load_npy("text_emb.npy");
    mx::array txt_ids = mx::astype(
        mx::squeeze(imagerr::test::load_npy("txt_ids.npy"), 0), mx::int32);
    mx::array img_ids = mx::astype(
        mx::squeeze(imagerr::test::load_npy("img_ids.npy"), 0), mx::int32);
    // timestep_step0.npy is already the /1000 value the transformer receives.
    mx::array t0 = mx::astype(imagerr::test::load_npy("timestep_step0.npy"), mx::float32);
    mx::eval(t0);
    Flux2Dit::Trace trace;
    mx::array v = dit.forward(hidden, text_emb, t0.item<float>(), txt_ids, img_ids, &trace);
    mx::eval(v);
    mx::save(out + "/cpp_temb.npy", mx::astype(trace.temb, mx::float32));
    mx::save(out + "/cpp_double0_img.npy", mx::astype(trace.double_img[0], mx::float32));
    mx::save(out + "/cpp_double0_txt.npy", mx::astype(trace.double_txt[0], mx::float32));
    mx::save(out + "/cpp_single0.npy", mx::astype(trace.single[0], mx::float32));
    mx::save(out + "/cpp_dit_out_step0.npy", mx::astype(v, mx::float32));
  }

  // VAE decode from the reconstructed pre-decode latents (latents_unpacked is
  // the post-pqc decoder-module input; decode() applies pqc itself).
  if (imagerr::test::has_fixture("latents_step3.npy")) {
    LoadOptions opts;
    opts.cast_dtype = mx::float32;
    Vae vae(cfg.vae, load_weights(dir + "/vae", opts));
    mx::array packed = mx::astype(imagerr::test::load_npy("latents_step3.npy"), mx::float32);
    mx::array z = mx::transpose(mx::reshape(packed, {1, 16, 16, packed.shape()[2]}),
                                {0, 3, 1, 2});
    z = Vae::unpatchify(vae.bn_denormalize(z));
    mx::array img = vae.decode(z);
    mx::eval(img);
    mx::save(out + "/cpp_vae_decode.npy", img);
  }
}
