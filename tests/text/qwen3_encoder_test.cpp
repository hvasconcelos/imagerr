// Qwen3 encoder: golden gate vs the diffusers text-encoder hidden states.
#include <doctest/doctest.h>

#include <fstream>

#include "core/config.h"
#include "core/weights.h"
#include "support/reference.h"
#include "text/qwen3_encoder.h"
#include "tokenizer/tokenizer.h"

using namespace imagerr;
namespace mx = mlx::core;

TEST_CASE("qwen3: tapped hidden states match diffusers (self-skips)") {
  if (!imagerr::test::klein_model_ready()) return;
  if (!imagerr::test::has_fixture("chat_ids.npy")) return;
  if (!imagerr::test::has_fixture("text_emb.npy")) return;
  const std::string dir = IMAGERR_MODEL_DIR_KLEIN;

  auto cfg = PipelineConfig::from_dir(dir);
  Qwen3Encoder enc(cfg.text_encoder, load_weights(dir + "/text_encoder"));

  // The exact padded ids the pipeline fed the encoder.
  auto ids = imagerr::test::load_token_ids("chat_ids.npy");
  // n_real: tokens before the right padding (pad id 151643 never appears in the
  // rendered chat prompt body, so the first pad marks the boundary).
  int n_real = static_cast<int>(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] == 151643) {
      n_real = static_cast<int>(i);
      break;
    }
  }

  auto tapped = enc.hidden_states(ids, n_real, {9, 18, 27});
  REQUIRE(tapped.size() == 3);
  // bf16 over 36 layers accumulates rounding (HF rounds at different points
  // than MLX); gate statistically — structural bugs crater the correlation.
  // Measured baselines: corr 0.99995+, nmae 0.02/0.07/0.11. The drift is
  // validated benign end-to-end: feeding these C++ embeddings into the
  // diffusers pipeline (same seed/noise) reproduces the reference image at
  // PSNR 32.9 dB (mean pixel diff 3.2/255).
  imagerr::test::assert_stats(tapped[0], imagerr::test::load_npy("text_h9.npy"), 0.9999f, 0.05f);
  imagerr::test::assert_stats(tapped[1], imagerr::test::load_npy("text_h18.npy"), 0.9995f, 0.15f);
  imagerr::test::assert_stats(tapped[2], imagerr::test::load_npy("text_h27.npy"), 0.999f, 0.20f);

  auto emb = enc.encode(ids, n_real);
  CHECK(emb.shape() == mx::Shape{1, 512, 7680});
  imagerr::test::assert_stats(emb, imagerr::test::load_npy("text_emb.npy"), 0.999f, 0.15f);
}
