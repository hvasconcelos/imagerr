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
  const std::string dir = IMAGERR_MODEL_DIR_KLEIN;
  if (dir.empty()) return;
  if (!std::ifstream(dir + "/text_encoder/model-00002-of-00002.safetensors").good()) return;
  if (!std::ifstream(imagerr::test::ref_path("chat_ids.npy")).good()) return;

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
  // bf16 over 36 layers accumulates; compare with a loose-but-meaningful bound.
  imagerr::test::assert_close(tapped[0], imagerr::test::load_npy("text_h9.npy"), 2e-2f, 2e-2f);
  imagerr::test::assert_close(tapped[1], imagerr::test::load_npy("text_h18.npy"), 3e-2f, 3e-2f);
  imagerr::test::assert_close(tapped[2], imagerr::test::load_npy("text_h27.npy"), 4e-2f, 4e-2f);

  auto emb = enc.encode(ids, n_real);
  CHECK(emb.shape() == mx::Shape{1, 512, 7680});
  imagerr::test::assert_close(emb, imagerr::test::load_npy("text_emb.npy"), 4e-2f, 4e-2f);
}
