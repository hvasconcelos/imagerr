// Weight loading: pure key/index helpers + a real-checkpoint integration load.
#include <doctest/doctest.h>

#include <fstream>

#include <nlohmann/json.hpp>

#include "core/weights.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;
using namespace imagerr;

TEST_CASE("weights: sanitize_key drops training buffers, keeps weights") {
  CHECK(sanitize_key("bn.num_batches_tracked") == std::nullopt);
  CHECK(sanitize_key("rotary_emb.inv_freq") == std::nullopt);
  CHECK(*sanitize_key("transformer_blocks.0.attn.to_q.weight") ==
        "transformer_blocks.0.attn.to_q.weight");
  CHECK(*sanitize_key("bn.running_mean") == "bn.running_mean");
}

TEST_CASE("weights: parse_shard_index extracts the weight map") {
  auto j = nlohmann::json::parse(R"({
    "metadata": {"total_size": 123},
    "weight_map": {
      "a.weight": "model-00001-of-00002.safetensors",
      "b.weight": "model-00002-of-00002.safetensors",
      "c.weight": "model-00001-of-00002.safetensors"
    }
  })");
  auto map = parse_shard_index(j);
  CHECK(map.size() == 3);
  auto files = shard_files(map);
  CHECK(files == std::vector<std::string>{"model-00001-of-00002.safetensors",
                                          "model-00002-of-00002.safetensors"});
}

TEST_CASE("weights: missing weight_map throws") {
  CHECK_THROWS_AS(parse_shard_index(nlohmann::json::parse("{}")), std::runtime_error);
}

TEST_CASE("weights: at() names the missing key") {
  Weights w;
  CHECK_THROWS_WITH_AS(w.at("nope.weight"), doctest::Contains("nope.weight"),
                       std::runtime_error);
}

TEST_CASE("weights: loads the real klein vae component (self-skips if absent)") {
  const std::string dir = IMAGERR_MODEL_DIR_KLEIN;
  if (dir.empty()) return;  // model not downloaded; skip

  // fp32 load (the VAE runs upcast).
  LoadOptions opts;
  opts.cast_dtype = mx::float32;
  Weights w = load_weights(dir + "/vae", opts);
  CHECK(w.size() > 100);
  CHECK(w.has("encoder.conv_in.weight"));
  CHECK(w.has("decoder.conv_out.weight"));
  // The latent BatchNorm: eval-mode running stats present, step counter dropped.
  CHECK(w.has("bn.running_mean"));
  CHECK(w.has("bn.running_var"));
  CHECK(!w.has("bn.num_batches_tracked"));
  CHECK(w.at("bn.running_mean").dtype() == mx::float32);
  // Nothing in the bf16 checkpoint is pre-quantized.
  CHECK(w.quant.empty());
}

TEST_CASE("weights: loads the sharded klein text encoder (self-skips if absent)") {
  const std::string dir = IMAGERR_MODEL_DIR_KLEIN;
  if (dir.empty()) return;
  // Skip while a download is in flight (index present, shards not yet).
  if (!std::ifstream(dir + "/text_encoder/model-00002-of-00002.safetensors").good()) return;

  Weights w = load_weights(dir + "/text_encoder");  // bf16 default
  CHECK(w.has("model.embed_tokens.weight"));
  CHECK(w.has("model.layers.35.mlp.down_proj.weight"));
  CHECK(w.has("model.layers.0.self_attn.q_norm.weight"));
  CHECK(w.at("model.embed_tokens.weight").dtype() == mx::bfloat16);
  // 36 layers x (9 attn/mlp weights + 2 norms) + embed + final norm.
  CHECK(w.size() > 36 * 9);
}
