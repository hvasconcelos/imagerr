// PipelineConfig parsing: sample JSONs mirror the actual klein repo configs.
#include <doctest/doctest.h>

#include <nlohmann/json.hpp>

#include "core/config.h"

using namespace imagerr;

namespace {
const char* kTransformerJson = R"({
  "_class_name": "Flux2Transformer2DModel",
  "attention_head_dim": 128,
  "axes_dims_rope": [32, 32, 32, 32],
  "eps": 1e-06,
  "guidance_embeds": false,
  "in_channels": 128,
  "joint_attention_dim": 7680,
  "mlp_ratio": 3.0,
  "num_attention_heads": 24,
  "num_layers": 5,
  "num_single_layers": 20,
  "out_channels": null,
  "patch_size": 1,
  "rope_theta": 2000,
  "timestep_guidance_channels": 256
})";

const char* kVaeJson = R"({
  "_class_name": "AutoencoderKLFlux2",
  "act_fn": "silu",
  "batch_norm_eps": 0.0001,
  "block_out_channels": [128, 256, 512, 512],
  "force_upcast": true,
  "in_channels": 3,
  "latent_channels": 32,
  "layers_per_block": 2,
  "mid_block_add_attention": true,
  "norm_num_groups": 32,
  "out_channels": 3,
  "patch_size": [2, 2],
  "sample_size": 1024,
  "use_post_quant_conv": true,
  "use_quant_conv": true
})";

const char* kSchedulerJson = R"({
  "_class_name": "FlowMatchEulerDiscreteScheduler",
  "base_image_seq_len": 256,
  "base_shift": 0.5,
  "max_image_seq_len": 4096,
  "max_shift": 1.15,
  "num_train_timesteps": 1000,
  "shift": 3.0,
  "time_shift_type": "exponential",
  "use_dynamic_shifting": true
})";

const char* kTextEncoderJson = R"({
  "architectures": ["Qwen3ForCausalLM"],
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "head_dim": 128,
  "hidden_size": 2560,
  "intermediate_size": 9728,
  "num_attention_heads": 32,
  "num_hidden_layers": 36,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06,
  "rope_theta": 1000000,
  "tie_word_embeddings": true,
  "vocab_size": 151936
})";
}  // namespace

TEST_CASE("config: transformer parses the klein schema") {
  auto c = parse_transformer_config(nlohmann::json::parse(kTransformerJson));
  CHECK(c.attention_head_dim == 128);
  CHECK(c.axes_dims_rope == std::vector<int>{32, 32, 32, 32});
  CHECK(c.guidance_embeds == false);
  CHECK(c.in_channels == 128);
  CHECK(c.joint_attention_dim == 7680);
  CHECK(c.num_layers == 5);
  CHECK(c.num_single_layers == 20);
  CHECK(c.out_channels == 128);  // null -> in_channels
  CHECK(c.rope_theta == doctest::Approx(2000.0f));
  CHECK(c.inner_dim() == 3072);
  CHECK(c.mlp_hidden() == 9216);
}

TEST_CASE("config: vae parses the klein schema") {
  auto c = parse_vae_config(nlohmann::json::parse(kVaeJson));
  CHECK(c.block_out_channels == std::vector<int>{128, 256, 512, 512});
  CHECK(c.latent_channels == 32);
  CHECK(c.patch_size == std::vector<int>{2, 2});
  CHECK(c.force_upcast);
  CHECK(c.batch_norm_eps == doctest::Approx(1e-4f));
  CHECK(c.spatial_factor() == 16);          // /8 conv * 2 patchify
  CHECK(c.packed_latent_channels() == 128); // 32 * 2 * 2
}

TEST_CASE("config: scheduler parses the klein schema") {
  auto c = parse_scheduler_config(nlohmann::json::parse(kSchedulerJson));
  CHECK(c.base_image_seq_len == 256);
  CHECK(c.base_shift == doctest::Approx(0.5f));
  CHECK(c.max_image_seq_len == 4096);
  CHECK(c.max_shift == doctest::Approx(1.15f));
  CHECK(c.time_shift_type == "exponential");
  CHECK(c.use_dynamic_shifting);
}

TEST_CASE("config: text encoder parses the klein schema") {
  auto c = parse_text_encoder_config(nlohmann::json::parse(kTextEncoderJson));
  CHECK(c.hidden_size == 2560);
  CHECK(c.num_hidden_layers == 36);
  CHECK(c.num_attention_heads == 32);
  CHECK(c.num_key_value_heads == 8);
  CHECK(c.head_dim == 128);
  CHECK(c.rope_theta == doctest::Approx(1000000.0f));
  CHECK(c.eos_token_id == 151645);
}

TEST_CASE("config: missing required field throws with the field name") {
  auto j = nlohmann::json::parse(kTransformerJson);
  j.erase("num_layers");
  CHECK_THROWS_WITH_AS(parse_transformer_config(j),
                       doctest::Contains("num_layers"), std::runtime_error);
}

TEST_CASE("config: from_dir loads the real klein snapshot (self-skips if absent)") {
  const std::string dir = IMAGERR_MODEL_DIR_KLEIN;
  if (dir.empty()) return;  // model not downloaded; skip
  auto c = PipelineConfig::from_dir(dir);
  CHECK(c.pipeline_class == "Flux2KleinPipeline");
  CHECK(c.is_distilled);
  CHECK(c.transformer.num_layers == 5);
  CHECK(c.vae.latent_channels == 32);
  CHECK(c.scheduler.use_dynamic_shifting);
  CHECK(c.text_encoder.num_hidden_layers == 36);
}
