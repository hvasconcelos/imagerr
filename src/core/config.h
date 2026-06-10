// Pipeline configuration parsed from a diffusers-layout model directory:
//   model_index.json                    pipeline class + component map
//   transformer/config.json             Flux2Transformer2DModel
//   vae/config.json                     AutoencoderKLFlux2
//   scheduler/scheduler_config.json     FlowMatchEulerDiscreteScheduler
//   text_encoder/config.json            Qwen3 (transformers)
//
// Every hyperparameter the engine consumes is a struct field read from JSON —
// never hardcoded at the use site. Required fields throw with the field name
// when absent so a wrong directory fails loud and early.
#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace imagerr {

// Quantization parameters for one weight (group-quantized int packing).
struct QuantParams {
  int group_size = 64;
  int bits = 4;
};

// transformer/config.json — Flux2Transformer2DModel.
struct TransformerConfig {
  int attention_head_dim = 0;
  std::vector<int> axes_dims_rope;  // 4 axes (t, h, w, l); sums to head_dim/2 freqs * 2
  float eps = 1e-6f;
  bool guidance_embeds = false;  // klein is distilled: no guidance embedder
  int in_channels = 0;           // patchified latent channels (128)
  int joint_attention_dim = 0;   // text embedding dim fed to context_embedder (7680)
  float mlp_ratio = 0.0f;
  int num_attention_heads = 0;
  int num_layers = 0;         // double-stream blocks
  int num_single_layers = 0;  // single-stream blocks
  int out_channels = 0;       // null in JSON -> in_channels
  int patch_size = 1;
  float rope_theta = 0.0f;
  int timestep_guidance_channels = 0;  // sinusoidal timestep embedding width

  int inner_dim() const { return num_attention_heads * attention_head_dim; }
  int mlp_hidden() const { return static_cast<int>(inner_dim() * mlp_ratio); }
};

// vae/config.json — AutoencoderKLFlux2.
struct VaeConfig {
  std::vector<int> block_out_channels;  // [128, 256, 512, 512]
  float batch_norm_eps = 1e-4f;
  bool force_upcast = true;  // run the conv core in fp32
  int in_channels = 3;
  int latent_channels = 0;  // 32 (pre-patchify)
  int layers_per_block = 0;
  bool mid_block_add_attention = true;
  int norm_num_groups = 0;
  int out_channels = 3;
  std::vector<int> patch_size;  // [2, 2]: 32ch /8 -> 128ch /16, outside the conv core
  bool use_post_quant_conv = true;
  bool use_quant_conv = true;

  // Total spatial downsampling of the *packed* latent grid: /8 from the conv
  // encoder times the 2x2 patchify.
  int spatial_factor() const {
    int conv = 1 << (static_cast<int>(block_out_channels.size()) - 1);
    return conv * (patch_size.empty() ? 1 : patch_size[0]);
  }
  int packed_latent_channels() const {
    int p = patch_size.empty() ? 1 : patch_size[0] * patch_size[1];
    return latent_channels * p;
  }
};

// scheduler/scheduler_config.json — FlowMatchEulerDiscreteScheduler.
struct SchedulerConfig {
  int base_image_seq_len = 0;
  float base_shift = 0.0f;
  int max_image_seq_len = 0;
  float max_shift = 0.0f;
  int num_train_timesteps = 0;
  float shift = 0.0f;  // static shift; unused when use_dynamic_shifting
  std::string time_shift_type;  // "exponential" for klein
  bool use_dynamic_shifting = false;
};

// text_encoder/config.json — Qwen3ForCausalLM (transformers schema).
struct TextEncoderConfig {
  int head_dim = 0;
  int hidden_size = 0;
  int intermediate_size = 0;
  int num_hidden_layers = 0;
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  float rms_norm_eps = 0.0f;
  float rope_theta = 0.0f;
  int vocab_size = 0;
  bool tie_word_embeddings = true;
  long bos_token_id = -1;
  long eos_token_id = -1;
};

struct PipelineConfig {
  std::string model_dir;       // resolved local directory (diffusers layout)
  std::string pipeline_class;  // "_class_name" from model_index.json
  bool is_distilled = false;
  TransformerConfig transformer;
  VaeConfig vae;
  SchedulerConfig scheduler;
  TextEncoderConfig text_encoder;

  // Parse all component configs from a diffusers-layout directory. Throws
  // std::runtime_error naming the file/field on any missing piece.
  static PipelineConfig from_dir(const std::string& model_dir);
};

// Per-component config parsers (exposed for unit testing on sample JSON).
TransformerConfig parse_transformer_config(const nlohmann::json& j);
VaeConfig parse_vae_config(const nlohmann::json& j);
SchedulerConfig parse_scheduler_config(const nlohmann::json& j);
TextEncoderConfig parse_text_encoder_config(const nlohmann::json& j);

}  // namespace imagerr
