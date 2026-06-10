#include "core/config.h"

#include <fstream>
#include <stdexcept>

namespace imagerr {

namespace {

nlohmann::json load_json(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("config: cannot open '" + path + "'");
  nlohmann::json j;
  f >> j;
  return j;
}

// Required field: throws naming the field. `ctx` names the config file.
template <typename T>
T req(const nlohmann::json& j, const char* key, const char* ctx) {
  auto it = j.find(key);
  if (it == j.end() || it->is_null()) {
    throw std::runtime_error(std::string("config: missing '") + key + "' in " + ctx);
  }
  return it->get<T>();
}

// Optional field with default; null counts as absent.
template <typename T>
T opt(const nlohmann::json& j, const char* key, T fallback) {
  auto it = j.find(key);
  if (it == j.end() || it->is_null()) return fallback;
  return it->get<T>();
}

}  // namespace

TransformerConfig parse_transformer_config(const nlohmann::json& j) {
  const char* ctx = "transformer/config.json";
  TransformerConfig c;
  c.attention_head_dim = req<int>(j, "attention_head_dim", ctx);
  c.axes_dims_rope = req<std::vector<int>>(j, "axes_dims_rope", ctx);
  c.eps = opt<float>(j, "eps", 1e-6f);
  c.guidance_embeds = req<bool>(j, "guidance_embeds", ctx);
  c.in_channels = req<int>(j, "in_channels", ctx);
  c.joint_attention_dim = req<int>(j, "joint_attention_dim", ctx);
  c.mlp_ratio = req<float>(j, "mlp_ratio", ctx);
  c.num_attention_heads = req<int>(j, "num_attention_heads", ctx);
  c.num_layers = req<int>(j, "num_layers", ctx);
  c.num_single_layers = req<int>(j, "num_single_layers", ctx);
  c.out_channels = opt<int>(j, "out_channels", c.in_channels);  // null -> in_channels
  c.patch_size = opt<int>(j, "patch_size", 1);
  c.rope_theta = req<float>(j, "rope_theta", ctx);
  c.timestep_guidance_channels = req<int>(j, "timestep_guidance_channels", ctx);
  return c;
}

VaeConfig parse_vae_config(const nlohmann::json& j) {
  const char* ctx = "vae/config.json";
  VaeConfig c;
  c.block_out_channels = req<std::vector<int>>(j, "block_out_channels", ctx);
  c.batch_norm_eps = opt<float>(j, "batch_norm_eps", 1e-4f);
  c.force_upcast = opt<bool>(j, "force_upcast", true);
  c.in_channels = req<int>(j, "in_channels", ctx);
  c.latent_channels = req<int>(j, "latent_channels", ctx);
  c.layers_per_block = req<int>(j, "layers_per_block", ctx);
  c.mid_block_add_attention = opt<bool>(j, "mid_block_add_attention", true);
  c.norm_num_groups = req<int>(j, "norm_num_groups", ctx);
  c.out_channels = req<int>(j, "out_channels", ctx);
  c.patch_size = req<std::vector<int>>(j, "patch_size", ctx);
  c.use_post_quant_conv = opt<bool>(j, "use_post_quant_conv", true);
  c.use_quant_conv = opt<bool>(j, "use_quant_conv", true);
  return c;
}

SchedulerConfig parse_scheduler_config(const nlohmann::json& j) {
  const char* ctx = "scheduler/scheduler_config.json";
  SchedulerConfig c;
  c.base_image_seq_len = req<int>(j, "base_image_seq_len", ctx);
  c.base_shift = req<float>(j, "base_shift", ctx);
  c.max_image_seq_len = req<int>(j, "max_image_seq_len", ctx);
  c.max_shift = req<float>(j, "max_shift", ctx);
  c.num_train_timesteps = req<int>(j, "num_train_timesteps", ctx);
  c.shift = opt<float>(j, "shift", 1.0f);
  c.time_shift_type = req<std::string>(j, "time_shift_type", ctx);
  c.use_dynamic_shifting = req<bool>(j, "use_dynamic_shifting", ctx);
  return c;
}

TextEncoderConfig parse_text_encoder_config(const nlohmann::json& j) {
  const char* ctx = "text_encoder/config.json";
  TextEncoderConfig c;
  c.head_dim = req<int>(j, "head_dim", ctx);
  c.hidden_size = req<int>(j, "hidden_size", ctx);
  c.intermediate_size = req<int>(j, "intermediate_size", ctx);
  c.num_hidden_layers = req<int>(j, "num_hidden_layers", ctx);
  c.num_attention_heads = req<int>(j, "num_attention_heads", ctx);
  c.num_key_value_heads = req<int>(j, "num_key_value_heads", ctx);
  c.rms_norm_eps = req<float>(j, "rms_norm_eps", ctx);
  c.rope_theta = req<float>(j, "rope_theta", ctx);
  c.vocab_size = req<int>(j, "vocab_size", ctx);
  c.tie_word_embeddings = opt<bool>(j, "tie_word_embeddings", true);
  c.bos_token_id = opt<long>(j, "bos_token_id", -1);
  c.eos_token_id = opt<long>(j, "eos_token_id", -1);
  return c;
}

PipelineConfig PipelineConfig::from_dir(const std::string& model_dir) {
  PipelineConfig c;
  c.model_dir = model_dir;

  const nlohmann::json index = load_json(model_dir + "/model_index.json");
  c.pipeline_class = req<std::string>(index, "_class_name", "model_index.json");
  c.is_distilled = opt<bool>(index, "is_distilled", false);

  c.transformer = parse_transformer_config(load_json(model_dir + "/transformer/config.json"));
  c.vae = parse_vae_config(load_json(model_dir + "/vae/config.json"));
  c.scheduler = parse_scheduler_config(load_json(model_dir + "/scheduler/scheduler_config.json"));
  c.text_encoder =
      parse_text_encoder_config(load_json(model_dir + "/text_encoder/config.json"));
  return c;
}

}  // namespace imagerr
