#include "text/qwen3_encoder.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "core/logging.h"
#include "mlx/fast.h"
#include "mlx/ops.h"

namespace mx = mlx::core;

namespace imagerr {

Qwen3Encoder::Qwen3Encoder(TextEncoderConfig cfg, Weights weights)
    : cfg_(cfg), w_(std::move(weights)) {
  log::debug("Qwen3Encoder: layers={} hidden={} heads={}/{} head_dim={}", cfg_.num_hidden_layers,
             cfg_.hidden_size, cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim);
}

mx::array Qwen3Encoder::linear(const mx::array& x, const std::string& key) const {
  QuantParams qp;
  if (w_.is_quantized(key, qp)) {
    const std::string base = key.substr(0, key.size() - std::string(".weight").size());
    return mx::quantized_matmul(x, w_.at(key), w_.at(base + ".scales"), w_.at(base + ".biases"),
                                /*transpose=*/true, qp.group_size, qp.bits);
  }
  return mx::matmul(x, mx::transpose(w_.at(key)));  // weight is (out, in)
}

mx::array Qwen3Encoder::rms_norm(const mx::array& x, const mx::array& w) const {
  // Validated equivalent to HF Qwen3RMSNorm's rounding (hand-rolling the
  // round-before-weight-multiply order produced bit-identical drift stats).
  return mx::fast::rms_norm(x, std::optional<mx::array>(w), cfg_.rms_norm_eps);
}

mx::array Qwen3Encoder::build_mask(int len, int n_real, mx::Dtype dtype) const {
  // mask[q, k] = 0 where k <= q (causal) AND k < n_real (right padding), else
  // -inf. Padded *query* rows still produce outputs — HF computes them too and
  // the DiT consumes all 512 positions — but padded keys are never attended.
  mx::array kpos = mx::arange(0, len, 1, mx::int32);
  mx::array qpos = mx::arange(0, len, 1, mx::int32);
  mx::array causal =
      mx::greater_equal(mx::reshape(qpos, {len, 1}), mx::reshape(kpos, {1, len}));
  mx::array valid = mx::less(mx::reshape(kpos, {1, len}), mx::array(n_real, mx::int32));
  mx::array keep = mx::logical_and(causal, valid);
  // Additive mask, never boolean (MLX #2894); dtype matches the activations.
  const float ninf = -std::numeric_limits<float>::infinity();
  mx::array mask = mx::where(keep, mx::array(0.0f, dtype), mx::array(ninf, dtype));
  return mx::reshape(mask, {1, 1, len, len});
}

std::vector<mx::array> Qwen3Encoder::hidden_states(const std::vector<int>& ids, int n_real,
                                                   const std::vector<int>& taps) const {
  const int L = static_cast<int>(ids.size());
  const int n_heads = cfg_.num_attention_heads;
  const int n_kv = cfg_.num_key_value_heads;
  const int hd = cfg_.head_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const int max_tap = *std::max_element(taps.begin(), taps.end());

  mx::array tokens = mx::array(ids.data(), {1, L}, mx::int32);
  mx::array h = mx::take(w_.at("model.embed_tokens.weight"), tokens, /*axis=*/0);

  const mx::array mask = build_mask(L, n_real, h.dtype());

  std::vector<mx::array> tapped;
  auto collect = [&](int hf_index, const mx::array& state) {
    if (std::find(taps.begin(), taps.end(), hf_index) != taps.end()) tapped.push_back(state);
  };
  collect(0, h);  // hidden_states[0] = embedding output

  for (int layer = 0; layer < cfg_.num_hidden_layers && layer < max_tap; ++layer) {
    const std::string base = "model.layers." + std::to_string(layer) + ".";

    // --- attention ---
    mx::array x = rms_norm(h, w_.at(base + "input_layernorm.weight"));
    auto to_heads = [&](const mx::array& proj, int heads, const char* norm_key) {
      mx::array p = mx::reshape(proj, {1, L, heads, hd});
      if (norm_key) p = rms_norm(p, w_.at(base + norm_key));  // Qwen3 per-head QK-Norm
      return mx::transpose(p, {0, 2, 1, 3});
    };
    mx::array q = to_heads(linear(x, base + "self_attn.q_proj.weight"), n_heads,
                           "self_attn.q_norm.weight");
    mx::array k = to_heads(linear(x, base + "self_attn.k_proj.weight"), n_kv,
                           "self_attn.k_norm.weight");
    mx::array v = to_heads(linear(x, base + "self_attn.v_proj.weight"), n_kv, nullptr);

    q = mx::fast::rope(q, hd, /*traditional=*/false, cfg_.rope_theta, /*scale=*/1.0f,
                       /*offset=*/0);
    k = mx::fast::rope(k, hd, /*traditional=*/false, cfg_.rope_theta, /*scale=*/1.0f,
                       /*offset=*/0);

    mx::array attn =
        mx::fast::scaled_dot_product_attention(q, k, v, scale, /*mask_mode=*/"", {mask});
    attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, L, n_heads * hd});
    h = mx::add(h, linear(attn, base + "self_attn.o_proj.weight"));

    // --- SwiGLU MLP ---
    mx::array post = rms_norm(h, w_.at(base + "post_attention_layernorm.weight"));
    mx::array gate = linear(post, base + "mlp.gate_proj.weight");
    mx::array up = linear(post, base + "mlp.up_proj.weight");
    mx::array silu = mx::multiply(gate, mx::sigmoid(gate));
    h = mx::add(h, linear(mx::multiply(silu, up), base + "mlp.down_proj.weight"));

    collect(layer + 1, h);  // hidden_states[layer+1] = this layer's output
  }

  if (tapped.size() != taps.size()) {
    throw std::runtime_error("qwen3: tap index beyond num_hidden_layers");
  }
  return tapped;
}

mx::array Qwen3Encoder::encode(const std::vector<int>& ids, int n_real,
                               const std::vector<int>& taps) const {
  // torch.stack(taps, dim=1).permute(0,2,1,3).reshape(B, L, n*hidden) is a
  // per-token concat of the taps in order.
  return mx::concatenate(hidden_states(ids, n_real, taps), /*axis=*/-1);
}

}  // namespace imagerr
