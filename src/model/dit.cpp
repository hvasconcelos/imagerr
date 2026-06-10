#include "model/dit.h"

#include <cmath>
#include <stdexcept>

#include "core/logging.h"
#include "model/rope4d.h"
#include "mlx/fast.h"
#include "mlx/ops.h"

namespace mx = mlx::core;

namespace imagerr {

namespace {
// Compute dtype: the checkpoint ships bf16 and the reference runs bf16.
constexpr auto kDtype = mx::bfloat16;
}  // namespace

Flux2Dit::Flux2Dit(TransformerConfig cfg, Weights weights)
    : cfg_(cfg), w_(std::move(weights)) {
  log::debug("Flux2Dit: double={} single={} dim={} heads={} head_dim={}", cfg_.num_layers,
             cfg_.num_single_layers, cfg_.inner_dim(), cfg_.num_attention_heads,
             cfg_.attention_head_dim);
}

mx::array Flux2Dit::linear(const mx::array& x, const std::string& key) const {
  QuantParams qp;
  if (w_.is_quantized(key, qp)) {
    const std::string base = key.substr(0, key.size() - std::string(".weight").size());
    return mx::quantized_matmul(x, w_.at(key), w_.at(base + ".scales"), w_.at(base + ".biases"),
                                /*transpose=*/true, qp.group_size, qp.bits);
  }
  return mx::matmul(x, mx::transpose(w_.at(key)));  // weight is (out, in), no biases anywhere
}

mx::array Flux2Dit::rms_norm_head(const mx::array& x, const std::string& key) const {
  return mx::fast::rms_norm(x, std::optional<mx::array>(w_.at(key)), cfg_.eps);
}

mx::array Flux2Dit::layer_norm_na(const mx::array& x) const {
  // LayerNorm(elementwise_affine=False): null weight/bias.
  return mx::fast::layer_norm(x, std::nullopt, std::nullopt, cfg_.eps);
}

mx::array Flux2Dit::modulation(const mx::array& temb, const std::string& key) const {
  mx::array m = mx::multiply(temb, mx::sigmoid(temb));  // SiLU
  return linear(m, key + ".linear.weight");
}

mx::array Flux2Dit::swiglu(const mx::array& x) const {
  // Flux2SwiGLU: chunk in half; SiLU(x1) * x2.
  const int last = x.shape().back();
  auto halves = mx::split(x, 2, -1);
  mx::array x1 = halves[0], x2 = halves[1];
  (void)last;
  return mx::multiply(mx::multiply(x1, mx::sigmoid(x1)), x2);
}

mx::array Flux2Dit::compute_temb(float timestep_over_1000) const {
  // Pipeline: timestep (= sigma after /1000) cast to the compute dtype, *1000
  // inside the forward, then the DDPM sinusoid in fp32.
  mx::array t = mx::astype(mx::array(timestep_over_1000), kDtype);
  t = mx::multiply(t, mx::array(1000.0f));  // bf16 * fp32 scalar -> follows torch's bf16 result
  t = mx::astype(t, kDtype);

  const int half = cfg_.timestep_guidance_channels / 2;  // 128
  // exponent = -ln(10000) * arange(half) / half (downscale_freq_shift = 0)
  mx::array expo = mx::multiply(mx::array(-std::log(10000.0f) / static_cast<float>(half)),
                                mx::arange(0, half, 1, mx::float32));
  mx::array freqs = mx::exp(expo);
  mx::array angles = mx::multiply(mx::astype(t, mx::float32), freqs);  // (half,)
  // cat[sin, cos] then flip_sin_to_cos -> cat[cos, sin]
  mx::array proj = mx::concatenate({mx::cos(angles), mx::sin(angles)}, -1);  // (256,)
  proj = mx::reshape(mx::astype(proj, kDtype), {1, cfg_.timestep_guidance_channels});

  // TimestepEmbedding: linear_1 -> SiLU -> linear_2 (no bias).
  mx::array h = linear(proj, "time_guidance_embed.timestep_embedder.linear_1.weight");
  h = mx::multiply(h, mx::sigmoid(h));
  return linear(h, "time_guidance_embed.timestep_embedder.linear_2.weight");  // (1, dim)
}

namespace {

// Modulation chunk: (B, 3*sets*dim) -> set i's (shift, scale, gate), each (B, 1, dim).
struct ModSet {
  mx::array shift, scale, gate;
};
ModSet mod_set(const mx::array& mod, int set_index, int dim) {
  const int B = mod.shape()[0];
  auto piece = [&](int chunk) {
    const int off = (set_index * 3 + chunk) * dim;
    return mx::reshape(mx::slice(mod, {0, off}, {B, off + dim}), {B, 1, dim});
  };
  return {piece(0), piece(1), piece(2)};
}

}  // namespace

mx::array Flux2Dit::forward(const mx::array& hidden, const mx::array& text_emb,
                            float timestep_over_1000, const mx::array& txt_ids,
                            const mx::array& img_ids, Trace* trace) const {
  const int B = hidden.shape()[0];
  const int S_img = hidden.shape()[1];
  const int S_txt = text_emb.shape()[1];
  const int S = S_txt + S_img;
  const int n_heads = cfg_.num_attention_heads;
  const int hd = cfg_.attention_head_dim;
  const int dim = cfg_.inner_dim();
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

  // 1. temb + the shared modulations (computed once, reused by every block).
  mx::array temb = compute_temb(timestep_over_1000);
  if (trace) trace->temb = temb;
  mx::array mod_img = modulation(temb, "double_stream_modulation_img");
  mx::array mod_txt = modulation(temb, "double_stream_modulation_txt");
  mx::array mod_single = modulation(temb, "single_stream_modulation");

  // 2. Input projections.
  mx::array img = linear(mx::astype(hidden, kDtype), "x_embedder.weight");
  mx::array txt = linear(mx::astype(text_emb, kDtype), "context_embedder.weight");

  // 3. RoPE tables: text first, matching the [txt, img] sequence concat.
  auto txt_rope = rope4d_cos_sin(txt_ids, cfg_.axes_dims_rope, cfg_.rope_theta);
  auto img_rope = rope4d_cos_sin(img_ids, cfg_.axes_dims_rope, cfg_.rope_theta);
  mx::array rope_cos = mx::concatenate({txt_rope.first, img_rope.first}, 0);
  mx::array rope_sin = mx::concatenate({txt_rope.second, img_rope.second}, 0);

  auto to_heads = [&](const mx::array& x) {
    // (B, L, dim) -> (B, n_heads, L, hd)
    return mx::transpose(mx::reshape(x, {B, x.shape()[1], n_heads, hd}), {0, 2, 1, 3});
  };
  auto from_heads = [&](const mx::array& x, int L) {
    return mx::reshape(mx::transpose(x, {0, 2, 1, 3}), {B, L, dim});
  };

  // 4. Double-stream blocks.
  const ModSet img_msa = mod_set(mod_img, 0, dim), img_mlp = mod_set(mod_img, 1, dim);
  const ModSet txt_msa = mod_set(mod_txt, 0, dim), txt_mlp = mod_set(mod_txt, 1, dim);
  for (int blk = 0; blk < cfg_.num_layers; ++blk) {
    const std::string base = "transformer_blocks." + std::to_string(blk) + ".";

    mx::array img_n = layer_norm_na(img);
    img_n = mx::add(mx::multiply(mx::add(mx::array(1.0f, kDtype), img_msa.scale), img_n),
                    img_msa.shift);
    mx::array txt_n = layer_norm_na(txt);
    txt_n = mx::add(mx::multiply(mx::add(mx::array(1.0f, kDtype), txt_msa.scale), txt_n),
                    txt_msa.shift);

    // Joint attention: per-stream QKV, per-head RMSNorm, concat [txt, img].
    mx::array q_img = rms_norm_head(to_heads(linear(img_n, base + "attn.to_q.weight")),
                                    base + "attn.norm_q.weight");
    mx::array k_img = rms_norm_head(to_heads(linear(img_n, base + "attn.to_k.weight")),
                                    base + "attn.norm_k.weight");
    mx::array v_img = to_heads(linear(img_n, base + "attn.to_v.weight"));
    mx::array q_txt = rms_norm_head(to_heads(linear(txt_n, base + "attn.add_q_proj.weight")),
                                    base + "attn.norm_added_q.weight");
    mx::array k_txt = rms_norm_head(to_heads(linear(txt_n, base + "attn.add_k_proj.weight")),
                                    base + "attn.norm_added_k.weight");
    mx::array v_txt = to_heads(linear(txt_n, base + "attn.add_v_proj.weight"));

    mx::array q = apply_rope4d(mx::concatenate({q_txt, q_img}, 2), rope_cos, rope_sin);
    mx::array k = apply_rope4d(mx::concatenate({k_txt, k_img}, 2), rope_cos, rope_sin);
    mx::array v = mx::concatenate({v_txt, v_img}, 2);

    mx::array attn = mx::fast::scaled_dot_product_attention(q, k, v, scale, /*mask_mode=*/"");
    mx::array attn_flat = from_heads(attn, S);
    mx::array attn_txt = mx::slice(attn_flat, {0, 0, 0}, {B, S_txt, dim});
    mx::array attn_img = mx::slice(attn_flat, {0, S_txt, 0}, {B, S, dim});

    // Image stream: gated attention residual, then gated SwiGLU FF.
    img = mx::add(img, mx::multiply(img_msa.gate, linear(attn_img, base + "attn.to_out.0.weight")));
    mx::array img_ff = layer_norm_na(img);
    img_ff = mx::add(mx::multiply(img_ff, mx::add(mx::array(1.0f, kDtype), img_mlp.scale)),
                     img_mlp.shift);
    img_ff = linear(swiglu(linear(img_ff, base + "ff.linear_in.weight")),
                    base + "ff.linear_out.weight");
    img = mx::add(img, mx::multiply(img_mlp.gate, img_ff));

    // Text stream: same shape with the context weights.
    txt = mx::add(txt,
                  mx::multiply(txt_msa.gate, linear(attn_txt, base + "attn.to_add_out.weight")));
    mx::array txt_ff = layer_norm_na(txt);
    txt_ff = mx::add(mx::multiply(txt_ff, mx::add(mx::array(1.0f, kDtype), txt_mlp.scale)),
                     txt_mlp.shift);
    txt_ff = linear(swiglu(linear(txt_ff, base + "ff_context.linear_in.weight")),
                    base + "ff_context.linear_out.weight");
    txt = mx::add(txt, mx::multiply(txt_mlp.gate, txt_ff));

    if (trace) {
      trace->double_img.push_back(img);
      trace->double_txt.push_back(txt);
    }
  }

  // 5. Single-stream blocks over the concatenated [txt, img] sequence.
  mx::array h = mx::concatenate({txt, img}, 1);
  const ModSet s_mod = mod_set(mod_single, 0, dim);
  const int mlp_hidden = cfg_.mlp_hidden();
  for (int blk = 0; blk < cfg_.num_single_layers; ++blk) {
    const std::string base = "single_transformer_blocks." + std::to_string(blk) + ".";

    mx::array x = layer_norm_na(h);
    x = mx::add(mx::multiply(mx::add(mx::array(1.0f, kDtype), s_mod.scale), x), s_mod.shift);

    // Fused parallel projection: [q | k | v | mlp_in(2*mlp_hidden)].
    mx::array proj = linear(x, base + "attn.to_qkv_mlp_proj.weight");
    mx::array q = rms_norm_head(to_heads(mx::slice(proj, {0, 0, 0}, {B, S, dim})),
                                base + "attn.norm_q.weight");
    mx::array k = rms_norm_head(to_heads(mx::slice(proj, {0, 0, dim}, {B, S, 2 * dim})),
                                base + "attn.norm_k.weight");
    mx::array v = to_heads(mx::slice(proj, {0, 0, 2 * dim}, {B, S, 3 * dim}));
    mx::array mlp = mx::slice(proj, {0, 0, 3 * dim}, {B, S, 3 * dim + 2 * mlp_hidden});

    q = apply_rope4d(q, rope_cos, rope_sin);
    k = apply_rope4d(k, rope_cos, rope_sin);
    mx::array attn = from_heads(
        mx::fast::scaled_dot_product_attention(q, k, v, scale, /*mask_mode=*/""), S);

    // Parallel FF + fused output projection over [attn | swiglu(mlp)].
    mx::array out = linear(mx::concatenate({attn, swiglu(mlp)}, -1), base + "attn.to_out.weight");
    h = mx::add(h, mx::multiply(s_mod.gate, out));

    if (trace) trace->single.push_back(h);
  }

  // 6. Drop text tokens; AdaLayerNormContinuous chunks (scale, shift) — note
  //    the order differs from the block modulations.
  mx::array img_out = mx::slice(h, {0, S_txt, 0}, {B, S, dim});
  mx::array cond = mx::multiply(temb, mx::sigmoid(temb));
  cond = linear(cond, "norm_out.linear.weight");  // (B, 2*dim)
  mx::array out_scale = mx::reshape(mx::slice(cond, {0, 0}, {B, dim}), {B, 1, dim});
  mx::array out_shift = mx::reshape(mx::slice(cond, {0, dim}, {B, 2 * dim}), {B, 1, dim});
  img_out = mx::add(
      mx::multiply(layer_norm_na(img_out), mx::add(mx::array(1.0f, kDtype), out_scale)),
      out_shift);
  return linear(img_out, "proj_out.weight");
}

}  // namespace imagerr
