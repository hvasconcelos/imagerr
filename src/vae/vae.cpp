#include "vae/vae.h"

#include <cmath>
#include <stdexcept>

#include "core/logging.h"
#include "mlx/fast.h"
#include "mlx/ops.h"

namespace mx = mlx::core;

namespace imagerr {

namespace {
constexpr float kNormEps = 1e-6f;  // GroupNorm eps in diffusers vae.py

mx::array silu(const mx::array& x) { return mx::multiply(x, mx::sigmoid(x)); }

// Nearest-neighbor 2x upsample, NHWC.
mx::array upsample2x(const mx::array& x) {
  const auto& s = x.shape();  // (B, H, W, C)
  mx::array e = mx::reshape(x, {s[0], s[1], 1, s[2], 1, s[3]});
  e = mx::broadcast_to(e, {s[0], s[1], 2, s[2], 2, s[3]});
  return mx::reshape(e, {s[0], 2 * s[1], 2 * s[2], s[3]});
}
}  // namespace

Vae::Vae(VaeConfig cfg, Weights weights) : cfg_(cfg), w_(std::move(weights)) {
  log::debug("Vae: blocks={} latent={} groups={}", cfg_.block_out_channels.size(),
             cfg_.latent_channels, cfg_.norm_num_groups);
}

mx::array Vae::conv(const mx::array& x, const std::string& base, int stride, int padding) const {
  // torch weight (O, I, KH, KW) -> MLX (O, KH, KW, I).
  mx::array w = mx::transpose(w_.at(base + ".weight"), {0, 2, 3, 1});
  mx::array y = mx::conv2d(x, w, {stride, stride}, {padding, padding});
  return mx::add(y, w_.at(base + ".bias"));
}

mx::array Vae::group_norm(const mx::array& x, const std::string& base) const {
  const auto& s = x.shape();  // (B, H, W, C)
  const int B = s[0], H = s[1], W = s[2], C = s[3];
  const int g = cfg_.norm_num_groups;
  // Normalize over (H, W, C/g) per group.
  mx::array v = mx::reshape(x, {B, H * W, g, C / g});
  mx::array mean = mx::mean(v, std::vector<int>{1, 3}, /*keepdims=*/true);
  mx::array var = mx::var(v, std::vector<int>{1, 3}, /*keepdims=*/true);
  v = mx::divide(mx::subtract(v, mean), mx::sqrt(mx::add(var, mx::array(kNormEps))));
  v = mx::reshape(v, {B, H, W, C});
  return mx::add(mx::multiply(v, w_.at(base + ".weight")), w_.at(base + ".bias"));
}

mx::array Vae::resnet(const mx::array& x, const std::string& base) const {
  mx::array h = conv(silu(group_norm(x, base + ".norm1")), base + ".conv1");
  h = conv(silu(group_norm(h, base + ".norm2")), base + ".conv2");
  mx::array shortcut = x;
  if (w_.has(base + ".conv_shortcut.weight")) {
    shortcut = conv(x, base + ".conv_shortcut", /*stride=*/1, /*padding=*/0);
  }
  return mx::add(h, shortcut);
}

mx::array Vae::attention(const mx::array& x, const std::string& base) const {
  const auto& s = x.shape();
  const int B = s[0], H = s[1], W = s[2], C = s[3];
  mx::array h = group_norm(x, base + ".group_norm");
  h = mx::reshape(h, {B, H * W, C});
  auto proj = [&](const char* name) {
    return mx::add(mx::matmul(h, mx::transpose(w_.at(base + "." + name + ".weight"))),
                   w_.at(base + std::string(".") + name + ".bias"));
  };
  // Single head of full channel width (SD VAE convention): (B, 1, HW, C).
  mx::array q = mx::expand_dims(proj("to_q"), 1);
  mx::array k = mx::expand_dims(proj("to_k"), 1);
  mx::array v = mx::expand_dims(proj("to_v"), 1);
  const float scale = 1.0f / std::sqrt(static_cast<float>(C));
  mx::array attn = mx::fast::scaled_dot_product_attention(q, k, v, scale, /*mask_mode=*/"");
  attn = mx::reshape(attn, {B, H * W, C});
  attn = mx::add(mx::matmul(attn, mx::transpose(w_.at(base + ".to_out.0.weight"))),
                 w_.at(base + ".to_out.0.bias"));
  return mx::add(mx::reshape(attn, {B, H, W, C}), x);
}

mx::array Vae::mid_block(const mx::array& x, const std::string& base) const {
  mx::array h = resnet(x, base + ".resnets.0");
  if (cfg_.mid_block_add_attention) h = attention(h, base + ".attentions.0");
  return resnet(h, base + ".resnets.1");
}

mx::array Vae::decode(const mx::array& z_nchw) const {
  mx::array z = mx::astype(z_nchw, mx::float32);
  if (cfg_.use_post_quant_conv) {
    z = mx::transpose(z, {0, 2, 3, 1});
    z = conv(z, "post_quant_conv", /*stride=*/1, /*padding=*/0);
    z = mx::transpose(z, {0, 3, 1, 2});
  }
  mx::array h = mx::transpose(z, {0, 2, 3, 1});  // NHWC

  h = conv(h, "decoder.conv_in");
  h = mid_block(h, "decoder.mid_block");

  // Up blocks walk reversed(block_out_channels); layers_per_block+1 resnets
  // each; 2x upsample (nearest + conv) on all but the last block.
  const int n_blocks = static_cast<int>(cfg_.block_out_channels.size());
  for (int b = 0; b < n_blocks; ++b) {
    const std::string base = "decoder.up_blocks." + std::to_string(b);
    for (int r = 0; r < cfg_.layers_per_block + 1; ++r) {
      h = resnet(h, base + ".resnets." + std::to_string(r));
    }
    if (b < n_blocks - 1) {
      h = conv(upsample2x(h), base + ".upsamplers.0.conv");
    }
  }

  h = silu(group_norm(h, "decoder.conv_norm_out"));
  h = conv(h, "decoder.conv_out");
  return mx::transpose(h, {0, 3, 1, 2});  // back to NCHW
}

mx::array Vae::encode_mode(const mx::array& image_nchw) const {
  mx::array h = mx::transpose(mx::astype(image_nchw, mx::float32), {0, 2, 3, 1});

  h = conv(h, "encoder.conv_in");
  const int n_blocks = static_cast<int>(cfg_.block_out_channels.size());
  for (int b = 0; b < n_blocks; ++b) {
    const std::string base = "encoder.down_blocks." + std::to_string(b);
    for (int r = 0; r < cfg_.layers_per_block; ++r) {
      h = resnet(h, base + ".resnets." + std::to_string(r));
    }
    if (b < n_blocks - 1) {
      // Downsample2D: asymmetric (0,1,0,1) pad then stride-2 conv, pad 0.
      const auto& s = h.shape();
      h = mx::pad(h, {{0, 0}, {0, 1}, {0, 1}, {0, 0}});
      (void)s;
      h = conv(h, base + ".downsamplers.0.conv", /*stride=*/2, /*padding=*/0);
    }
  }
  h = mid_block(h, "encoder.mid_block");
  h = silu(group_norm(h, "encoder.conv_norm_out"));
  h = conv(h, "encoder.conv_out");  // (B, H/8, W/8, 2*latent) moments

  if (cfg_.use_quant_conv) h = conv(h, "quant_conv", /*stride=*/1, /*padding=*/0);

  // Posterior mode (argmax): the mean — first half of the moment channels.
  const auto& s = h.shape();
  mx::array mean = mx::slice(h, {0, 0, 0, 0}, {s[0], s[1], s[2], cfg_.latent_channels});
  return mx::transpose(mean, {0, 3, 1, 2});
}

mx::array Vae::bn_normalize(const mx::array& z) const {
  // Eval-mode BatchNorm2d (affine=False): running stats over the C axis (NCHW).
  mx::array mean = mx::reshape(w_.at("bn.running_mean"), {1, -1, 1, 1});
  mx::array std_ = mx::sqrt(
      mx::add(mx::reshape(w_.at("bn.running_var"), {1, -1, 1, 1}), mx::array(cfg_.batch_norm_eps)));
  return mx::divide(mx::subtract(mx::astype(z, mx::float32), mean), std_);
}

mx::array Vae::bn_denormalize(const mx::array& z) const {
  mx::array mean = mx::reshape(w_.at("bn.running_mean"), {1, -1, 1, 1});
  mx::array std_ = mx::sqrt(
      mx::add(mx::reshape(w_.at("bn.running_var"), {1, -1, 1, 1}), mx::array(cfg_.batch_norm_eps)));
  return mx::add(mx::multiply(mx::astype(z, mx::float32), std_), mean);
}

mx::array Vae::patchify(const mx::array& z) {
  const auto& s = z.shape();  // (B, C, H, W)
  const int B = s[0], C = s[1], H = s[2], W = s[3];
  mx::array v = mx::reshape(z, {B, C, H / 2, 2, W / 2, 2});
  v = mx::transpose(v, {0, 1, 3, 5, 2, 4});
  return mx::reshape(v, {B, C * 4, H / 2, W / 2});
}

mx::array Vae::unpatchify(const mx::array& z) {
  const auto& s = z.shape();  // (B, 4C, H, W)
  const int B = s[0], C4 = s[1], H = s[2], W = s[3];
  mx::array v = mx::reshape(z, {B, C4 / 4, 2, 2, H, W});
  v = mx::transpose(v, {0, 1, 4, 2, 5, 3});
  return mx::reshape(v, {B, C4 / 4, H * 2, W * 2});
}

}  // namespace imagerr
