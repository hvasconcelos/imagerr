// AutoencoderKLFlux2: the standard diffusers KL-VAE conv core (/8 spatial)
// plus the Flux2-specific latent pipeline — 2x2 patchify to 128 channels and
// an eval-mode BatchNorm normalization (replacing scaling/shift factors).
// Ports diffusers vae.py Encoder/Decoder + autoencoder_kl_flux2.py.
//
// Runs in fp32 (`force_upcast`). Tensors are NCHW at the API boundary to match
// the PyTorch fixtures; MLX convs are NHWC internally — the transposes live
// in this module only.
#pragma once

#include "core/config.h"
#include "core/weights.h"
#include "mlx/mlx.h"

namespace imagerr {

class Vae {
 public:
  Vae(VaeConfig cfg, Weights weights);

  // z: (B, latent_channels, H/8, W/8) -> image (B, 3, H, W) in [-1, 1].
  mlx::core::array decode(const mlx::core::array& z) const;

  // image (B, 3, H, W) in [-1, 1] -> posterior mean (B, latent_channels,
  // H/8, W/8) (sample_mode="argmax": the first half of the moments).
  mlx::core::array encode_mode(const mlx::core::array& image) const;

  // Eval-mode BatchNorm over the 128 patched channels.
  mlx::core::array bn_normalize(const mlx::core::array& z) const;    // (z - mean) / std
  mlx::core::array bn_denormalize(const mlx::core::array& z) const;  // z * std + mean

  // (B, C, H, W) <-> (B, 4C, H/2, W/2), channel-major patch order (c, ph, pw).
  static mlx::core::array patchify(const mlx::core::array& z);
  static mlx::core::array unpatchify(const mlx::core::array& z);

  const VaeConfig& config() const { return cfg_; }

 private:
  mlx::core::array conv(const mlx::core::array& x, const std::string& base, int stride = 1,
                        int padding = 1) const;  // NHWC; weights transposed from torch layout
  mlx::core::array group_norm(const mlx::core::array& x, const std::string& base) const;
  mlx::core::array resnet(const mlx::core::array& x, const std::string& base) const;
  mlx::core::array mid_block(const mlx::core::array& x, const std::string& base) const;
  mlx::core::array attention(const mlx::core::array& x, const std::string& base) const;

  VaeConfig cfg_;
  Weights w_;
};

}  // namespace imagerr
