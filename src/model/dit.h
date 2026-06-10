// Flux2 transformer (the klein 4B DiT): x/context embedders, shared AdaLN
// modulations, 5 double-stream + 20 single-stream blocks, AdaLN-continuous
// final layer. Ports diffusers transformer_flux2.py (pinned SHA in
// reference/README.md) onto MLX.
//
// Layout notes (silent-bug traps, all fixture-gated):
//   - Joint attention concatenates TEXT FIRST: [txt, img] on the sequence
//     axis, and the rotary table is cat([txt_rope, img_rope]) to match.
//   - Modulation chunks are (shift, scale, gate) per set; the final
//     AdaLayerNormContinuous chunks (scale, shift) — opposite order.
//   - All double blocks share ONE modulation tensor (computed once from temb),
//     ditto single blocks. Modulation linears: SiLU(temb) -> Linear, no bias.
//   - timestep enters as t/1000 (the pipeline divides), is cast to the
//     compute dtype and multiplied by 1000 inside the forward.
#pragma once

#include <vector>

#include "core/config.h"
#include "core/weights.h"
#include "mlx/mlx.h"

namespace imagerr {

class Flux2Dit {
 public:
  Flux2Dit(TransformerConfig cfg, Weights weights);

  // Optional per-stage capture for the golden-fixture tests.
  struct Trace {
    mlx::core::array temb{mlx::core::array(0.0f)};
    std::vector<mlx::core::array> double_img, double_txt;  // per double block
    std::vector<mlx::core::array> single;                  // per single block (concat stream)
  };

  // hidden:   (B, S_img, in_channels) packed latents (+ reference tokens)
  // text_emb: (B, S_txt, joint_attention_dim)
  // timestep_over_1000: the pipeline's `timestep / 1000` value (== sigma)
  // txt_ids/img_ids: (S_txt, 4) / (S_img, 4) int32 position ids
  // Returns the velocity prediction (B, S_img, out_channels).
  mlx::core::array forward(const mlx::core::array& hidden, const mlx::core::array& text_emb,
                           float timestep_over_1000, const mlx::core::array& txt_ids,
                           const mlx::core::array& img_ids, Trace* trace = nullptr) const;

  // Exposed for the fixture gates.
  mlx::core::array compute_temb(float timestep_over_1000) const;

  const TransformerConfig& config() const { return cfg_; }

 private:
  mlx::core::array linear(const mlx::core::array& x, const std::string& key) const;
  mlx::core::array rms_norm_head(const mlx::core::array& x, const std::string& key) const;
  mlx::core::array layer_norm_na(const mlx::core::array& x) const;  // no-affine LayerNorm
  // SiLU(temb) -> Linear; returns (B, 3*sets*dim).
  mlx::core::array modulation(const mlx::core::array& temb, const std::string& key) const;
  mlx::core::array swiglu(const mlx::core::array& x) const;

  TransformerConfig cfg_;
  Weights w_;
};

}  // namespace imagerr
