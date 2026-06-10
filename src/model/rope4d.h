// 4-axis rotary embeddings for the Flux2 DiT (Flux2PosEmbed +
// apply_rotary_emb from diffusers, interleaved-pair real layout).
//
// Position ids are (S, 4) integer coordinates (t, h, w, l); each axis a
// contributes axes_dims[a] dims of the head (sum == head_dim). Frequencies
// follow theta**(-2i/d) per axis; cos/sin are repeat-interleaved pairs
// ([c0,c0,c1,c1,...]) concatenated across axes -> (S, head_dim).
//
// mx::fast::rope cannot express 4D positions (1D offset only), so application
// is hand-rolled: x_even/x_odd pair rotation in fp32, cast back — exactly
// diffusers' apply_rotary_emb(use_real_unbind_dim=-1). Same approach as
// mlxforge's Qwen3-VL M-RoPE. Gated by rope_cos/sin.npy before any block work.
#pragma once

#include <utility>
#include <vector>

#include "mlx/mlx.h"

namespace imagerr {

// Build {cos, sin}, each (S, head_dim) float32, from integer ids (S, 4).
std::pair<mlx::core::array, mlx::core::array> rope4d_cos_sin(
    const mlx::core::array& ids, const std::vector<int>& axes_dims, float theta);

// Apply the rotation to x (B, n_heads, S, head_dim); cos/sin are (S, head_dim).
// Computed in fp32, returned in x's dtype.
mlx::core::array apply_rope4d(const mlx::core::array& x, const mlx::core::array& cos,
                              const mlx::core::array& sin);

}  // namespace imagerr
