// Qwen3-4B text encoder for the klein pipeline.
// Adapted from mlxforge src/model/{decoder_model,qwen3}.cpp (upstream fixes
// must be ported manually): single full-sequence forward, no KV cache or
// batching, plus the pipeline-specific concern — collecting intermediate
// hidden states (HF `output.hidden_states[k]`) and concatenating the taps
// per-token into the (B, 512, 7680) embedding the DiT consumes.
//
// HF indexing: hidden_states[0] is the embedding output, hidden_states[k] the
// output of decoder layer k-1 — so tap k collects after layer k-1. Gated
// against text_h{9,18,27}.npy and text_emb.npy.
#pragma once

#include <vector>

#include "core/config.h"
#include "core/weights.h"
#include "mlx/mlx.h"

namespace imagerr {

class Qwen3Encoder {
 public:
  Qwen3Encoder(TextEncoderConfig cfg, Weights weights);

  // Forward `ids` (right-padded to a fixed length; `n_real` unpadded tokens)
  // and return the tapped hidden states, each (1, L, hidden). `taps` are HF
  // hidden_states indices (0 = embedding output).
  std::vector<mlx::core::array> hidden_states(const std::vector<int>& ids, int n_real,
                                              const std::vector<int>& taps) const;

  // The pipeline's prompt embedding: taps concatenated per-token on the last
  // axis -> (1, L, taps.size() * hidden).
  mlx::core::array encode(const std::vector<int>& ids, int n_real,
                          const std::vector<int>& taps = {9, 18, 27}) const;

  const TextEncoderConfig& config() const { return cfg_; }

 private:
  mlx::core::array linear(const mlx::core::array& x, const std::string& key) const;
  mlx::core::array rms_norm(const mlx::core::array& x, const mlx::core::array& w) const;
  // Combined causal + right-padding additive mask, (1, 1, L, L) in `dtype`.
  mlx::core::array build_mask(int len, int n_real, mlx::core::Dtype dtype) const;

  TextEncoderConfig cfg_;
  Weights w_;
};

}  // namespace imagerr
