// Flux2KleinPipeline orchestration: tokenizer -> Qwen3 encoder -> flow-match
// Euler loop over the DiT -> BN denorm + unpatchify -> VAE decode.
// Single-threaded; the runtime engine (M8) owns the thread.
//
// RNG note: production noise comes from mx::random::normal and is NOT
// seed-compatible with torch. Fixture tests inject the dumped init_latents.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/config.h"
#include "model/dit.h"
#include "scheduler/flow_match.h"
#include "text/qwen3_encoder.h"
#include "tokenizer/tokenizer.h"
#include "vae/vae.h"

namespace imagerr {

struct GenerateOptions {
  int width = 1024;   // rounded down to a multiple of 16
  int height = 1024;  // rounded down to a multiple of 16
  int steps = 4;      // klein is 4-step distilled
  uint64_t seed = 0;
  // Inject the initial packed noise (B, S_img, in_channels) — fixture tests.
  std::optional<mlx::core::array> init_latents;
  // Called after each step; return false to cancel (generate() then throws
  // std::runtime_error("cancelled")).
  std::function<bool(int step, int total_steps)> progress;
};

struct ImageResult {
  std::vector<uint8_t> rgb;  // H*W*3
  int width = 0;
  int height = 0;
};

class Pipeline {
 public:
  // Load every component from a resolved diffusers-layout model directory.
  // quantize_bits: 0 = checkpoint dtype; 4/8 = quantize the DiT + text-encoder
  // linears at load (mx::quantize, group 64). The VAE, embedders, modulation
  // and norms stay dense.
  static Pipeline load(const std::string& model_dir, int quantize_bits = 0);

  // Text -> image.
  ImageResult generate(const std::string& prompt, const GenerateOptions& opts) const;

  // (Text + reference images) -> image. Each reference is encoded PNG/JPEG
  // bytes. Output size defaults to the first reference's (preprocessed) size
  // when opts.width/height are <= 0.
  ImageResult edit(const std::string& prompt,
                   const std::vector<std::vector<uint8_t>>& reference_images,
                   const GenerateOptions& opts) const;

  // Exposed for tests: the final latents (B, S_img, C) after the denoise loop.
  mlx::core::array denoise(const mlx::core::array& text_emb, int latent_h, int latent_w,
                           const GenerateOptions& opts,
                           const std::vector<mlx::core::array>& ref_latents_packed,
                           const std::vector<std::pair<int, int>>& ref_grids) const;

  const PipelineConfig& config() const { return cfg_; }
  const Tokenizer& tokenizer() const { return tok_; }
  const Qwen3Encoder& text_encoder() const { return encoder_; }
  const Vae& vae() const { return vae_; }
  const Flux2Dit& dit() const { return dit_; }

 private:
  Pipeline(PipelineConfig cfg, Tokenizer tok, Qwen3Encoder enc, Flux2Dit dit, Vae vae);

  // Decode latents (B, S, C) on the (latent_h, latent_w) grid to an image.
  ImageResult latents_to_image(const mlx::core::array& packed, int latent_h, int latent_w) const;

  PipelineConfig cfg_;
  Tokenizer tok_;
  Qwen3Encoder encoder_;
  Flux2Dit dit_;
  Vae vae_;
};

// Position-id builders (exposed for tests).
// Target latents: (0, h, w, 0) over a latent_h x latent_w grid -> (S, 4).
mlx::core::array latent_ids(int latent_h, int latent_w);
// Text: (0, 0, 0, l) -> (S_txt, 4).
mlx::core::array text_ids(int seq_len);
// Reference image i (0-based): (10*(i+1), h, w, 0) -> (S, 4).
mlx::core::array reference_ids(int latent_h, int latent_w, int ref_index);

}  // namespace imagerr
