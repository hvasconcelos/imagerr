// Load, sanitize and dtype-cast model weights from safetensors.
// Vendored from mlxforge src/core/weights.h; upstream fixes must be ported
// manually. Adapted for diffusers component directories: each component
// (transformer/, vae/, text_encoder/) is loaded separately, weight basenames
// are auto-detected (diffusion_pytorch_model vs model), and floating tensors
// are cast to bf16 by default (the checkpoint/compute dtype).
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/config.h"
#include "mlx/array.h"

namespace imagerr {

// Canonicalize a raw safetensors key. Returns the canonical key, or nullopt to
// drop the tensor (buffers we never use, e.g. BatchNorm's num_batches_tracked).
// Pure string logic — unit tested.
std::optional<std::string> sanitize_key(const std::string& raw);

// Parse a safetensors index JSON's "weight_map" (tensor key -> shard filename).
std::unordered_map<std::string, std::string> parse_shard_index(const nlohmann::json& index_json);

// The unique shard filenames referenced by a weight_map, sorted for determinism.
std::vector<std::string> shard_files(
    const std::unordered_map<std::string, std::string>& weight_map);

struct LoadOptions {
  // Cast target for floating tensors. The VAE wants fp32 (force_upcast); the
  // transformer and text encoder load bf16. Integer tensors (packed quantized
  // weights) are never cast.
  mlx::core::Dtype cast_dtype = mlx::core::bfloat16;
  // Quant params recorded for any pre-quantized weight (".scales" sibling).
  QuantParams quant{};
};

struct Weights {
  std::unordered_map<std::string, mlx::core::array> tensors;
  // Quant params for each quantized weight, keyed by the weight base (the key
  // without the trailing ".weight"). A weight is quantized iff "<base>.scales"
  // is present in `tensors`; this map records its group_size/bits. Dense
  // weights have no entry here.
  std::unordered_map<std::string, QuantParams> quant;

  bool has(const std::string& key) const { return tensors.count(key) > 0; }
  // Throws std::runtime_error naming the key if absent.
  const mlx::core::array& at(const std::string& key) const;
  size_t size() const { return tensors.size(); }

  // Whether `weight_key` (ending in ".weight") is an integer-quantized weight,
  // i.e. it has a sibling "<base>.scales" tensor. On true, fills `out` with the
  // weight's quant params (from `quant`, falling back to QuantParams defaults).
  bool is_quantized(const std::string& weight_key, QuantParams& out) const;

  // Human-readable "key  [shape]  dtype" dump, sorted by key.
  std::string summary() const;
};

// Load every weight tensor from one diffusers component directory (e.g.
// "<model>/transformer"), applying sanitize and the dtype cast. Handles both
// single-file and sharded (index JSON) layouts with either the diffusers
// ("diffusion_pytorch_model") or transformers ("model") basename. Throws if no
// safetensors are found.
Weights load_weights(const std::string& component_dir, const LoadOptions& opts = {});

// Quantize-at-load (M7): group-quantize every eligible 2D ".weight" tensor
// in-place with mx::quantize (affine, group_size from `params`), replacing the
// dense tensor with the packed weight + ".scales"/".biases" siblings and
// recording `params` in `quant`. `eligible` filters by canonical key; tensors
// whose last dim is not divisible by the group size are left dense. Returns
// the number of quantized weights.
size_t quantize_weights(Weights& w, const QuantParams& params,
                        const std::function<bool(const std::string&)>& eligible);

}  // namespace imagerr
