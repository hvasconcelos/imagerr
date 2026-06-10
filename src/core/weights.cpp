// Vendored from mlxforge src/core/weights.cpp; upstream fixes must be ported
// manually. Adapted: diffusers component dirs, basename auto-detection,
// configurable cast dtype (bf16 default), no MoE/vision/GGUF handling.
#include "core/weights.h"

#include <algorithm>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "core/logging.h"
#include "mlx/io.h"
#include "mlx/ops.h"

namespace mx = mlx::core;

namespace imagerr {

namespace {

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

const char* dtype_name(mx::Dtype dt) {
  if (dt == mx::float16) return "float16";
  if (dt == mx::bfloat16) return "bfloat16";
  if (dt == mx::float32) return "float32";
  if (dt == mx::int32) return "int32";
  if (dt == mx::uint32) return "uint32";
  return "other";
}

}  // namespace

std::optional<std::string> sanitize_key(const std::string& raw) {
  // BatchNorm's step counter is a training buffer, never read at inference.
  if (ends_with(raw, ".num_batches_tracked")) return std::nullopt;
  // Rotary position buffers are recomputed, never loaded as weights.
  if (ends_with(raw, ".inv_freq") || raw.find("rotary_emb.inv_freq") != std::string::npos) {
    return std::nullopt;
  }
  return raw;  // diffusers keys are already canonical per component
}

std::unordered_map<std::string, std::string> parse_shard_index(const nlohmann::json& index_json) {
  auto it = index_json.find("weight_map");
  if (it == index_json.end() || !it->is_object()) {
    throw std::runtime_error("safetensors index: missing 'weight_map' object");
  }
  return it->get<std::unordered_map<std::string, std::string>>();
}

std::vector<std::string> shard_files(
    const std::unordered_map<std::string, std::string>& weight_map) {
  std::set<std::string> uniq;
  for (const auto& [key, file] : weight_map) uniq.insert(file);
  return {uniq.begin(), uniq.end()};
}

const mx::array& Weights::at(const std::string& key) const {
  auto it = tensors.find(key);
  if (it == tensors.end()) {
    throw std::runtime_error("weights: missing tensor '" + key + "'");
  }
  return it->second;
}

bool Weights::is_quantized(const std::string& weight_key, QuantParams& out) const {
  static const std::string kWeightSuffix = ".weight";
  if (!ends_with(weight_key, kWeightSuffix)) return false;
  const std::string base = weight_key.substr(0, weight_key.size() - kWeightSuffix.size());
  if (!tensors.count(base + ".scales")) return false;
  auto it = quant.find(base);
  out = (it != quant.end()) ? it->second : QuantParams{};
  return true;
}

std::string Weights::summary() const {
  std::vector<std::string> keys;
  keys.reserve(tensors.size());
  for (const auto& [k, _] : tensors) keys.push_back(k);
  std::sort(keys.begin(), keys.end());

  std::ostringstream os;
  for (const auto& k : keys) {
    const auto& a = tensors.at(k);
    const auto& shape = a.shape();
    os << k << "  [";
    for (size_t i = 0; i < shape.size(); ++i) {
      os << shape[i] << (i + 1 < shape.size() ? ", " : "");
    }
    os << "]  " << dtype_name(a.dtype()) << "\n";
  }
  return os.str();
}

namespace {

// Merge one shard's tensors into `out`, applying sanitize + the dtype cast.
void absorb(std::unordered_map<std::string, mx::array>& out,
            const std::unordered_map<std::string, mx::array>& shard, mx::Dtype cast_dtype) {
  for (const auto& [raw, arr] : shard) {
    auto canon = sanitize_key(raw);
    if (!canon) continue;  // dropped buffer
    // Cast only floating tensors; packed quantized weights (uint32) and other
    // integer tensors are kept as-is.
    mx::array value = mx::issubdtype(arr.dtype(), mx::floating) && arr.dtype() != cast_dtype
                          ? mx::astype(arr, cast_dtype)
                          : arr;
    out.emplace(*canon, value);
  }
}

// Record quant params for every quantized weight: any base with a ".scales"
// sibling is quantized; group_size/bits come from the load options.
void index_quantized(Weights& w, const LoadOptions& opts) {
  static const std::string kScales = ".scales";
  for (const auto& [key, _] : w.tensors) {
    if (!ends_with(key, kScales)) continue;
    const std::string base = key.substr(0, key.size() - kScales.size());
    w.quant.emplace(base, opts.quant);
  }
}

}  // namespace

Weights load_weights(const std::string& component_dir, const LoadOptions& opts) {
  // diffusers components name their weights "diffusion_pytorch_model";
  // transformers components (the text encoder) use "model".
  static const char* kBasenames[] = {"diffusion_pytorch_model", "model"};

  Weights w;
  bool loaded = false;
  for (const char* base : kBasenames) {
    const std::string index_path = component_dir + "/" + base + ".safetensors.index.json";
    std::ifstream index_file(index_path);
    if (index_file) {
      nlohmann::json index_json;
      index_file >> index_json;
      auto weight_map = parse_shard_index(index_json);
      const auto files = shard_files(weight_map);
      const bool all_present = std::all_of(files.begin(), files.end(), [&](const std::string& f) {
        return std::ifstream(component_dir + "/" + f).good();
      });
      if (all_present) {
        log::debug("weights: sharded checkpoint, {} files", files.size());
        for (const auto& file : files) {
          log::debug("weights: loading shard {}", file);
          absorb(w.tensors, mx::load_safetensors(component_dir + "/" + file).first,
                 opts.cast_dtype);
        }
        loaded = true;
        break;
      }
      log::debug("weights: index.json shards absent; trying single file");
    }
    const std::string single = component_dir + "/" + base + ".safetensors";
    if (std::ifstream(single)) {
      log::debug("weights: single-file checkpoint '{}'", single);
      absorb(w.tensors, mx::load_safetensors(single).first, opts.cast_dtype);
      loaded = true;
      break;
    }
  }
  if (!loaded) {
    throw std::runtime_error("weights: no *.safetensors[.index.json] in '" + component_dir + "'");
  }

  index_quantized(w, opts);
  log::info("weights: loaded {} tensors from '{}'{}", w.tensors.size(), component_dir,
            w.quant.empty() ? "" : " (" + std::to_string(w.quant.size()) + " quantized)");
  return w;
}

size_t quantize_weights(Weights& w, const QuantParams& params,
                        const std::function<bool(const std::string&)>& eligible) {
  static const std::string kWeightSuffix = ".weight";
  std::vector<std::string> keys;
  for (const auto& [key, arr] : w.tensors) {
    if (!ends_with(key, kWeightSuffix)) continue;
    if (arr.ndim() != 2) continue;  // linears only — convs/norms/vectors stay dense
    if (arr.shape().back() % params.group_size != 0) continue;
    if (!mx::issubdtype(arr.dtype(), mx::floating)) continue;  // already packed
    const std::string base = key.substr(0, key.size() - kWeightSuffix.size());
    if (w.tensors.count(base + ".scales")) continue;  // pre-quantized
    if (!eligible(key)) continue;
    keys.push_back(key);
  }

  for (const auto& key : keys) {
    const std::string base = key.substr(0, key.size() - kWeightSuffix.size());
    auto parts = mx::quantize(w.tensors.at(key), params.group_size, params.bits);
    // affine mode: {packed weight, scales, biases}.
    w.tensors.erase(key);
    w.tensors.emplace(key, parts[0]);
    w.tensors.emplace(base + ".scales", parts[1]);
    w.tensors.emplace(base + ".biases", parts[2]);
    w.quant.emplace(base, params);
  }
  if (!keys.empty()) {
    log::info("weights: quantized {} linears to {}-bit (group {})", keys.size(), params.bits,
              params.group_size);
  }
  return keys.size();
}

}  // namespace imagerr
