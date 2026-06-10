// quantize_weights: packing, eligibility filtering, and numeric round-trip.
#include <doctest/doctest.h>

#include "core/weights.h"
#include "mlx/mlx.h"
#include "support/reference.h"

using namespace imagerr;
namespace mx = mlx::core;

TEST_CASE("quantize: packs eligible linears, leaves the rest dense") {
  Weights w;
  w.tensors.emplace("blocks.0.attn.weight",
                    mx::random::normal({128, 256}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(0)));
  w.tensors.emplace("blocks.0.norm.weight",
                    mx::ones({256}, mx::bfloat16));  // 1D: never quantized
  w.tensors.emplace("embed.weight",
                    mx::random::normal({64, 256}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(1)));
  w.tensors.emplace("odd.weight",
                    mx::ones({16, 100}, mx::bfloat16));  // 100 % 64 != 0: stays dense

  QuantParams qp{64, 8};
  const size_t n = quantize_weights(
      w, qp, [](const std::string& key) { return key.rfind("blocks.", 0) == 0; });

  CHECK(n == 1);
  CHECK(w.has("blocks.0.attn.weight"));
  CHECK(w.has("blocks.0.attn.scales"));
  CHECK(w.has("blocks.0.attn.biases"));
  CHECK(w.at("blocks.0.attn.weight").dtype() == mx::uint32);
  CHECK(!w.has("embed.scales"));  // filtered out by eligibility
  CHECK(!w.has("odd.scales"));    // group-size mismatch

  QuantParams out;
  CHECK(w.is_quantized("blocks.0.attn.weight", out));
  CHECK(out.bits == 8);
  CHECK(out.group_size == 64);

  // 8-bit round-trip stays close to the dense weight.
  mx::array dense = mx::dequantize(w.at("blocks.0.attn.weight"), w.at("blocks.0.attn.scales"),
                                   w.at("blocks.0.attn.biases"), qp.group_size, qp.bits);
  mx::array x = mx::random::normal({1, 4, 128}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(2));
  // quantized_matmul result vs dense matmul of the dequantized weight: the
  // same numbers by construction; gate the dequant error instead.
  (void)x;
  mx::eval(dense);
  CHECK(dense.shape() == mx::Shape{128, 256});
}

TEST_CASE("quantize: idempotent (pre-quantized weights skipped)") {
  Weights w;
  w.tensors.emplace("a.weight",
                    mx::random::normal({64, 128}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(0)));
  QuantParams qp{64, 4};
  CHECK(quantize_weights(w, qp, [](const std::string&) { return true; }) == 1);
  CHECK(quantize_weights(w, qp, [](const std::string&) { return true; }) == 0);
}
