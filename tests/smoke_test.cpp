// Build smoke: MLX links, runs a trivial Metal op, and the core lib is sane.
#include <doctest/doctest.h>

#include "core/version.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;

TEST_CASE("smoke: version string is set") {
  CHECK(std::string(imagerr::version()) == "0.1.0");
}

TEST_CASE("smoke: mlx evaluates a trivial graph") {
  mx::array a = mx::ones({2, 3});
  mx::array b = mx::sum(a * 2.0f);
  mx::eval(b);
  CHECK(b.item<float>() == doctest::Approx(12.0f));
}
