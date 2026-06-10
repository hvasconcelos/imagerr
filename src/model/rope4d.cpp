#include "model/rope4d.h"

#include <stdexcept>

#include "mlx/ops.h"

namespace mx = mlx::core;

namespace imagerr {

std::pair<mx::array, mx::array> rope4d_cos_sin(const mx::array& ids,
                                               const std::vector<int>& axes_dims, float theta) {
  if (ids.ndim() != 2 || ids.shape()[1] != static_cast<int>(axes_dims.size())) {
    throw std::runtime_error("rope4d: ids must be (S, n_axes)");
  }
  const int S = ids.shape()[0];

  std::vector<mx::array> cos_parts, sin_parts;
  for (size_t a = 0; a < axes_dims.size(); ++a) {
    const int d = axes_dims[a];
    // freqs = theta ** (-arange(0, d, 2) / d)  -> (d/2,)
    mx::array idx = mx::arange(0, d, 2, mx::float32);
    mx::array freqs = mx::power(mx::array(theta), mx::negative(mx::divide(idx, mx::array(static_cast<float>(d)))));
    // angles = pos_a (S,1) * freqs (1,d/2) -> (S, d/2)
    mx::array pos = mx::astype(
        mx::slice(ids, {0, static_cast<int>(a)}, {S, static_cast<int>(a) + 1}), mx::float32);
    mx::array angles = mx::multiply(pos, mx::reshape(freqs, {1, d / 2}));
    // repeat-interleave pairs: (S, d/2) -> (S, d/2, 2) -> (S, d)
    auto interleave = [&](const mx::array& v) {
      mx::array e = mx::expand_dims(v, -1);
      return mx::reshape(mx::concatenate({e, e}, -1), {S, d});
    };
    cos_parts.push_back(interleave(mx::cos(angles)));
    sin_parts.push_back(interleave(mx::sin(angles)));
  }
  return {mx::concatenate(cos_parts, -1), mx::concatenate(sin_parts, -1)};
}

mx::array apply_rope4d(const mx::array& x, const mx::array& cos, const mx::array& sin) {
  const auto& s = x.shape();  // (B, H, S, D)
  const int B = s[0], H = s[1], S = s[2], D = s[3];

  mx::array xf = mx::astype(x, mx::float32);
  // Split interleaved pairs: (B,H,S,D) -> (B,H,S,D/2,2); rotated = (-imag, real).
  mx::array pairs = mx::reshape(xf, {B, H, S, D / 2, 2});
  mx::array x_real = mx::slice(pairs, {0, 0, 0, 0, 0}, {B, H, S, D / 2, 1});
  mx::array x_imag = mx::slice(pairs, {0, 0, 0, 0, 1}, {B, H, S, D / 2, 2});
  mx::array rotated =
      mx::reshape(mx::concatenate({mx::negative(x_imag), x_real}, -1), {B, H, S, D});

  mx::array c = mx::reshape(cos, {1, 1, S, D});
  mx::array si = mx::reshape(sin, {1, 1, S, D});
  return mx::astype(mx::add(mx::multiply(xf, c), mx::multiply(rotated, si)), x.dtype());
}

}  // namespace imagerr
