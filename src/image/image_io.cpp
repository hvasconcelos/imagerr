#include "image/image_io.h"

#include <cmath>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include "mlx/ops.h"

namespace mx = mlx::core;

namespace imagerr {

DecodedImage decode_image(const uint8_t* data, size_t len) {
  int w = 0, h = 0, channels = 0;
  unsigned char* pixels =
      stbi_load_from_memory(data, static_cast<int>(len), &w, &h, &channels, /*req_comp=*/3);
  if (!pixels) {
    throw std::runtime_error(std::string("image: decode failed: ") + stbi_failure_reason());
  }
  DecodedImage img;
  img.width = w;
  img.height = h;
  img.rgb.assign(pixels, pixels + static_cast<size_t>(w) * h * 3);
  stbi_image_free(pixels);
  return img;
}

mx::array image_to_tensor(const DecodedImage& img) {
  mx::array u8(img.rgb.data(), {1, img.height, img.width, 3}, mx::uint8);
  mx::array f = mx::divide(mx::astype(u8, mx::float32), mx::array(255.0f));
  f = mx::subtract(mx::multiply(f, mx::array(2.0f)), mx::array(1.0f));  // [0,1] -> [-1,1]
  return mx::transpose(f, {0, 3, 1, 2});                                // NCHW
}

std::vector<uint8_t> tensor_to_rgb8(const mx::array& image, int* out_w, int* out_h) {
  const auto& s = image.shape();  // (B, 3, H, W)
  const int H = s[2], W = s[3];
  mx::array x = mx::slice(mx::astype(image, mx::float32), {0, 0, 0, 0}, {1, 3, H, W});
  x = mx::add(mx::divide(x, mx::array(2.0f)), mx::array(0.5f));
  x = mx::clip(x, mx::array(0.0f), mx::array(1.0f));
  x = mx::round(mx::multiply(x, mx::array(255.0f)));
  x = mx::contiguous(mx::transpose(mx::astype(x, mx::uint8), {0, 2, 3, 1}));  // (1, H, W, 3)
  mx::eval(x);
  const uint8_t* p = x.data<uint8_t>();
  *out_w = W;
  *out_h = H;
  return std::vector<uint8_t>(p, p + static_cast<size_t>(H) * W * 3);
}

std::vector<uint8_t> encode_png(const uint8_t* rgb, int width, int height) {
  std::vector<uint8_t> out;
  auto cb = [](void* ctx, void* data, int size) {
    auto* v = static_cast<std::vector<uint8_t>*>(ctx);
    v->insert(v->end(), static_cast<uint8_t*>(data), static_cast<uint8_t*>(data) + size);
  };
  if (!stbi_write_png_to_func(cb, &out, width, height, 3, rgb, width * 3)) {
    throw std::runtime_error("image: PNG encode failed");
  }
  return out;
}

void write_png(const std::string& path, const uint8_t* rgb, int width, int height) {
  if (!stbi_write_png(path.c_str(), width, height, 3, rgb, width * 3)) {
    throw std::runtime_error("image: cannot write '" + path + "'");
  }
}

}  // namespace imagerr
