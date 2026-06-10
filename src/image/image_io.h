// Image decode/encode via stb (header-only, private to this TU).
// Decode adapts mlxforge src/vision/image_decode.h; PNG encode is new
// (stb_image_write).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "mlx/mlx.h"

namespace imagerr {

struct DecodedImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgb;  // H*W*3, row-major
};

// Decode JPEG/PNG/BMP/... bytes to RGB8. Throws std::runtime_error on failure.
DecodedImage decode_image(const uint8_t* data, size_t len);

// RGB8 (H, W, 3) -> (1, 3, H, W) float in [-1, 1] (the VAE input range).
mlx::core::array image_to_tensor(const DecodedImage& img);

// (B, 3, H, W) float in [-1, 1] -> RGB8 bytes of the first batch element,
// matching diffusers postprocess: clamp(x/2 + 0.5, 0, 1) * 255, round.
std::vector<uint8_t> tensor_to_rgb8(const mlx::core::array& image, int* out_w, int* out_h);

// Encode RGB8 to PNG bytes. Throws on failure.
std::vector<uint8_t> encode_png(const uint8_t* rgb, int width, int height);

// Convenience: write a PNG file.
void write_png(const std::string& path, const uint8_t* rgb, int width, int height);

}  // namespace imagerr
