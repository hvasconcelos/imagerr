/* imagerr — FLUX.2 klein image generation engine on Apple MLX.
 *
 * Stable C ABI (the product surface; conventions follow mlxforge.h):
 *   - No C++ types cross the boundary; strings are UTF-8, NUL-terminated.
 *   - Every fallible call takes a `char** err`; on failure it returns the
 *     documented failure value and, if err is non-NULL, sets *err to a
 *     newly-allocated message the caller frees with imagerr_string_free().
 *   - Pixel buffers returned by generate/edit are freed with
 *     imagerr_pixels_free().
 *   - No C++ exception ever escapes.
 *   - Append-only: existing declarations never change; additions bump
 *     IMAGERR_ABI_VERSION. Guarded by scripts/check-abi.sh.
 */
#ifndef IMAGERR_H
#define IMAGERR_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IMAGERR_ABI_VERSION 1

/* Opaque engine handle: one loaded model + its GPU worker thread. */
typedef struct imagerr_engine imagerr_engine;

typedef struct {
  /* 0 = load checkpoint dtype; 4 or 8 = quantize linear weights at load. */
  int quantize_bits;
} imagerr_engine_opts;

typedef struct {
  int width;                /* <= 0 => 1024 (rounded down to /16) */
  int height;               /* <= 0 => 1024 (rounded down to /16) */
  int steps;                /* <= 0 => 4 (klein is 4-step distilled) */
  unsigned long long seed;  /* MLX RNG seed (not torch-compatible) */
} imagerr_gen_opts;

/* One encoded reference image (PNG/JPEG/BMP bytes). */
typedef struct {
  const unsigned char* data;
  size_t len;
} imagerr_image_input;

/* Progress callback: fires on the engine's worker thread after each denoise
 * step. Return 0 to continue, non-zero to cancel (the call then fails with a
 * "cancelled" error). */
typedef int (*imagerr_progress_cb)(int step, int total_steps, void* user);

/* ---- library ------------------------------------------------------------ */

const char* imagerr_version(void);
int imagerr_abi_version(void);
void imagerr_string_free(char* s);
void imagerr_pixels_free(unsigned char* pixels);

/* ---- engine lifecycle ---------------------------------------------------- */

/* Create an engine for `model_spec` (a local diffusers-layout directory or a
 * HuggingFace repo id such as "black-forest-labs/FLUX.2-klein-4B"). Loading
 * happens on the worker thread; the first generate/edit call waits for it.
 * `opts` may be NULL for defaults. Returns NULL on immediate failure. */
imagerr_engine* imagerr_engine_create(const char* model_spec, const imagerr_engine_opts* opts,
                                      char** err);

/* Block until the model finished loading. Returns 1 when ready, 0 on load
 * failure (with *err set). */
int imagerr_engine_ready(imagerr_engine* engine, char** err);

void imagerr_engine_free(imagerr_engine* engine);

/* ---- generation ----------------------------------------------------------- */

/* Text -> image. Synchronous. On success returns 0 and sets *out_pixels to a
 * malloc'd RGB8 buffer (*out_width x *out_height x 3, row-major; free with
 * imagerr_pixels_free). `opts`, `cb`, `user` may be NULL. Returns non-zero on
 * failure with *err set. */
int imagerr_generate(imagerr_engine* engine, const char* prompt, const imagerr_gen_opts* opts,
                     imagerr_progress_cb cb, void* user, unsigned char** out_pixels,
                     int* out_width, int* out_height, char** err);

/* (Text + reference images) -> image. `images` holds `n_images` encoded
 * reference images (>= 1). When opts->width/height are <= 0 the output takes
 * the first reference's size. Same output contract as imagerr_generate. */
int imagerr_edit(imagerr_engine* engine, const char* prompt, const imagerr_image_input* images,
                 size_t n_images, const imagerr_gen_opts* opts, imagerr_progress_cb cb,
                 void* user, unsigned char** out_pixels, int* out_width, int* out_height,
                 char** err);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* IMAGERR_H */
