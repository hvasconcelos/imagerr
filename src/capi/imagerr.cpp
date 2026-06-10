// C ABI implementation: thin exception-safe wrappers over imagerr::Engine.
#include "capi/imagerr.h"

#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "core/version.h"
#include "runtime/engine.h"

namespace {

char* dup_string(const std::string& s) {
  char* out = static_cast<char*>(std::malloc(s.size() + 1));
  if (out) std::memcpy(out, s.c_str(), s.size() + 1);
  return out;
}

void set_err(char** err, const std::string& message) {
  if (err) *err = dup_string(message);
}

imagerr::GenerateOptions to_options(const imagerr_gen_opts* opts, imagerr_progress_cb cb,
                                    void* user) {
  imagerr::GenerateOptions o;
  if (opts) {
    if (opts->width > 0) o.width = opts->width;
    if (opts->height > 0) o.height = opts->height;
    if (opts->steps > 0) o.steps = opts->steps;
    o.seed = opts->seed;
  }
  if (cb) {
    o.progress = [cb, user](int step, int total) { return cb(step, total, user) == 0; };
  }
  return o;
}

int deliver(const imagerr::ImageResult& img, unsigned char** out_pixels, int* out_width,
            int* out_height, char** err) {
  unsigned char* buf = static_cast<unsigned char*>(std::malloc(img.rgb.size()));
  if (!buf) {
    set_err(err, "out of memory");
    return 1;
  }
  std::memcpy(buf, img.rgb.data(), img.rgb.size());
  *out_pixels = buf;
  if (out_width) *out_width = img.width;
  if (out_height) *out_height = img.height;
  return 0;
}

}  // namespace

struct imagerr_engine {
  imagerr::Engine impl;
  imagerr_engine(const char* spec, const imagerr::EngineOptions& opts) : impl(spec, opts) {}
};

extern "C" {

const char* imagerr_version(void) { return imagerr::version(); }

int imagerr_abi_version(void) { return IMAGERR_ABI_VERSION; }

void imagerr_string_free(char* s) { std::free(s); }

void imagerr_pixels_free(unsigned char* pixels) { std::free(pixels); }

imagerr_engine* imagerr_engine_create(const char* model_spec, const imagerr_engine_opts* opts,
                                      char** err) {
  if (!model_spec || !*model_spec) {
    set_err(err, "model_spec is required");
    return nullptr;
  }
  try {
    imagerr::EngineOptions o;
    if (opts) o.quantize_bits = opts->quantize_bits;
    return new imagerr_engine(model_spec, o);
  } catch (const std::exception& e) {
    set_err(err, e.what());
    return nullptr;
  } catch (...) {
    set_err(err, "unknown error");
    return nullptr;
  }
}

int imagerr_engine_ready(imagerr_engine* engine, char** err) {
  if (!engine) {
    set_err(err, "engine is NULL");
    return 0;
  }
  try {
    std::string load_err;
    if (engine->impl.wait_ready(&load_err)) return 1;
    set_err(err, load_err);
    return 0;
  } catch (const std::exception& e) {
    set_err(err, e.what());
    return 0;
  }
}

int imagerr_generate(imagerr_engine* engine, const char* prompt, const imagerr_gen_opts* opts,
                     imagerr_progress_cb cb, void* user, unsigned char** out_pixels,
                     int* out_width, int* out_height, char** err) {
  if (!engine || !prompt || !out_pixels) {
    set_err(err, "engine, prompt and out_pixels are required");
    return 1;
  }
  try {
    return deliver(engine->impl.generate(prompt, to_options(opts, cb, user)), out_pixels,
                   out_width, out_height, err);
  } catch (const std::exception& e) {
    set_err(err, e.what());
    return 1;
  } catch (...) {
    set_err(err, "unknown error");
    return 1;
  }
}

int imagerr_edit(imagerr_engine* engine, const char* prompt, const imagerr_image_input* images,
                 size_t n_images, const imagerr_gen_opts* opts, imagerr_progress_cb cb,
                 void* user, unsigned char** out_pixels, int* out_width, int* out_height,
                 char** err) {
  if (!engine || !prompt || !out_pixels || !images || n_images == 0) {
    set_err(err, "engine, prompt, images and out_pixels are required");
    return 1;
  }
  try {
    std::vector<std::vector<uint8_t>> refs;
    refs.reserve(n_images);
    for (size_t i = 0; i < n_images; ++i) {
      if (!images[i].data || images[i].len == 0) {
        set_err(err, "images[" + std::to_string(i) + "] is empty");
        return 1;
      }
      refs.emplace_back(images[i].data, images[i].data + images[i].len);
    }
    return deliver(engine->impl.edit(prompt, refs, to_options(opts, cb, user)), out_pixels,
                   out_width, out_height, err);
  } catch (const std::exception& e) {
    set_err(err, e.what());
    return 1;
  } catch (...) {
    set_err(err, "unknown error");
    return 1;
  }
}

void imagerr_engine_free(imagerr_engine* engine) { delete engine; }

}  // extern "C"
