# C ABI

`src/capi/imagerr.h` is the product surface: a stable, append-only C ABI for
embedding the engine in applications and language bindings (Node, Swift,
Rust, Python ctypes — anything that can call C).

## Contract

- No C++ types cross the boundary. Strings are UTF-8, NUL-terminated.
- Every fallible call takes `char** err`; on failure it returns the
  documented failure value and sets `*err` to a newly-allocated message the
  caller frees with `imagerr_string_free()`.
- Pixel buffers from generate/edit are freed with `imagerr_pixels_free()`.
- No C++ exception ever escapes; all implementations are try/catch-wrapped.
- **Append-only**: existing declarations never change. Additions bump
  `IMAGERR_ABI_VERSION`. `scripts/check-abi.sh` diffs the dylib's exported
  symbols against `cmake/abi-baseline.txt` and fails on any removal; it also
  fails if cpp-httplib symbols leak into the library.

## Reference

```c
#define IMAGERR_ABI_VERSION 1

const char* imagerr_version(void);
int         imagerr_abi_version(void);
void        imagerr_string_free(char* s);
void        imagerr_pixels_free(unsigned char* pixels);
```

### Engine lifecycle

```c
typedef struct { int quantize_bits; /* 0 | 4 | 8 */ } imagerr_engine_opts;

imagerr_engine* imagerr_engine_create(const char* model_spec,
                                      const imagerr_engine_opts* opts, char** err);
int  imagerr_engine_ready(imagerr_engine* engine, char** err);  /* blocks; 1 = ready */
void imagerr_engine_free(imagerr_engine* engine);
```

`model_spec` is a local diffusers-layout directory or a HuggingFace repo id
(`black-forest-labs/FLUX.2-klein-4B`). Creation returns immediately; the model
loads on the engine's worker thread (HF cache reused, downloaded otherwise).
The first generate/edit call — or `imagerr_engine_ready` — waits for the load.

### Generation

```c
typedef struct {
  int width, height;         /* <= 0 => 1024, rounded down to /16 */
  int steps;                 /* <= 0 => 4 */
  unsigned long long seed;   /* MLX RNG; NOT torch-seed-compatible */
} imagerr_gen_opts;

typedef struct { const unsigned char* data; size_t len; } imagerr_image_input;

/* Fires on the worker thread after each step; non-zero return cancels. */
typedef int (*imagerr_progress_cb)(int step, int total_steps, void* user);

int imagerr_generate(imagerr_engine*, const char* prompt, const imagerr_gen_opts*,
                     imagerr_progress_cb cb, void* user,
                     unsigned char** out_pixels, int* out_width, int* out_height,
                     char** err);

int imagerr_edit(imagerr_engine*, const char* prompt,
                 const imagerr_image_input* images, size_t n_images,
                 const imagerr_gen_opts*, imagerr_progress_cb cb, void* user,
                 unsigned char** out_pixels, int* out_width, int* out_height,
                 char** err);
```

Both are synchronous and return `0` on success with `*out_pixels` set to a
malloc'd RGB8 buffer (`width × height × 3`, row-major). `imagerr_edit` takes
one or more encoded reference images (PNG/JPEG/BMP bytes); when
`opts->width/height <= 0` the output takes the first reference's size.
Cancellation surfaces as a non-zero return with a "cancelled" error message.

Calls may run concurrently from any thread; the engine serializes them onto
its single GPU worker.

## Example

```c
#include <imagerr.h>
#include <stdio.h>

static int on_step(int step, int total, void* user) {
  fprintf(stderr, "step %d/%d\n", step, total);
  return 0;  /* continue */
}

int main(void) {
  char* err = NULL;
  imagerr_engine* e =
      imagerr_engine_create("black-forest-labs/FLUX.2-klein-4B", NULL, &err);
  if (!e) { fprintf(stderr, "%s\n", err); imagerr_string_free(err); return 1; }

  imagerr_gen_opts opts = { .width = 1024, .height = 1024, .steps = 4, .seed = 7 };
  unsigned char* pixels; int w, h;
  if (imagerr_generate(e, "a red cube on a blue table", &opts, on_step, NULL,
                       &pixels, &w, &h, &err) != 0) {
    fprintf(stderr, "%s\n", err); imagerr_string_free(err);
    imagerr_engine_free(e); return 1;
  }
  /* ... write pixels (w*h*3 RGB8) ... */
  imagerr_pixels_free(pixels);
  imagerr_engine_free(e);
  return 0;
}
```

Build against the installed artifacts (`make install` puts the dylib, the
header and `imagerr.pc` in place):

```sh
cc demo.c $(pkg-config --cflags --libs imagerr) -o demo
```
