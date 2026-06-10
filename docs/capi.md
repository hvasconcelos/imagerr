# C ABI

`src/capi/pictor.h` is the product surface: a stable, append-only C ABI for
embedding the engine in applications and language bindings (Node, Swift,
Rust, Python ctypes — anything that can call C).

## Contract

- No C++ types cross the boundary. Strings are UTF-8, NUL-terminated.
- Every fallible call takes `char** err`; on failure it returns the
  documented failure value and sets `*err` to a newly-allocated message the
  caller frees with `pictor_string_free()`.
- Pixel buffers from generate/edit are freed with `pictor_pixels_free()`.
- No C++ exception ever escapes; all implementations are try/catch-wrapped.
- **Append-only**: existing declarations never change. Additions bump
  `PICTOR_ABI_VERSION`. `scripts/check-abi.sh` diffs the dylib's exported
  symbols against `cmake/abi-baseline.txt` and fails on any removal; it also
  fails if cpp-httplib symbols leak into the library.

## Reference

```c
#define PICTOR_ABI_VERSION 1

const char* pictor_version(void);
int         pictor_abi_version(void);
void        pictor_string_free(char* s);
void        pictor_pixels_free(unsigned char* pixels);
```

### Engine lifecycle

```c
typedef struct { int quantize_bits; /* 0 | 4 | 8 */ } pictor_engine_opts;

pictor_engine* pictor_engine_create(const char* model_spec,
                                      const pictor_engine_opts* opts, char** err);
int  pictor_engine_ready(pictor_engine* engine, char** err);  /* blocks; 1 = ready */
void pictor_engine_free(pictor_engine* engine);
```

`model_spec` is a local diffusers-layout directory or a HuggingFace repo id
(`black-forest-labs/FLUX.2-klein-4B`). Creation returns immediately; the model
loads on the engine's worker thread (HF cache reused, downloaded otherwise).
The first generate/edit call — or `pictor_engine_ready` — waits for the load.

### Generation

```c
typedef struct {
  int width, height;         /* <= 0 => 1024, rounded down to /16 */
  int steps;                 /* <= 0 => 4 */
  unsigned long long seed;   /* MLX RNG; NOT torch-seed-compatible */
} pictor_gen_opts;

typedef struct { const unsigned char* data; size_t len; } pictor_image_input;

/* Fires on the worker thread after each step; non-zero return cancels. */
typedef int (*pictor_progress_cb)(int step, int total_steps, void* user);

int pictor_generate(pictor_engine*, const char* prompt, const pictor_gen_opts*,
                     pictor_progress_cb cb, void* user,
                     unsigned char** out_pixels, int* out_width, int* out_height,
                     char** err);

int pictor_edit(pictor_engine*, const char* prompt,
                 const pictor_image_input* images, size_t n_images,
                 const pictor_gen_opts*, pictor_progress_cb cb, void* user,
                 unsigned char** out_pixels, int* out_width, int* out_height,
                 char** err);
```

Both are synchronous and return `0` on success with `*out_pixels` set to a
malloc'd RGB8 buffer (`width × height × 3`, row-major). `pictor_edit` takes
one or more encoded reference images (PNG/JPEG/BMP bytes); when
`opts->width/height <= 0` the output takes the first reference's size.
Cancellation surfaces as a non-zero return with a "cancelled" error message.

Calls may run concurrently from any thread; the engine serializes them onto
its single GPU worker.

## Example

```c
#include <pictor.h>
#include <stdio.h>

static int on_step(int step, int total, void* user) {
  fprintf(stderr, "step %d/%d\n", step, total);
  return 0;  /* continue */
}

int main(void) {
  char* err = NULL;
  pictor_engine* e =
      pictor_engine_create("black-forest-labs/FLUX.2-klein-4B", NULL, &err);
  if (!e) { fprintf(stderr, "%s\n", err); pictor_string_free(err); return 1; }

  pictor_gen_opts opts = { .width = 1024, .height = 1024, .steps = 4, .seed = 7 };
  unsigned char* pixels; int w, h;
  if (pictor_generate(e, "a red cube on a blue table", &opts, on_step, NULL,
                       &pixels, &w, &h, &err) != 0) {
    fprintf(stderr, "%s\n", err); pictor_string_free(err);
    pictor_engine_free(e); return 1;
  }
  /* ... write pixels (w*h*3 RGB8) ... */
  pictor_pixels_free(pixels);
  pictor_engine_free(e);
  return 0;
}
```

Build against the installed artifacts (`make install` puts the dylib, the
header and `pictor.pc` in place):

```sh
cc demo.c $(pkg-config --cflags --libs pictor) -o demo
```
