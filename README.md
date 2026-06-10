# imagerr

On-device image generation for Apple Silicon: a from-scratch C++17 inference
engine for **FLUX.2 [klein] 4B** (Apache 2.0) on [MLX](https://github.com/ml-explore/mlx)
(Metal). One model covers text→image, instruction editing, and multi-reference
generation, step-distilled to 4 steps.

The product is **`libimagerr.dylib`** — a stable C ABI (`src/capi/imagerr.h`)
for embedding in apps and language bindings. The CLI and HTTP server are QA
harnesses on the same engine.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build
```

Requires macOS on Apple Silicon and the Xcode Metal toolchain. Dependencies
are FetchContent-pinned (MLX v0.31.2, doctest, spdlog, stb, cpp-httplib).

## Use

```sh
# text -> image (downloads black-forest-labs/FLUX.2-klein-4B on first run, ~16GB)
build/imagerr-cli generate "a photo of a red cube on a blue table" --out cube.png

# editing / multi-reference
build/imagerr-cli edit "make the cube green" --image cube.png --out green.png

# quantized (less memory: ~5GB at 4-bit vs ~16.5GB bf16)
build/imagerr-cli generate "..." --quantize 4

# HTTP server (OpenAI Images API shape)
build/imagerr --port 8080
curl -s localhost:8080/v1/images/generations -d '{"prompt":"a red cube","seed":1}'
```

C ABI:

```c
imagerr_engine* e = imagerr_engine_create("black-forest-labs/FLUX.2-klein-4B", NULL, &err);
unsigned char* pixels; int w, h;
imagerr_generate(e, "a red cube", NULL, NULL, NULL, &pixels, &w, &h, &err);
/* pixels: RGB8, w*h*3; free with imagerr_pixels_free */
```

## Correctness

Every numerically-sensitive stage (tokenizer ids, text-encoder hidden states,
scheduler sigmas, DiT per-block outputs, denoise trajectory, VAE decode) is
gated against `.npy` golden fixtures dumped from the diffusers
`Flux2KleinPipeline` (`reference/dump_ref.py`, pinned SHA). See `CLAUDE.md`
for the invariants.

## License

The code is for the imagerr project; FLUX.2 klein 4B weights are Apache 2.0
(Black Forest Labs).
