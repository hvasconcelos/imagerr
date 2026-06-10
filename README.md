# imagerr

On-device image generation for Apple Silicon: a from-scratch **C++17
inference engine for FLUX.2 [klein] 4B** (Apache 2.0) on
[MLX](https://github.com/ml-explore/mlx) (Metal). One checkpoint covers
**text→image**, **instruction editing**, and **multi-reference generation**,
step-distilled to 4 denoising steps — no Python anywhere in the runtime.

The product is **`libimagerr.dylib`**: a stable, append-only C ABI
(`src/capi/imagerr.h`) for embedding in apps and language bindings. The CLI
and the OpenAI-Images-API HTTP server are QA harnesses on the same engine.

```sh
build/imagerr-cli generate "a photo of a red cube on a blue table" --out cube.png
build/imagerr-cli edit "make the cube green" --image cube.png --out green.png
```

512×512 in ~8 s of denoising (4 steps) on an M-series machine; 1024×1024 in
~75 s including model load. `--quantize 4` drops the footprint from ~16.5 GB
(bf16) to ~5 GB.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build
```

Requires macOS on Apple Silicon and the Xcode Metal toolchain. All
dependencies are FetchContent-pinned (MLX v0.31.2, doctest, spdlog, stb,
cpp-httplib); nothing else to install.

Targets: `libimagerr.dylib` (the product), `imagerr-cli`, `imagerr`
(HTTP server), `imagerr_tests`. Lean release:
`-DIMAGERR_BUILD_SERVER=OFF -DIMAGERR_BUILD_CLI=OFF`.

## Use

The first run downloads `black-forest-labs/FLUX.2-klein-4B` (~16 GB, reused
from the HuggingFace cache when present).

```sh
# text -> image
build/imagerr-cli generate "a golden retriever wearing a wizard hat" \
  --size 1024x1024 --seed 42 --out puppy.png

# editing / multi-reference (the output keeps the reference's size by default)
build/imagerr-cli edit "make it watercolor" --image puppy.png --out wc.png

# 4-bit quantized (~5 GB resident)
build/imagerr-cli generate "..." --quantize 4

# HTTP server (OpenAI Images API shape)
build/imagerr --port 8080
curl -s localhost:8080/v1/images/generations \
  -d '{"prompt":"a red cube on a blue table","seed":7}'
```

C ABI in one breath:

```c
imagerr_engine* e = imagerr_engine_create("black-forest-labs/FLUX.2-klein-4B", NULL, &err);
unsigned char* pixels; int w, h;
imagerr_generate(e, "a red cube", NULL, NULL, NULL, &pixels, &w, &h, &err);
/* pixels: RGB8 w*h*3 — free with imagerr_pixels_free */
```

## Correctness

Every numerically-sensitive stage is gated against `.npy` golden fixtures
dumped from the diffusers `Flux2KleinPipeline` (pinned commit): tokenizer ids
**byte-exact**, scheduler **exact**, RoPE tables exact, DiT step-0 velocity
corr 0.99997, VAE decode corr 0.999997, and the text-encoder's bf16
accumulation drift validated benign end-to-end (PSNR 32.9 dB feeding the C++
embeddings back through the torch pipeline). 43/43 tests green.

## Documentation

| Doc | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | component map, inference flow, threading model, invariants |
| [docs/model.md](docs/model.md) | the FLUX.2 klein architecture as implemented (DiT, encoder, VAE, scheduler) |
| [docs/capi.md](docs/capi.md) | C ABI reference, stability policy, example program |
| [docs/applications.md](docs/applications.md) | CLI and HTTP server usage |
| [docs/testing.md](docs/testing.md) | golden-fixture workflow, statistical gates, debugging |
| [docs/quantization.md](docs/quantization.md) | quantize-at-load details and footprints |

`CLAUDE.md` holds the contributor invariants; `reference/` holds the pinned
diffusers sources and the fixture dump script.

## License

imagerr code: © the imagerr project. FLUX.2 [klein] 4B weights: Apache 2.0
(Black Forest Labs).
