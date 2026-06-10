# imagerr

FLUX.2 [klein] 4B inference engine in C++17 on Apple MLX (Metal): text→image and
(text+images)→image editing. The product is `libimagerr.dylib` (stable C ABI,
`src/capi/imagerr.h`); the CLI and HTTP server are QA harnesses. Sibling project:
`~/Desktop/layerx/Code/mlxforge` (LLM engine) — several modules are vendored from
it (marked `// Vendored from mlxforge`); port upstream fixes manually.

## Build & test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

Deps are FetchContent-pinned in `cmake/Dependencies.cmake` (MLX v0.31.2). Bump
deliberately.

## Architecture (verified against HF configs + diffusers)

- Diffusers-layout repo `black-forest-labs/FLUX.2-klein-4B`: `transformer/`
  (5 double + 20 single stream blocks, dim 3072, 24 heads, SwiGLU 9216, QK
  RMSNorm, AdaLN modulation, 4-axis RoPE θ=2000 dims [32,32,32,32], in/out 128),
  `text_encoder/` (Qwen3-4B, taps hidden_states {9,18,27} → (B,512,7680)),
  `vae/` (KL /8, 32ch → 2×2 patchify → 128ch, eval-mode BatchNorm latent
  normalization), `scheduler/` (FlowMatchEuler, exponential dynamic shift with
  the pipeline's `compute_empirical_mu` — NOT the generic `calculate_shift` —
  4 steps distilled, no CFG).
- Position ids: text (0,0,0,ℓ); image (0,h,w,0); editing reference images
  t = 10·(i+1), sequence-concatenated after the target tokens.

## Invariants (hard-won; do not regress)

- **Golden-fixture-first**: every numerically-sensitive stage is gated against
  `.npy` fixtures from `reference/dump_ref.py` (diffusers) via
  `tests/support/reference.h` (`assert_close`). Build nothing on top of an
  ungated stage.
- **One GPU thread owns all MLX arrays** (they are thread-bound). The runtime
  engine loads and runs the model on its single worker thread.
- `mx::contiguous()` before `data<T>()` — `data<T>()` ignores strides.
- Attention masks are **additive bf16/fp16, never boolean** (MLX bug #2894).
- MLX convs are **NHWC**; the PyTorch reference is NCHW. Transpose at the
  boundaries, gate with fixtures.
- Compute dtype is **bf16** (checkpoint dtype; matches reference numerics).
  VAE runs fp32 (`force_upcast`).
- Initial noise comes from `mx::random::normal`; torch seeds are NOT
  reproducible here. Fixture tests inject the dumped `init_latents.npy`.
- 4-axis RoPE is hand-rolled (interleaved-pair layout) — `mx::fast::rope` only
  takes a 1D offset. Same approach as mlxforge's Qwen3-VL M-RoPE.

## Style

2-space indent, ~100 columns, C++17, no exceptions across the C ABI. Match
mlxforge conventions.
