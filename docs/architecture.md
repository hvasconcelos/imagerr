# Architecture

imagerr is a from-scratch C++17 inference engine for **FLUX.2 [klein] 4B** on
Apple MLX (Metal). One checkpoint covers text→image, instruction editing, and
multi-reference generation, step-distilled to 4 denoising steps with no
classifier-free guidance.

**The library is the product.** `libimagerr.dylib` exposes a stable C ABI
(`src/capi/imagerr.h`); the CLI (`imagerr-cli`) and the HTTP server
(`imagerr`) are QA harnesses built on the same engine and excluded from the
released artifact.

## Component map

```
src/
├── core/        config (diffusers model_index + per-component configs),
│                weights (safetensors loader, bf16/fp32 cast, quantization),
│                model_source (spec -> local dir), hf_download (libcurl),
│                env, logging (spdlog)
├── tokenizer/   byte-level BPE (from scratch, no Rust) + ChatML prompt render
├── text/        Qwen3-4B encoder: 36-layer forward, hidden-state taps
├── model/       Flux2 DiT (double/single blocks, AdaLN) + 4-axis RoPE
├── vae/         AutoencoderKLFlux2: conv core (fp32) + patchify + latent BN
├── scheduler/   FlowMatchEuler: linspace sigmas, empirical mu, exp shift
├── image/       stb decode (JPEG/PNG/BMP) + PNG encode
├── runtime/     pipeline (orchestration), engine (GPU worker thread + queue)
└── capi/        the C ABI (the product surface)
```

## Inference flow

```
prompt ──> Tokenizer ──> Qwen3Encoder ──────────────┐ (1, 512, 7680)
                                                    ▼
noise (B, S, 128) ──┐                       ┌── Flux2Dit ──┐  x4 Euler steps
ref images ─> VAE ──┴─> [target | refs] ───>│  velocity    │─> latents
              encode    seq concat          └──────────────┘
                                                    │
latents ─> unpack ─> BN denorm ─> unpatchify ─> VAE decode ─> RGB8 PNG
```

1. **Text encoding.** The prompt is rendered with the Qwen3 ChatML template
   (`enable_thinking=False`, generation prompt appended), tokenized,
   right-padded to 512 with `<|endoftext|>`. The Qwen3-4B forward collects HF
   `hidden_states[9, 18, 27]` and concatenates them per token into the
   `(1, 512, 7680)` embedding the DiT consumes (all 512 positions, pads
   included).
2. **Latent preparation.** Noise is sampled as `(1, 128, H/16, W/16)` and
   packed to `(1, H·W/256, 128)` tokens. For editing, each reference image is
   VAE-encoded (posterior mean), 2×2-patchified, BN-normalized, packed, and
   concatenated *after* the target tokens with position ids at `t = 10·(i+1)`.
3. **Denoising.** 4 flow-match Euler steps. Each step runs one DiT forward
   over `[text | target | refs]`; predictions are sliced to the target tokens;
   the Euler update happens in fp32 and is cast back to bf16.
4. **Decoding.** Final latents are unpacked to the grid, BN-denormalized,
   unpatchified to `(1, 32, H/8, W/8)`, and decoded by the conv VAE (fp32) to
   `[-1, 1]` RGB, then quantized to RGB8.

## Threading model

**One GPU worker thread owns every MLX array.** MLX arrays are thread-bound,
so the `Engine` loads the `Pipeline` on its worker thread and runs every job
there. Callers (`imagerr_generate`/`imagerr_edit`, the server handlers)
submit jobs through a mutex/condvar queue and block on a future. Progress
callbacks fire on the worker thread between denoise steps; returning non-zero
cancels the job. Requests serialize — one image generates at a time.

## Compute dtypes

| Stage | dtype | why |
|---|---|---|
| Text encoder, DiT | bf16 | checkpoint dtype; matches the reference numerics |
| Euler update | fp32 | the diffusers scheduler upcasts the sample |
| VAE conv core | fp32 | `force_upcast: true` in the VAE config |
| RoPE application | fp32 internally | mirrors diffusers `apply_rotary_emb` |

## Invariants (hard-won; see CLAUDE.md)

- Golden-fixture-first: every numerically-sensitive stage is gated against
  `.npy` fixtures from the diffusers reference (see [testing.md](testing.md)).
- `mx::contiguous()` before `data<T>()` — `data<T>()` ignores strides.
- Attention masks are additive bf16, never boolean (MLX #2894).
- MLX convs are NHWC; the PyTorch reference is NCHW. The transposes live
  inside `src/vae/vae.cpp` only.
- Initial noise comes from `mx::random::normal`; torch seeds are **not**
  reproducible here. Fixture tests inject the dumped noise tensor.

## Vendored code

Several modules are copy-adapted from the sibling project
`~/Desktop/layerx/Code/mlxforge` (LLM engine), marked
`// Vendored from mlxforge`: weights/env/logging/model_source/hf_download,
the BPE tokenizer, the test reference harness, and the ABI-guard script.
Upstream fixes must be ported manually.
