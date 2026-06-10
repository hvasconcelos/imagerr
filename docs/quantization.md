# Quantization

imagerr quantizes **at load**: the bf16 checkpoint is downloaded once and
`mx::quantize` (affine, group size 64) packs the eligible weights when the
engine starts. Deterministic, no dependence on third-party repacked repos.

```sh
imagerr-cli generate "..." --quantize 4      # or 8
```

C ABI: `imagerr_engine_opts{ .quantize_bits = 4 }`.

## What gets quantized

| Component | Quantized | Stays dense |
|---|---|---|
| DiT | all `transformer_blocks.*` and `single_transformer_blocks.*` linears (252 weights — QKV/out, fused single-block projections, SwiGLU in/out, both streams) | `x_embedder`, `context_embedder`, timestep MLP, the three modulation linears, `norm_out`, `proj_out`, all norm weights |
| Text encoder | all `model.layers.*` attention + MLP linears (100 weights) | token embedding (also the tied head), Q/K norms, layer norms |
| VAE | nothing | everything (convs aren't matmuls; it is 0.3 GB anyway) |

Rationale: the block linears are ~99% of the parameters; the embedders and
modulation path are small and condition every block, so the quality cost of
quantizing them isn't worth the negligible memory win.

Eligibility is mechanical (`quantize_weights` in `src/core/weights.cpp`):
2D `.weight` tensors whose last dim divides the group size, filtered by a
per-component key predicate. Packed weights get `.scales`/`.biases` siblings
and a `QuantParams` entry; the existing per-weight `is_quantized()` dispatch
in the DiT/encoder `linear()` paths then routes them through
`mx::quantized_matmul` — the same mechanism that would serve a pre-quantized
checkpoint.

## Footprint

| bits | resident | notes |
|---|---|---|
| bf16 | ~16.5 GB | default; matches the reference numerics |
| 8 | ~9 GB | visually indistinguishable in spot checks |
| 4 | ~5 GB | minor texture-level differences; fits 16 GB Macs |

## Pre-quantized repos (not supported in v1)

mlx-community/mflux-format pre-quantized exports use different key naming
than the diffusers layout. The loader's `.scales`-sibling detection would
handle the tensors themselves, but the key remap is unverified — quantize-at-
load is the supported path.
