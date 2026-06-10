# Model: FLUX.2 [klein] 4B

Black Forest Labs' rectified-flow transformer (Apache 2.0), distilled to
4 steps. imagerr loads the diffusers-layout repo
`black-forest-labs/FLUX.2-klein-4B` as canonical:

```
model_index.json                  Flux2KleinPipeline, is_distilled: true
transformer/                      Flux2Transformer2DModel (the DiT, ~3.9B)
text_encoder/                     Qwen3-4B (sharded safetensors)
tokenizer/                        Qwen2 BPE + chat_template.jinja
vae/                              AutoencoderKLFlux2
scheduler/                        FlowMatchEulerDiscreteScheduler
```

Implementation reference: the pinned diffusers sources snapshotted in
`reference/upstream/` (SHA in `reference/README.md`).

## Text encoder (`src/text/qwen3_encoder.*`)

Stock Qwen3-4B: 36 layers, hidden 2560, 32 query / 8 KV heads (GQA),
head_dim 128, per-head RMSNorm on Q/K before RoPE (θ=1e6), SwiGLU MLP.

The pipeline-specific part: a single full-sequence forward (no KV cache)
under a combined **causal + right-padding** additive mask, collecting HF
`hidden_states[9, 18, 27]` (index 0 is the embedding output, so tap *k* is
the output of decoder layer *k−1*). The three taps are concatenated per token
into `(1, 512, 7680)`. Padded positions are masked as **keys** but still
produce outputs as queries — the DiT consumes all 512 positions, matching HF.

## Transformer (`src/model/dit.*`)

`Flux2Transformer2DModel`: inner dim 3072 (24 heads × 128), **5 double-stream
+ 20 single-stream blocks**, SwiGLU ratio 3.0 (hidden 9216), eps 1e-6, no
guidance embedder (distilled).

- **Timestep embedding.** The pipeline hands the transformer `timestep/1000`
  (= sigma); the forward multiplies by 1000, runs the 256-channel DDPM
  sinusoid (`flip_sin_to_cos`, shift 0) and a 2-layer SiLU MLP → `temb`.
- **Modulations are shared.** `double_stream_modulation_img/txt` (2 sets) and
  `single_stream_modulation` (1 set) are computed **once per forward** from
  `temb` and reused by every block. Each set chunks to `(shift, scale, gate)`.
- **Double block.** Per stream: no-affine LayerNorm → `(1+scale)·x + shift` →
  QKV with per-head RMSNorm → joint attention over the concat **[text, image]**
  (text first!) → gated residual → no-affine LayerNorm + second modulation set
  → SwiGLU FF (`linear_in` → chunk-2 SiLU gate → `linear_out`) → gated
  residual. Text uses the `add_*_proj` / `to_add_out` / `ff_context` weights.
- **Single block.** Parallel (ViT-22B style): one fused
  `to_qkv_mlp_proj: 3072 → 3·3072 + 2·9216`, attention and SwiGLU computed in
  parallel from the same normed input, fused `to_out: 3072+9216 → 3072`, one
  modulation set, one gated residual.
- **Final layer.** `AdaLayerNormContinuous` — careful: it chunks
  **(scale, shift)**, the opposite order of the block modulations — then
  `proj_out: 3072 → 128`.

## RoPE (`src/model/rope4d.*`)

4 axes `(t, h, w, l)` × 32 dims each, θ=2000, **interleaved-pair** real
layout (`repeat_interleave`): per axis, `freqs = θ^(-2i/d)`, angles
`pos⊗freqs`, cos/sin duplicated per pair and concatenated across axes →
`(S, 128)`. Applied by hand-rolled pair rotation in fp32
(`x·cos + rotate(x)·sin` with `rotate = interleave(-x_odd, x_even)`) —
`mx::fast::rope` only supports 1D offsets.

Position ids: text `(0,0,0,ℓ)` ℓ=0..511; target latents `(0,h,w,0)`
row-major; reference image *i* `(10·(i+1), h, w, 0)`.

## VAE (`src/vae/vae.*`)

`AutoencoderKLFlux2` = the standard diffusers KL-VAE conv core (/8 spatial,
block channels [128, 256, 512, 512], GroupNorm(32) eps 1e-6, single-head
mid-block attention, asymmetric (0,1,0,1) downsample padding, nearest-2×
upsample) with two Flux2-specific pieces **outside** the conv core:

1. **2×2 patchify**: `(B, 32, H/8, W/8) → (B, 128, H/16, W/16)`, channel
   order `(c, ph, pw)`.
2. **Latent BatchNorm**: eval-mode running stats over the 128 patched
   channels (`bn.running_mean/var`, eps 1e-4) replace the usual
   scaling/shift factors: `z_norm = (patchify(z) − mean)/std` after encode,
   inverse before decode.

Encoding for image conditioning takes the posterior **mean** (`argmax` mode —
first half of the moment channels after `quant_conv`), no sampling. The whole
VAE runs fp32 (`force_upcast`). Tensors are NCHW at the API boundary; the
NHWC transposes for MLX convs are internal.

## Scheduler (`src/scheduler/flow_match.*`)

`sigmas = linspace(1, 1/n, n)` shifted by the **exponential** map
`σ' = e^μ / (e^μ + (1/σ − 1))`, terminal 0 appended;
`timesteps = σ'·1000`. μ comes from the klein pipeline's
`compute_empirical_mu(image_seq_len, num_steps)` — a piecewise formula with a
`>4300`-token branch — **not** the generic `calculate_shift`. Euler step:
`x ← x + (σ_{i+1} − σ_i)·v`, computed in fp32.

## Memory

| Configuration | resident |
|---|---|
| bf16 (default) | ~16.5 GB (encoder ~8, DiT ~7.8, VAE 0.3) |
| 8-bit (`--quantize 8`) | ~9 GB |
| 4-bit (`--quantize 4`) | ~5 GB |

At 1024×1024: 4096 image tokens + 512 text tokens = 4608-token attention.
