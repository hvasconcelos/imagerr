# Testing & the golden-reference workflow

The non-negotiable guarantee: every numerically-sensitive C++ stage matches
the diffusers `Flux2KleinPipeline` reference. Nothing is built on top of an
ungated stage. This caught two real bugs during bring-up — both in fixture
semantics, zero in the model code — within minutes of the gates going live.

## The dump

`reference/dump_ref.py` runs the instrumented diffusers pipeline (pinned
commit — see `reference/README.md`) on CPU with a fixed prompt/seed at
256×256, 4 steps, and writes `.npy` fixtures to `reference/fixtures_klein4b/`
(committed, ~70 MB):

| Stage | Fixtures |
|---|---|
| tokenizer | `chat_ids` (the exact padded ids fed to Qwen3) |
| text encoder | `text_h9/h18/h27`, `text_emb` |
| scheduler | `sigmas`, `timesteps` |
| DiT inputs | `init_latents` (the actual torch noise), `txt_ids`, `img_ids`, `timestep_step0` |
| DiT stages | `temb`, `rope_cos/sin`, `double0/double4/single0/single19` outputs, `dit_out_step0` |
| trajectory | `latents_step0..3` |
| VAE | `latents_unpacked`, `vae_decode`, `image` |
| editing | `edit_packed_input`, `edit_img_ids`, `edit_vae_encode_input`, `edit_ref_latents_mode`, `edit_latents_step0..3`, `edit_image` |

`manifest.json` records shapes, dtypes, versions and arguments.

Setup and rerun:

```sh
python3.12 -m venv reference/.venv
reference/.venv/bin/pip install torch numpy pillow transformers accelerate \
  "git+https://github.com/huggingface/diffusers@<pinned SHA>"
reference/.venv/bin/python reference/dump_ref.py --edit
```

## Fixture-semantics traps (learned the hard way)

- `timestep_step0.npy` is the transformer **kwarg** — the pipeline already
  divided by 1000 (it is `sigma`, i.e. `1.0` at step 0). Don't divide again.
- `latents_unpacked.npy` is the **decoder module's input** — i.e. *after*
  `post_quant_conv`. `Vae::decode()` applies pqc itself; tests reconstruct
  the pre-decode latents from `latents_step3` instead.
- Initial noise is **injected from the fixture** (`init_latents.npy`); torch
  and MLX RNGs are not compatible, so production seeds differ from diffusers
  seeds by design.

## Exact vs statistical gates

Pure-math and single-op stages gate **elementwise** (`assert_close`, or exact
token equality): tokenizer ids, sigmas/timesteps, RoPE tables, position ids,
temb, VAE decode (fp32).

Deep bf16 stacks gate **statistically** (`assert_stats`: Pearson correlation
+ normalized MAE). HF and MLX round at different points (RMSNorm weight
multiply, RoPE application, softmax), and the per-layer ulp differences
compound over 36 encoder layers / 25 DiT blocks; attention-sink activations
reach |x| in the thousands, where bf16 ulps defeat any sane rtol/atol. A
structural bug (wrong RoPE layout, swapped chunk order, wrong mask) craters
the correlation; rounding drift does not. Measured baselines:

| Stage | corr | nmae |
|---|---|---|
| text_emb | 0.99992 | 0.087 |
| dit_out_step0 | 0.99997 | 0.006 |
| latents_step3 (4-step trajectory) | >0.995 | <0.10 |
| vae_decode | 0.999997 | 0.002 |

The encoder drift is validated benign end-to-end: feeding the C++ embeddings
into the torch pipeline (same seed/noise) reproduces the reference image at
**PSNR 32.9 dB** (mean pixel diff 3.2/255).

This mirrors mlxforge's lesson: *"decode-with-cache vs full-recompute logits
differ by fp16 accumulation order — compare argmax/exact tokens, not raw
logits at tight tolerance."*

## Running

```sh
ctest --test-dir build --output-on-failure
```

43 tests. Model-dependent tests self-skip while the snapshot is incomplete
(`imagerr::test::klein_model_ready()`); fixture-dependent tests self-skip
until the dump has run (`has_fixture()`). With both present, nothing skips.

## Debugging divergences

Set `IMAGERR_DEBUG_DUMP=/some/dir` and run the test binary: the opt-in
`debug: dump cpp stage outputs` case writes the C++ engine's stage outputs as
`.npy` (`cpp_text_emb.npy`, `cpp_dit_out_step0.npy`, …) so they can be
compared offline with numpy (correlation, error percentiles, where in the
tensor the divergence lives) instead of through first-divergence assertions.

## ABI guard

```sh
scripts/check-abi.sh                      # verify against cmake/abi-baseline.txt
UPDATE_BASELINE=1 scripts/check-abi.sh    # lock in new (append-only) symbols
```

Fails on any missing baseline symbol (a breaking change) and on cpp-httplib
symbols leaking into the dylib.
