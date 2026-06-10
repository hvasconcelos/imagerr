# Golden reference fixtures

`dump_ref.py` runs the diffusers `Flux2KleinPipeline` on the exact repo the C++
engine loads (`black-forest-labs/FLUX.2-klein-4B`) and dumps `.npy` tensors that
gate every numerically-sensitive C++ stage. Any divergence in C++ is a real bug,
not a model mismatch.

## Setup

```sh
python3 -m venv reference/.venv
reference/.venv/bin/pip install -U torch numpy pillow transformers accelerate sentencepiece
# Flux2 support lives on diffusers main; pin the exact commit used for the
# committed fixtures (recorded in fixtures_klein4b/manifest.json):
reference/.venv/bin/pip install "git+https://github.com/huggingface/diffusers@0cc1cdb2ee2f2275ed7cf65ca8e6d6360e3b9139"
```

## Dump

```sh
reference/.venv/bin/python reference/dump_ref.py --edit
```

Defaults: 256x256, 4 steps, seed 0, CPU (deterministic, slow — run once).
Fixtures land in `reference/fixtures_klein4b/` and are committed; the small
image size keeps them tiny. `manifest.json` records shapes, dtypes, the
diffusers/torch versions, and the dump arguments.

## Notes

- Initial noise is dumped (`init_latents`) rather than re-derived: torch and
  MLX RNGs differ, so the C++ fixture tests inject this tensor. Production uses
  `mx::random::normal` and is not seed-compatible with diffusers (documented).
- The text-encoder hidden-state taps (layers 9/18/27) are asserted at dump time
  and recorded in the manifest; the C++ encoder resolves its tap indices from
  these fixtures.
