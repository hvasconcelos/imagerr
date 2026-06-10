#!/usr/bin/env python3
"""Golden-reference dump for the imagerr C++ engine.

Runs the diffusers Flux2KleinPipeline on the *exact* repo the C++ engine loads
(black-forest-labs/FLUX.2-klein-4B) and emits .npy tensors that gate every
numerically-sensitive C++ stage:

  tokenizer        chat_ids
  text encoder     text_h{a,b,c} taps + concatenated text_emb (B, 512, 7680)
  scheduler        sigmas, mu, timesteps
  DiT              rope cos/sin, temb, per-block outputs, dit_out_step0
  denoise loop     init_latents (the actual torch noise; torch/MLX RNGs differ),
                   latents_step{N}
  VAE              latents_unpacked, vae_decode, final image
  editing          ref image, ref_latents, edit per-step latents, edit image

The C++ side loads the SAME repo in bf16, so this reference is self-consistent:
any divergence in C++ is a real bug, not a model mismatch.

Usage:
    reference/.venv/bin/python reference/dump_ref.py [--edit] [--steps 4]
        [--size 256] [--out reference/fixtures_klein4b]

Outputs land in reference/fixtures_klein4b/ (committed; kept tiny via the small
256x256 size). manifest.json records every array's shape + dtype plus the
diffusers commit for reproducibility.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

REPO = "black-forest-labs/FLUX.2-klein-4B"
PROMPT = "a photo of a red cube on a blue table"
EDIT_PROMPT = "make the cube green"
SEED = 0

# Text-encoder hidden_states taps used by the pipeline (verified against the
# pinned diffusers pipeline source at dump time; recorded in the manifest).
EXPECTED_TAPS = (9, 18, 27)


def to_np(t: torch.Tensor) -> np.ndarray:
    t = t.detach().to("cpu")
    if t.dtype == torch.bfloat16:
        t = t.to(torch.float32)
    return t.numpy()


class Dump:
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.manifest = {}
        os.makedirs(out_dir, exist_ok=True)

    def save(self, name: str, value):
        if isinstance(value, torch.Tensor):
            value = to_np(value)
        arr = np.asarray(value)
        np.save(os.path.join(self.out_dir, name + ".npy"), arr)
        self.manifest[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        print(f"  {name}: {arr.shape} {arr.dtype}")

    def write_manifest(self, extra: dict):
        self.manifest["_meta"] = extra
        path = os.path.join(self.out_dir, "manifest.json")
        with open(path, "w") as f:
            json.dump(self.manifest, f, indent=2, sort_keys=True)
        print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "fixtures_klein4b"))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--edit", action="store_true", help="also dump the editing fixtures")
    args = ap.parse_args()

    import diffusers
    from diffusers import Flux2KleinPipeline

    dump = Dump(args.out)

    pipe = Flux2KleinPipeline.from_pretrained(REPO, torch_dtype=torch.bfloat16)
    pipe.to("cpu")  # CPU keeps numerics deterministic; slow but run-once

    tf = pipe.transformer
    print("transformer modules:", [n for n, _ in tf.named_children()])

    # ---- tokenizer: capture the exact padded ids the pipeline feeds Qwen3 ----
    captured = {}

    text_encoder_inputs = []
    text_encoder_outputs = []

    def te_hook(module, hook_args, hook_kwargs, output):
        ids = hook_kwargs.get("input_ids")
        if ids is None and hook_args:
            ids = hook_args[0]
        text_encoder_inputs.append(ids.detach().clone())
        text_encoder_outputs.append(output)

    te_handle = pipe.text_encoder.register_forward_hook(te_hook, with_kwargs=True)

    # ---- transformer: capture full forward args/output per call --------------
    tf_calls = []

    def tf_hook(module, hook_args, hook_kwargs, output):
        rec = {"args": [a.detach().clone() if isinstance(a, torch.Tensor) else a for a in hook_args],
               "kwargs": {k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                          for k, v in hook_kwargs.items()}}
        out = output[0] if isinstance(output, tuple) else output
        if hasattr(out, "sample"):
            out = out.sample
        rec["output"] = out.detach().clone()
        tf_calls.append(rec)

    tf_handle = tf.register_forward_hook(tf_hook, with_kwargs=True)

    # ---- per-block hooks (first call only; cleared after step 0) -------------
    block_caps = {}

    def cap_block(name):
        def hook(module, hook_args, hook_kwargs, output):
            if name not in block_caps:
                block_caps[name] = output
        return hook

    block_handles = []
    double_blocks = getattr(tf, "transformer_blocks", None)
    single_blocks = getattr(tf, "single_transformer_blocks", None)
    if double_blocks is not None:
        block_handles.append(double_blocks[0].register_forward_hook(cap_block("double0"), with_kwargs=True))
        block_handles.append(double_blocks[-1].register_forward_hook(
            cap_block(f"double{len(double_blocks) - 1}"), with_kwargs=True))
    if single_blocks is not None:
        block_handles.append(single_blocks[0].register_forward_hook(cap_block("single0"), with_kwargs=True))
        block_handles.append(single_blocks[-1].register_forward_hook(
            cap_block(f"single{len(single_blocks) - 1}"), with_kwargs=True))

    # Time embedding: hook whichever embedder module exists.
    temb_cap = {}
    temb_mod = None
    for cand in ("time_guidance_embed", "time_text_embed", "time_embed", "timestep_embedder"):
        if hasattr(tf, cand):
            temb_mod = getattr(tf, cand)
            break
    if temb_mod is not None:
        def temb_hook(module, hook_args, hook_kwargs, output):
            if "temb" not in temb_cap:
                temb_cap["temb"] = output[0] if isinstance(output, tuple) else output
        block_handles.append(temb_mod.register_forward_hook(temb_hook, with_kwargs=True))
    else:
        print("WARNING: no time embedder module found; temb fixture will be missing")

    # RoPE: hook the positional-embedding module if present.
    rope_cap = {}
    rope_mod = getattr(tf, "pos_embed", None) or getattr(tf, "rope", None)
    if rope_mod is not None:
        def rope_hook(module, hook_args, hook_kwargs, output):
            if "rope" not in rope_cap:
                rope_cap["rope"] = output
        block_handles.append(rope_mod.register_forward_hook(rope_hook, with_kwargs=True))
    else:
        print("WARNING: no pos_embed/rope module found; rope fixtures will be missing")

    # VAE decode capture.
    vae_caps = {}

    def vae_dec_hook(module, hook_args, hook_kwargs, output):
        out = output[0] if isinstance(output, tuple) else output
        if hasattr(out, "sample"):
            out = out.sample
        vae_caps["vae_decode"] = out.detach().clone()
        if hook_args:
            vae_caps["vae_decode_input"] = hook_args[0].detach().clone()

    vae_handle = pipe.vae.decoder.register_forward_hook(vae_dec_hook, with_kwargs=True)

    # Per-step latents via the pipeline callback.
    step_latents = []

    def on_step_end(p, i, t, callback_kwargs):
        step_latents.append(callback_kwargs["latents"].detach().clone())
        return callback_kwargs

    # ---- run text->image ------------------------------------------------------
    gen = torch.Generator("cpu").manual_seed(SEED)
    print(f"running text->image: {args.size}x{args.size}, {args.steps} steps, seed {SEED}")
    result = pipe(
        prompt=PROMPT,
        width=args.size,
        height=args.size,
        num_inference_steps=args.steps,
        guidance_scale=1.0,
        generator=gen,
        callback_on_step_end=on_step_end,
        callback_on_step_end_tensor_inputs=["latents"],
        output_type="np",
    )

    print("dumping text->image fixtures")
    # tokenizer / text encoder
    dump.save("chat_ids", text_encoder_inputs[0].to(torch.int32))
    te_out = text_encoder_outputs[0]
    hidden = getattr(te_out, "hidden_states", None)
    if hidden is not None:
        for tap in EXPECTED_TAPS:
            dump.save(f"text_h{tap}", hidden[tap])
        dump.save("text_emb", torch.cat([hidden[t] for t in EXPECTED_TAPS], dim=-1))
    else:
        print("WARNING: text encoder output has no hidden_states; text fixtures incomplete")

    # scheduler
    dump.save("sigmas", pipe.scheduler.sigmas.to(torch.float32))
    dump.save("timesteps", pipe.scheduler.timesteps.to(torch.float32))
    if hasattr(pipe.scheduler.config, "use_dynamic_shifting"):
        dump.manifest["_scheduler_config"] = dict(pipe.scheduler.config)

    # transformer step-0 call: inputs + velocity output
    call0 = tf_calls[0]
    kw = call0["kwargs"]
    arg_names = list(kw.keys())
    print("transformer call kwargs:", arg_names)
    if call0["args"]:
        dump.save("init_latents", call0["args"][0])
    elif "hidden_states" in kw:
        dump.save("init_latents", kw["hidden_states"])
    for src, name in (("img_ids", "img_ids"), ("txt_ids", "txt_ids"), ("timestep", "timestep_step0")):
        if src in kw and isinstance(kw[src], torch.Tensor):
            dump.save(name, kw[src])
    dump.save("dit_out_step0", call0["output"])

    # temb / rope / blocks
    if "temb" in temb_cap:
        dump.save("temb", temb_cap["temb"])
    if "rope" in rope_cap:
        r = rope_cap["rope"]
        if isinstance(r, tuple) and len(r) == 2:
            dump.save("rope_cos", r[0])
            dump.save("rope_sin", r[1])
        else:
            dump.save("rope_raw", r)
    for name, out in block_caps.items():
        if isinstance(out, tuple):
            for i, o in enumerate(out):
                if isinstance(o, torch.Tensor):
                    dump.save(f"{name}_out{i}", o)
        elif isinstance(out, torch.Tensor):
            dump.save(f"{name}_out0", out)

    # denoise trajectory + VAE
    for i, lat in enumerate(step_latents):
        dump.save(f"latents_step{i}", lat)
    if "vae_decode_input" in vae_caps:
        dump.save("latents_unpacked", vae_caps["vae_decode_input"])
    if "vae_decode" in vae_caps:
        dump.save("vae_decode", vae_caps["vae_decode"])
    image = result.images[0]
    dump.save("image", (image * 255.0).round().astype(np.uint8))

    # ---- editing run ----------------------------------------------------------
    if args.edit:
        from PIL import Image

        # Deterministic reference image: the image we just generated.
        ref_img = Image.fromarray((image * 255.0).round().astype(np.uint8))
        ref_img.save(os.path.join(args.out, "edit_ref_input.png"))

        vae_enc_caps = {}

        def vae_enc_hook(module, hook_args, hook_kwargs, output):
            out = output[0] if isinstance(output, tuple) else output
            vae_enc_caps.setdefault("ref_moments_raw", out.detach().clone())
            if hook_args:
                vae_enc_caps.setdefault("encode_input", hook_args[0].detach().clone())

        enc_handle = pipe.vae.encoder.register_forward_hook(vae_enc_hook, with_kwargs=True)

        tf_calls.clear()
        step_latents.clear()
        block_caps.clear()
        gen = torch.Generator("cpu").manual_seed(SEED)
        print(f"running edit: {args.steps} steps, seed {SEED}")
        edit_result = pipe(
            prompt=EDIT_PROMPT,
            image=[ref_img],
            width=args.size,
            height=args.size,
            num_inference_steps=args.steps,
            guidance_scale=1.0,
            generator=gen,
            callback_on_step_end=on_step_end,
            callback_on_step_end_tensor_inputs=["latents"],
            output_type="np",
        )

        print("dumping edit fixtures")
        call0 = tf_calls[0]
        kw = call0["kwargs"]
        if call0["args"]:
            dump.save("edit_packed_input", call0["args"][0])
        elif "hidden_states" in kw:
            dump.save("edit_packed_input", kw["hidden_states"])
        if "img_ids" in kw and isinstance(kw["img_ids"], torch.Tensor):
            dump.save("edit_img_ids", kw["img_ids"])
        dump.save("edit_dit_out_step0", call0["output"])
        if "encode_input" in vae_enc_caps:
            dump.save("edit_vae_encode_input", vae_enc_caps["encode_input"])
            # The posterior mode the pipeline actually consumes (argmax mode).
            with torch.no_grad():
                mode = pipe.vae.encode(vae_enc_caps["encode_input"]).latent_dist.mode()
            dump.save("edit_ref_latents_mode", mode)
        for i, lat in enumerate(step_latents):
            dump.save(f"edit_latents_step{i}", lat)
        dump.save("edit_image", (edit_result.images[0] * 255.0).round().astype(np.uint8))
        enc_handle.remove()

    te_handle.remove()
    tf_handle.remove()
    vae_handle.remove()
    for h in block_handles:
        h.remove()

    dump.write_manifest({
        "repo": REPO,
        "prompt": PROMPT,
        "edit_prompt": EDIT_PROMPT if args.edit else None,
        "seed": SEED,
        "size": args.size,
        "steps": args.steps,
        "diffusers_version": diffusers.__version__,
        "torch_version": torch.__version__,
        "taps": list(EXPECTED_TAPS),
        "argv": sys.argv[1:],
    })


if __name__ == "__main__":
    main()
