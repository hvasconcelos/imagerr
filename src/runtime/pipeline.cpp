#include "runtime/pipeline.h"

#include <stdexcept>

#include "core/logging.h"
#include "core/weights.h"
#include "image/image_io.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;

namespace imagerr {

namespace {
constexpr auto kDtype = mx::bfloat16;

// (B, C, H, W) -> (B, H*W, C)  (the pipeline's _pack_latents).
mx::array pack_latents(const mx::array& z) {
  const auto& s = z.shape();
  return mx::transpose(mx::reshape(z, {s[0], s[1], s[2] * s[3]}), {0, 2, 1});
}

// (B, H*W, C) on a row-major (h, w) grid -> (B, C, H, W). Generation ids are
// emitted row-major, so the scatter in _unpack_latents_with_ids is a reshape.
mx::array unpack_latents(const mx::array& packed, int latent_h, int latent_w) {
  const auto& s = packed.shape();  // (B, S, C)
  mx::array v = mx::reshape(packed, {s[0], latent_h, latent_w, s[2]});
  return mx::transpose(v, {0, 3, 1, 2});
}

mx::array make_ids(int t, int h, int w, int l) {
  // cartesian_prod(arange(t_dim), arange(h), arange(w), arange(l)) flattened
  // row-major; here exactly one of the dims is > 1 per use, except latents
  // (h, w both > 1) — build the general product.
  std::vector<int32_t> out;
  out.reserve(static_cast<size_t>(std::max(t, 1)) * h * w * l * 4);
  for (int ti = 0; ti < std::max(t, 1); ++ti) {
    for (int hi = 0; hi < h; ++hi) {
      for (int wi = 0; wi < w; ++wi) {
        for (int li = 0; li < l; ++li) {
          out.push_back(ti);
          out.push_back(hi);
          out.push_back(wi);
          out.push_back(li);
        }
      }
    }
  }
  return mx::array(out.data(), {static_cast<int>(out.size() / 4), 4}, mx::int32);
}
}  // namespace

mx::array latent_ids(int latent_h, int latent_w) { return make_ids(1, latent_h, latent_w, 1); }

mx::array text_ids(int seq_len) { return make_ids(1, 1, 1, seq_len); }

mx::array reference_ids(int latent_h, int latent_w, int ref_index) {
  mx::array ids = make_ids(1, latent_h, latent_w, 1);
  // t = 10 * (i + 1) on the first coordinate.
  mx::array t_col = mx::full({ids.shape()[0], 1}, 10 * (ref_index + 1), mx::int32);
  mx::array rest = mx::slice(ids, {0, 1}, {ids.shape()[0], 4});
  return mx::concatenate({t_col, rest}, 1);
}

Pipeline::Pipeline(PipelineConfig cfg, Tokenizer tok, Qwen3Encoder enc, Flux2Dit dit, Vae vae)
    : cfg_(std::move(cfg)),
      tok_(std::move(tok)),
      encoder_(std::move(enc)),
      dit_(std::move(dit)),
      vae_(std::move(vae)) {}

Pipeline Pipeline::load(const std::string& model_dir, int quantize_bits) {
  log::init();
  if (quantize_bits != 0 && quantize_bits != 4 && quantize_bits != 8) {
    throw std::runtime_error("pipeline: quantize_bits must be 0, 4 or 8");
  }
  PipelineConfig cfg = PipelineConfig::from_dir(model_dir);
  Tokenizer tok = Tokenizer::from_model_dir(model_dir);

  const QuantParams qp{/*group_size=*/64, /*bits=*/quantize_bits};

  log::info("pipeline: loading text encoder");
  Weights enc_w = load_weights(model_dir + "/text_encoder");
  if (quantize_bits) {
    // Attention + MLP linears only; the embedding (also the tied head) and
    // norms stay dense for quality.
    quantize_weights(enc_w, qp, [](const std::string& key) {
      return key.rfind("model.layers.", 0) == 0;
    });
  }
  Qwen3Encoder enc(cfg.text_encoder, std::move(enc_w));

  log::info("pipeline: loading transformer");
  Weights dit_w = load_weights(model_dir + "/transformer");
  if (quantize_bits) {
    // Block linears (~99% of DiT params). Embedders, timestep MLP, modulation
    // and proj_out stay dense — small and modulation-critical.
    quantize_weights(dit_w, qp, [](const std::string& key) {
      return key.rfind("transformer_blocks.", 0) == 0 ||
             key.rfind("single_transformer_blocks.", 0) == 0;
    });
  }
  Flux2Dit dit(cfg.transformer, std::move(dit_w));
  log::info("pipeline: loading vae");
  LoadOptions vae_opts;
  vae_opts.cast_dtype = mx::float32;  // force_upcast
  Vae vae(cfg.vae, load_weights(model_dir + "/vae", vae_opts));
  log::info("pipeline: ready");
  return Pipeline(std::move(cfg), std::move(tok), std::move(enc), std::move(dit), std::move(vae));
}

mx::array Pipeline::denoise(const mx::array& text_emb, int latent_h, int latent_w,
                            const GenerateOptions& opts,
                            const std::vector<mx::array>& ref_latents_packed,
                            const std::vector<std::pair<int, int>>& ref_grids) const {
  const int S_img = latent_h * latent_w;
  const int packed_c = cfg_.vae.packed_latent_channels();

  // Initial noise: packed (B, S_img, C). Fixture path injects the dumped
  // tensor; production samples MLX-side (documented: not torch-seed-compatible).
  mx::array latents = opts.init_latents
                          ? mx::astype(*opts.init_latents, kDtype)
                          : mx::astype(pack_latents(mx::random::normal(
                                           {1, packed_c, latent_h, latent_w}, mx::float32,
                                           0.0f, 1.0f,
                                           mx::random::key(opts.seed))),
                                       kDtype);

  // Position ids: target grid, then each reference with its t offset.
  mx::array img_ids = latent_ids(latent_h, latent_w);
  mx::array ref_concat = latents;  // placeholder; rebuilt below if refs exist
  bool has_refs = !ref_latents_packed.empty();
  if (has_refs) {
    std::vector<mx::array> id_parts{img_ids};
    std::vector<mx::array> lat_parts;
    for (size_t i = 0; i < ref_latents_packed.size(); ++i) {
      id_parts.push_back(reference_ids(ref_grids[i].first, ref_grids[i].second,
                                       static_cast<int>(i)));
      lat_parts.push_back(mx::astype(ref_latents_packed[i], kDtype));
    }
    img_ids = mx::concatenate(id_parts, 0);
    ref_concat = mx::concatenate(lat_parts, 1);
  }
  mx::array txt_ids = text_ids(text_emb.shape()[1]);

  // Schedule from the *target* token count (latents.shape[1] in the pipeline).
  Schedule sched = make_schedule(opts.steps, S_img, cfg_.scheduler);

  for (int i = 0; i < opts.steps; ++i) {
    // Pipeline: timestep = sigma*1000 in fp32, /1000 handed to the DiT.
    const float timestep_over_1000 = sched.timesteps[i] / 1000.0f;

    mx::array model_input =
        has_refs ? mx::concatenate({latents, ref_concat}, 1) : latents;
    mx::array v = dit_.forward(model_input, text_emb, timestep_over_1000, txt_ids, img_ids);
    // Keep only the target-token predictions.
    v = mx::slice(v, {0, 0, 0}, {1, S_img, v.shape()[2]});

    // Euler step in fp32 (the scheduler upcasts), then back to compute dtype.
    mx::array x32 = mx::astype(latents, mx::float32);
    x32 = mx::add(x32, mx::multiply(mx::array(sched.dt(i)), mx::astype(v, mx::float32)));
    latents = mx::astype(x32, kDtype);
    mx::eval(latents);

    if (opts.progress && !opts.progress(i + 1, opts.steps)) {
      throw std::runtime_error("cancelled");
    }
    log::debug("pipeline: step {}/{} done", i + 1, opts.steps);
  }
  return latents;
}

ImageResult Pipeline::latents_to_image(const mx::array& packed, int latent_h,
                                       int latent_w) const {
  mx::array z = unpack_latents(mx::astype(packed, mx::float32), latent_h, latent_w);
  z = vae_.bn_denormalize(z);
  z = Vae::unpatchify(z);
  mx::array image = vae_.decode(z);
  mx::eval(image);

  ImageResult r;
  r.rgb = tensor_to_rgb8(image, &r.width, &r.height);
  return r;
}

ImageResult Pipeline::generate(const std::string& prompt, const GenerateOptions& opts) const {
  const int factor = cfg_.vae.spatial_factor();  // 16
  const int width = std::max(factor, (opts.width / factor) * factor);
  const int height = std::max(factor, (opts.height / factor) * factor);
  const int latent_h = height / factor;
  const int latent_w = width / factor;

  auto padded = tok_.encode_padded(Tokenizer::render_chat_prompt(prompt));
  mx::array text_emb = encoder_.encode(padded.ids, padded.n_real);
  mx::eval(text_emb);
  log::debug("pipeline: text encoded ({} real tokens)", padded.n_real);

  mx::array latents = denoise(text_emb, latent_h, latent_w, opts, {}, {});
  return latents_to_image(latents, latent_h, latent_w);
}

ImageResult Pipeline::edit(const std::string& prompt,
                           const std::vector<std::vector<uint8_t>>& reference_images,
                           const GenerateOptions& opts) const {
  const int factor = cfg_.vae.spatial_factor();

  // Encode each reference: decode -> [-1,1] tensor (cropped to /16) -> VAE
  // posterior mean -> patchify -> BN normalize -> pack.
  std::vector<mx::array> refs;
  std::vector<std::pair<int, int>> grids;
  int default_w = opts.width, default_h = opts.height;
  for (const auto& bytes : reference_images) {
    DecodedImage img = decode_image(bytes.data(), bytes.size());
    const int w16 = (img.width / factor) * factor;
    const int h16 = (img.height / factor) * factor;
    if (w16 < factor || h16 < factor) {
      throw std::runtime_error("edit: reference image too small");
    }
    mx::array t = image_to_tensor(img);
    t = mx::slice(t, {0, 0, 0, 0}, {1, 3, h16, w16});  // top-left crop to /16

    mx::array z = vae_.encode_mode(t);
    z = vae_.bn_normalize(Vae::patchify(z));
    grids.emplace_back(h16 / factor, w16 / factor);
    refs.push_back(mx::astype(pack_latents(z), kDtype));
    if (default_w <= 0) default_w = w16;
    if (default_h <= 0) default_h = h16;
  }

  GenerateOptions o = opts;
  o.width = default_w > 0 ? default_w : 1024;
  o.height = default_h > 0 ? default_h : 1024;
  const int width = std::max(factor, (o.width / factor) * factor);
  const int height = std::max(factor, (o.height / factor) * factor);
  const int latent_h = height / factor;
  const int latent_w = width / factor;

  auto padded = tok_.encode_padded(Tokenizer::render_chat_prompt(prompt));
  mx::array text_emb = encoder_.encode(padded.ids, padded.n_real);
  mx::eval(text_emb);

  mx::array latents = denoise(text_emb, latent_h, latent_w, o, refs, grids);
  return latents_to_image(latents, latent_h, latent_w);
}

}  // namespace imagerr
