#pragma once

// Vendored from mlxforge src/core/hf_download.h; upstream fixes must be ported
// manually. Adapted: file selection targets diffusers-layout repos
// (model_index.json + per-component subfolders); GGUF support dropped.
//
// Download a model's files from the HuggingFace Hub into a local directory,
// using system libcurl. This is the only place in the engine that speaks HTTP as
// a client; keep curl symbols confined to hf_download.cpp.
//
// The flow: list the repo's files via the HF model-info API, filter to the
// inference-relevant set (model_index + component configs + tokenizer +
// subfolder safetensors), then fetch each over HTTPS (following the cross-host
// redirect to the LFS CDN). Files land in a sibling ".incomplete-<pid>"
// directory that is renamed into place only once all downloads succeed, so a
// half-finished pull never looks like a usable model.

#include <string>
#include <vector>

namespace imagerr {

// Download `repo_id` (e.g. "black-forest-labs/FLUX.2-klein-4B") at `revision`
// into `dest_dir`, creating it. Returns `dest_dir`. Throws std::runtime_error
// on a network error, an HTTP error (with a targeted message for gated/missing
// repos), or if the repo is not a loadable diffusers pipeline.
std::string hf_download_repo(const std::string& repo_id, const std::string& dest_dir,
                             const std::string& revision = "main");

// Parse an HF model-info JSON body (from /api/models/<repo>) into the list of
// `siblings[].rfilename` entries. Pure; no network. Exposed for unit testing.
std::vector<std::string> parse_repo_siblings(const std::string& model_info_json);

// From a repo's full file list, pick the files this engine needs to load a
// diffusers-layout pipeline: model_index.json, per-component *.json configs,
// tokenizer files, and *subfolder* safetensors (+ index JSONs). Root-level
// safetensors (BFL single-file exports) are excluded — the engine loads the
// component layout. Pure. Throws if the result lacks model_index.json or any
// safetensors. Exposed for unit testing.
std::vector<std::string> select_files_to_download(const std::vector<std::string>& siblings);

}  // namespace imagerr
