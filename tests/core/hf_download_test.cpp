// HF download file selection: pure logic, no network.
#include <doctest/doctest.h>

#include <algorithm>

#include "core/hf_download.h"

using namespace imagerr;

namespace {
// The actual klein repo file list (June 2026).
const std::vector<std::string> kKleinSiblings = {
    ".gitattributes",
    "LICENSE.md",
    "README.md",
    "editing.jpg",
    "flux-2-klein-4b.safetensors",
    "model_index.json",
    "others.jpg",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/generation_config.json",
    "text_encoder/model-00001-of-00002.safetensors",
    "text_encoder/model-00002-of-00002.safetensors",
    "text_encoder/model.safetensors.index.json",
    "tokenizer/added_tokens.json",
    "tokenizer/chat_template.jinja",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
};

bool contains(const std::vector<std::string>& v, const std::string& s) {
  return std::find(v.begin(), v.end(), s) != v.end();
}
}  // namespace

TEST_CASE("hf: parse_repo_siblings reads rfilenames") {
  auto files = parse_repo_siblings(
      R"({"siblings": [{"rfilename": "model_index.json"}, {"rfilename": "vae/config.json"}]})");
  CHECK(files == std::vector<std::string>{"model_index.json", "vae/config.json"});
}

TEST_CASE("hf: selects the diffusers component layout, skips the BFL root file") {
  auto picked = select_files_to_download(kKleinSiblings);
  CHECK(contains(picked, "model_index.json"));
  CHECK(contains(picked, "transformer/config.json"));
  CHECK(contains(picked, "transformer/diffusion_pytorch_model.safetensors"));
  CHECK(contains(picked, "text_encoder/model.safetensors.index.json"));
  CHECK(contains(picked, "text_encoder/model-00002-of-00002.safetensors"));
  CHECK(contains(picked, "tokenizer/tokenizer.json"));
  CHECK(contains(picked, "tokenizer/merges.txt"));
  CHECK(contains(picked, "tokenizer/chat_template.jinja"));
  CHECK(contains(picked, "scheduler/scheduler_config.json"));
  // Excluded: the 7.75GB root-level single-file export, docs, images.
  CHECK(!contains(picked, "flux-2-klein-4b.safetensors"));
  CHECK(!contains(picked, "README.md"));
  CHECK(!contains(picked, "editing.jpg"));
}

TEST_CASE("hf: non-diffusers repos are rejected with a reason") {
  CHECK_THROWS_WITH_AS(select_files_to_download({"config.json", "model.safetensors"}),
                       doctest::Contains("model_index.json"), std::runtime_error);
  CHECK_THROWS_WITH_AS(select_files_to_download({"model_index.json", "vae/config.json"}),
                       doctest::Contains("safetensors"), std::runtime_error);
}
