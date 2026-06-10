// Tokenizer: chat-template rendering + golden ids vs the diffusers dump.
#include <doctest/doctest.h>

#include <fstream>

#include "support/reference.h"
#include "tokenizer/tokenizer.h"

using namespace imagerr;

TEST_CASE("tokenizer: chat prompt renders the klein template") {
  CHECK(Tokenizer::render_chat_prompt("hi") ==
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
}

TEST_CASE("tokenizer: encodes + pads byte-identically to the pipeline (self-skips)") {
  const std::string dir = IMAGERR_MODEL_DIR_KLEIN;
  if (dir.empty()) return;  // model not downloaded; skip

  auto tok = Tokenizer::from_model_dir(dir);
  CHECK(tok.pad_id() == 151643);  // <|endoftext|>

  // ChatML special tokens resolve to single ids.
  CHECK(tok.encode("<|im_start|>") == std::vector<int>{151644});
  CHECK(tok.encode("<|im_end|>") == std::vector<int>{151645});

  // Round-trip plain text.
  auto ids = tok.encode("a photo of a red cube on a blue table");
  CHECK(tok.decode(ids) == "a photo of a red cube on a blue table");

  // Golden gate: the exact padded ids the pipeline fed Qwen3 (chat_ids.npy).
  std::ifstream fixture(imagerr::test::ref_path("chat_ids.npy"));
  if (!fixture.good()) return;  // fixtures not dumped yet; skip
  auto expected = imagerr::test::load_token_ids("chat_ids.npy");
  auto padded =
      tok.encode_padded(Tokenizer::render_chat_prompt("a photo of a red cube on a blue table"),
                        static_cast<int>(expected.size()));
  imagerr::test::assert_tokens_equal(padded.ids, expected);
}
