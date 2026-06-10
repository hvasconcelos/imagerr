// Prompt tokenizer for the klein text encoder (Qwen3-4B, ChatML).
// Wraps the vendored byte-level BPE backend and owns the two pipeline-specific
// concerns: rendering the chat template the Flux2KleinPipeline applies, and
// right-padding/truncating to the fixed 512-token window the DiT consumes.
//
// The chat rendering matches tokenizer/chat_template.jinja for the only case
// the pipeline uses: a single user message, add_generation_prompt=True,
// enable_thinking=False. Byte-identity is gated against the chat_ids.npy
// fixture (reference/dump_ref.py).
#pragma once

#include <string>
#include <vector>

#include "tokenizer/bpe.h"

namespace imagerr {

struct PaddedIds {
  std::vector<int> ids;  // length == max_len (right-padded / truncated)
  int n_real = 0;        // tokens before padding (the HF attention_mask sum)
};

class Tokenizer {
 public:
  // Load <model_dir>/tokenizer/tokenizer.json. Throws on a malformed file.
  static Tokenizer from_model_dir(const std::string& model_dir);

  // The ChatML prompt the pipeline feeds the text encoder.
  static std::string render_chat_prompt(const std::string& user_prompt);

  // Encode `text` and right-pad with <|endoftext|> (or truncate) to `max_len`.
  PaddedIds encode_padded(const std::string& text, int max_len = 512) const;

  std::vector<int> encode(const std::string& text) const { return bpe_.encode(text); }
  std::string decode(const std::vector<int>& ids) const { return bpe_.decode(ids); }

  int pad_id() const { return pad_id_; }

 private:
  explicit Tokenizer(BpeTokenizer bpe);

  BpeTokenizer bpe_;
  int pad_id_ = -1;  // <|endoftext|>
};

}  // namespace imagerr
