#include "tokenizer/tokenizer.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace imagerr {

namespace {
std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("tokenizer: cannot open '" + path + "'");
  std::ostringstream os;
  os << f.rdbuf();
  return os.str();
}
}  // namespace

Tokenizer::Tokenizer(BpeTokenizer bpe) : bpe_(std::move(bpe)) {
  // The pipeline pads with the tokenizer's pad token, <|endoftext|>. The BPE
  // backend emits special literals as single ids, so encoding it resolves the id.
  const auto ids = bpe_.encode("<|endoftext|>");
  if (ids.size() != 1) throw std::runtime_error("tokenizer: cannot resolve <|endoftext|> pad id");
  pad_id_ = ids[0];
}

Tokenizer Tokenizer::from_model_dir(const std::string& model_dir) {
  const std::string path = model_dir + "/tokenizer/tokenizer.json";
  return Tokenizer(BpeTokenizer::from_blob(read_file(path)));
}

std::string Tokenizer::render_chat_prompt(const std::string& user_prompt) {
  // tokenizer/chat_template.jinja for: messages=[{user}], add_generation_prompt
  // =True, enable_thinking=False. The empty think block is part of the template.
  return "<|im_start|>user\n" + user_prompt +
         "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

PaddedIds Tokenizer::encode_padded(const std::string& text, int max_len) const {
  PaddedIds out;
  out.ids = bpe_.encode(text);
  if (static_cast<int>(out.ids.size()) > max_len) out.ids.resize(max_len);
  out.n_real = static_cast<int>(out.ids.size());
  out.ids.resize(max_len, pad_id_);
  return out;
}

}  // namespace imagerr
