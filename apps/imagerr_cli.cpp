// imagerr CLI harness: generate / edit / dump-weights.
//
//   imagerr-cli generate "a red cube" [--model SPEC] [--out out.png]
//       [--size 1024x1024] [--steps 4] [--seed 0]
//   imagerr-cli edit "make it green" --image ref.png [--image ref2.png] ...
//   imagerr-cli dump-weights <component>   # transformer|vae|text_encoder
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "core/logging.h"
#include "core/model_source.h"
#include "core/weights.h"
#include "image/image_io.h"
#include "runtime/pipeline.h"

using namespace imagerr;

namespace {

constexpr const char* kDefaultModel = "black-forest-labs/FLUX.2-klein-4B";

void usage() {
  std::fprintf(stderr,
               "usage:\n"
               "  imagerr-cli generate \"prompt\" [--model SPEC] [--out FILE.png]\n"
               "      [--size WxH] [--steps N] [--seed N] [--quantize 4|8]\n"
               "  imagerr-cli edit \"prompt\" --image FILE [--image FILE]... [same flags]\n"
               "  imagerr-cli dump-weights COMPONENT [--model SPEC]\n");
}

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open '" + path + "'");
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

}  // namespace

int main(int argc, char** argv) {
  log::init();
  if (argc < 2) {
    usage();
    return 2;
  }
  const std::string cmd = argv[1];

  std::string model = kDefaultModel;
  std::string prompt;
  std::string out_path = "out.png";
  std::vector<std::string> image_paths;
  int quantize_bits = 0;
  GenerateOptions opts;

  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model") {
      model = next();
    } else if (a == "--out") {
      out_path = next();
    } else if (a == "--image") {
      image_paths.push_back(next());
    } else if (a == "--quantize") {
      quantize_bits = std::stoi(next());
    } else if (a == "--steps") {
      opts.steps = std::stoi(next());
    } else if (a == "--seed") {
      opts.seed = std::stoull(next());
    } else if (a == "--size") {
      const std::string s = next();
      const auto x = s.find('x');
      if (x == std::string::npos) throw std::runtime_error("--size expects WxH");
      opts.width = std::stoi(s.substr(0, x));
      opts.height = std::stoi(s.substr(x + 1));
    } else if (prompt.empty() && a[0] != '-') {
      prompt = a;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      usage();
      return 2;
    }
  }

  try {
    const std::string dir = resolve_model_dir(model);

    if (cmd == "dump-weights") {
      if (prompt.empty()) throw std::runtime_error("dump-weights needs a component name");
      Weights w = load_weights(dir + "/" + prompt);
      std::cout << w.summary();
      return 0;
    }

    if (cmd != "generate" && cmd != "edit") {
      usage();
      return 2;
    }
    if (prompt.empty()) throw std::runtime_error("missing prompt");

    Pipeline pipe = Pipeline::load(dir, quantize_bits);
    opts.progress = [](int step, int total) {
      std::fprintf(stderr, "step %d/%d\n", step, total);
      return true;
    };

    ImageResult img;
    if (cmd == "generate") {
      img = pipe.generate(prompt, opts);
    } else {
      if (image_paths.empty()) throw std::runtime_error("edit needs at least one --image");
      // Edit defaults to the reference's size unless --size was given.
      if (opts.width == 1024 && opts.height == 1024) opts.width = opts.height = 0;
      std::vector<std::vector<uint8_t>> refs;
      for (const auto& p : image_paths) refs.push_back(read_file(p));
      img = pipe.edit(prompt, refs, opts);
    }

    write_png(out_path, img.rgb.data(), img.width, img.height);
    std::cout << out_path << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
