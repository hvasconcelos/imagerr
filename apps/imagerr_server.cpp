// imagerr HTTP server harness — OpenAI Images API shape on cpp-httplib.
// A QA harness on the engine, not part of the shipped library (mlxforge's
// "the library is the product" philosophy).
//
//   imagerr [--model SPEC] [--host 127.0.0.1] [--port 8080]
//
// Endpoints:
//   POST /v1/images/generations  {"prompt", "n", "size", "seed", "steps",
//                                 "response_format": "b64_json"}
//   POST /v1/images/edits        multipart (image[] files + prompt fields) or
//                                JSON {"prompt", "images": ["<base64>", ...]}
//   GET  /v1/models              model listing
//   GET  /health                 readiness probe
//
// Requests are serialized onto the engine's single GPU worker; concurrent
// requests queue (no batching in v1).
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "core/logging.h"
#include "image/image_io.h"
#include "runtime/engine.h"

using namespace imagerr;
using nlohmann::json;

namespace {

constexpr const char* kDefaultModel = "black-forest-labs/FLUX.2-klein-4B";

std::string base64_encode(const uint8_t* data, size_t len) {
  static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((len + 2) / 3 * 4);
  for (size_t i = 0; i < len; i += 3) {
    uint32_t v = static_cast<uint32_t>(data[i]) << 16;
    if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
    if (i + 2 < len) v |= data[i + 2];
    out.push_back(tbl[(v >> 18) & 63]);
    out.push_back(tbl[(v >> 12) & 63]);
    out.push_back(i + 1 < len ? tbl[(v >> 6) & 63] : '=');
    out.push_back(i + 2 < len ? tbl[v & 63] : '=');
  }
  return out;
}

std::vector<uint8_t> base64_decode(const std::string& in) {
  auto val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  std::vector<uint8_t> out;
  out.reserve(in.size() / 4 * 3);
  uint32_t buf = 0;
  int bits = 0;
  for (char c : in) {
    const int v = val(c);
    if (v < 0) continue;  // skip '=', whitespace
    buf = (buf << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((buf >> bits) & 0xFF));
    }
  }
  return out;
}

// Parse "1024x1024" -> (w, h); returns false on a malformed string.
bool parse_size(const std::string& s, int* w, int* h) {
  const auto x = s.find('x');
  if (x == std::string::npos) return false;
  try {
    *w = std::stoi(s.substr(0, x));
    *h = std::stoi(s.substr(x + 1));
  } catch (...) {
    return false;
  }
  return *w > 0 && *h > 0;
}

GenerateOptions options_from_json(const json& body) {
  GenerateOptions opts;
  if (body.contains("size") && body["size"].is_string()) {
    if (!parse_size(body["size"].get<std::string>(), &opts.width, &opts.height)) {
      throw std::runtime_error("invalid size (expected \"WxH\")");
    }
  }
  if (body.contains("steps")) opts.steps = body["steps"].get<int>();
  if (body.contains("seed")) opts.seed = body["seed"].get<uint64_t>();
  return opts;
}

void reply_error(httplib::Response& res, int status, const std::string& message) {
  res.status = status;
  res.set_content(json{{"error", {{"message", message}, {"type", "invalid_request_error"}}}}.dump(),
                  "application/json");
}

void reply_image(httplib::Response& res, const ImageResult& img) {
  std::vector<uint8_t> png = encode_png(img.rgb.data(), img.width, img.height);
  json out = {{"created", 0},
              {"data", json::array({{{"b64_json", base64_encode(png.data(), png.size())}}})}};
  res.set_content(out.dump(), "application/json");
}

}  // namespace

int main(int argc, char** argv) {
  log::init();

  std::string model = kDefaultModel;
  std::string host = "127.0.0.1";
  int port = 8080;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model")
      model = next();
    else if (a == "--host")
      host = next();
    else if (a == "--port")
      port = std::stoi(next());
    else {
      std::fprintf(stderr, "usage: imagerr [--model SPEC] [--host HOST] [--port PORT]\n");
      return 2;
    }
  }

  Engine engine(model, EngineOptions{});

  httplib::Server server;
  server.set_read_timeout(600);
  server.set_write_timeout(600);

  server.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
    std::string err;
    const bool ready = engine.wait_ready(&err);
    res.status = ready ? 200 : 503;
    res.set_content(json{{"status", ready ? "ok" : "loading_failed"},
                         {"error", err}}.dump(),
                    "application/json");
  });

  server.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
    res.set_content(json{{"object", "list"},
                         {"data", json::array({{{"id", model},
                                                {"object", "model"},
                                                {"owned_by", "imagerr"}}})}}
                        .dump(),
                    "application/json");
  });

  server.Post("/v1/images/generations", [&](const httplib::Request& req,
                                            httplib::Response& res) {
    try {
      const json body = json::parse(req.body);
      if (!body.contains("prompt") || !body["prompt"].is_string()) {
        return reply_error(res, 400, "prompt is required");
      }
      reply_image(res, engine.generate(body["prompt"].get<std::string>(),
                                       options_from_json(body)));
    } catch (const json::exception& e) {
      reply_error(res, 400, std::string("invalid JSON: ") + e.what());
    } catch (const std::exception& e) {
      reply_error(res, 500, e.what());
    }
  });

  server.Post("/v1/images/edits", [&](const httplib::Request& req, httplib::Response& res) {
    try {
      std::string prompt;
      std::vector<std::vector<uint8_t>> images;
      GenerateOptions opts;
      opts.width = opts.height = 0;  // default to the reference's size

      if (req.is_multipart_form_data()) {
        const auto& form = req.form;
        prompt = form.get_field("prompt");
        for (const char* key : {"image", "image[]"}) {
          for (const auto& f : form.get_files(key)) {
            images.emplace_back(f.content.begin(), f.content.end());
          }
        }
        if (form.has_field("size") &&
            !parse_size(form.get_field("size"), &opts.width, &opts.height)) {
          return reply_error(res, 400, "invalid size");
        }
        if (form.has_field("steps")) opts.steps = std::stoi(form.get_field("steps"));
        if (form.has_field("seed")) opts.seed = std::stoull(form.get_field("seed"));
      } else {
        const json body = json::parse(req.body);
        if (body.contains("prompt")) prompt = body["prompt"].get<std::string>();
        GenerateOptions parsed = options_from_json(body);
        if (body.contains("size")) {
          opts.width = parsed.width;
          opts.height = parsed.height;
        }
        opts.steps = parsed.steps;
        opts.seed = parsed.seed;
        if (body.contains("images") && body["images"].is_array()) {
          for (const auto& b64 : body["images"]) {
            images.push_back(base64_decode(b64.get<std::string>()));
          }
        }
      }

      if (prompt.empty()) return reply_error(res, 400, "prompt is required");
      if (images.empty()) return reply_error(res, 400, "at least one image is required");
      reply_image(res, engine.edit(prompt, images, opts));
    } catch (const json::exception& e) {
      reply_error(res, 400, std::string("invalid JSON: ") + e.what());
    } catch (const std::exception& e) {
      reply_error(res, 500, e.what());
    }
  });

  log::info("imagerr server: model '{}' on http://{}:{}", model, host, port);
  if (!server.listen(host, port)) {
    log::error("imagerr server: failed to bind {}:{}", host, port);
    return 1;
  }
  return 0;
}
