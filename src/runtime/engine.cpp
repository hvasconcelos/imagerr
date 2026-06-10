#include "runtime/engine.h"

#include <stdexcept>

#include "core/logging.h"
#include "core/model_source.h"

namespace imagerr {

Engine::Engine(const std::string& model_spec, const EngineOptions& opts) {
  log::init();
  worker_ = std::thread([this, model_spec, opts] { worker_main(model_spec, opts); });
}

Engine::~Engine() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (worker_.joinable()) worker_.join();
}

void Engine::worker_main(std::string model_spec, EngineOptions opts) {
  // The pipeline (and every MLX array) lives and dies on this thread.
  try {
    const std::string dir = resolve_model_dir(model_spec);
    auto pipeline = std::make_unique<Pipeline>(Pipeline::load(dir));
    (void)opts;  // quantize_bits lands with M7
    {
      std::lock_guard<std::mutex> lock(mu_);
      model_dir_ = dir;
      pipeline_ = std::move(pipeline);
      ready_ = true;
    }
  } catch (const std::exception& e) {
    std::lock_guard<std::mutex> lock(mu_);
    load_failed_ = true;
    load_error_ = e.what();
    log::error("engine: load failed: {}", load_error_);
  }
  cv_.notify_all();
  if (load_failed_) return;

  for (;;) {
    Job job;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] { return stop_ || !jobs_.empty(); });
      if (stop_ && jobs_.empty()) return;
      job = std::move(jobs_.front());
      jobs_.pop_front();
    }
    job();  // exceptions are captured into the job's promise inside the lambda
  }
}

void Engine::submit(Job job) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (stop_) throw std::runtime_error("engine: shut down");
    jobs_.push_back(std::move(job));
  }
  cv_.notify_all();
}

bool Engine::wait_ready(std::string* err) {
  std::unique_lock<std::mutex> lock(mu_);
  cv_.wait(lock, [&] { return ready_ || load_failed_; });
  if (load_failed_ && err) *err = load_error_;
  return ready_;
}

ImageResult Engine::generate(const std::string& prompt, const GenerateOptions& opts) {
  std::string err;
  if (!wait_ready(&err)) throw std::runtime_error("engine: model load failed: " + err);

  auto promise = std::make_shared<std::promise<ImageResult>>();
  auto future = promise->get_future();
  submit([this, prompt, opts, promise] {
    try {
      promise->set_value(pipeline_->generate(prompt, opts));
    } catch (...) {
      promise->set_exception(std::current_exception());
    }
  });
  return future.get();
}

ImageResult Engine::edit(const std::string& prompt,
                         const std::vector<std::vector<uint8_t>>& reference_images,
                         const GenerateOptions& opts) {
  std::string err;
  if (!wait_ready(&err)) throw std::runtime_error("engine: model load failed: " + err);

  auto promise = std::make_shared<std::promise<ImageResult>>();
  auto future = promise->get_future();
  submit([this, prompt, reference_images, opts, promise] {
    try {
      promise->set_value(pipeline_->edit(prompt, reference_images, opts));
    } catch (...) {
      promise->set_exception(std::current_exception());
    }
  });
  return future.get();
}

}  // namespace imagerr
