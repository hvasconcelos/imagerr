// Engine: the single GPU worker thread that owns every MLX array.
//
// MLX arrays are thread-bound (mlxforge invariant), so the Pipeline is loaded
// and run entirely on the worker thread; callers submit jobs through a queue
// and block on a future. Progress callbacks fire on the worker thread between
// denoise steps; returning false cancels the job.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "runtime/pipeline.h"

namespace imagerr {

struct EngineOptions {
  // 0 = load checkpoint dtype; 4 or 8 = quantize linear weights at load (M7).
  int quantize_bits = 0;
};

class Engine {
 public:
  // Resolves `model_spec` (dir or HF repo id) and spawns the worker, which
  // loads the pipeline. Construction returns immediately; the first job waits
  // for the load. A load failure surfaces on every subsequent call.
  Engine(const std::string& model_spec, const EngineOptions& opts);
  ~Engine();

  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Blocks until the pipeline load finished; returns false (with the error in
  // `err`) if it failed.
  bool wait_ready(std::string* err = nullptr);

  // Synchronous: queue the job and wait. Throws std::runtime_error on failure
  // (including "cancelled" when the progress callback returns false).
  ImageResult generate(const std::string& prompt, const GenerateOptions& opts);
  ImageResult edit(const std::string& prompt,
                   const std::vector<std::vector<uint8_t>>& reference_images,
                   const GenerateOptions& opts);

  const std::string& model_dir() const { return model_dir_; }

 private:
  using Job = std::function<void()>;
  void worker_main(std::string model_spec, EngineOptions opts);
  void submit(Job job);

  std::string model_dir_;

  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Job> jobs_;
  bool stop_ = false;

  // Load state (guarded by mu_).
  bool ready_ = false;
  bool load_failed_ = false;
  std::string load_error_;

  std::unique_ptr<Pipeline> pipeline_;  // touched only by the worker thread
  std::thread worker_;
};

}  // namespace imagerr
