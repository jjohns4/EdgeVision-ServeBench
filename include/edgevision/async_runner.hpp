#pragma once

#include <memory>
#include <string>
#include <vector>

#include "edgevision/config.hpp"
#include "edgevision/status.hpp"

namespace edgevision {

struct AsyncRunnerOptions {
  int queue_capacity = 8;
};

struct AsyncRunSummary {
  std::string backend;
  std::string model_name;
  int requested_images = 0;
  int processed_images = 0;
  int failed_images = 0;
  int total_detections = 0;
  double wall_time_ms = 0.0;
  double throughput_fps = 0.0;
  int queue_capacity = 8;
  int preprocess_workers = 1;
  int infer_workers = 1;
  double preprocess_mean_ms = 0.0;
  double inference_mean_ms = 0.0;
  double postprocess_mean_ms = 0.0;
  double total_stage_mean_ms = 0.0;
};

class AsyncRunner {
 public:
  AsyncRunner();
  ~AsyncRunner();

  AsyncRunner(const AsyncRunner&) = delete;
  AsyncRunner& operator=(const AsyncRunner&) = delete;
  AsyncRunner(AsyncRunner&&) noexcept;
  AsyncRunner& operator=(AsyncRunner&&) noexcept;

  Status Initialize(const AppConfig& config, const AsyncRunnerOptions& options = {});
  Status RunImageList(const std::vector<std::string>& image_paths,
                      AsyncRunSummary* summary);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace edgevision
