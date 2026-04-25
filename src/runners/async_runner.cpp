#include "edgevision/async_runner.hpp"

#include "../backends/tensorrt/trt_engine.hpp"
#include "../core/pipeline/execution_options.hpp"
#include "../postprocess/yolo_postprocessor.hpp"
#include "../preprocess/image_preprocessor.hpp"

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <deque>
#include <mutex>
#include <thread>

namespace edgevision {
namespace {

double DurationMs(std::chrono::steady_clock::time_point start_time,
                  std::chrono::steady_clock::time_point end_time) {
  return std::chrono::duration<double, std::milli>(end_time - start_time).count();
}

template <typename T>
class BoundedBlockingQueue {
 public:
  explicit BoundedBlockingQueue(size_t capacity) : capacity_(capacity) {}

  bool Push(T value) {
    std::unique_lock<std::mutex> lock(mutex_);
    not_full_.wait(lock, [&] { return closed_ || queue_.size() < capacity_; });
    if (closed_) {
      return false;
    }

    queue_.push_back(std::move(value));
    not_empty_.notify_one();
    return true;
  }

  bool Pop(T* value) {
    if (value == nullptr) {
      return false;
    }

    std::unique_lock<std::mutex> lock(mutex_);
    not_empty_.wait(lock, [&] { return closed_ || !queue_.empty(); });
    if (queue_.empty()) {
      return false;
    }

    *value = std::move(queue_.front());
    queue_.pop_front();
    not_full_.notify_one();
    return true;
  }

  void Close() {
    std::lock_guard<std::mutex> lock(mutex_);
    closed_ = true;
    not_empty_.notify_all();
    not_full_.notify_all();
  }

 private:
  size_t capacity_ = 0;
  std::deque<T> queue_;
  bool closed_ = false;
  std::mutex mutex_;
  std::condition_variable not_empty_;
  std::condition_variable not_full_;
};

struct ImageTask {
  size_t frame_index = 0;
  std::string image_path;
};

struct PreparedPacket {
  size_t frame_index = 0;
  std::string image_path;
  internal::PreparedInput prepared;
};

struct ResultPacket {
  size_t frame_index = 0;
  FrameResult frame;
};

struct Aggregates {
  size_t processed_images = 0;
  size_t total_detections = 0;
  double preprocess_sum_ms = 0.0;
  double inference_sum_ms = 0.0;
  double postprocess_sum_ms = 0.0;
  double total_stage_sum_ms = 0.0;
};

}  // namespace

class AsyncRunner::Impl {
 public:
  bool initialized = false;
  AppConfig config;
  AsyncRunnerOptions options;
  internal::ExecutionOptions execution_options;
  internal::TrtEngineRunner trt_engine;
};

AsyncRunner::AsyncRunner() : impl_(std::make_unique<Impl>()) {}

AsyncRunner::~AsyncRunner() = default;

AsyncRunner::AsyncRunner(AsyncRunner&&) noexcept = default;

AsyncRunner& AsyncRunner::operator=(AsyncRunner&&) noexcept = default;

Status AsyncRunner::Initialize(const AppConfig& config, const AsyncRunnerOptions& options) {
  if (config.runtime.backend != "tensorrt") {
    return Status(StatusCode::kConfigError,
                  "AsyncRunner H5-A currently supports TensorRT backend only.");
  }

  if (options.queue_capacity <= 0) {
    return Status(StatusCode::kInvalidArgument,
                  "AsyncRunnerOptions.queue_capacity must be positive.");
  }

  Status status = impl_->trt_engine.Initialize(config.model.engine_path);
  if (!status.ok()) {
    return status;
  }

  impl_->config = config;
  impl_->options = options;
  impl_->execution_options = internal::ResolveExecutionOptions(config);
  impl_->initialized = true;
  return Status::Ok();
}

Status AsyncRunner::RunImageList(const std::vector<std::string>& image_paths,
                                 AsyncRunSummary* summary) {
  if (!impl_->initialized) {
    return Status(StatusCode::kNotInitialized, "AsyncRunner is not initialized.");
  }

  if (summary == nullptr) {
    return Status(StatusCode::kInvalidArgument, "AsyncRunSummary output pointer is null.");
  }

  if (image_paths.empty()) {
    return Status(StatusCode::kInvalidArgument, "Image path list is empty.");
  }

  *summary = AsyncRunSummary{};

  const size_t queue_capacity = static_cast<size_t>(impl_->options.queue_capacity);
  BoundedBlockingQueue<ImageTask> source_queue(queue_capacity);
  BoundedBlockingQueue<PreparedPacket> prepared_queue(queue_capacity);
  BoundedBlockingQueue<ResultPacket> result_queue(queue_capacity);

  std::mutex error_mutex;
  Status worker_status = Status::Ok();
  std::atomic<bool> stop_requested{false};

  auto fail = [&](const Status& status) {
    std::lock_guard<std::mutex> lock(error_mutex);
    if (worker_status.ok()) {
      worker_status = status;
    }
    stop_requested.store(true);
    source_queue.Close();
    prepared_queue.Close();
    result_queue.Close();
  };

  Aggregates aggregates;
  const auto wall_start = std::chrono::steady_clock::now();

  std::thread source_thread([&]() {
    for (size_t index = 0; index < image_paths.size(); ++index) {
      if (stop_requested.load()) {
        break;
      }

      ImageTask task;
      task.frame_index = index;
      task.image_path = image_paths[index];
      if (!source_queue.Push(std::move(task))) {
        break;
      }
    }

    source_queue.Close();
  });

  std::thread preprocess_thread([&]() {
    ImageTask task;
    while (source_queue.Pop(&task)) {
      if (stop_requested.load()) {
        break;
      }

      PreparedPacket packet;
      packet.frame_index = task.frame_index;
      packet.image_path = task.image_path;

      Status status = internal::LoadAndPreprocessImage(
          task.image_path, impl_->config.model.input_width, impl_->config.model.input_height,
          &packet.prepared);
      if (!status.ok()) {
        fail(status);
        break;
      }

      if (!prepared_queue.Push(std::move(packet))) {
        break;
      }
    }

    prepared_queue.Close();
  });

  std::thread infer_thread([&]() {
    PreparedPacket packet;
    while (prepared_queue.Pop(&packet)) {
      if (stop_requested.load()) {
        break;
      }

      ResultPacket result_packet;
      result_packet.frame_index = packet.frame_index;
      result_packet.frame.source_path = packet.image_path;
      result_packet.frame.backend = impl_->config.runtime.backend;
      result_packet.frame.model_name = impl_->config.model.model_name;
      result_packet.frame.timing = packet.prepared.timing;

      internal::InferenceTensorOutput output;
      const auto inference_start = std::chrono::steady_clock::now();
      Status status = impl_->trt_engine.Run(
          packet.prepared.tensor_values,
          std::vector<int64_t>(packet.prepared.shape.begin(), packet.prepared.shape.end()),
          &output);
      const auto inference_end = std::chrono::steady_clock::now();
      result_packet.frame.timing.inference_ms = DurationMs(inference_start, inference_end);
      if (!status.ok()) {
        fail(status);
        break;
      }

      const auto postprocess_start = std::chrono::steady_clock::now();
      status = internal::DecodeYoloDetections(
          output, packet.prepared.metadata, impl_->execution_options.score_threshold,
          impl_->execution_options.nms_iou_threshold, &result_packet.frame.detections);
      const auto postprocess_end = std::chrono::steady_clock::now();
      result_packet.frame.timing.postprocess_ms =
          DurationMs(postprocess_start, postprocess_end);
      if (!status.ok()) {
        fail(status);
        break;
      }

      result_packet.frame.timing.total_ms = result_packet.frame.timing.preprocess_ms +
                                            result_packet.frame.timing.inference_ms +
                                            result_packet.frame.timing.postprocess_ms;

      if (!result_queue.Push(std::move(result_packet))) {
        break;
      }
    }

    result_queue.Close();
  });

  ResultPacket result_packet;
  while (result_queue.Pop(&result_packet)) {
    ++aggregates.processed_images;
    aggregates.total_detections += result_packet.frame.detections.size();
    aggregates.preprocess_sum_ms += result_packet.frame.timing.preprocess_ms;
    aggregates.inference_sum_ms += result_packet.frame.timing.inference_ms;
    aggregates.postprocess_sum_ms += result_packet.frame.timing.postprocess_ms;
    aggregates.total_stage_sum_ms += result_packet.frame.timing.total_ms;
  }

  source_thread.join();
  preprocess_thread.join();
  infer_thread.join();

  if (!worker_status.ok()) {
    return worker_status;
  }

  const auto wall_end = std::chrono::steady_clock::now();
  const double wall_time_ms = DurationMs(wall_start, wall_end);
  const double processed = static_cast<double>(aggregates.processed_images);

  summary->backend = impl_->config.runtime.backend;
  summary->model_name = impl_->config.model.model_name;
  summary->requested_images = static_cast<int>(image_paths.size());
  summary->processed_images = static_cast<int>(aggregates.processed_images);
  summary->failed_images = static_cast<int>(image_paths.size() - aggregates.processed_images);
  summary->total_detections = static_cast<int>(aggregates.total_detections);
  summary->wall_time_ms = wall_time_ms;
  summary->throughput_fps = wall_time_ms <= 0.0 ? 0.0 : processed * 1000.0 / wall_time_ms;
  summary->queue_capacity = impl_->options.queue_capacity;
  summary->preprocess_workers = 1;
  summary->infer_workers = 1;
  summary->preprocess_mean_ms = processed <= 0.0 ? 0.0 : aggregates.preprocess_sum_ms / processed;
  summary->inference_mean_ms = processed <= 0.0 ? 0.0 : aggregates.inference_sum_ms / processed;
  summary->postprocess_mean_ms = processed <= 0.0 ? 0.0 : aggregates.postprocess_sum_ms / processed;
  summary->total_stage_mean_ms = processed <= 0.0 ? 0.0 : aggregates.total_stage_sum_ms / processed;

  return Status::Ok();
}

}  // namespace edgevision
