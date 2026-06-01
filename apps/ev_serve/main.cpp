#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <yaml-cpp/yaml.h>

#include <cuda_runtime_api.h>

#include "edgevision/config.hpp"
#include "src/backends/tensorrt/trt_engine.hpp"
#include "src/core/pipeline/execution_options.hpp"
#include "src/postprocess/yolo_postprocessor.hpp"
#include "src/preprocess/image_preprocessor.hpp"
#include "edgevision/sync_runner.hpp"
#include "edgevision/types.hpp"

namespace {

volatile sig_atomic_t g_stop_requested = 0;
std::atomic<unsigned long long> g_request_counter{0};

using Clock = std::chrono::steady_clock;

struct ServiceConfig {
  edgevision::AppConfig app;
  std::string host = "127.0.0.1";
  int port = 8080;
  int workers = 1;
  int queue_capacity = 64;
  int request_timeout_ms = 2000;
  bool profiling_enabled = true;
  struct MicroBatchingConfig {
    bool enabled = false;
    int max_batch_size = 4;
    int max_wait_ms = 5;
  } micro_batching;
};

struct InferenceResult {
  bool ok = false;
  int http_status = 500;
  std::string error;
  edgevision::FrameResult frame;
  double queue_wait_ms = 0.0;
  double batch_wait_ms = 0.0;
  int worker_id = -1;
  bool batch_enabled = false;
  std::string batch_id;
  int batch_size = 1;
  int max_batch_size = 1;
  int max_wait_ms = 0;
};

struct ResponseState {
  std::mutex mutex;
  std::condition_variable done_cv;
  bool done = false;
  bool timed_out = false;
  InferenceResult result;
};

struct InferenceTask {
  std::string request_id;
  std::string image_path;
  Clock::time_point request_start_time;
  Clock::time_point enqueue_time;
  Clock::time_point dequeue_time;
  Clock::time_point deadline;
  std::shared_ptr<ResponseState> state;
};

class BoundedRequestQueue {
 public:
  explicit BoundedRequestQueue(size_t capacity) : capacity_(capacity) {}

  bool TryPush(InferenceTask task) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_ || queue_.size() >= capacity_) {
      return false;
    }
    queue_.push_back(std::move(task));
    not_empty_.notify_one();
    return true;
  }

  bool Pop(InferenceTask* task) {
    if (task == nullptr) {
      return false;
    }

    std::unique_lock<std::mutex> lock(mutex_);
    not_empty_.wait(lock, [&] { return closed_ || !queue_.empty(); });
    if (queue_.empty()) {
      return false;
    }

    *task = std::move(queue_.front());
    queue_.pop_front();
    return true;
  }

  bool PopUntil(Clock::time_point deadline, InferenceTask* task) {
    if (task == nullptr) {
      return false;
    }

    std::unique_lock<std::mutex> lock(mutex_);
    while (!closed_ && queue_.empty()) {
      if (not_empty_.wait_until(lock, deadline) == std::cv_status::timeout) {
        return false;
      }
    }

    if (queue_.empty()) {
      return false;
    }

    *task = std::move(queue_.front());
    queue_.pop_front();
    return true;
  }

  void Close() {
    std::lock_guard<std::mutex> lock(mutex_);
    closed_ = true;
    not_empty_.notify_all();
  }

  size_t Size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size();
  }

 private:
  size_t capacity_ = 0;
  std::deque<InferenceTask> queue_;
  bool closed_ = false;
  mutable std::mutex mutex_;
  std::condition_variable not_empty_;
};

class ServiceMetrics {
 public:
  explicit ServiceMetrics(bool micro_batching_enabled)
      : micro_batching_enabled_(micro_batching_enabled) {}

  void RecordInferRequest() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++requests_total_;
  }

  void RecordBadRequest() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++requests_bad_request_;
  }

  void RecordQueueFull() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++requests_queue_full_;
  }

  void RecordTimeout() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++requests_timeout_;
  }

  void RecordInferenceError() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++requests_inference_error_;
  }

  void RecordOk(double queue_wait_ms,
                double batch_wait_ms,
                double preprocess_ms,
                double inference_ms,
                double postprocess_ms,
                double total_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++requests_ok_;
    queue_wait_sum_ms_ += queue_wait_ms;
    preprocess_sum_ms_ += preprocess_ms;
    inference_sum_ms_ += inference_ms;
    postprocess_sum_ms_ += postprocess_ms;
    total_sum_ms_ += total_ms;
    if (micro_batching_enabled_) {
      batch_wait_sum_ms_ += batch_wait_ms;
    }
  }

  void RecordBatch(size_t batch_size) {
    if (!micro_batching_enabled_) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ++batch_count_;
    batch_sizes_.push_back(batch_size);
  }

  std::string ToJson(size_t current_queue_size,
                     size_t queue_capacity,
                     int workers) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const unsigned long long requests_failed =
        requests_total_ >= requests_ok_ ? requests_total_ - requests_ok_ : 0;
    const double ok_count = static_cast<double>(requests_ok_);
    const double batch_count = static_cast<double>(batch_count_);
    const double batch_size_sum = std::accumulate(batch_sizes_.begin(), batch_sizes_.end(), 0.0);
    double batch_size_mean = 0.0;
    double batch_size_p95 = 0.0;
    double batch_size_max = 0.0;
    if (!batch_sizes_.empty()) {
      batch_size_mean = batch_size_sum / batch_count;
      std::vector<size_t> sorted_sizes = batch_sizes_;
      std::sort(sorted_sizes.begin(), sorted_sizes.end());
      const size_t p95_index =
          static_cast<size_t>(std::ceil(0.95 * static_cast<double>(sorted_sizes.size() - 1)));
      batch_size_p95 = static_cast<double>(sorted_sizes[p95_index]);
      batch_size_max = static_cast<double>(*std::max_element(sorted_sizes.begin(), sorted_sizes.end()));
    }

    std::ostringstream output;
    output << "{\n"
           << "  \"requests_total\": " << requests_total_ << ",\n"
           << "  \"requests_ok\": " << requests_ok_ << ",\n"
           << "  \"requests_failed\": " << requests_failed << ",\n"
           << "  \"requests_bad_request\": " << requests_bad_request_ << ",\n"
           << "  \"requests_queue_full\": " << requests_queue_full_ << ",\n"
           << "  \"requests_timeout\": " << requests_timeout_ << ",\n"
           << "  \"requests_inference_error\": " << requests_inference_error_ << ",\n"
           << "  \"current_queue_size\": " << current_queue_size << ",\n"
           << "  \"queue_capacity\": " << queue_capacity << ",\n"
           << "  \"workers\": " << workers << ",\n"
           << "  \"micro_batching_enabled\": " << (micro_batching_enabled_ ? "true" : "false") << ",\n"
           << "  \"batch_count\": " << batch_count_ << ",\n"
           << std::fixed << std::setprecision(6)
           << "  \"batch_size_mean\": " << (batch_count_ == 0 ? 0.0 : batch_size_mean) << ",\n"
           << "  \"batch_size_p95\": " << (batch_count_ == 0 ? 0.0 : batch_size_p95) << ",\n"
           << "  \"batch_size_max\": " << (batch_count_ == 0 ? 0.0 : batch_size_max) << ",\n"
           << "  \"batch_wait_mean_ms\": " << Mean(batch_wait_sum_ms_, ok_count) << ",\n"
           << "  \"latency_ms\": {\n"
           << "    \"queue_wait_mean\": " << Mean(queue_wait_sum_ms_, ok_count) << ",\n"
           << "    \"preprocess_mean\": " << Mean(preprocess_sum_ms_, ok_count) << ",\n"
           << "    \"inference_mean\": " << Mean(inference_sum_ms_, ok_count) << ",\n"
           << "    \"postprocess_mean\": " << Mean(postprocess_sum_ms_, ok_count) << ",\n"
           << "    \"total_mean\": " << Mean(total_sum_ms_, ok_count) << "\n"
           << "  }\n"
           << "}\n";
    return output.str();
  }

 private:
  static double Mean(double sum, double count) {
    return count <= 0.0 ? 0.0 : sum / count;
  }

  mutable std::mutex mutex_;
  unsigned long long requests_total_ = 0;
  unsigned long long requests_ok_ = 0;
  unsigned long long requests_bad_request_ = 0;
  unsigned long long requests_queue_full_ = 0;
  unsigned long long requests_timeout_ = 0;
  unsigned long long requests_inference_error_ = 0;
  double queue_wait_sum_ms_ = 0.0;
  double preprocess_sum_ms_ = 0.0;
  double inference_sum_ms_ = 0.0;
  double postprocess_sum_ms_ = 0.0;
  double total_sum_ms_ = 0.0;
  double batch_wait_sum_ms_ = 0.0;
  bool micro_batching_enabled_ = false;
  size_t batch_count_ = 0;
  std::vector<size_t> batch_sizes_;
};

void PrintUsage(const char* argv0) {
  std::cerr << "Usage: " << argv0 << " <config.yaml>\n";
}

void HandleSignal(int) {
  g_stop_requested = 1;
}

template <typename T>
T ReadScalar(const YAML::Node& node, const char* key, const T& default_value) {
  if (!node || !node[key]) {
    return default_value;
  }
  return node[key].as<T>();
}

edgevision::Status LoadServiceConfig(const std::string& path, ServiceConfig* config) {
  if (config == nullptr) {
    return edgevision::Status(edgevision::StatusCode::kInvalidArgument,
                              "ServiceConfig output pointer is null.");
  }

  try {
    const YAML::Node root = YAML::LoadFile(path);
    ServiceConfig parsed;

    const YAML::Node model_node = root["model"];
    parsed.app.runtime.backend =
        ReadScalar<std::string>(model_node, "backend", parsed.app.runtime.backend);
    parsed.app.model.model_name =
        ReadScalar<std::string>(model_node, "model_name", parsed.app.model.model_name);
    parsed.app.model.onnx_path =
        ReadScalar<std::string>(model_node, "onnx_path", parsed.app.model.onnx_path);
    parsed.app.model.engine_path =
        ReadScalar<std::string>(model_node, "engine_path", parsed.app.model.engine_path);
    parsed.app.model.input_width =
        ReadScalar<int>(model_node, "input_width", parsed.app.model.input_width);
    parsed.app.model.input_height =
        ReadScalar<int>(model_node, "input_height", parsed.app.model.input_height);

    const YAML::Node service_node = root["service"];
    parsed.host = ReadScalar<std::string>(service_node, "host", parsed.host);
    parsed.port = ReadScalar<int>(service_node, "port", parsed.port);
    parsed.workers = ReadScalar<int>(service_node, "workers", parsed.workers);
    parsed.queue_capacity =
        ReadScalar<int>(service_node, "queue_capacity", parsed.queue_capacity);
    parsed.request_timeout_ms =
        ReadScalar<int>(service_node, "request_timeout_ms", parsed.request_timeout_ms);

    const YAML::Node profiling_node = root["profiling"];
    parsed.profiling_enabled =
        ReadScalar<bool>(profiling_node, "enabled", parsed.profiling_enabled);

    const YAML::Node micro_batching_node = service_node ? service_node["micro_batching"] : YAML::Node();
    parsed.micro_batching.enabled =
        ReadScalar<bool>(micro_batching_node, "enabled", parsed.micro_batching.enabled);
    parsed.micro_batching.max_batch_size =
        ReadScalar<int>(micro_batching_node, "max_batch_size",
                        parsed.micro_batching.max_batch_size);
    parsed.micro_batching.max_wait_ms =
        ReadScalar<int>(micro_batching_node, "max_wait_ms",
                        parsed.micro_batching.max_wait_ms);

    if (parsed.app.runtime.backend != "tensorrt" &&
        parsed.app.runtime.backend != "onnxruntime") {
      return edgevision::Status(edgevision::StatusCode::kConfigError,
                                "model.backend must be tensorrt or onnxruntime.");
    }
    if (parsed.app.model.input_width <= 0 || parsed.app.model.input_height <= 0) {
      return edgevision::Status(edgevision::StatusCode::kConfigError,
                                "model input size must be positive.");
    }
    if (parsed.port <= 0 || parsed.port > 65535) {
      return edgevision::Status(edgevision::StatusCode::kConfigError,
                                "service.port must be within 1..65535.");
    }
    if (parsed.workers <= 0 || parsed.queue_capacity <= 0 ||
        parsed.request_timeout_ms <= 0) {
      return edgevision::Status(edgevision::StatusCode::kConfigError,
                                "service workers, queue_capacity, and request_timeout_ms must be positive.");
    }
    if (parsed.workers != 1 && parsed.workers != 2 && parsed.workers != 4) {
      return edgevision::Status(edgevision::StatusCode::kConfigError,
                                "service.workers must be one of 1, 2, or 4.");
    }

    if (parsed.micro_batching.max_batch_size <= 0 || parsed.micro_batching.max_wait_ms <= 0) {
      return edgevision::Status(edgevision::StatusCode::kConfigError,
                                "service.micro_batching.max_batch_size and max_wait_ms must be positive.");
    }
    if (parsed.micro_batching.max_batch_size != 1 &&
        parsed.micro_batching.max_batch_size != 2 &&
        parsed.micro_batching.max_batch_size != 4) {
      return edgevision::Status(edgevision::StatusCode::kConfigError,
                                "service.micro_batching.max_batch_size must be one of 1, 2, or 4.");
    }
    if (parsed.micro_batching.enabled) {
      if (parsed.app.runtime.backend != "tensorrt") {
        return edgevision::Status(edgevision::StatusCode::kConfigError,
                                  "service.micro_batching.enabled currently requires backend=tensorrt.");
      }
      if (parsed.workers != 1) {
        return edgevision::Status(edgevision::StatusCode::kConfigError,
                                  "service.micro_batching.enabled currently requires service.workers=1.");
      }
    }

    *config = parsed;
    return edgevision::Status::Ok();
  } catch (const YAML::BadFile&) {
    return edgevision::Status(edgevision::StatusCode::kNotFound,
                              "Failed to open YAML file: " + path);
  } catch (const YAML::Exception& ex) {
    return edgevision::Status(edgevision::StatusCode::kConfigError, ex.what());
  }
}

std::string VersionJson(const ServiceConfig& config) {
  std::ostringstream output;
  output << "{\n"
         << "  \"app\": \"EdgeVision-ServeBench\",\n"
         << "  \"backend\": \"" << config.app.runtime.backend << "\",\n"
         << "  \"model_name\": \"" << config.app.model.model_name << "\",\n"
         << "  \"input_width\": " << config.app.model.input_width << ",\n"
         << "  \"input_height\": " << config.app.model.input_height << "\n"
         << "}\n";
  return output.str();
}

std::string JsonEscape(const std::string& value) {
  std::ostringstream escaped;
  for (const char character : value) {
    switch (character) {
      case '\\':
        escaped << "\\\\";
        break;
      case '"':
        escaped << "\\\"";
        break;
      case '\n':
        escaped << "\\n";
        break;
      case '\r':
        escaped << "\\r";
        break;
      case '\t':
        escaped << "\\t";
        break;
      default:
        escaped << character;
        break;
    }
  }
  return escaped.str();
}

std::string NextRequestId() {
  const unsigned long long value = g_request_counter.fetch_add(1) + 1;
  std::ostringstream id;
  id << "req-" << std::setw(6) << std::setfill('0') << value;
  return id.str();
}

edgevision::Status PreflightBackend(const ServiceConfig& config) {
  if (config.app.runtime.backend != "tensorrt") {
    return edgevision::Status::Ok();
  }

  int device_count = 0;
  const cudaError_t error = cudaGetDeviceCount(&device_count);
  if (error != cudaSuccess) {
    return edgevision::Status(
        edgevision::StatusCode::kInternal,
        std::string("CUDA device is unavailable: ") + cudaGetErrorString(error));
  }
  if (device_count <= 0) {
    return edgevision::Status(edgevision::StatusCode::kInternal,
                              "CUDA device is unavailable: no CUDA-capable device was found.");
  }
  return edgevision::Status::Ok();
}

std::string HttpResponse(int status_code,
                         const std::string& status_text,
                         const std::string& body) {
  std::ostringstream response;
  response << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
           << "Content-Type: application/json\r\n"
           << "Content-Length: " << body.size() << "\r\n"
           << "Connection: close\r\n"
           << "\r\n"
           << body;
  return response.str();
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::string body;
};

HttpRequest ParseHttpRequest(const std::string& request) {
  HttpRequest parsed;
  std::istringstream input(request);
  input >> parsed.method >> parsed.path;

  const std::string delimiter = "\r\n\r\n";
  const size_t body_offset = request.find(delimiter);
  if (body_offset != std::string::npos) {
    parsed.body = request.substr(body_offset + delimiter.size());
  }
  return parsed;
}

bool ExtractImagePath(const std::string& body, std::string* image_path) {
  if (image_path == nullptr) {
    return false;
  }

  const std::string key = "\"image_path\"";
  const size_t key_pos = body.find(key);
  if (key_pos == std::string::npos) {
    return false;
  }

  const size_t colon_pos = body.find(':', key_pos + key.size());
  if (colon_pos == std::string::npos) {
    return false;
  }

  size_t quote_pos = body.find('"', colon_pos + 1);
  if (quote_pos == std::string::npos) {
    return false;
  }
  ++quote_pos;

  std::ostringstream parsed;
  bool escaped = false;
  for (size_t index = quote_pos; index < body.size(); ++index) {
    const char character = body[index];
    if (escaped) {
      switch (character) {
        case '"':
        case '\\':
        case '/':
          parsed << character;
          break;
        case 'n':
          parsed << '\n';
          break;
        case 'r':
          parsed << '\r';
          break;
        case 't':
          parsed << '\t';
          break;
        default:
          return false;
      }
      escaped = false;
      continue;
    }

    if (character == '\\') {
      escaped = true;
      continue;
    }
    if (character == '"') {
      *image_path = parsed.str();
      return !image_path->empty();
    }
    parsed << character;
  }
  return false;
}

std::string ErrorJson(const std::string& request_id, const std::string& error) {
  std::ostringstream output;
  output << "{\n"
         << "  \"status\": \"error\",\n"
         << "  \"error\": \"" << JsonEscape(error) << "\",\n"
         << "  \"request_id\": \"" << request_id << "\"\n"
         << "}\n";
  return output.str();
}

std::string InferResponseJson(const std::string& request_id,
                              const edgevision::FrameResult& result,
                              double queue_wait_ms,
                              double batch_wait_ms,
                              double total_ms,
                              int worker_id,
                              bool batch_enabled,
                              const std::string& batch_id,
                              int batch_size,
                              int max_batch_size,
                              int max_wait_ms) {
  std::ostringstream output;
  output << "{\n"
         << "  \"request_id\": \"" << request_id << "\",\n"
         << "  \"status\": \"ok\",\n"
         << "  \"worker_id\": " << worker_id << ",\n"
         << "  \"backend\": \"" << JsonEscape(result.backend) << "\",\n"
         << "  \"model_name\": \"" << JsonEscape(result.model_name) << "\",\n"
         << "  \"image_path\": \"" << JsonEscape(result.source_path) << "\",\n"
         << "  \"detections\": [\n";
  for (size_t index = 0; index < result.detections.size(); ++index) {
    const edgevision::Detection& detection = result.detections[index];
    output << "    {\n"
           << "      \"class_id\": " << detection.class_id << ",\n"
           << "      \"score\": " << std::fixed << std::setprecision(6)
           << detection.score << ",\n"
           << "      \"bbox\": ["
           << detection.x << ", "
           << detection.y << ", "
           << detection.x + detection.width << ", "
           << detection.y + detection.height << "]\n"
           << "    }";
    if (index + 1 < result.detections.size()) {
      output << ",";
    }
    output << "\n";
  }
  output << "  ],\n"
         << "  \"batch\": {\n"
         << "    \"enabled\": " << (batch_enabled ? "true" : "false") << ",\n"
         << "    \"batch_id\": \"" << JsonEscape(batch_id) << "\",\n"
         << "    \"batch_size\": " << batch_size << ",\n"
         << "    \"max_batch_size\": " << max_batch_size << ",\n"
         << "    \"max_wait_ms\": " << max_wait_ms << "\n"
         << "  },\n"
         << "  \"latency_ms\": {\n"
         << "    \"queue_wait\": " << queue_wait_ms << ",\n"
         << "    \"batch_wait\": " << batch_wait_ms << ",\n"
         << "    \"preprocess\": " << result.timing.preprocess_ms << ",\n"
         << "    \"inference\": " << result.timing.inference_ms << ",\n"
         << "    \"postprocess\": " << result.timing.postprocess_ms << ",\n"
         << "    \"total\": " << total_ms << "\n"
         << "  }\n"
         << "}\n";
  return output.str();
}

double DurationMs(Clock::time_point start_time, Clock::time_point end_time) {
  return std::chrono::duration<double, std::milli>(end_time - start_time).count();
}

struct BatchPreparedSample {
  std::string image_path;
  edgevision::internal::PreparedInput prepared_input;
};

struct BatchPreparedInput {
  std::vector<BatchPreparedSample> samples;
  std::array<int64_t, 4> shape = {0, 3, 0, 0};
  std::vector<float> tensor_values;
};

edgevision::Status PrepareBatchInput(const std::vector<InferenceTask>& tasks,
                                     int input_width,
                                     int input_height,
                                     BatchPreparedInput* prepared) {
  if (prepared == nullptr) {
    return edgevision::Status(edgevision::StatusCode::kInvalidArgument,
                              "BatchPreparedInput output pointer is null.");
  }

  if (tasks.empty()) {
    return edgevision::Status(edgevision::StatusCode::kInvalidArgument,
                              "Batch input task list is empty.");
  }

  prepared->shape = {static_cast<int64_t>(tasks.size()), 3, input_height, input_width};
  prepared->samples.clear();
  prepared->tensor_values.clear();
  prepared->samples.reserve(tasks.size());
  prepared->tensor_values.reserve(static_cast<size_t>(tasks.size() * 3 * input_height * input_width));

  for (const InferenceTask& task : tasks) {
    BatchPreparedSample sample;
    sample.image_path = task.image_path;
    edgevision::Status status = edgevision::internal::LoadAndPreprocessImage(
        task.image_path, input_width, input_height, &sample.prepared_input);
    if (!status.ok()) {
      return status;
    }

    if (sample.prepared_input.shape.size() != 4 || sample.prepared_input.shape[0] != 1 ||
        sample.prepared_input.shape[1] != 3 || sample.prepared_input.shape[2] != input_height ||
        sample.prepared_input.shape[3] != input_width) {
      return edgevision::Status(edgevision::StatusCode::kInternal,
                                "Prepared sample shape does not match batch layout.");
    }

    prepared->tensor_values.insert(prepared->tensor_values.end(),
                                   sample.prepared_input.tensor_values.begin(),
                                   sample.prepared_input.tensor_values.end());
    prepared->samples.push_back(std::move(sample));
  }

  return edgevision::Status::Ok();
}

edgevision::Status DecodeBatchDetections(
    const edgevision::internal::InferenceTensorOutput& batch_output,
    const BatchPreparedInput& prepared,
    const edgevision::internal::ExecutionOptions& execution_options,
    std::vector<std::vector<edgevision::Detection>>* detections_by_sample,
    std::vector<double>* postprocess_ms_by_sample) {
  if (detections_by_sample == nullptr) {
    return edgevision::Status(edgevision::StatusCode::kInvalidArgument,
                              "Batch detections output pointer is null.");
  }
  if (postprocess_ms_by_sample == nullptr) {
    return edgevision::Status(edgevision::StatusCode::kInvalidArgument,
                              "Batch postprocess timings output pointer is null.");
  }

  if (batch_output.shape.size() < 3) {
    return edgevision::Status(edgevision::StatusCode::kInternal,
                              "Batch output shape must include a batch dimension.");
  }

  const int64_t batch_size = batch_output.shape.front();
  if (batch_size <= 0 || static_cast<size_t>(batch_size) != prepared.samples.size()) {
    return edgevision::Status(edgevision::StatusCode::kInternal,
                              "Batch output batch dimension does not match prepared samples.");
  }

  std::vector<int64_t> sample_shape(batch_output.shape.begin() + 1, batch_output.shape.end());
  if (sample_shape.empty()) {
    return edgevision::Status(edgevision::StatusCode::kInternal,
                              "Batch output sample shape is empty.");
  }

  size_t sample_elements = 1;
  for (int64_t dimension : sample_shape) {
    if (dimension <= 0) {
      return edgevision::Status(edgevision::StatusCode::kInternal,
                                "Batch output sample shape contains a non-positive dimension.");
    }
    sample_elements *= static_cast<size_t>(dimension);
  }

  const size_t expected_elements = sample_elements * static_cast<size_t>(batch_size);
  if (expected_elements != batch_output.values.size()) {
    return edgevision::Status(edgevision::StatusCode::kInternal,
                              "Batch output element count does not match its shape.");
  }

  detections_by_sample->clear();
  detections_by_sample->reserve(static_cast<size_t>(batch_size));
  postprocess_ms_by_sample->clear();
  postprocess_ms_by_sample->reserve(static_cast<size_t>(batch_size));
  for (int64_t sample_index = 0; sample_index < batch_size; ++sample_index) {
    edgevision::internal::InferenceTensorOutput sample_output;
    sample_output.name = batch_output.name;
    sample_output.shape = sample_shape;
    const size_t offset = static_cast<size_t>(sample_index) * sample_elements;
    sample_output.values.assign(batch_output.values.begin() + static_cast<std::ptrdiff_t>(offset),
                                batch_output.values.begin() + static_cast<std::ptrdiff_t>(offset + sample_elements));

    const auto postprocess_start = Clock::now();
    std::vector<edgevision::Detection> detections;
    edgevision::Status status = edgevision::internal::DecodeYoloDetections(
        sample_output,
        prepared.samples[static_cast<size_t>(sample_index)].prepared_input.metadata,
        execution_options.score_threshold, execution_options.nms_iou_threshold, &detections);
    const auto postprocess_end = Clock::now();
    if (!status.ok()) {
      return status;
    }

    detections_by_sample->push_back(std::move(detections));
    postprocess_ms_by_sample->push_back(DurationMs(postprocess_start, postprocess_end));
  }

  return edgevision::Status::Ok();
}

std::string NextBatchId() {
  static std::atomic<unsigned long long> g_batch_counter{0};
  const unsigned long long value = g_batch_counter.fetch_add(1) + 1;
  std::ostringstream id;
  id << "batch-" << std::setw(6) << std::setfill('0') << value;
  return id.str();
}

void CompleteTask(const InferenceTask& task, InferenceResult result) {
  std::lock_guard<std::mutex> lock(task.state->mutex);
  task.state->result = std::move(result);
  task.state->done = true;
  task.state->done_cv.notify_all();
}

void WorkerLoop(int worker_id,
                BoundedRequestQueue* queue,
                edgevision::SyncRunner* runner) {
  if (queue == nullptr || runner == nullptr) {
    return;
  }

  InferenceTask task;
  while (queue->Pop(&task)) {
    task.dequeue_time = Clock::now();
    InferenceResult result;
    result.queue_wait_ms = DurationMs(task.enqueue_time, task.dequeue_time);
    result.worker_id = worker_id;
    result.batch_enabled = false;
    result.batch_id.clear();
    result.batch_size = 1;
    result.max_batch_size = 1;
    result.max_wait_ms = 0;
    result.batch_wait_ms = 0.0;

    try {
      edgevision::InputFrame input;
      input.source_path = task.image_path;
      const edgevision::Status status = runner->Run(input, &result.frame);
      if (status.ok()) {
        result.ok = true;
        result.http_status = 200;
      } else {
        result.ok = false;
        result.error = status.message();
        if (status.code() == edgevision::StatusCode::kNotFound ||
            status.code() == edgevision::StatusCode::kInvalidArgument) {
          result.http_status = 400;
        } else {
          result.http_status = 500;
        }
      }
    } catch (const std::exception& ex) {
      result.ok = false;
      result.http_status = 500;
      result.error = ex.what();
    } catch (...) {
      result.ok = false;
      result.http_status = 500;
      result.error = "unknown inference exception";
    }

    CompleteTask(task, std::move(result));
  }
}

void MicroBatchWorkerLoop(int worker_id,
                          BoundedRequestQueue* queue,
                          edgevision::internal::TrtEngineRunner* runner,
                          const ServiceConfig& config,
                          const edgevision::internal::ExecutionOptions& execution_options,
                          ServiceMetrics* metrics) {
  if (queue == nullptr || runner == nullptr) {
    return;
  }

  const int max_batch_size = config.micro_batching.max_batch_size;
  const int max_wait_ms = config.micro_batching.max_wait_ms;

  InferenceTask first_task;
  while (queue->Pop(&first_task)) {
    first_task.dequeue_time = Clock::now();
    std::vector<InferenceTask> tasks;
    tasks.push_back(std::move(first_task));
    const Clock::time_point batch_collect_start = Clock::now();
    const Clock::time_point first_deadline =
        std::min(tasks.front().deadline,
                 batch_collect_start + std::chrono::milliseconds(max_wait_ms));
    while (tasks.size() < static_cast<size_t>(max_batch_size)) {
      InferenceTask next_task;
      if (!queue->PopUntil(first_deadline, &next_task)) {
        break;
      }
      next_task.dequeue_time = Clock::now();
      tasks.push_back(std::move(next_task));
    }

    const std::string batch_id = NextBatchId();
    if (metrics != nullptr) {
      metrics->RecordBatch(tasks.size());
    }

    const Clock::time_point batch_preprocess_start = Clock::now();
    BatchPreparedInput prepared;
    edgevision::Status status = PrepareBatchInput(tasks, config.app.model.input_width,
                                                 config.app.model.input_height, &prepared);
    if (!status.ok()) {
      const int http_status =
          (status.code() == edgevision::StatusCode::kNotFound ||
           status.code() == edgevision::StatusCode::kInvalidArgument)
              ? 400
              : 500;
      for (InferenceTask& task : tasks) {
        InferenceResult result;
        result.ok = false;
        result.http_status = http_status;
        result.error = status.message();
        result.queue_wait_ms = DurationMs(task.enqueue_time, task.dequeue_time);
        result.batch_wait_ms = DurationMs(task.dequeue_time, batch_preprocess_start);
        result.worker_id = worker_id;
        result.batch_enabled = true;
        result.batch_id = batch_id;
        result.batch_size = static_cast<int>(tasks.size());
        result.max_batch_size = max_batch_size;
        result.max_wait_ms = max_wait_ms;
        CompleteTask(task, std::move(result));
      }
    continue;
    }

    edgevision::internal::InferenceTensorOutput batch_output;
    const auto inference_start_time = Clock::now();
    status = runner->RunBatch(
        prepared.tensor_values, std::vector<int64_t>(prepared.shape.begin(), prepared.shape.end()),
        &batch_output);
    const auto inference_end_time = Clock::now();

    std::vector<std::vector<edgevision::Detection>> detections_by_sample;
    std::vector<double> postprocess_ms_by_sample;
    if (status.ok()) {
      status = DecodeBatchDetections(batch_output, prepared, execution_options,
                                     &detections_by_sample, &postprocess_ms_by_sample);
    }

    const double inference_ms = DurationMs(inference_start_time, inference_end_time);
    const Clock::time_point response_complete_time = Clock::now();

    if (!status.ok()) {
      const int http_status =
          (status.code() == edgevision::StatusCode::kNotFound ||
           status.code() == edgevision::StatusCode::kInvalidArgument)
              ? 400
              : 500;
      for (InferenceTask& task : tasks) {
        InferenceResult result;
        result.ok = false;
        result.http_status = http_status;
        result.error = status.message();
        result.queue_wait_ms = DurationMs(task.enqueue_time, task.dequeue_time);
        result.batch_wait_ms = DurationMs(task.dequeue_time, batch_preprocess_start);
        result.worker_id = worker_id;
        result.batch_enabled = true;
        result.batch_id = batch_id;
        result.batch_size = static_cast<int>(tasks.size());
        result.max_batch_size = max_batch_size;
        result.max_wait_ms = max_wait_ms;
        CompleteTask(task, std::move(result));
      }
    continue;
    }

    for (size_t index = 0; index < tasks.size(); ++index) {
      InferenceTask& task = tasks[index];
      InferenceResult result;
      result.ok = true;
      result.http_status = 200;
      result.frame.source_path = task.image_path;
      result.frame.backend = config.app.runtime.backend;
      result.frame.model_name = config.app.model.model_name;
      result.frame.detections = std::move(detections_by_sample[index]);
      result.frame.timing = prepared.samples[index].prepared_input.timing;
      result.frame.timing.inference_ms = inference_ms;
      result.frame.timing.postprocess_ms = postprocess_ms_by_sample[index];
      result.queue_wait_ms = DurationMs(task.enqueue_time, task.dequeue_time);
      result.batch_wait_ms = DurationMs(task.dequeue_time, batch_preprocess_start);
      result.worker_id = worker_id;
      result.batch_enabled = true;
      result.batch_id = batch_id;
      result.batch_size = static_cast<int>(tasks.size());
      result.max_batch_size = max_batch_size;
      result.max_wait_ms = max_wait_ms;
      result.frame.timing.total_ms = DurationMs(task.request_start_time, response_complete_time);
      CompleteTask(task, std::move(result));
    }

  }
}

std::string StatusText(int http_status) {
  switch (http_status) {
    case 200:
      return "OK";
    case 400:
      return "Bad Request";
    case 404:
      return "Not Found";
    case 405:
      return "Method Not Allowed";
    case 503:
      return "Service Unavailable";
    case 504:
      return "Gateway Timeout";
    default:
      return "Internal Server Error";
  }
}

std::string HandleInfer(const HttpRequest& request,
                        const ServiceConfig& config,
                        BoundedRequestQueue* queue,
                        ServiceMetrics* metrics) {
  const std::string request_id = NextRequestId();
  if (queue == nullptr) {
    return HttpResponse(500, "Internal Server Error",
                        ErrorJson(request_id, "request queue is not initialized"));
  }

  std::string image_path;
  if (!ExtractImagePath(request.body, &image_path)) {
    if (metrics != nullptr) {
      metrics->RecordBadRequest();
    }
    return HttpResponse(400, "Bad Request",
                        ErrorJson(request_id, "malformed JSON or missing image_path"));
  }

  if (!std::filesystem::exists(image_path)) {
    if (metrics != nullptr) {
      metrics->RecordBadRequest();
    }
    return HttpResponse(400, "Bad Request",
                        ErrorJson(request_id, "image_path does not exist: " + image_path));
  }

  const auto request_start_time = Clock::now();
  const auto deadline =
      request_start_time + std::chrono::milliseconds(config.request_timeout_ms);

  auto state = std::make_shared<ResponseState>();
  InferenceTask task;
  task.request_id = request_id;
  task.image_path = image_path;
  task.request_start_time = request_start_time;
  task.enqueue_time = Clock::now();
  task.deadline = deadline;
  task.state = state;

  if (!queue->TryPush(std::move(task))) {
    if (metrics != nullptr) {
      metrics->RecordQueueFull();
    }
    return HttpResponse(503, "Service Unavailable",
                        ErrorJson(request_id, "request queue is full"));
  }

  std::unique_lock<std::mutex> lock(state->mutex);
  const bool completed =
      state->done_cv.wait_until(lock, deadline, [&] { return state->done; });
  if (!completed) {
    state->timed_out = true;
    if (metrics != nullptr) {
      metrics->RecordTimeout();
    }
    return HttpResponse(504, "Gateway Timeout",
                        ErrorJson(request_id, "request timeout"));
  }

  const InferenceResult result = state->result;
  lock.unlock();

  if (!result.ok) {
    const int status = result.http_status == 0 ? 500 : result.http_status;
    if (metrics != nullptr) {
      if (status == 400) {
        metrics->RecordBadRequest();
      } else {
        metrics->RecordInferenceError();
      }
    }
    return HttpResponse(status, StatusText(status), ErrorJson(request_id, result.error));
  }

  const double total_ms = DurationMs(request_start_time, Clock::now());
  if (metrics != nullptr) {
    metrics->RecordOk(result.queue_wait_ms, result.batch_wait_ms,
                      result.frame.timing.preprocess_ms,
                      result.frame.timing.inference_ms,
                      result.frame.timing.postprocess_ms, total_ms);
  }
  return HttpResponse(200, "OK",
                      InferResponseJson(request_id, result.frame,
                                        result.queue_wait_ms, result.batch_wait_ms,
                                        total_ms, result.worker_id,
                                        result.batch_enabled, result.batch_id,
                                        result.batch_size, result.max_batch_size,
                                        result.max_wait_ms));
}

void ServeConnection(int client_fd,
                     const ServiceConfig& config,
                     int actual_workers,
                     BoundedRequestQueue* queue,
                     ServiceMetrics* metrics) {
  char buffer[4096];
  const ssize_t received = recv(client_fd, buffer, sizeof(buffer) - 1, 0);
  if (received <= 0) {
    close(client_fd);
    return;
  }
  buffer[received] = '\0';

  const HttpRequest request = ParseHttpRequest(std::string(buffer));
  std::string response;
  if (request.path == "/health" || request.path == "/version") {
    if (request.method != "GET") {
      response = HttpResponse(405, "Method Not Allowed",
                              ErrorJson(NextRequestId(), "method not allowed"));
    } else if (request.path == "/health") {
      response = HttpResponse(200, "OK", "{\n  \"status\": \"ok\"\n}\n");
    } else {
      response = HttpResponse(200, "OK", VersionJson(config));
    }
  } else if (request.path == "/metrics") {
    if (request.method != "GET") {
      response = HttpResponse(405, "Method Not Allowed",
                              ErrorJson(NextRequestId(), "method not allowed"));
    } else if (queue == nullptr || metrics == nullptr) {
      response = HttpResponse(500, "Internal Server Error",
                              ErrorJson(NextRequestId(), "metrics are not initialized"));
    } else {
      response = HttpResponse(
          200, "OK",
          metrics->ToJson(queue->Size(), static_cast<size_t>(config.queue_capacity),
                          actual_workers));
    }
  } else if (request.path == "/v1/infer") {
    if (metrics != nullptr) {
      metrics->RecordInferRequest();
    }
    if (request.method != "POST") {
      response = HttpResponse(405, "Method Not Allowed",
                              ErrorJson(NextRequestId(), "method not allowed"));
    } else {
      response = HandleInfer(request, config, queue, metrics);
    }
  } else {
    response = HttpResponse(404, "Not Found",
                            ErrorJson(NextRequestId(), "not_found"));
  }

  send(client_fd, response.data(), response.size(), 0);
  close(client_fd);
}

int RunHttpServer(const ServiceConfig& config,
                  int actual_workers,
                  BoundedRequestQueue* queue,
                  ServiceMetrics* metrics) {
  const int server_fd = socket(AF_INET, SOCK_STREAM, 0);
  if (server_fd < 0) {
    std::cerr << "Failed to create socket: " << std::strerror(errno) << "\n";
    return 1;
  }

  int reuse = 1;
  setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(static_cast<uint16_t>(config.port));
  if (inet_pton(AF_INET, config.host.c_str(), &address.sin_addr) != 1) {
    std::cerr << "Invalid service.host: " << config.host << "\n";
    close(server_fd);
    return 1;
  }

  if (bind(server_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
    std::cerr << "Failed to bind " << config.host << ":" << config.port
              << ": " << std::strerror(errno) << "\n";
    close(server_fd);
    return 1;
  }

  if (listen(server_fd, 16) < 0) {
    std::cerr << "Failed to listen: " << std::strerror(errno) << "\n";
    close(server_fd);
    return 1;
  }

  std::cout << "Listening on http://" << config.host << ":" << config.port << "\n";
  while (!g_stop_requested) {
    sockaddr_in client_address{};
    socklen_t client_length = sizeof(client_address);
    const int client_fd =
        accept(server_fd, reinterpret_cast<sockaddr*>(&client_address), &client_length);
    if (client_fd < 0) {
      if (errno == EINTR) {
        continue;
      }
      std::cerr << "accept failed: " << std::strerror(errno) << "\n";
      close(server_fd);
      return 1;
    }
    std::thread([client_fd, &config, actual_workers, queue, metrics]() {
      ServeConnection(client_fd, config, actual_workers, queue, metrics);
    }).detach();
  }

  close(server_fd);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    PrintUsage(argv[0]);
    return 1;
  }

  ServiceConfig config;
  edgevision::Status status = LoadServiceConfig(argv[1], &config);
  if (!status.ok()) {
    std::cerr << "Failed to load service config: " << status.message() << "\n";
    return 1;
  }

  status = PreflightBackend(config);
  if (!status.ok()) {
    std::cerr << "Backend initialization failed: " << status.message() << "\n";
    return 1;
  }

  const edgevision::internal::ExecutionOptions execution_options =
      edgevision::internal::ResolveExecutionOptions(config.app);

  std::unique_ptr<edgevision::internal::TrtEngineRunner> batch_runner;
  std::vector<std::unique_ptr<edgevision::SyncRunner>> runners;
  if (config.micro_batching.enabled) {
    batch_runner = std::make_unique<edgevision::internal::TrtEngineRunner>();
    status = batch_runner->Initialize(config.app.model.engine_path);
    if (!status.ok()) {
      std::cerr << "Backend initialization failed: " << status.message() << "\n";
      return 1;
    }

    const size_t batch_elements = static_cast<size_t>(config.micro_batching.max_batch_size) *
                                   3U * static_cast<size_t>(config.app.model.input_width) *
                                   static_cast<size_t>(config.app.model.input_height);
    std::vector<float> probe_tensor(batch_elements, 0.0F);
    std::vector<int64_t> probe_shape = {
        static_cast<int64_t>(config.micro_batching.max_batch_size), 3,
        config.app.model.input_height, config.app.model.input_width};
    edgevision::internal::InferenceTensorOutput probe_output;
    status = batch_runner->RunBatch(probe_tensor, probe_shape, &probe_output);
    if (!status.ok()) {
      std::cerr << "Backend batch validation failed: " << status.message() << "\n";
      return 1;
    }
  } else {
    runners.reserve(static_cast<size_t>(config.workers));
    for (int worker_id = 0; worker_id < config.workers; ++worker_id) {
      auto runner = std::make_unique<edgevision::SyncRunner>();
      status = runner->Initialize(config.app);
      if (!status.ok()) {
        std::cerr << "Backend initialization failed for worker " << worker_id
                  << ": " << status.message() << "\n";
        return 1;
      }
      runners.push_back(std::move(runner));
    }
  }

  std::cout << "EdgeVision Serve\n"
            << "  backend: " << config.app.runtime.backend << "\n"
            << "  model: " << config.app.model.model_name << "\n"
            << "  input_size: " << config.app.model.input_width << "x"
            << config.app.model.input_height << "\n"
            << "  workers: " << (config.micro_batching.enabled ? 1 : config.workers) << "\n"
            << "  runner_init: "
            << (config.micro_batching.enabled ? 1 : runners.size()) << "/"
            << (config.micro_batching.enabled ? 1 : config.workers) << "\n"
            << "  address: http://" << config.host << ":" << config.port << "\n";

  signal(SIGINT, HandleSignal);
  signal(SIGTERM, HandleSignal);

  BoundedRequestQueue queue(static_cast<size_t>(config.queue_capacity));
  ServiceMetrics metrics(config.micro_batching.enabled);
  std::vector<std::thread> worker_threads;
  if (config.micro_batching.enabled) {
    worker_threads.emplace_back(MicroBatchWorkerLoop, 0, &queue, batch_runner.get(),
                                std::cref(config), std::cref(execution_options),
                                &metrics);
  } else {
    worker_threads.reserve(runners.size());
    for (size_t index = 0; index < runners.size(); ++index) {
      worker_threads.emplace_back(WorkerLoop, static_cast<int>(index), &queue,
                                  runners[index].get());
    }
  }

  const int actual_workers = config.micro_batching.enabled ? 1 : static_cast<int>(runners.size());
  const int exit_code = RunHttpServer(config, actual_workers,
                                      &queue, &metrics);
  queue.Close();
  for (std::thread& worker_thread : worker_threads) {
    worker_thread.join();
  }
  return exit_code;
}
