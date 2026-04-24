#include "edgevision/sync_runner.hpp"

#include "../backends/onnxruntime/ort_session.hpp"
#include "../core/pipeline/execution_options.hpp"
#include "../postprocess/result_visualizer.hpp"
#include "../postprocess/yolo_postprocessor.hpp"
#include "../preprocess/image_preprocessor.hpp"

#include <utility>
#include <vector>

namespace edgevision {

class SyncRunner::Impl {
 public:
  bool initialized = false;
  AppConfig config;
  internal::ExecutionOptions execution_options;
  internal::OrtSessionRunner ort_session;
};

SyncRunner::SyncRunner() : impl_(std::make_unique<Impl>()) {}

SyncRunner::~SyncRunner() = default;

SyncRunner::SyncRunner(SyncRunner&&) noexcept = default;

SyncRunner& SyncRunner::operator=(SyncRunner&&) noexcept = default;

Status SyncRunner::Initialize(const AppConfig& config) {
  if (config.runtime.backend != "onnxruntime") {
    return Status(StatusCode::kUnimplemented,
                  "Step 1B only implements real ONNX Runtime inference.");
  }

  if (config.model.model_name != "yolo11s") {
    return Status(StatusCode::kConfigError,
                  "SyncRunner only accepts the yolo11s model in Step 1B.");
  }

  if (config.model.onnx_path.empty()) {
    return Status(StatusCode::kConfigError,
                  "model.onnx_path must be set for ONNX Runtime inference.");
  }

  Status status = impl_->ort_session.Initialize(config.model.onnx_path);
  if (!status.ok()) {
    return status;
  }

  impl_->config = config;
  impl_->execution_options = internal::ResolveExecutionOptions(config);
  impl_->initialized = true;
  return Status::Ok();
}

Status SyncRunner::Run(const InputFrame& input, FrameResult* result) {
  if (!impl_->initialized) {
    return Status(StatusCode::kNotInitialized, "SyncRunner is not initialized.");
  }

  if (result == nullptr) {
    return Status(StatusCode::kInvalidArgument, "FrameResult output pointer is null.");
  }

  const std::string source_path =
      input.source_path.empty() ? impl_->config.io.input_image : input.source_path;
  if (source_path.empty()) {
    return Status(StatusCode::kInvalidArgument,
                  "Input image path is empty for SyncRunner::Run().");
  }

  internal::PreparedInput prepared;
  Status status = internal::LoadAndPreprocessImage(
      source_path, impl_->config.model.input_width, impl_->config.model.input_height, &prepared);
  if (!status.ok()) {
    return status;
  }

  const std::vector<int64_t> input_shape(prepared.shape.begin(), prepared.shape.end());
  internal::OrtTensorOutput output;
  status = impl_->ort_session.Run(prepared.tensor_values, input_shape, &output);
  if (!status.ok()) {
    return status;
  }

  result->source_path = source_path;
  result->backend = "onnxruntime";
  result->model_name = impl_->config.model.model_name;
  result->detections.clear();

  status = internal::DecodeYoloDetections(
      output, prepared.metadata, impl_->execution_options.score_threshold,
      impl_->execution_options.nms_iou_threshold, &result->detections);
  if (!status.ok()) {
    return status;
  }

  status = internal::SaveAnnotatedResultImage(
      prepared.original_image, *result, impl_->execution_options.output_image_path);
  if (!status.ok()) {
    return status;
  }

  return Status::Ok();
}

}  // namespace edgevision
