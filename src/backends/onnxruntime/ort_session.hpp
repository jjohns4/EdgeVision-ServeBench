#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "edgevision/status.hpp"

namespace edgevision {
namespace internal {

struct OrtTensorOutput {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<float> values;
};

class OrtSessionRunner {
 public:
  OrtSessionRunner() : env_(ORT_LOGGING_LEVEL_WARNING, "edgevision_sdk") {}

  Status Initialize(const std::string& model_path) {
    if (model_path.empty()) {
      return Status(StatusCode::kInvalidArgument, "Model ONNX path is empty.");
    }

    if (!std::filesystem::exists(model_path)) {
      return Status(StatusCode::kNotFound,
                    "Model ONNX file was not found: " + model_path);
    }

    try {
      session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
      session_options_.SetIntraOpNumThreads(1);

      session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options_);

      Ort::AllocatorWithDefaultOptions allocator;

      const size_t input_count = session_->GetInputCount();
      if (input_count == 0) {
        return Status(StatusCode::kInternal,
                      "ONNX Runtime session has no inputs.");
      }

      input_names_.clear();
      input_name_ptrs_.clear();
      for (size_t index = 0; index < input_count; ++index) {
        auto input_name = session_->GetInputNameAllocated(index, allocator);
        input_names_.push_back(input_name.get());
      }
      for (const std::string& name : input_names_) {
        input_name_ptrs_.push_back(name.c_str());
      }

      const size_t output_count = session_->GetOutputCount();
      if (output_count == 0) {
        return Status(StatusCode::kInternal,
                      "ONNX Runtime session has no outputs.");
      }

      output_names_.clear();
      output_name_ptrs_.clear();
      for (size_t index = 0; index < output_count; ++index) {
        auto output_name = session_->GetOutputNameAllocated(index, allocator);
        output_names_.push_back(output_name.get());
      }
      for (const std::string& name : output_names_) {
        output_name_ptrs_.push_back(name.c_str());
      }

      return Status::Ok();
    } catch (const Ort::Exception& ex) {
      return Status(StatusCode::kInternal, ex.what());
    }
  }

  Status Run(const std::vector<float>& input_tensor_values,
             const std::vector<int64_t>& input_shape,
             OrtTensorOutput* output) const {
    if (output == nullptr) {
      return Status(StatusCode::kInvalidArgument,
                    "OrtTensorOutput output pointer is null.");
    }

    if (!session_) {
      return Status(StatusCode::kNotInitialized,
                    "ONNX Runtime session is not initialized.");
    }

    if (input_tensor_values.empty()) {
      return Status(StatusCode::kInvalidArgument, "Input tensor is empty.");
    }

    if (input_shape.size() != 4) {
      return Status(StatusCode::kInvalidArgument,
                    "Input tensor shape must be 4D.");
    }

    try {
      Ort::MemoryInfo memory_info =
          Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

      Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
          memory_info, const_cast<float*>(input_tensor_values.data()),
          input_tensor_values.size(), input_shape.data(), input_shape.size());

      std::vector<Ort::Value> output_tensors = session_->Run(
          Ort::RunOptions{nullptr}, input_name_ptrs_.data(), &input_tensor, 1,
          output_name_ptrs_.data(), output_name_ptrs_.size());

      if (output_tensors.empty()) {
        return Status(StatusCode::kInternal,
                      "ONNX Runtime session produced no outputs.");
      }

      Ort::Value& first_output = output_tensors.front();
      if (!first_output.IsTensor()) {
        return Status(StatusCode::kInternal,
                      "ONNX Runtime first output is not a tensor.");
      }

      Ort::TensorTypeAndShapeInfo shape_info =
          first_output.GetTensorTypeAndShapeInfo();
      const ONNXTensorElementDataType element_type = shape_info.GetElementType();
      if (element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        return Status(StatusCode::kInternal,
                      "ONNX Runtime first output is not float32.");
      }

      OrtTensorOutput parsed_output;
      parsed_output.name = output_names_.front();
      parsed_output.shape = shape_info.GetShape();

      const size_t element_count = shape_info.GetElementCount();
      const float* output_data = first_output.GetTensorData<float>();
      parsed_output.values.assign(output_data, output_data + element_count);

      *output = std::move(parsed_output);
      return Status::Ok();
    } catch (const Ort::Exception& ex) {
      return Status(StatusCode::kInternal, ex.what());
    }
  }

 private:
  Ort::Env env_;
  Ort::SessionOptions session_options_;
  std::unique_ptr<Ort::Session> session_;
  std::vector<std::string> input_names_;
  std::vector<const char*> input_name_ptrs_;
  std::vector<std::string> output_names_;
  std::vector<const char*> output_name_ptrs_;
};

}  // namespace internal
}  // namespace edgevision
