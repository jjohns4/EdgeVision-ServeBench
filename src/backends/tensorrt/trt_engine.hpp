#pragma once

#include <cuda_runtime_api.h>
#include <NvInfer.h>
#include <NvInferPlugin.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "../../core/pipeline/inference_output.hpp"
#include "edgevision/status.hpp"

namespace edgevision {
namespace internal {

class TrtLogger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity > Severity::kWARNING) {
      return;
    }
    std::cerr << "[TensorRT] " << message << "\n";
  }
};

template <typename T>
struct TrtDeleter {
  void operator()(T* object) const {
    delete object;
  }
};

class CudaBuffer {
 public:
  CudaBuffer() = default;
  ~CudaBuffer() {
    if (data_ != nullptr) {
      cudaFree(data_);
    }
  }

  CudaBuffer(const CudaBuffer&) = delete;
  CudaBuffer& operator=(const CudaBuffer&) = delete;

  size_t capacity_bytes() const { return capacity_bytes_; }

  Status EnsureCapacity(size_t bytes) {
    if (bytes == 0) {
      return Status(StatusCode::kInvalidArgument,
                    "CUDA buffer allocation size must be positive.");
    }

    if (data_ != nullptr && capacity_bytes_ >= bytes) {
      return Status::Ok();
    }

    if (data_ != nullptr) {
      cudaFree(data_);
      data_ = nullptr;
      capacity_bytes_ = 0;
    }

    const cudaError_t error = cudaMalloc(&data_, bytes);
    if (error != cudaSuccess) {
      return Status(StatusCode::kInternal,
                    std::string("cudaMalloc failed: ") + cudaGetErrorString(error));
    }

    capacity_bytes_ = bytes;
    return Status::Ok();
  }

  void* data() const { return data_; }

 private:
  void* data_ = nullptr;
  size_t capacity_bytes_ = 0;
};

inline Status CheckCuda(cudaError_t error, const std::string& action) {
  if (error == cudaSuccess) {
    return Status::Ok();
  }
  return Status(StatusCode::kInternal,
                action + ": " + cudaGetErrorString(error));
}

inline bool HasDynamicDimension(const nvinfer1::Dims& dims) {
  for (int index = 0; index < dims.nbDims; ++index) {
    if (dims.d[index] < 0) {
      return true;
    }
  }
  return false;
}

inline bool ShapesMatch(const nvinfer1::Dims& lhs, const nvinfer1::Dims& rhs) {
  if (lhs.nbDims != rhs.nbDims) {
    return false;
  }
  for (int index = 0; index < lhs.nbDims; ++index) {
    if (lhs.d[index] != rhs.d[index]) {
      return false;
    }
  }
  return true;
}

inline size_t Volume(const nvinfer1::Dims& dims) {
  size_t volume = 1;
  for (int index = 0; index < dims.nbDims; ++index) {
    if (dims.d[index] <= 0) {
      return 0;
    }
    volume *= static_cast<size_t>(dims.d[index]);
  }
  return volume;
}

inline nvinfer1::Dims MakeDims(const std::vector<int64_t>& shape) {
  nvinfer1::Dims dims{};
  dims.nbDims = static_cast<int>(shape.size());
  for (int index = 0; index < dims.nbDims; ++index) {
    dims.d[index] = static_cast<int>(shape[index]);
  }
  return dims;
}

inline std::vector<int64_t> ToInt64Shape(const nvinfer1::Dims& dims) {
  std::vector<int64_t> shape;
  shape.reserve(static_cast<size_t>(dims.nbDims));
  for (int index = 0; index < dims.nbDims; ++index) {
    shape.push_back(static_cast<int64_t>(dims.d[index]));
  }
  return shape;
}

inline Status ReadBinaryFile(const std::string& path, std::vector<char>* content) {
  if (content == nullptr) {
    return Status(StatusCode::kInvalidArgument,
                  "Binary file output buffer is null.");
  }

  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    return Status(StatusCode::kNotFound,
                  "Failed to open TensorRT engine file: " + path);
  }

  const std::streamsize size = input.tellg();
  if (size <= 0) {
    return Status(StatusCode::kInternal,
                  "TensorRT engine file is empty: " + path);
  }

  input.seekg(0, std::ios::beg);
  content->assign(static_cast<size_t>(size), 0);
  if (!input.read(content->data(), size)) {
    return Status(StatusCode::kInternal,
                  "Failed to read TensorRT engine file: " + path);
  }

  return Status::Ok();
}

class TrtEngineRunner {
 public:
  TrtEngineRunner() = default;

  ~TrtEngineRunner() {
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
    }
  }

  Status Initialize(const std::string& engine_path) {
    if (engine_path.empty()) {
      return Status(StatusCode::kConfigError,
                    "model.engine_path must be set for TensorRT inference.");
    }

    if (!std::filesystem::exists(engine_path)) {
      return Status(StatusCode::kNotFound,
                    "TensorRT engine artifact is missing: " + engine_path);
    }

    std::vector<char> serialized_engine;
    Status status = ReadBinaryFile(engine_path, &serialized_engine);
    if (!status.ok()) {
      return status;
    }

    if (!initLibNvInferPlugins(&logger_, "")) {
      return Status(StatusCode::kInternal,
                    "Failed to initialize TensorRT plugin library.");
    }

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) {
      return Status(StatusCode::kInternal,
                    "Failed to create TensorRT runtime.");
    }

    engine_.reset(runtime_->deserializeCudaEngine(serialized_engine.data(),
                                                  serialized_engine.size()));
    if (!engine_) {
      return Status(StatusCode::kInternal,
                    "Failed to deserialize TensorRT engine.");
    }

    context_.reset(engine_->createExecutionContext());
    if (!context_) {
      return Status(StatusCode::kInternal,
                    "Failed to create TensorRT execution context.");
    }

    status = CheckCuda(cudaStreamCreate(&stream_), "cudaStreamCreate failed");
    if (!status.ok()) {
      stream_ = nullptr;
      return status;
    }

    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    const int io_count = engine_->getNbIOTensors();
    for (int index = 0; index < io_count; ++index) {
      const char* tensor_name = engine_->getIOTensorName(index);
      if (tensor_name == nullptr) {
        return Status(StatusCode::kInternal,
                      "TensorRT engine returned a null tensor name.");
      }

      const nvinfer1::TensorIOMode mode = engine_->getTensorIOMode(tensor_name);
      if (mode == nvinfer1::TensorIOMode::kINPUT) {
        input_names.emplace_back(tensor_name);
      } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
        output_names.emplace_back(tensor_name);
      }
    }

    if (input_names.size() != 1 || output_names.size() != 1) {
      return Status(StatusCode::kInternal,
                    "Step 2B TensorRT runner expects exactly one input and one output tensor.");
    }

    input_tensor_name_ = input_names.front();
    output_tensor_name_ = output_names.front();

    if (engine_->getTensorDataType(input_tensor_name_.c_str()) != nvinfer1::DataType::kFLOAT) {
      return Status(StatusCode::kInternal,
                    "Step 2B TensorRT runner only supports float32 input tensors.");
    }

    if (engine_->getTensorDataType(output_tensor_name_.c_str()) != nvinfer1::DataType::kFLOAT) {
      return Status(StatusCode::kInternal,
                    "Step 2B TensorRT runner only supports float32 output tensors.");
    }

    if (engine_->getTensorLocation(input_tensor_name_.c_str()) != nvinfer1::TensorLocation::kDEVICE ||
        engine_->getTensorLocation(output_tensor_name_.c_str()) != nvinfer1::TensorLocation::kDEVICE) {
      return Status(StatusCode::kInternal,
                    "Step 2B TensorRT runner only supports device IO tensors.");
    }

    return Status::Ok();
  }

  Status Run(const std::vector<float>& input_tensor_values,
             const std::vector<int64_t>& input_shape,
             InferenceTensorOutput* output) {
    if (input_shape.size() != 4) {
      return Status(StatusCode::kInvalidArgument,
                    "TensorRT input tensor shape must be 4D.");
    }

    if (input_shape[0] != 1) {
      return Status(StatusCode::kInvalidArgument,
                    "TensorRT dynamic runtime only supports batch size 1.");
    }

    return RunInternal(input_tensor_values, input_shape, output);
  }

  Status RunBatch(const std::vector<float>& input_tensor_values,
                  const std::vector<int64_t>& input_shape,
                  InferenceTensorOutput* output) {
    return RunInternal(input_tensor_values, input_shape, output);
  }

 private:
  Status RunInternal(const std::vector<float>& input_tensor_values,
                     const std::vector<int64_t>& input_shape,
                     InferenceTensorOutput* output) {
    if (output == nullptr) {
      return Status(StatusCode::kInvalidArgument,
                    "TensorRT output pointer is null.");
    }

    if (!runtime_ || !engine_ || !context_) {
      return Status(StatusCode::kNotInitialized,
                    "TensorRT engine is not initialized.");
    }

    if (input_shape.size() != 4) {
      return Status(StatusCode::kInvalidArgument,
                    "TensorRT input tensor shape must be 4D.");
    }

    if (input_shape[0] <= 0) {
      return Status(StatusCode::kInvalidArgument,
                    "TensorRT batch size must be positive.");
    }

    const nvinfer1::Dims requested_input_dims = MakeDims(input_shape);
    const nvinfer1::Dims engine_input_dims =
        engine_->getTensorShape(input_tensor_name_.c_str());

    if (HasDynamicDimension(engine_input_dims)) {
      if (!context_->setInputShape(input_tensor_name_.c_str(), requested_input_dims)) {
        return Status(StatusCode::kInternal,
                      std::string("TensorRT engine/profile rejected requested batch shape. ") +
                          "The engine likely does not support batch size " +
                          std::to_string(input_shape[0]) + ".");
      }
    } else if (!ShapesMatch(engine_input_dims, requested_input_dims)) {
      return Status(StatusCode::kInternal,
                    std::string("TensorRT engine input shape does not support the requested batch size ") +
                        std::to_string(input_shape[0]) + ".");
    }

    const size_t expected_input_elements = Volume(requested_input_dims);
    if (expected_input_elements != input_tensor_values.size()) {
      return Status(StatusCode::kInvalidArgument,
                    "Input tensor element count does not match its shape.");
    }

    const nvinfer1::Dims output_dims =
        context_->getTensorShape(output_tensor_name_.c_str());
    if (HasDynamicDimension(output_dims)) {
      return Status(StatusCode::kInternal,
                    "TensorRT output shape is unresolved after setting the batch input shape.");
    }

    const size_t output_elements = Volume(output_dims);
    if (output_elements == 0) {
      return Status(StatusCode::kInternal,
                    "TensorRT output tensor has zero elements.");
    }

    const size_t input_bytes = expected_input_elements * sizeof(float);
    const size_t output_bytes = output_elements * sizeof(float);

    Status status = input_buffer_.EnsureCapacity(input_bytes);
    if (!status.ok()) {
      return status;
    }

    status = output_buffer_.EnsureCapacity(output_bytes);
    if (!status.ok()) {
      return status;
    }

    status = CheckCuda(cudaMemcpyAsync(input_buffer_.data(), input_tensor_values.data(),
                                       input_bytes,
                                       cudaMemcpyHostToDevice, stream_),
                       "cudaMemcpyAsync input failed");
    if (!status.ok()) {
      return status;
    }

    if (!context_->setTensorAddress(input_tensor_name_.c_str(), input_buffer_.data())) {
      return Status(StatusCode::kInternal,
                    "Failed to bind TensorRT input tensor address.");
    }

    if (!context_->setTensorAddress(output_tensor_name_.c_str(), output_buffer_.data())) {
      return Status(StatusCode::kInternal,
                    "Failed to bind TensorRT output tensor address.");
    }

    if (!context_->enqueueV3(stream_)) {
      return Status(StatusCode::kInternal,
                    "TensorRT enqueueV3 execution failed.");
    }

    InferenceTensorOutput parsed_output;
    parsed_output.name = output_tensor_name_;
    parsed_output.shape = ToInt64Shape(output_dims);
    parsed_output.values.resize(output_elements);

    status = CheckCuda(cudaMemcpyAsync(parsed_output.values.data(), output_buffer_.data(),
                                       output_bytes,
                                       cudaMemcpyDeviceToHost, stream_),
                       "cudaMemcpyAsync output failed");
    if (!status.ok()) {
      return status;
    }

    status = CheckCuda(cudaStreamSynchronize(stream_),
                       "cudaStreamSynchronize failed");
    if (!status.ok()) {
      return status;
    }

    *output = std::move(parsed_output);
    return Status::Ok();
  }

  TrtLogger logger_;
  std::unique_ptr<nvinfer1::IRuntime, TrtDeleter<nvinfer1::IRuntime>> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine, TrtDeleter<nvinfer1::ICudaEngine>> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext, TrtDeleter<nvinfer1::IExecutionContext>> context_;
  cudaStream_t stream_ = nullptr;
  std::string input_tensor_name_;
  std::string output_tensor_name_;
  CudaBuffer input_buffer_;
  CudaBuffer output_buffer_;
};

}  // namespace internal
}  // namespace edgevision
