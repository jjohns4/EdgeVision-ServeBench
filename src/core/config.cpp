#include "edgevision/config.hpp"

#include "../core/pipeline/execution_options.hpp"

#include <algorithm>
#include <cctype>
#include <exception>

#include <yaml-cpp/yaml.h>

namespace edgevision {
namespace {

std::string ToLower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

bool IsSupportedBackend(const std::string& backend) {
  return backend == "tensorrt" || backend == "onnxruntime";
}

template <typename T>
T ReadScalar(const YAML::Node& node, const char* key, const T& default_value) {
  if (!node || !node[key]) {
    return default_value;
  }
  return node[key].as<T>();
}

}  // namespace

Status LoadAppConfigFromYaml(const std::string& yaml_path, AppConfig* config) {
  if (config == nullptr) {
    return Status(StatusCode::kInvalidArgument, "AppConfig output pointer is null.");
  }

  if (yaml_path.empty()) {
    return Status(StatusCode::kInvalidArgument, "YAML path is empty.");
  }

  try {
    const YAML::Node root = YAML::LoadFile(yaml_path);

    AppConfig parsed;

    const YAML::Node runtime_node = root["runtime"];
    parsed.runtime.backend = ToLower(ReadScalar<std::string>(runtime_node, "backend", parsed.runtime.backend));
    parsed.runtime.device_id = ReadScalar<int>(runtime_node, "device_id", parsed.runtime.device_id);
    parsed.runtime.enable_fp16 = ReadScalar<bool>(runtime_node, "enable_fp16", parsed.runtime.enable_fp16);

    const YAML::Node model_node = root["model"];
    parsed.model.model_name = ToLower(ReadScalar<std::string>(model_node, "model_name", parsed.model.model_name));
    parsed.model.onnx_path = ReadScalar<std::string>(model_node, "onnx_path", parsed.model.onnx_path);
    parsed.model.engine_path = ReadScalar<std::string>(model_node, "engine_path", parsed.model.engine_path);
    parsed.model.input_width = ReadScalar<int>(model_node, "input_width", parsed.model.input_width);
    parsed.model.input_height = ReadScalar<int>(model_node, "input_height", parsed.model.input_height);

    const YAML::Node io_node = root["io"];
    parsed.io.input_image = ReadScalar<std::string>(io_node, "input_image", parsed.io.input_image);
    parsed.io.output_dir = ReadScalar<std::string>(io_node, "output_dir", parsed.io.output_dir);

    if (!IsSupportedBackend(parsed.runtime.backend)) {
      return Status(StatusCode::kConfigError,
                    "Unsupported runtime.backend. Expected tensorrt or onnxruntime.");
    }

    if (parsed.model.model_name != "yolo11s") {
      return Status(StatusCode::kConfigError,
                    "Step 1A only accepts model.model_name = yolo11s.");
    }

    if (parsed.model.input_width <= 0 || parsed.model.input_height <= 0) {
      return Status(StatusCode::kConfigError,
                    "model.input_width and model.input_height must be positive.");
    }

    internal::ExecutionOptions execution_options;
    Status status = internal::LoadExecutionOptionsFromYaml(yaml_path, &execution_options);
    if (!status.ok()) {
      return status;
    }

    internal::RegisterExecutionOptions(parsed, execution_options);

    *config = parsed;
    return Status::Ok();
  } catch (const YAML::BadFile&) {
    return Status(StatusCode::kNotFound, "Failed to open YAML file: " + yaml_path);
  } catch (const YAML::Exception& ex) {
    return Status(StatusCode::kConfigError, ex.what());
  } catch (const std::exception& ex) {
    return Status(StatusCode::kInternal, ex.what());
  }
}

}  // namespace edgevision
