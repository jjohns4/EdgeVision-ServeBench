#pragma once

#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <tuple>

#include <yaml-cpp/yaml.h>

#include "edgevision/config.hpp"
#include "edgevision/status.hpp"

namespace edgevision {
namespace internal {

struct ExecutionOptions {
  float score_threshold = 0.25F;
  float nms_iou_threshold = 0.45F;
  std::string output_image_path;
};

inline std::string MakeAppConfigKey(const AppConfig& config) {
  return config.runtime.backend + "|" + std::to_string(config.runtime.device_id) + "|" +
         (config.runtime.enable_fp16 ? "1" : "0") + "|" + config.model.model_name + "|" +
         config.model.onnx_path + "|" + config.model.engine_path + "|" +
         std::to_string(config.model.input_width) + "|" +
         std::to_string(config.model.input_height) + "|" + config.io.input_image + "|" +
         config.io.output_dir;
}

inline std::map<std::string, ExecutionOptions>& ExecutionOptionsRegistry() {
  static std::map<std::string, ExecutionOptions> registry;
  return registry;
}

inline std::mutex& ExecutionOptionsMutex() {
  static std::mutex mutex;
  return mutex;
}

inline std::string BuildDefaultOutputImagePath(const AppConfig& config) {
  const std::filesystem::path input_path(config.io.input_image);
  std::filesystem::path output_dir = config.io.output_dir.empty()
                                         ? std::filesystem::path("artifacts/outputs")
                                         : std::filesystem::path(config.io.output_dir);
  const std::string stem = input_path.stem().empty() ? "result" : input_path.stem().string();
  return (output_dir / (stem + "_ort.jpg")).string();
}

template <typename T>
T ReadYamlValue(const YAML::Node& node, const char* key, const T& default_value) {
  if (!node || !node[key]) {
    return default_value;
  }
  return node[key].as<T>();
}

inline Status LoadExecutionOptionsFromYaml(const std::string& yaml_path,
                                           ExecutionOptions* options) {
  if (options == nullptr) {
    return Status(StatusCode::kInvalidArgument,
                  "ExecutionOptions output pointer is null.");
  }

  try {
    const YAML::Node root = YAML::LoadFile(yaml_path);

    ExecutionOptions parsed;

    const YAML::Node postprocess_node = root["postprocess"];
    parsed.score_threshold =
        ReadYamlValue<float>(postprocess_node, "score_threshold", parsed.score_threshold);
    if (postprocess_node && postprocess_node["conf_threshold"]) {
      parsed.score_threshold = postprocess_node["conf_threshold"].as<float>();
    }
    parsed.nms_iou_threshold = ReadYamlValue<float>(
        postprocess_node, "nms_iou_threshold", parsed.nms_iou_threshold);
    if (postprocess_node && postprocess_node["iou_threshold"]) {
      parsed.nms_iou_threshold = postprocess_node["iou_threshold"].as<float>();
    }

    const YAML::Node io_node = root["io"];
    parsed.output_image_path =
        ReadYamlValue<std::string>(io_node, "output_image", parsed.output_image_path);

    const YAML::Node visualization_node = root["visualization"];
    if (visualization_node && visualization_node["output_image_path"]) {
      parsed.output_image_path =
          visualization_node["output_image_path"].as<std::string>();
    }

    if (parsed.score_threshold < 0.0F || parsed.score_threshold > 1.0F) {
      return Status(StatusCode::kConfigError,
                    "postprocess.score_threshold must be within [0, 1].");
    }

    if (parsed.nms_iou_threshold < 0.0F || parsed.nms_iou_threshold > 1.0F) {
      return Status(StatusCode::kConfigError,
                    "postprocess.nms_iou_threshold must be within [0, 1].");
    }

    *options = parsed;
    return Status::Ok();
  } catch (const YAML::BadFile&) {
    return Status(StatusCode::kNotFound, "Failed to open YAML file: " + yaml_path);
  } catch (const YAML::Exception& ex) {
    return Status(StatusCode::kConfigError, ex.what());
  }
}

inline void RegisterExecutionOptions(const AppConfig& config, ExecutionOptions options) {
  if (options.output_image_path.empty()) {
    options.output_image_path = BuildDefaultOutputImagePath(config);
  }

  std::lock_guard<std::mutex> lock(ExecutionOptionsMutex());
  ExecutionOptionsRegistry()[MakeAppConfigKey(config)] = std::move(options);
}

inline ExecutionOptions ResolveExecutionOptions(const AppConfig& config) {
  const std::string key = MakeAppConfigKey(config);
  std::lock_guard<std::mutex> lock(ExecutionOptionsMutex());
  const auto it = ExecutionOptionsRegistry().find(key);
  if (it != ExecutionOptionsRegistry().end()) {
    return it->second;
  }

  ExecutionOptions fallback;
  fallback.output_image_path = BuildDefaultOutputImagePath(config);
  return fallback;
}

}  // namespace internal
}  // namespace edgevision
