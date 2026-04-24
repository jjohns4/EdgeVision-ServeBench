#pragma once

#include <string>

#include "edgevision/status.hpp"

namespace edgevision {

struct RuntimeConfig {
  std::string backend = "tensorrt";
  int device_id = 0;
  bool enable_fp16 = true;
};

struct ModelConfig {
  std::string model_name = "yolo11s";
  std::string onnx_path;
  std::string engine_path;
  int input_width = 640;
  int input_height = 640;
};

struct IoConfig {
  std::string input_image;
  std::string output_dir;
};

struct AppConfig {
  RuntimeConfig runtime;
  ModelConfig model;
  IoConfig io;
};

Status LoadAppConfigFromYaml(const std::string& yaml_path, AppConfig* config);

}  // namespace edgevision
