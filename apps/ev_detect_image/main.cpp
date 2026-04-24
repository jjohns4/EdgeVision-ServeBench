#include <iostream>
#include <string>

#include "edgevision/config.hpp"
#include "edgevision/sync_runner.hpp"
#include "edgevision/types.hpp"

namespace {

void PrintUsage(const char* argv0) {
  std::cerr << "Usage: " << argv0 << " <config.yaml>\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    PrintUsage(argv[0]);
    return 1;
  }

  const std::string config_path = argv[1];

  edgevision::AppConfig config;
  edgevision::Status status = edgevision::LoadAppConfigFromYaml(config_path, &config);
  if (!status.ok()) {
    std::cerr << "Failed to load config: " << status.message() << "\n";
    return 1;
  }

  edgevision::SyncRunner runner;
  status = runner.Initialize(config);
  if (!status.ok()) {
    std::cerr << "Initialize failed: " << status.message() << "\n";
    return 1;
  }

  std::cout << "Inference backend initialized"
            << " | backend=" << config.runtime.backend
            << " | model=" << config.model.model_name;
  if (config.runtime.backend == "onnxruntime") {
    std::cout << " | onnx=" << config.model.onnx_path;
  } else if (config.runtime.backend == "tensorrt") {
    std::cout << " | engine=" << config.model.engine_path;
  }
  std::cout << "\n";

  edgevision::InputFrame input;
  input.source_path = config.io.input_image;

  edgevision::FrameResult result;
  status = runner.Run(input, &result);
  if (!status.ok()) {
    std::cerr << "Run failed: " << status.message() << "\n";
    return 1;
  }

  std::cout << "Real single-image inference completed"
            << " | backend=" << result.backend
            << " | input=" << result.source_path
            << " | detections=" << result.detections.size() << "\n";

  return 0;
}
