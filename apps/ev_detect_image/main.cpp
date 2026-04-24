#include <iostream>
#include <string>

#include "../../src/core/pipeline/execution_options.hpp"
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

  edgevision::internal::ExecutionOptions execution_options;
  status = edgevision::internal::LoadExecutionOptionsFromYaml(config_path, &execution_options);
  if (!status.ok()) {
    std::cerr << "Failed to load execution options: " << status.message() << "\n";
    return 1;
  }
  edgevision::internal::RegisterExecutionOptions(config, execution_options);
  execution_options = edgevision::internal::ResolveExecutionOptions(config);

  edgevision::SyncRunner runner;
  status = runner.Initialize(config);
  if (!status.ok()) {
    std::cerr << "Initialize failed: " << status.message() << "\n";
    return 1;
  }

  std::cout << "ONNX Runtime session initialized"
            << " | model=" << config.model.model_name
            << " | onnx=" << config.model.onnx_path << "\n";

  edgevision::InputFrame input;
  input.source_path = config.io.input_image;

  edgevision::FrameResult result;
  status = runner.Run(input, &result);
  if (!status.ok()) {
    std::cerr << "Run failed: " << status.message() << "\n";
    return 1;
  }

  std::cout << "Real ONNX Runtime inference completed"
            << " | input=" << result.source_path
            << " | detections=" << result.detections.size()
            << " | score_threshold=" << execution_options.score_threshold
            << " | nms_iou_threshold=" << execution_options.nms_iou_threshold
            << " | output_image=" << execution_options.output_image_path << "\n";

  return 0;
}
