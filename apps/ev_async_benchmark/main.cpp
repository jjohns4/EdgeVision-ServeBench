#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "edgevision/async_runner.hpp"
#include "edgevision/config.hpp"

namespace {

struct AsyncCliConfig {
  std::string images_dir;
  std::string summary_json_path;
  int max_images = 0;
  int queue_capacity = 8;
};

void PrintUsage(const char* argv0) {
  std::cerr << "Usage: " << argv0 << " <config.yaml>\n";
}

bool HasSupportedImageExtension(const std::filesystem::path& path) {
  const std::string extension = path.extension().string();
  return extension == ".jpg" || extension == ".jpeg" || extension == ".png" ||
         extension == ".bmp";
}

std::vector<std::filesystem::path> CollectImagePaths(
    const std::filesystem::path& images_dir) {
  std::vector<std::filesystem::path> image_paths;
  for (const auto& entry : std::filesystem::directory_iterator(images_dir)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    if (!HasSupportedImageExtension(entry.path())) {
      continue;
    }
    image_paths.push_back(entry.path());
  }

  std::sort(image_paths.begin(), image_paths.end());
  return image_paths;
}

bool LoadAsyncCliConfig(const std::string& yaml_path,
                        AsyncCliConfig* config,
                        std::string* error_message) {
  if (config == nullptr || error_message == nullptr) {
    return false;
  }

  try {
    const YAML::Node root = YAML::LoadFile(yaml_path);

    const YAML::Node coco_node = root["coco"];
    if (!coco_node || !coco_node["images_dir"]) {
      *error_message = "The config must define coco.images_dir.";
      return false;
    }

    config->images_dir = coco_node["images_dir"].as<std::string>();

    const YAML::Node eval_node = root["eval"];
    if (eval_node && eval_node["max_images"]) {
      config->max_images = eval_node["max_images"].as<int>();
    }

    const YAML::Node async_node = root["async"];
    if (async_node && async_node["queue_capacity"]) {
      config->queue_capacity = async_node["queue_capacity"].as<int>();
    }

    const YAML::Node output_node = root["output"];
    if (output_node && output_node["summary_json"]) {
      config->summary_json_path = output_node["summary_json"].as<std::string>();
    }

    const YAML::Node benchmark_node = root["benchmark"];
    if (config->summary_json_path.empty() && benchmark_node && benchmark_node["summary_json"]) {
      config->summary_json_path = benchmark_node["summary_json"].as<std::string>();
    }

    if (config->summary_json_path.empty()) {
      *error_message = "The config must define output.summary_json or benchmark.summary_json.";
      return false;
    }

    return true;
  } catch (const YAML::Exception& ex) {
    *error_message = ex.what();
    return false;
  }
}

void WriteSummaryJson(const std::filesystem::path& output_path,
                      const edgevision::AsyncRunSummary& summary) {
  if (output_path.has_parent_path()) {
    std::filesystem::create_directories(output_path.parent_path());
  }

  std::ofstream output(output_path);
  output << "{\n"
         << "  \"backend\": \"" << summary.backend << "\",\n"
         << "  \"model_name\": \"" << summary.model_name << "\",\n"
         << "  \"requested_images\": " << summary.requested_images << ",\n"
         << "  \"processed_images\": " << summary.processed_images << ",\n"
         << "  \"failed_images\": " << summary.failed_images << ",\n"
         << "  \"total_detections\": " << summary.total_detections << ",\n"
         << std::fixed << std::setprecision(6)
         << "  \"wall_time_ms\": " << summary.wall_time_ms << ",\n"
         << "  \"throughput_fps\": " << summary.throughput_fps << ",\n"
         << "  \"queue_capacity\": " << summary.queue_capacity << ",\n"
         << "  \"preprocess_workers\": " << summary.preprocess_workers << ",\n"
         << "  \"infer_workers\": " << summary.infer_workers << ",\n"
         << "  \"preprocess_mean_ms\": " << summary.preprocess_mean_ms << ",\n"
         << "  \"inference_mean_ms\": " << summary.inference_mean_ms << ",\n"
         << "  \"postprocess_mean_ms\": " << summary.postprocess_mean_ms << ",\n"
         << "  \"total_stage_mean_ms\": " << summary.total_stage_mean_ms << "\n"
         << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    PrintUsage(argv[0]);
    return 1;
  }

  const std::string config_path = argv[1];

  edgevision::AppConfig app_config;
  edgevision::Status status = edgevision::LoadAppConfigFromYaml(config_path, &app_config);
  if (!status.ok()) {
    std::cerr << "Failed to load app config: " << status.message() << "\n";
    return 1;
  }

  AsyncCliConfig async_config;
  std::string error_message;
  if (!LoadAsyncCliConfig(config_path, &async_config, &error_message)) {
    std::cerr << "Failed to load async config: " << error_message << "\n";
    return 1;
  }

  const std::filesystem::path images_dir(async_config.images_dir);
  if (!std::filesystem::exists(images_dir) ||
      !std::filesystem::is_directory(images_dir)) {
    std::cerr << "COCO images directory does not exist: " << images_dir << "\n";
    return 1;
  }

  const std::vector<std::filesystem::path> image_paths = CollectImagePaths(images_dir);
  if (image_paths.empty()) {
    std::cerr << "No images were found in: " << images_dir << "\n";
    return 1;
  }

  size_t images_to_process = image_paths.size();
  if (async_config.max_images > 0) {
    images_to_process =
        std::min(image_paths.size(), static_cast<size_t>(async_config.max_images));
  }

  std::vector<std::string> selected_image_paths;
  selected_image_paths.reserve(images_to_process);
  for (size_t index = 0; index < images_to_process; ++index) {
    selected_image_paths.push_back(image_paths[index].string());
  }

  edgevision::AsyncRunner runner;
  edgevision::AsyncRunnerOptions options;
  options.queue_capacity = async_config.queue_capacity;

  status = runner.Initialize(app_config, options);
  if (!status.ok()) {
    std::cerr << "Initialize failed: " << status.message() << "\n";
    return 1;
  }

  std::cout << "Async benchmark starting"
            << " | backend=" << app_config.runtime.backend
            << " | model_name=" << app_config.model.model_name
            << " | images_total=" << image_paths.size()
            << " | max_images=" << async_config.max_images
            << " | images_to_process=" << images_to_process
            << " | queue_capacity=" << async_config.queue_capacity
            << " | summary_json=" << async_config.summary_json_path << "\n";

  edgevision::AsyncRunSummary summary;
  status = runner.RunImageList(selected_image_paths, &summary);
  if (!status.ok()) {
    std::cerr << "RunImageList failed: " << status.message() << "\n";
    return 1;
  }

  const std::filesystem::path summary_json_path(async_config.summary_json_path);
  WriteSummaryJson(summary_json_path, summary);

  std::cout << "Async benchmark finished"
            << " | backend=" << summary.backend
            << " | model_name=" << summary.model_name
            << " | requested_images=" << summary.requested_images
            << " | processed_images=" << summary.processed_images
            << " | failed_images=" << summary.failed_images
            << " | total_detections=" << summary.total_detections
            << " | wall_time_ms=" << std::fixed << std::setprecision(3)
            << summary.wall_time_ms
            << " | throughput_fps=" << summary.throughput_fps
            << " | queue_capacity=" << summary.queue_capacity
            << " | preprocess_workers=" << summary.preprocess_workers
            << " | infer_workers=" << summary.infer_workers
            << " | preprocess_mean_ms=" << summary.preprocess_mean_ms
            << " | inference_mean_ms=" << summary.inference_mean_ms
            << " | postprocess_mean_ms=" << summary.postprocess_mean_ms
            << " | total_stage_mean_ms=" << summary.total_stage_mean_ms
            << " | summary_json=" << summary_json_path << "\n";

  return 0;
}
