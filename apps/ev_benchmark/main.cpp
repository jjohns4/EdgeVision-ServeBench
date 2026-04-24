#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "edgevision/config.hpp"
#include "edgevision/sync_runner.hpp"
#include "edgevision/types.hpp"

namespace {

struct BenchmarkConfig {
  std::string images_dir;
  std::string summary_json_path;
  std::string visualization_sink_path;
  int max_images = 0;
};

void PrintUsage(const char* argv0) {
  std::cerr << "Usage: " << argv0 << " <config.yaml>\n";
}

bool HasSupportedImageExtension(const std::filesystem::path& path) {
  const std::string extension = path.extension().string();
  return extension == ".jpg" || extension == ".jpeg" || extension == ".png" ||
         extension == ".bmp";
}

bool LoadBenchmarkConfig(const std::string& yaml_path,
                         BenchmarkConfig* config,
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

    const YAML::Node benchmark_node = root["benchmark"];
    if (!benchmark_node || !benchmark_node["summary_json"]) {
      *error_message = "The config must define benchmark.summary_json.";
      return false;
    }

    config->images_dir = coco_node["images_dir"].as<std::string>();
    config->summary_json_path = benchmark_node["summary_json"].as<std::string>();

    const YAML::Node eval_node = root["eval"];
    if (eval_node && eval_node["max_images"]) {
      config->max_images = eval_node["max_images"].as<int>();
    }

    const YAML::Node io_node = root["io"];
    if (io_node && io_node["output_image"]) {
      config->visualization_sink_path = io_node["output_image"].as<std::string>();
    }

    const YAML::Node visualization_node = root["visualization"];
    if (visualization_node && visualization_node["output_image_path"]) {
      config->visualization_sink_path =
          visualization_node["output_image_path"].as<std::string>();
    }

    return true;
  } catch (const YAML::Exception& ex) {
    *error_message = ex.what();
    return false;
  }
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

double ComputePercentile(std::vector<double> values, double percentile) {
  if (values.empty()) {
    return 0.0;
  }

  std::sort(values.begin(), values.end());
  const double scaled_index =
      percentile * static_cast<double>(values.size() - 1);
  const size_t lower_index = static_cast<size_t>(scaled_index);
  const size_t upper_index =
      std::min(values.size() - 1, lower_index + 1);
  const double fraction = scaled_index - static_cast<double>(lower_index);
  return values[lower_index] * (1.0 - fraction) + values[upper_index] * fraction;
}

bool WriteSummaryJson(const std::filesystem::path& output_path,
                      const edgevision::AppConfig& app_config,
                      size_t image_count,
                      size_t total_detections,
                      double total_time_ms,
                      double mean_latency_ms,
                      double p50_latency_ms,
                      double p90_latency_ms,
                      double p95_latency_ms,
                      double fps) {
  if (output_path.has_parent_path()) {
    std::filesystem::create_directories(output_path.parent_path());
  }

  std::ofstream output(output_path);
  if (!output) {
    return false;
  }

  output << "{\n"
         << "  \"backend\": \"" << app_config.runtime.backend << "\",\n"
         << "  \"model_name\": \"" << app_config.model.model_name << "\",\n"
         << "  \"image_count\": " << image_count << ",\n"
         << "  \"total_detections\": " << total_detections << ",\n"
         << std::fixed << std::setprecision(6)
         << "  \"total_time_ms\": " << total_time_ms << ",\n"
         << "  \"mean_latency_ms\": " << mean_latency_ms << ",\n"
         << "  \"p50_latency_ms\": " << p50_latency_ms << ",\n"
         << "  \"p90_latency_ms\": " << p90_latency_ms << ",\n"
         << "  \"p95_latency_ms\": " << p95_latency_ms << ",\n"
         << "  \"fps\": " << fps << "\n"
         << "}\n";
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    PrintUsage(argv[0]);
    return 1;
  }

  const std::string config_path = argv[1];

  edgevision::AppConfig app_config;
  edgevision::Status status =
      edgevision::LoadAppConfigFromYaml(config_path, &app_config);
  if (!status.ok()) {
    std::cerr << "Failed to load app config: " << status.message() << "\n";
    return 1;
  }

  BenchmarkConfig benchmark_config;
  std::string error_message;
  if (!LoadBenchmarkConfig(config_path, &benchmark_config, &error_message)) {
    std::cerr << "Failed to load benchmark config: " << error_message << "\n";
    return 1;
  }

  const std::filesystem::path images_dir(benchmark_config.images_dir);
  if (!std::filesystem::exists(images_dir) ||
      !std::filesystem::is_directory(images_dir)) {
    std::cerr << "COCO images directory does not exist: " << images_dir << "\n";
    return 1;
  }

  const std::vector<std::filesystem::path> image_paths =
      CollectImagePaths(images_dir);
  if (image_paths.empty()) {
    std::cerr << "No images were found in: " << images_dir << "\n";
    return 1;
  }

  size_t images_to_process = image_paths.size();
  if (benchmark_config.max_images > 0) {
    images_to_process =
        std::min(image_paths.size(), static_cast<size_t>(benchmark_config.max_images));
  }

  edgevision::SyncRunner runner;
  status = runner.Initialize(app_config);
  if (!status.ok()) {
    std::cerr << "Initialize failed: " << status.message() << "\n";
    return 1;
  }

  std::cout << "Benchmark starting"
            << " | backend=" << app_config.runtime.backend
            << " | model_name=" << app_config.model.model_name
            << " | images_total=" << image_paths.size()
            << " | max_images=" << benchmark_config.max_images
            << " | images_to_process=" << images_to_process
            << " | summary_json=" << benchmark_config.summary_json_path << "\n";

  std::vector<double> latencies_ms;
  latencies_ms.reserve(images_to_process);
  size_t total_detections = 0;

  for (size_t index = 0; index < images_to_process; ++index) {
    edgevision::InputFrame input;
    input.source_path = image_paths[index].string();

    edgevision::FrameResult result;
    const auto start_time = std::chrono::steady_clock::now();
    status = runner.Run(input, &result);
    const auto end_time = std::chrono::steady_clock::now();
    if (!status.ok()) {
      std::cerr << "Run failed for " << image_paths[index]
                << ": " << status.message() << "\n";
      return 1;
    }

    const double latency_ms =
        std::chrono::duration<double, std::milli>(end_time - start_time).count();
    latencies_ms.push_back(latency_ms);
    total_detections += result.detections.size();

    if ((index + 1) % 10 == 0 || (index + 1) == images_to_process) {
      std::cout << "Processed images: " << (index + 1)
                << "/" << images_to_process << "\n";
    }
  }

  const double total_time_ms =
      std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0);
  const double mean_latency_ms =
      latencies_ms.empty() ? 0.0 : total_time_ms / latencies_ms.size();
  const double p50_latency_ms = ComputePercentile(latencies_ms, 0.50);
  const double p90_latency_ms = ComputePercentile(latencies_ms, 0.90);
  const double p95_latency_ms = ComputePercentile(latencies_ms, 0.95);
  const double fps =
      total_time_ms <= 0.0 ? 0.0
                           : static_cast<double>(latencies_ms.size()) * 1000.0 / total_time_ms;

  const std::filesystem::path summary_json_path(benchmark_config.summary_json_path);
  if (!WriteSummaryJson(summary_json_path, app_config, latencies_ms.size(),
                        total_detections, total_time_ms, mean_latency_ms,
                        p50_latency_ms, p90_latency_ms, p95_latency_ms, fps)) {
    std::cerr << "Failed to write benchmark summary JSON: "
              << summary_json_path << "\n";
    return 1;
  }

  if (!benchmark_config.visualization_sink_path.empty()) {
    std::error_code remove_error;
    std::filesystem::remove(benchmark_config.visualization_sink_path, remove_error);
  }

  std::cout << "Benchmark finished"
            << " | backend=" << app_config.runtime.backend
            << " | model_name=" << app_config.model.model_name
            << " | image_count=" << latencies_ms.size()
            << " | total_detections=" << total_detections
            << " | total_time_ms=" << std::fixed << std::setprecision(3) << total_time_ms
            << " | mean_latency_ms=" << mean_latency_ms
            << " | p50_latency_ms=" << p50_latency_ms
            << " | p90_latency_ms=" << p90_latency_ms
            << " | p95_latency_ms=" << p95_latency_ms
            << " | fps=" << fps
            << " | summary_json=" << summary_json_path << "\n";

  return 0;
}
