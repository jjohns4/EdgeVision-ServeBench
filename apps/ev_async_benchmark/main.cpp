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
#include "edgevision/core/run_artifacts.hpp"

namespace {

struct AsyncCliConfig {
  std::string images_dir;
  std::string summary_json_path;
  int max_images = 0;
  int queue_capacity = 8;
};

struct RunArtifacts {
  std::filesystem::path run_dir;
  std::filesystem::path run_config_path;
  std::filesystem::path summary_json_path;
  std::filesystem::path report_md_path;
};

void PrintUsage(const char* argv0) {
  std::cerr << "Usage: " << argv0 << " <config.yaml>\n";
}

RunArtifacts CreateRunArtifacts(const edgevision::AppConfig& app_config) {
  const std::string run_id =
      edgevision::core::make_timestamp() + "_async_benchmark_" +
      edgevision::core::sanitize_run_name(app_config.runtime.backend) + "_" +
      edgevision::core::sanitize_run_name(app_config.model.model_name);

  RunArtifacts artifacts;
  artifacts.run_dir = std::filesystem::path("artifacts") / "runs" / run_id;
  for (int suffix = 1; std::filesystem::exists(artifacts.run_dir); ++suffix) {
    artifacts.run_dir =
        std::filesystem::path("artifacts") / "runs" / (run_id + "_" + std::to_string(suffix));
  }

  edgevision::core::ensure_directory(artifacts.run_dir);
  artifacts.run_config_path = artifacts.run_dir / "run_config.yaml";
  artifacts.summary_json_path = artifacts.run_dir / "summary.json";
  artifacts.report_md_path = artifacts.run_dir / "report.md";
  return artifacts;
}

void WriteRunConfigSnapshot(const std::string& config_path,
                            const edgevision::AppConfig& app_config,
                            const AsyncCliConfig& async_config,
                            const RunArtifacts& artifacts) {
  std::ostringstream fallback;
  fallback << "source_config: " << config_path << "\n"
           << "runtime:\n"
           << "  backend: " << app_config.runtime.backend << "\n"
           << "  device_id: " << app_config.runtime.device_id << "\n"
           << "  enable_fp16: " << (app_config.runtime.enable_fp16 ? "true" : "false") << "\n"
           << "model:\n"
           << "  model_name: " << app_config.model.model_name << "\n"
           << "  onnx_path: " << app_config.model.onnx_path << "\n"
           << "  engine_path: " << app_config.model.engine_path << "\n"
           << "  input_width: " << app_config.model.input_width << "\n"
           << "  input_height: " << app_config.model.input_height << "\n"
           << "coco:\n"
           << "  images_dir: " << async_config.images_dir << "\n"
           << "eval:\n"
           << "  max_images: " << async_config.max_images << "\n"
           << "async:\n"
           << "  queue_capacity: " << async_config.queue_capacity << "\n";
  edgevision::core::copy_config_or_write_fallback(
      config_path, artifacts.run_config_path, fallback.str());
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

std::string BottleneckStage(const edgevision::AsyncRunSummary& summary) {
  std::string stage = "preprocess";
  double max_mean_ms = summary.preprocess_mean_ms;
  if (summary.inference_mean_ms > max_mean_ms) {
    stage = "inference";
    max_mean_ms = summary.inference_mean_ms;
  }
  if (summary.postprocess_mean_ms > max_mean_ms) {
    stage = "postprocess";
  }
  return stage;
}

std::string BottleneckNotes(const edgevision::AsyncRunSummary& summary) {
  const std::string stage = BottleneckStage(summary);
  if (stage == "preprocess") {
    return "preprocess stage is the largest stage.";
  }
  if (stage == "inference") {
    return "inference stage is the largest stage.";
  }
  return "postprocess stage is the largest stage.";
}

bool WriteRunSummaryJson(const RunArtifacts& artifacts,
                         const std::filesystem::path& legacy_summary_json_path,
                         const edgevision::AsyncRunSummary& summary) {
  std::ofstream output(artifacts.summary_json_path);
  if (!output) {
    return false;
  }

  output << "{\n"
         << "  \"mode\": \"async_benchmark\",\n"
         << "  \"backend\": \"" << edgevision::core::json_escape(summary.backend) << "\",\n"
         << "  \"model_name\": \"" << edgevision::core::json_escape(summary.model_name) << "\",\n"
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
         << "  \"total_stage_mean_ms\": " << summary.total_stage_mean_ms << ",\n"
         << "  \"legacy_summary_json\": \""
         << edgevision::core::json_escape(legacy_summary_json_path.string()) << "\",\n"
         << "  \"report_md\": \""
         << edgevision::core::json_escape(artifacts.report_md_path.string()) << "\"\n"
         << "}\n";
  return true;
}

bool WriteAsyncBenchmarkReport(const RunArtifacts& artifacts,
                               const std::filesystem::path& legacy_summary_json_path,
                               const std::string& config_path,
                               const AsyncCliConfig& async_config,
                               const edgevision::AsyncRunSummary& summary) {
  std::ofstream output(artifacts.report_md_path);
  if (!output) {
    return false;
  }

  output << "# EdgeVision Async Benchmark Report\n\n"
         << "AsyncRunner measures pipeline wall-clock throughput for image sequences. "
         << "It is not equivalent to request-level service latency.\n\n"
         << "## Run Info\n\n"
         << "| field | value |\n"
         << "| --- | --- |\n"
         << "| mode | async_benchmark |\n"
         << "| backend | " << summary.backend << " |\n"
         << "| model | " << summary.model_name << " |\n"
         << "| source_config | " << config_path << " |\n"
         << "| images_dir | " << async_config.images_dir << " |\n"
         << "| run_dir | " << artifacts.run_dir.string() << " |\n\n"
         << "## Pipeline Summary\n\n"
         << "| metric | value |\n"
         << "| --- | ---: |\n"
         << "| requested_images | " << summary.requested_images << " |\n"
         << "| processed_images | " << summary.processed_images << " |\n"
         << "| failed_images | " << summary.failed_images << " |\n"
         << "| total_detections | " << summary.total_detections << " |\n"
         << std::fixed << std::setprecision(6)
         << "| wall_time_ms | " << summary.wall_time_ms << " |\n"
         << "| throughput_fps | " << summary.throughput_fps << " |\n\n"
         << "## Latency Mean\n\n"
         << "| stage | mean_ms |\n"
         << "| --- | ---: |\n"
         << "| preprocess | " << summary.preprocess_mean_ms << " |\n"
         << "| inference | " << summary.inference_mean_ms << " |\n"
         << "| postprocess | " << summary.postprocess_mean_ms << " |\n"
         << "| total_stage | " << summary.total_stage_mean_ms << " |\n\n"
         << "## Queue / Worker Config\n\n"
         << "| field | value |\n"
         << "| --- | ---: |\n"
         << "| queue_capacity | " << summary.queue_capacity << " |\n"
         << "| preprocess_workers | " << summary.preprocess_workers << " |\n"
         << "| infer_workers | " << summary.infer_workers << " |\n\n"
         << "## Bottleneck Notes\n\n"
         << "- Bottleneck stage: " << BottleneckStage(summary) << "\n"
         << "- " << BottleneckNotes(summary) << "\n\n"
         << "## Artifacts\n\n"
         << "| artifact | path |\n"
         << "| --- | --- |\n"
         << "| run_config | " << artifacts.run_config_path.string() << " |\n"
         << "| run_summary | " << artifacts.summary_json_path.string() << " |\n"
         << "| report | " << artifacts.report_md_path.string() << " |\n"
         << "| legacy_summary | " << legacy_summary_json_path.string() << " |\n\n"
         << "`latency.csv` is deferred for this minimal Stage 0.5-B change; "
         << "AsyncRunner currently reports aggregate pipeline stage means.\n";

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

  RunArtifacts run_artifacts;
  try {
    run_artifacts = CreateRunArtifacts(app_config);
    WriteRunConfigSnapshot(config_path, app_config, async_config, run_artifacts);
  } catch (const std::exception& ex) {
    std::cerr << "Failed to prepare async benchmark run artifacts: "
              << ex.what() << "\n";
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
            << " | run_dir=" << run_artifacts.run_dir
            << " | legacy_summary_json=" << async_config.summary_json_path << "\n";

  edgevision::AsyncRunSummary summary;
  status = runner.RunImageList(selected_image_paths, &summary);
  if (!status.ok()) {
    std::cerr << "RunImageList failed: " << status.message() << "\n";
    return 1;
  }

  const std::filesystem::path summary_json_path(async_config.summary_json_path);
  WriteSummaryJson(summary_json_path, summary);

  if (!WriteRunSummaryJson(run_artifacts, summary_json_path, summary)) {
    std::cerr << "Failed to write async run summary JSON: "
              << run_artifacts.summary_json_path << "\n";
    return 1;
  }

  if (!WriteAsyncBenchmarkReport(run_artifacts, summary_json_path, config_path,
                                 async_config, summary)) {
    std::cerr << "Failed to write async benchmark report: "
              << run_artifacts.report_md_path << "\n";
    return 1;
  }

  std::cout << "\nEdgeVision Async Benchmark\n"
            << "  backend: " << summary.backend << "\n"
            << "  model: " << summary.model_name << "\n"
            << "  requested / processed / failed: "
            << summary.requested_images << " / " << summary.processed_images
            << " / " << summary.failed_images << "\n"
            << "  queue_capacity: " << summary.queue_capacity << "\n"
            << "  workers: preprocess=" << summary.preprocess_workers
            << ", infer=" << summary.infer_workers << "\n"
            << std::fixed << std::setprecision(3)
            << "Result\n"
            << "  detections: " << summary.total_detections << "\n"
            << "  throughput_fps: " << summary.throughput_fps << "\n"
            << "  wall_time_ms: " << summary.wall_time_ms << "\n"
            << "Latency mean\n"
            << "  preprocess: " << summary.preprocess_mean_ms << "\n"
            << "  inference: " << summary.inference_mean_ms << "\n"
            << "  postprocess: " << summary.postprocess_mean_ms << "\n"
            << "  total_stage: " << summary.total_stage_mean_ms << "\n"
            << "Artifacts\n"
            << "  report: " << run_artifacts.report_md_path << "\n"
            << "  summary: " << run_artifacts.summary_json_path << "\n"
            << "  legacy_summary: " << summary_json_path << "\n";

  return 0;
}
