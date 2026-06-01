#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "edgevision/config.hpp"
#include "edgevision/core/run_artifacts.hpp"
#include "edgevision/sync_runner.hpp"
#include "edgevision/types.hpp"
#include "../../src/preprocess/image_preprocessor.hpp"

namespace {

constexpr const char* kDisableVisualizationPath = "__edgevision_disable_visualization__";

struct StageStats {
  double mean_ms = 0.0;
  double p50_ms = 0.0;
  double p90_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  double min_ms = 0.0;
  double max_ms = 0.0;
};

struct BenchmarkConfig {
  std::string images_dir;
  std::string summary_json_path;
  std::string visualization_sink_path;
  std::string legacy_visualization_path;
  int max_images = 0;
  bool preload_images = false;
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
      edgevision::core::make_timestamp() + "_benchmark_" +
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
           << "  input_height: " << app_config.model.input_height << "\n";
  edgevision::core::copy_config_or_write_fallback(
      config_path, artifacts.run_config_path, fallback.str());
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

    const YAML::Node benchmark_options_node = root["benchmark"];
    if (benchmark_options_node && benchmark_options_node["preload_images"]) {
      config->preload_images = benchmark_options_node["preload_images"].as<bool>();
    }

    const YAML::Node io_node = root["io"];
    std::string output_dir;
    std::string input_image;
    if (io_node && io_node["output_dir"]) {
      output_dir = io_node["output_dir"].as<std::string>();
    }
    if (io_node && io_node["input_image"]) {
      input_image = io_node["input_image"].as<std::string>();
    }
    if (io_node && io_node["output_image"]) {
      config->visualization_sink_path = io_node["output_image"].as<std::string>();
    }

    const YAML::Node visualization_node = root["visualization"];
    if (visualization_node && visualization_node["output_image_path"]) {
      config->visualization_sink_path =
          visualization_node["output_image_path"].as<std::string>();
    }

    if (!output_dir.empty() && !input_image.empty()) {
      const std::filesystem::path input_path(input_image);
      const std::filesystem::path output_dir_path(output_dir);
      const std::string stem =
          input_path.stem().empty() ? "result" : input_path.stem().string();
      config->legacy_visualization_path =
          (output_dir_path / (stem + "_ort.jpg")).string();
    }

    return true;
  } catch (const YAML::Exception& ex) {
    *error_message = ex.what();
    return false;
  }
}

bool WriteBenchmarkRuntimeConfig(const std::string& source_yaml_path,
                                 std::string* generated_yaml_path,
                                 std::string* error_message) {
  if (generated_yaml_path == nullptr || error_message == nullptr) {
    return false;
  }

  try {
    YAML::Node root = YAML::LoadFile(source_yaml_path);
    if (!root["io"]) {
      root["io"] = YAML::Node(YAML::NodeType::Map);
    }
    root["io"]["output_image"] = kDisableVisualizationPath;

    if (!root["visualization"]) {
      root["visualization"] = YAML::Node(YAML::NodeType::Map);
    }
    root["visualization"]["output_image_path"] = kDisableVisualizationPath;

    const auto unique_suffix =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path temp_path =
        std::filesystem::temp_directory_path() /
        ("edgevision_benchmark_runtime_" + std::to_string(unique_suffix) + ".yaml");

    std::ofstream output(temp_path);
    if (!output) {
      *error_message = "Failed to create temporary benchmark runtime config.";
      return false;
    }

    output << root;
    output.close();

    *generated_yaml_path = temp_path.string();
    return true;
  } catch (const YAML::Exception& ex) {
    *error_message = ex.what();
    return false;
  } catch (const std::exception& ex) {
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

StageStats BuildStageStats(const std::vector<double>& values) {
  StageStats stats;
  if (values.empty()) {
    return stats;
  }

  stats.mean_ms =
      std::accumulate(values.begin(), values.end(), 0.0) / values.size();
  stats.p50_ms = ComputePercentile(values, 0.50);
  stats.p90_ms = ComputePercentile(values, 0.90);
  stats.p95_ms = ComputePercentile(values, 0.95);
  stats.p99_ms = ComputePercentile(values, 0.99);
  const auto minmax = std::minmax_element(values.begin(), values.end());
  stats.min_ms = *minmax.first;
  stats.max_ms = *minmax.second;
  return stats;
}

void WriteStageStatsJson(std::ostream& output,
                         const char* name,
                         const StageStats& stats,
                         bool with_trailing_comma) {
  output << "    \"" << name << "\": {\n"
         << std::fixed << std::setprecision(6)
         << "      \"mean_ms\": " << stats.mean_ms << ",\n"
         << "      \"p50_ms\": " << stats.p50_ms << ",\n"
         << "      \"p90_ms\": " << stats.p90_ms << ",\n"
         << "      \"p95_ms\": " << stats.p95_ms << ",\n"
         << "      \"p99_ms\": " << stats.p99_ms << ",\n"
         << "      \"min_ms\": " << stats.min_ms << ",\n"
         << "      \"max_ms\": " << stats.max_ms << "\n"
         << "    }";
  if (with_trailing_comma) {
    output << ",";
  }
  output << "\n";
}

bool WriteSummaryJson(const std::filesystem::path& output_path,
                      const edgevision::AppConfig& app_config,
                      size_t image_count,
                      size_t total_detections,
                      double total_time_ms,
                      const StageStats& image_load_stats,
                      const StageStats& resize_letterbox_stats,
                      const StageStats& normalize_chw_stats,
                      const StageStats& tensor_pack_stats,
                      const StageStats& preprocess_stats,
                      const StageStats& inference_stats,
                      const StageStats& postprocess_stats,
                      const StageStats& visualization_stats,
                      const StageStats& total_stats,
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
         << "  \"mean_latency_ms\": " << total_stats.mean_ms << ",\n"
         << "  \"p50_latency_ms\": " << total_stats.p50_ms << ",\n"
         << "  \"p90_latency_ms\": " << total_stats.p90_ms << ",\n"
         << "  \"p95_latency_ms\": " << total_stats.p95_ms << ",\n"
         << "  \"fps\": " << fps << ",\n"
         << "  \"latency_ms\": {\n";
  WriteStageStatsJson(output, "image_load", image_load_stats, true);
  WriteStageStatsJson(output, "resize_letterbox", resize_letterbox_stats, true);
  WriteStageStatsJson(output, "normalize_chw", normalize_chw_stats, true);
  WriteStageStatsJson(output, "tensor_pack", tensor_pack_stats, true);
  WriteStageStatsJson(output, "preprocess", preprocess_stats, true);
  WriteStageStatsJson(output, "inference", inference_stats, true);
  WriteStageStatsJson(output, "postprocess", postprocess_stats, true);
  WriteStageStatsJson(output, "visualization", visualization_stats, true);
  WriteStageStatsJson(output, "total", total_stats, false);
  output << "  }\n"
         << "}\n";
  return true;
}

std::string BottleneckStage(const StageStats& image_load_stats,
                            const StageStats& preprocess_stats,
                            const StageStats& inference_stats,
                            const StageStats& postprocess_stats) {
  std::string stage = "image_load";
  double max_mean_ms = image_load_stats.mean_ms;
  if (preprocess_stats.mean_ms > max_mean_ms) {
    stage = "preprocess";
    max_mean_ms = preprocess_stats.mean_ms;
  }
  if (inference_stats.mean_ms > max_mean_ms) {
    stage = "inference";
    max_mean_ms = inference_stats.mean_ms;
  }
  if (postprocess_stats.mean_ms > max_mean_ms) {
    stage = "postprocess";
  }
  return stage;
}

std::string BottleneckNotes(const StageStats& image_load_stats,
                            const StageStats& preprocess_stats,
                            const StageStats& inference_stats,
                            const StageStats& postprocess_stats) {
  const std::string stage =
      BottleneckStage(image_load_stats, preprocess_stats, inference_stats, postprocess_stats);

  std::ostringstream notes;
  if (stage == "image_load") {
    notes << "image loading dominates this run; use preload benchmark "
          << "to isolate model runtime.";
  } else if (stage == "preprocess") {
    notes << "preprocess is the largest stage.";
  } else if (stage == "inference") {
    notes << "inference dominates this run.";
  } else {
    notes << "postprocess is the largest measured stage in this run.";
  }

  if (postprocess_stats.mean_ms >= inference_stats.mean_ms * 0.75 &&
      postprocess_stats.mean_ms > 0.0) {
    notes << " postprocess is non-trivial relative to inference.";
  }
  return notes.str();
}

bool WriteRunSummaryJson(const RunArtifacts& artifacts,
                         const std::filesystem::path& legacy_summary_json_path,
                         const edgevision::AppConfig& app_config,
                         size_t image_count,
                         size_t total_detections,
                         double total_time_ms,
                         const StageStats& image_load_stats,
                         const StageStats& preprocess_stats,
                         const StageStats& inference_stats,
                         const StageStats& postprocess_stats,
                         const StageStats& total_stats,
                         double fps) {
  std::ofstream output(artifacts.summary_json_path);
  if (!output) {
    return false;
  }

  output << "{\n"
         << "  \"mode\": \"benchmark\",\n"
         << "  \"backend\": \"" << edgevision::core::json_escape(app_config.runtime.backend) << "\",\n"
         << "  \"model_name\": \"" << edgevision::core::json_escape(app_config.model.model_name) << "\",\n"
         << "  \"image_count\": " << image_count << ",\n"
         << "  \"processed_images\": " << image_count << ",\n"
         << "  \"failed_images\": 0,\n"
         << "  \"total_detections\": " << total_detections << ",\n"
         << std::fixed << std::setprecision(6)
         << "  \"total_time_ms\": " << total_time_ms << ",\n"
         << "  \"fps\": " << fps << ",\n"
         << "  \"total_mean_ms\": " << total_stats.mean_ms << ",\n"
         << "  \"total_p95_ms\": " << total_stats.p95_ms << ",\n"
         << "  \"image_load_mean_ms\": " << image_load_stats.mean_ms << ",\n"
         << "  \"preprocess_mean_ms\": " << preprocess_stats.mean_ms << ",\n"
         << "  \"inference_mean_ms\": " << inference_stats.mean_ms << ",\n"
         << "  \"postprocess_mean_ms\": " << postprocess_stats.mean_ms << ",\n"
         << "  \"legacy_summary_json\": \""
         << edgevision::core::json_escape(legacy_summary_json_path.string()) << "\",\n"
         << "  \"report_md\": \""
         << edgevision::core::json_escape(artifacts.report_md_path.string()) << "\"\n"
         << "}\n";
  return true;
}

void WriteReportStageRow(std::ostream& output,
                         const char* stage,
                         const StageStats& stats) {
  output << "| " << stage << " | " << std::fixed << std::setprecision(6)
         << stats.mean_ms << " | " << stats.p50_ms << " | "
         << stats.p95_ms << " | " << stats.p99_ms << " |\n";
}

bool WriteBenchmarkReport(const RunArtifacts& artifacts,
                          const std::filesystem::path& legacy_summary_json_path,
                          const std::string& config_path,
                          const edgevision::AppConfig& app_config,
                          size_t image_count,
                          size_t total_detections,
                          double total_time_ms,
                          const StageStats& image_load_stats,
                          const StageStats& resize_letterbox_stats,
                          const StageStats& tensor_pack_stats,
                          const StageStats& preprocess_stats,
                          const StageStats& inference_stats,
                          const StageStats& postprocess_stats,
                          const StageStats& total_stats,
                          double fps) {
  std::ofstream output(artifacts.report_md_path);
  if (!output) {
    return false;
  }

  const std::string bottleneck_notes =
      BottleneckNotes(image_load_stats, preprocess_stats, inference_stats, postprocess_stats);

  output << "# EdgeVision Benchmark Report\n\n"
         << "## Run Info\n\n"
         << "| field | value |\n"
         << "| --- | --- |\n"
         << "| mode | benchmark |\n"
         << "| backend | " << app_config.runtime.backend << " |\n"
         << "| model | " << app_config.model.model_name << " |\n"
         << "| input_size | " << app_config.model.input_width << "x"
         << app_config.model.input_height << " |\n"
         << "| source_config | " << config_path << " |\n"
         << "| run_dir | " << artifacts.run_dir.string() << " |\n\n"
         << "## Summary Table\n\n"
         << "| metric | value |\n"
         << "| --- | ---: |\n"
         << "| processed_images | " << image_count << " |\n"
         << "| failed_images | 0 |\n"
         << "| total_detections | " << total_detections << " |\n"
         << std::fixed << std::setprecision(6)
         << "| total_time_ms | " << total_time_ms << " |\n"
         << "| fps | " << fps << " |\n"
         << "| total_mean_ms | " << total_stats.mean_ms << " |\n"
         << "| total_p95_ms | " << total_stats.p95_ms << " |\n\n"
         << "## Latency Table\n\n"
         << "| stage | mean_ms | p50_ms | p95_ms | p99_ms |\n"
         << "| --- | ---: | ---: | ---: | ---: |\n";
  WriteReportStageRow(output, "image_load", image_load_stats);
  WriteReportStageRow(output, "resize_letterbox", resize_letterbox_stats);
  WriteReportStageRow(output, "tensor_pack", tensor_pack_stats);
  WriteReportStageRow(output, "preprocess", preprocess_stats);
  WriteReportStageRow(output, "inference", inference_stats);
  WriteReportStageRow(output, "postprocess", postprocess_stats);
  WriteReportStageRow(output, "total", total_stats);

  output << "\n## Bottleneck Notes\n\n"
         << "- Bottleneck stage: "
         << BottleneckStage(image_load_stats, preprocess_stats, inference_stats,
                            postprocess_stats)
         << "\n"
         << "- " << bottleneck_notes << "\n\n"
         << "## Artifacts\n\n"
         << "| artifact | path |\n"
         << "| --- | --- |\n"
         << "| run_config | " << artifacts.run_config_path.string() << " |\n"
         << "| run_summary | " << artifacts.summary_json_path.string() << " |\n"
         << "| report | " << artifacts.report_md_path.string() << " |\n"
         << "| legacy_summary | " << legacy_summary_json_path.string() << " |\n\n"
         << "`latency.csv` is deferred for this minimal Stage 0.5-A change; "
         << "the existing summary statistics remain the regression source.\n";

  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    PrintUsage(argv[0]);
    return 1;
  }

  const std::string config_path = argv[1];

  BenchmarkConfig benchmark_config;
  std::string error_message;
  if (!LoadBenchmarkConfig(config_path, &benchmark_config, &error_message)) {
    std::cerr << "Failed to load benchmark config: " << error_message << "\n";
    return 1;
  }

  std::string runtime_config_path;
  if (!WriteBenchmarkRuntimeConfig(config_path, &runtime_config_path, &error_message)) {
    std::cerr << "Failed to prepare benchmark runtime config: "
              << error_message << "\n";
    return 1;
  }

  edgevision::AppConfig app_config;
  edgevision::Status status =
      edgevision::LoadAppConfigFromYaml(runtime_config_path, &app_config);
  std::error_code remove_runtime_config_error;
  std::filesystem::remove(runtime_config_path, remove_runtime_config_error);
  if (!status.ok()) {
    std::cerr << "Failed to load app config: " << status.message() << "\n";
    return 1;
  }

  RunArtifacts run_artifacts;
  try {
    run_artifacts = CreateRunArtifacts(app_config);
    WriteRunConfigSnapshot(config_path, app_config, run_artifacts);
  } catch (const std::exception& ex) {
    std::cerr << "Failed to prepare benchmark run artifacts: "
              << ex.what() << "\n";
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

  double preload_total_ms = 0.0;
  if (benchmark_config.preload_images) {
    edgevision::internal::ClearPreloadedImages();
    const auto preload_start_time = std::chrono::steady_clock::now();
    for (size_t index = 0; index < images_to_process; ++index) {
      const std::string image_path = image_paths[index].string();
      cv::Mat image = cv::imread(image_path, cv::IMREAD_COLOR);
      if (image.empty()) {
        std::cerr << "Failed to preload image: " << image_path << "\n";
        return 1;
      }
      edgevision::internal::RegisterPreloadedImage(image_path, std::move(image));
    }
    const auto preload_end_time = std::chrono::steady_clock::now();
    preload_total_ms = std::chrono::duration<double, std::milli>(
                           preload_end_time - preload_start_time)
                           .count();
    std::cout << "Preload finished"
              << " | preload_images=true"
              << " | images_preloaded=" << images_to_process
              << " | preload_total_ms=" << std::fixed << std::setprecision(3)
              << preload_total_ms << "\n";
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
            << " | preload_images=" << (benchmark_config.preload_images ? "true" : "false")
            << " | run_dir=" << run_artifacts.run_dir
            << " | legacy_summary_json=" << benchmark_config.summary_json_path << "\n";

  std::vector<double> image_load_latencies_ms;
  std::vector<double> resize_letterbox_latencies_ms;
  std::vector<double> normalize_chw_latencies_ms;
  std::vector<double> tensor_pack_latencies_ms;
  std::vector<double> preprocess_latencies_ms;
  std::vector<double> inference_latencies_ms;
  std::vector<double> postprocess_latencies_ms;
  std::vector<double> visualization_latencies_ms;
  std::vector<double> total_latencies_ms;
  image_load_latencies_ms.reserve(images_to_process);
  resize_letterbox_latencies_ms.reserve(images_to_process);
  normalize_chw_latencies_ms.reserve(images_to_process);
  tensor_pack_latencies_ms.reserve(images_to_process);
  preprocess_latencies_ms.reserve(images_to_process);
  inference_latencies_ms.reserve(images_to_process);
  postprocess_latencies_ms.reserve(images_to_process);
  visualization_latencies_ms.reserve(images_to_process);
  total_latencies_ms.reserve(images_to_process);
  size_t total_detections = 0;

  for (size_t index = 0; index < images_to_process; ++index) {
    edgevision::InputFrame input;
    input.source_path = image_paths[index].string();

    edgevision::FrameResult result;
    status = runner.Run(input, &result);
    if (!status.ok()) {
      std::cerr << "Run failed for " << image_paths[index]
                << ": " << status.message() << "\n";
      return 1;
    }

    image_load_latencies_ms.push_back(result.timing.image_load_ms);
    resize_letterbox_latencies_ms.push_back(result.timing.resize_letterbox_ms);
    normalize_chw_latencies_ms.push_back(result.timing.normalize_chw_ms);
    tensor_pack_latencies_ms.push_back(result.timing.tensor_pack_ms);
    preprocess_latencies_ms.push_back(result.timing.preprocess_ms);
    inference_latencies_ms.push_back(result.timing.inference_ms);
    postprocess_latencies_ms.push_back(result.timing.postprocess_ms);
    visualization_latencies_ms.push_back(result.timing.visualization_ms);
    total_latencies_ms.push_back(result.timing.total_ms);
    total_detections += result.detections.size();

    if ((index + 1) % 10 == 0 || (index + 1) == images_to_process) {
      std::cout << "Processed images: " << (index + 1)
                << "/" << images_to_process << "\n";
    }
  }

  const StageStats image_load_stats = BuildStageStats(image_load_latencies_ms);
  const StageStats resize_letterbox_stats =
      BuildStageStats(resize_letterbox_latencies_ms);
  const StageStats normalize_chw_stats = BuildStageStats(normalize_chw_latencies_ms);
  const StageStats tensor_pack_stats = BuildStageStats(tensor_pack_latencies_ms);
  const StageStats preprocess_stats = BuildStageStats(preprocess_latencies_ms);
  const StageStats inference_stats = BuildStageStats(inference_latencies_ms);
  const StageStats postprocess_stats = BuildStageStats(postprocess_latencies_ms);
  const StageStats visualization_stats = BuildStageStats(visualization_latencies_ms);
  const StageStats total_stats = BuildStageStats(total_latencies_ms);
  const double total_time_ms =
      std::accumulate(total_latencies_ms.begin(), total_latencies_ms.end(), 0.0);
  const double fps =
      total_time_ms <= 0.0 ? 0.0
                           : static_cast<double>(total_latencies_ms.size()) * 1000.0 / total_time_ms;

  const std::filesystem::path summary_json_path(benchmark_config.summary_json_path);
  if (!WriteSummaryJson(summary_json_path, app_config, total_latencies_ms.size(),
                        total_detections, total_time_ms, image_load_stats,
                        resize_letterbox_stats, normalize_chw_stats,
                        tensor_pack_stats, preprocess_stats, inference_stats,
                        postprocess_stats, visualization_stats, total_stats, fps)) {
    std::cerr << "Failed to write benchmark summary JSON: "
              << summary_json_path << "\n";
    return 1;
  }

  if (!WriteRunSummaryJson(run_artifacts, summary_json_path, app_config,
                           total_latencies_ms.size(), total_detections,
                           total_time_ms, image_load_stats, preprocess_stats,
                           inference_stats, postprocess_stats, total_stats, fps)) {
    std::cerr << "Failed to write run summary JSON: "
              << run_artifacts.summary_json_path << "\n";
    return 1;
  }

  if (!WriteBenchmarkReport(run_artifacts, summary_json_path, config_path, app_config,
                            total_latencies_ms.size(), total_detections,
                            total_time_ms, image_load_stats,
                            resize_letterbox_stats, tensor_pack_stats,
                            preprocess_stats, inference_stats, postprocess_stats,
                            total_stats, fps)) {
    std::cerr << "Failed to write benchmark report: "
              << run_artifacts.report_md_path << "\n";
    return 1;
  }

  if (!benchmark_config.visualization_sink_path.empty()) {
    std::error_code remove_error;
    std::filesystem::remove(benchmark_config.visualization_sink_path, remove_error);
  }

  if (!benchmark_config.legacy_visualization_path.empty()) {
    std::error_code remove_error;
    std::filesystem::remove(benchmark_config.legacy_visualization_path, remove_error);
  }

  edgevision::internal::ClearPreloadedImages();

  const std::string bottleneck_stage =
      BottleneckStage(image_load_stats, preprocess_stats, inference_stats, postprocess_stats);

  std::cout << "\nEdgeVision Benchmark\n"
            << "  mode: benchmark\n"
            << "  backend: " << app_config.runtime.backend << "\n"
            << "  model: " << app_config.model.model_name << "\n"
            << "  images: " << total_latencies_ms.size()
            << " processed, 0 failed\n"
            << "  output_dir: " << run_artifacts.run_dir << "\n"
            << std::fixed << std::setprecision(3)
            << "Result\n"
            << "  detections: " << total_detections << "\n"
            << "  fps: " << fps << "\n"
            << "  total_mean_ms: " << total_stats.mean_ms << "\n"
            << "  total_p95_ms: " << total_stats.p95_ms << "\n"
            << "Latency mean\n"
            << "  image_load_ms: " << image_load_stats.mean_ms << "\n"
            << "  preprocess_ms: " << preprocess_stats.mean_ms << "\n"
            << "  inference_ms: " << inference_stats.mean_ms << "\n"
            << "  postprocess_ms: " << postprocess_stats.mean_ms << "\n"
            << "Bottleneck\n"
            << "  stage: " << bottleneck_stage << "\n"
            << "  note: "
            << BottleneckNotes(image_load_stats, preprocess_stats, inference_stats,
                               postprocess_stats)
            << "\n"
            << "Artifacts\n"
            << "  report: " << run_artifacts.report_md_path << "\n"
            << "  summary: " << run_artifacts.summary_json_path << "\n"
            << "  legacy_summary: " << summary_json_path << "\n";

  return 0;
}
