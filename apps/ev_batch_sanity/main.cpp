#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "edgevision/config.hpp"
#include "edgevision/core/run_artifacts.hpp"
#include "edgevision/status.hpp"
#include "edgevision/types.hpp"

#include "src/backends/tensorrt/trt_engine.hpp"
#include "src/core/pipeline/execution_options.hpp"
#include "src/postprocess/yolo_postprocessor.hpp"
#include "src/preprocess/image_preprocessor.hpp"

namespace {

struct BatchSanityConfig {
  std::string run_name = "batch_sanity";
  std::vector<int> batch_sizes = {1, 2, 4};
  std::filesystem::path config_path;
};

struct PreparedBatchInput {
  std::array<int64_t, 4> shape = {0, 3, 0, 0};
  std::vector<float> tensor_values;
  std::vector<edgevision::internal::PreprocessMetadata> metadata_per_sample;
  std::vector<std::string> source_paths;
};

struct BatchCaseResult {
  int batch_size = 0;
  bool ok = false;
  bool counts_match_baseline = false;
  std::string failure;
  std::vector<int64_t> output_shape;
  std::vector<size_t> detection_counts;
  double run_ms = 0.0;
};

struct BatchSanitySummary {
  std::string run_name;
  std::string backend;
  std::string model_name;
  std::string engine_path;
  std::string image_path;
  int input_width = 0;
  int input_height = 0;
  std::vector<int> batch_sizes;
  std::vector<BatchCaseResult> cases;
  bool passed = false;
  std::string failure;
  std::filesystem::path run_dir;
  std::filesystem::path config_copy_path;
  std::filesystem::path summary_path;
  std::filesystem::path report_path;
};

void PrintUsage(const char* argv0) {
  std::cerr << "Usage: " << argv0 << " <config.yaml>\n";
}

template <typename T>
std::string JsonArray(const std::vector<T>& values) {
  std::ostringstream out;
  out << "[";
  for (size_t index = 0; index < values.size(); ++index) {
    if (index > 0) {
      out << ", ";
    }
    out << values[index];
  }
  out << "]";
  return out.str();
}

std::string JsonArray(const std::vector<std::string>& values) {
  std::ostringstream out;
  out << "[";
  for (size_t index = 0; index < values.size(); ++index) {
    if (index > 0) {
      out << ", ";
    }
    out << "\"" << edgevision::core::json_escape(values[index]) << "\"";
  }
  out << "]";
  return out.str();
}

std::vector<int> ParseBatchSizes(const YAML::Node& root) {
  std::vector<int> sizes;
  const YAML::Node batch_node = root["batch"];
  if (batch_node && batch_node["sizes"] && batch_node["sizes"].IsSequence()) {
    for (const YAML::Node& value : batch_node["sizes"]) {
      sizes.push_back(value.as<int>());
    }
  }

  if (sizes.empty()) {
    sizes = {1, 2, 4};
  }

  for (int size : sizes) {
    if (size <= 0) {
      throw std::runtime_error("batch.sizes must contain positive integers.");
    }
  }

  std::sort(sizes.begin(), sizes.end());
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  if (std::find(sizes.begin(), sizes.end(), 1) == sizes.end()) {
    sizes.insert(sizes.begin(), 1);
  }
  return sizes;
}

BatchSanityConfig LoadBatchSanityConfig(const std::string& yaml_path,
                                       edgevision::AppConfig* app_config,
                                       edgevision::internal::ExecutionOptions* execution_options) {
  BatchSanityConfig parsed;
  parsed.config_path = yaml_path;

  edgevision::Status status = edgevision::LoadAppConfigFromYaml(yaml_path, app_config);
  if (!status.ok()) {
    throw std::runtime_error("Failed to load app config: " + status.message());
  }

  status = edgevision::internal::LoadExecutionOptionsFromYaml(yaml_path, execution_options);
  if (!status.ok()) {
    throw std::runtime_error("Failed to load execution options: " + status.message());
  }

  const YAML::Node root = YAML::LoadFile(yaml_path);
  parsed.batch_sizes = ParseBatchSizes(root);

  const YAML::Node output_node = root["output"];
  if (output_node && output_node["run_name"]) {
    parsed.run_name = output_node["run_name"].as<std::string>();
  }

  return parsed;
}

edgevision::Status PrepareBatchInput(const std::vector<std::string>& image_paths,
                                     int input_width,
                                     int input_height,
                                     PreparedBatchInput* prepared) {
  if (prepared == nullptr) {
    return edgevision::Status(edgevision::StatusCode::kInvalidArgument,
                              "PreparedBatchInput output pointer is null.");
  }

  if (image_paths.empty()) {
    return edgevision::Status(edgevision::StatusCode::kInvalidArgument,
                              "Batch image path list is empty.");
  }

  prepared->shape = {static_cast<int64_t>(image_paths.size()), 3, input_height, input_width};
  prepared->tensor_values.clear();
  prepared->metadata_per_sample.clear();
  prepared->source_paths.clear();
  prepared->tensor_values.reserve(static_cast<size_t>(image_paths.size() * 3 * input_height * input_width));
  prepared->metadata_per_sample.reserve(image_paths.size());
  prepared->source_paths.reserve(image_paths.size());

  for (const std::string& image_path : image_paths) {
    edgevision::internal::PreparedInput sample;
    edgevision::Status status = edgevision::internal::LoadAndPreprocessImage(
        image_path, input_width, input_height, &sample);
    if (!status.ok()) {
      return status;
    }

    if (sample.shape.size() != 4 || sample.shape[0] != 1 || sample.shape[1] != 3 ||
        sample.shape[2] != input_height || sample.shape[3] != input_width) {
      return edgevision::Status(edgevision::StatusCode::kInternal,
                                "Prepared sample shape does not match the expected batch layout.");
    }

    prepared->tensor_values.insert(prepared->tensor_values.end(),
                                   sample.tensor_values.begin(), sample.tensor_values.end());
    prepared->metadata_per_sample.push_back(sample.metadata);
    prepared->source_paths.push_back(image_path);
  }

  return edgevision::Status::Ok();
}

edgevision::Status DecodeBatchDetections(
    const edgevision::internal::InferenceTensorOutput& batch_output,
    const PreparedBatchInput& prepared,
    const edgevision::internal::ExecutionOptions& execution_options,
    std::vector<std::vector<edgevision::Detection>>* detections_by_sample) {
  if (detections_by_sample == nullptr) {
    return edgevision::Status(edgevision::StatusCode::kInvalidArgument,
                              "Batch detections output pointer is null.");
  }

  if (batch_output.shape.size() < 3) {
    return edgevision::Status(edgevision::StatusCode::kInternal,
                              "Batch output shape must include a leading batch dimension.");
  }

  const int64_t batch_dim = batch_output.shape.front();
  if (batch_dim <= 0) {
    return edgevision::Status(edgevision::StatusCode::kInternal,
                              "Batch output has an invalid batch dimension.");
  }

  if (static_cast<size_t>(batch_dim) != prepared.metadata_per_sample.size()) {
    return edgevision::Status(edgevision::StatusCode::kInternal,
                              "Batch output batch dimension does not match the prepared input.");
  }

  std::vector<int64_t> sample_shape(batch_output.shape.begin() + 1, batch_output.shape.end());
  if (sample_shape.empty()) {
    return edgevision::Status(edgevision::StatusCode::kInternal,
                              "Batch output sample shape is empty.");
  }

  size_t sample_elements = 1;
  for (int64_t dimension : sample_shape) {
    if (dimension <= 0) {
      return edgevision::Status(edgevision::StatusCode::kInternal,
                                "Batch output sample shape contains a non-positive dimension.");
    }
    sample_elements *= static_cast<size_t>(dimension);
  }

  const size_t expected_elements = sample_elements * static_cast<size_t>(batch_dim);
  if (expected_elements != batch_output.values.size()) {
    return edgevision::Status(edgevision::StatusCode::kInternal,
                              "Batch output element count does not match its shape.");
  }

  detections_by_sample->clear();
  detections_by_sample->reserve(static_cast<size_t>(batch_dim));
  for (int64_t index = 0; index < batch_dim; ++index) {
    edgevision::internal::InferenceTensorOutput sample_output;
    sample_output.name = batch_output.name;
    sample_output.shape = sample_shape;
    const auto begin = batch_output.values.begin() +
                       static_cast<std::ptrdiff_t>(index * static_cast<int64_t>(sample_elements));
    const auto end = begin + static_cast<std::ptrdiff_t>(sample_elements);
    sample_output.values.assign(begin, end);

    std::vector<edgevision::Detection> detections;
    edgevision::Status status = edgevision::internal::DecodeYoloDetections(
        sample_output, prepared.metadata_per_sample[static_cast<size_t>(index)],
        execution_options.score_threshold, execution_options.nms_iou_threshold, &detections);
    if (!status.ok()) {
      return status;
    }

    detections_by_sample->push_back(std::move(detections));
  }

  return edgevision::Status::Ok();
}

BatchCaseResult RunBatchCase(const edgevision::AppConfig& app_config,
                             const edgevision::internal::ExecutionOptions& execution_options,
                             edgevision::internal::TrtEngineRunner* runner,
                             const std::string& image_path,
                             int batch_size) {
  BatchCaseResult result;
  result.batch_size = batch_size;

  std::vector<std::string> image_paths(static_cast<size_t>(batch_size), image_path);
  PreparedBatchInput prepared;

  const auto prep_start = std::chrono::steady_clock::now();
  edgevision::Status status = PrepareBatchInput(
      image_paths, app_config.model.input_width, app_config.model.input_height, &prepared);
  const auto prep_end = std::chrono::steady_clock::now();
  result.run_ms = std::chrono::duration<double, std::milli>(prep_end - prep_start).count();
  if (!status.ok()) {
    result.failure = status.message();
    return result;
  }

  edgevision::internal::InferenceTensorOutput batch_output;
  const auto run_start = std::chrono::steady_clock::now();
  status = runner->RunBatch(prepared.tensor_values,
                            std::vector<int64_t>(prepared.shape.begin(), prepared.shape.end()),
                            &batch_output);
  const auto run_end = std::chrono::steady_clock::now();
  result.run_ms = std::chrono::duration<double, std::milli>(run_end - run_start).count();
  if (!status.ok()) {
    result.failure = status.message();
    return result;
  }

  result.output_shape = batch_output.shape;

  std::vector<std::vector<edgevision::Detection>> detections_by_sample;
  status = DecodeBatchDetections(batch_output, prepared, execution_options, &detections_by_sample);
  if (!status.ok()) {
    result.failure = status.message();
    return result;
  }

  result.ok = true;
  result.detection_counts.reserve(detections_by_sample.size());
  for (const auto& detections : detections_by_sample) {
    result.detection_counts.push_back(detections.size());
  }
  return result;
}

std::string ShapeToString(const std::vector<int64_t>& shape) {
  std::ostringstream out;
  out << "[";
  for (size_t index = 0; index < shape.size(); ++index) {
    if (index > 0) {
      out << ", ";
    }
    out << shape[index];
  }
  out << "]";
  return out.str();
}

std::string BuildSummaryJson(const BatchSanitySummary& summary) {
  std::ostringstream out;
  out << "{\n";
  out << "  \"mode\": \"batch_sanity\",\n";
  out << "  \"run_name\": \"" << edgevision::core::json_escape(summary.run_name) << "\",\n";
  out << "  \"backend\": \"" << edgevision::core::json_escape(summary.backend) << "\",\n";
  out << "  \"model_name\": \"" << edgevision::core::json_escape(summary.model_name) << "\",\n";
  out << "  \"engine_path\": \"" << edgevision::core::json_escape(summary.engine_path) << "\",\n";
  out << "  \"image_path\": \"" << edgevision::core::json_escape(summary.image_path) << "\",\n";
  out << "  \"input_width\": " << summary.input_width << ",\n";
  out << "  \"input_height\": " << summary.input_height << ",\n";
  out << "  \"batch_sizes\": " << JsonArray(summary.batch_sizes) << ",\n";
  out << "  \"passed\": " << (summary.passed ? "true" : "false") << ",\n";
  out << "  \"failure\": \"" << edgevision::core::json_escape(summary.failure) << "\",\n";
  out << "  \"cases\": [\n";
  for (size_t index = 0; index < summary.cases.size(); ++index) {
    const BatchCaseResult& item = summary.cases[index];
    out << "    {\n";
    out << "      \"batch_size\": " << item.batch_size << ",\n";
    out << "      \"ok\": " << (item.ok ? "true" : "false") << ",\n";
    out << "      \"counts_match_baseline\": " << (item.counts_match_baseline ? "true" : "false") << ",\n";
    out << "      \"failure\": \"" << edgevision::core::json_escape(item.failure) << "\",\n";
    out << "      \"output_shape\": " << JsonArray(item.output_shape) << ",\n";
    out << "      \"detection_counts\": " << JsonArray(item.detection_counts) << ",\n";
    out << "      \"run_ms\": " << std::fixed << std::setprecision(6) << item.run_ms << "\n";
    out << "    }";
    if (index + 1 != summary.cases.size()) {
      out << ",";
    }
    out << "\n";
  }
  out << "  ],\n";
  out << "  \"report_md\": \"" << edgevision::core::json_escape(summary.report_path.string()) << "\"\n";
  out << "}\n";
  return out.str();
}

std::string BuildReportMarkdown(const BatchSanitySummary& summary) {
  std::ostringstream out;
  out << "# EdgeVision Batch Inference Proof\n\n";
  out << "## Run Info\n";
  out << "- run_name: `" << summary.run_name << "`\n";
  out << "- backend: `" << summary.backend << "`\n";
  out << "- model: `" << summary.model_name << "`\n";
  out << "- engine: `" << summary.engine_path << "`\n";
  out << "- image: `" << summary.image_path << "`\n";
  out << "- input_size: `" << summary.input_width << "x" << summary.input_height << "`\n";
  out << "- batch_sizes: `" << JsonArray(summary.batch_sizes) << "`\n";
  out << "- status: `" << (summary.passed ? "passed" : "failed") << "`\n\n";

  out << "## Batch Cases\n";
  out << "| batch | status | output_shape | detection_counts | counts_match_baseline | run_ms |\n";
  out << "| --- | --- | --- | --- | --- | ---: |\n";
  for (const BatchCaseResult& item : summary.cases) {
    out << "| " << item.batch_size << " | " << (item.ok ? "ok" : "failed")
        << " | `" << ShapeToString(item.output_shape) << "`"
        << " | `" << JsonArray(item.detection_counts) << "`"
        << " | " << (item.counts_match_baseline ? "yes" : "no")
        << " | " << std::fixed << std::setprecision(3) << item.run_ms << " |\n";
  }
  out << "\n";

  out << "## Notes\n";
  out << "- This is a batch inference proof, not service micro-batching.\n";
  out << "- The proof assumes the batch axis is the leading axis of the batch tensor.\n";
  out << "- NMS is applied per sample after slicing the batch output.\n";
  out << "- If the engine/profile does not support batch>1, the proof fails fast.\n";
  out << "- A batch call must be a single backend `RunBatch()` invocation, not a loop over single-image runs.\n\n";

  if (!summary.failure.empty()) {
    out << "## Failure\n";
    out << summary.failure << "\n\n";
  }

  out << "## Artifacts\n";
  out << "- summary: `" << summary.summary_path.string() << "`\n";
  out << "- report: `" << summary.report_path.string() << "`\n";
  out << "- config: `" << summary.config_copy_path.string() << "`\n";

  return out.str();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    PrintUsage(argv[0]);
    return 1;
  }

  const std::string config_path = argv[1];

  edgevision::AppConfig app_config;
  edgevision::internal::ExecutionOptions execution_options;
  BatchSanityConfig batch_config;
  try {
    batch_config = LoadBatchSanityConfig(config_path, &app_config, &execution_options);
  } catch (const std::exception& ex) {
    std::cerr << "Failed to load batch sanity config: " << ex.what() << "\n";
    return 1;
  }

  if (app_config.runtime.backend != "tensorrt") {
    std::cerr << "Batch sanity proof currently requires the TensorRT backend.\n";
    return 1;
  }

  if (app_config.io.input_image.empty()) {
    std::cerr << "Batch sanity proof requires io.input_image to be set.\n";
    return 1;
  }

  const std::string run_name = edgevision::core::sanitize_run_name(batch_config.run_name);
  const std::string timestamp = edgevision::core::make_timestamp();
  const std::filesystem::path run_dir =
      std::filesystem::path("artifacts/runs") /
      (timestamp + "_batch_sanity_" + run_name);
  edgevision::core::ensure_directory(run_dir);

  const std::filesystem::path config_copy_path = run_dir / "batch_config.yaml";
  const std::filesystem::path summary_path = run_dir / "summary.json";
  const std::filesystem::path report_path = run_dir / "report.md";

  const bool config_written = edgevision::core::copy_config_or_write_fallback(
      std::filesystem::path(config_path), config_copy_path,
      "# batch sanity config copy fallback\n");
  if (!config_written) {
    std::cerr << "Failed to write batch config artifact.\n";
    return 1;
  }

  edgevision::internal::TrtEngineRunner runner;
  edgevision::Status status = runner.Initialize(app_config.model.engine_path);

  BatchSanitySummary summary;
  summary.run_name = run_name;
  summary.backend = app_config.runtime.backend;
  summary.model_name = app_config.model.model_name;
  summary.engine_path = app_config.model.engine_path;
  summary.image_path = app_config.io.input_image;
  summary.input_width = app_config.model.input_width;
  summary.input_height = app_config.model.input_height;
  summary.batch_sizes = batch_config.batch_sizes;
  summary.run_dir = run_dir;
  summary.config_copy_path = config_copy_path;
  summary.summary_path = summary_path;
  summary.report_path = report_path;

  if (!status.ok()) {
    summary.failure = status.message();
  } else {
    const auto baseline_it = std::find(summary.batch_sizes.begin(), summary.batch_sizes.end(), 1);
    const int baseline_size =
        baseline_it != summary.batch_sizes.end() ? 1 : summary.batch_sizes.front();
    size_t baseline_count = 0;
    bool baseline_set = false;

    for (int batch_size : summary.batch_sizes) {
      BatchCaseResult case_result = RunBatchCase(
          app_config, execution_options, &runner, app_config.io.input_image, batch_size);
      if (!case_result.ok) {
        summary.failure = "batch=" + std::to_string(batch_size) + ": " + case_result.failure;
        summary.cases.push_back(std::move(case_result));
        break;
      }

      if (batch_size == baseline_size) {
        if (!case_result.detection_counts.empty()) {
          baseline_count = case_result.detection_counts.front();
          baseline_set = true;
        }
      }

      summary.cases.push_back(std::move(case_result));
    }

    if (summary.failure.empty()) {
      if (!baseline_set) {
        summary.failure = "Failed to establish a batch=1 baseline.";
      } else {
        for (BatchCaseResult& item : summary.cases) {
          if (!item.ok || item.detection_counts.empty()) {
            continue;
          }

          item.counts_match_baseline = std::all_of(
              item.detection_counts.begin(), item.detection_counts.end(),
              [baseline_count](size_t value) { return value == baseline_count; });
          if (!item.counts_match_baseline) {
            summary.failure = "batch=" + std::to_string(item.batch_size) +
                              " produced detection counts that differ from the baseline.";
            break;
          }
        }
      }
    }
  }

  summary.passed = summary.failure.empty() && status.ok();

  const std::string summary_json = BuildSummaryJson(summary);
  const std::string report_md = BuildReportMarkdown(summary);

  if (!edgevision::core::write_text_file(summary_path, summary_json)) {
    std::cerr << "Failed to write summary artifact: " << summary_path << "\n";
    return 1;
  }
  if (!edgevision::core::write_text_file(report_path, report_md)) {
    std::cerr << "Failed to write report artifact: " << report_path << "\n";
    return 1;
  }

  std::cout << "EdgeVision Batch Inference Proof\n";
  std::cout << "  backend: " << summary.backend << "\n";
  std::cout << "  model: " << summary.model_name << "\n";
  std::cout << "  engine: " << summary.engine_path << "\n";
  std::cout << "  image: " << summary.image_path << "\n";
  std::cout << "  batch_sizes: " << JsonArray(summary.batch_sizes) << "\n";
  std::cout << "  status: " << (summary.passed ? "passed" : "failed") << "\n";
  std::cout << "Artifacts\n";
  std::cout << "  summary: " << summary.summary_path << "\n";
  std::cout << "  report: " << summary.report_path << "\n";
  std::cout << "  config: " << summary.config_copy_path << "\n";

  if (!summary.passed) {
    std::cerr << "Batch proof failed: " << summary.failure << "\n";
    return 1;
  }

  return 0;
}
