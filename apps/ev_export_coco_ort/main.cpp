#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "edgevision/config.hpp"
#include "edgevision/sync_runner.hpp"
#include "edgevision/types.hpp"

namespace {

struct CocoExportConfig {
  std::string images_dir;
  std::string prediction_json;
  int max_images = 0;
};

constexpr int kCocoCategoryIds[80] = {
    1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36,
    37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53,
    54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73,
    74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90};

void PrintUsage(const char* argv0) {
  std::cerr << "Usage: " << argv0 << " <config.yaml>\n";
}

bool HasSupportedImageExtension(const std::filesystem::path& path) {
  const std::string extension = path.extension().string();
  return extension == ".jpg" || extension == ".jpeg" || extension == ".png" ||
         extension == ".bmp";
}

bool LoadCocoExportConfig(const std::string& yaml_path, CocoExportConfig* config,
                          std::string* error_message) {
  if (config == nullptr || error_message == nullptr) {
    return false;
  }

  try {
    const YAML::Node root = YAML::LoadFile(yaml_path);
    const YAML::Node coco_node = root["coco"];
    if (!coco_node) {
      *error_message = "Missing required 'coco' section in config YAML.";
      return false;
    }

    if (!coco_node["images_dir"] || !coco_node["prediction_json"]) {
      *error_message =
          "The 'coco' section must define 'images_dir' and 'prediction_json'.";
      return false;
    }

    config->images_dir = coco_node["images_dir"].as<std::string>();
    config->prediction_json = coco_node["prediction_json"].as<std::string>();

    const YAML::Node eval_node = root["eval"];
    if (eval_node && eval_node["max_images"]) {
      config->max_images = eval_node["max_images"].as<int>();
    }
    return true;
  } catch (const YAML::Exception& ex) {
    *error_message = ex.what();
    return false;
  }
}

std::vector<std::filesystem::path> CollectImagePaths(const std::filesystem::path& images_dir) {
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

bool ParseCocoImageId(const std::filesystem::path& image_path, int64_t* image_id,
                      std::string* error_message) {
  if (image_id == nullptr || error_message == nullptr) {
    return false;
  }

  try {
    *image_id = std::stoll(image_path.stem().string());
    return true;
  } catch (const std::exception&) {
    *error_message = "Failed to parse COCO image id from filename: " + image_path.string();
    return false;
  }
}

bool MapToCocoCategoryId(int class_id, int* category_id, std::string* error_message) {
  if (category_id == nullptr || error_message == nullptr) {
    return false;
  }

  if (class_id < 0 || class_id >= 80) {
    *error_message = "Detection class_id is outside the COCO 80-class mapping range.";
    return false;
  }

  *category_id = kCocoCategoryIds[class_id];
  return true;
}

void WriteDetectionJson(std::ostream& output, int64_t image_id, int category_id,
                        const edgevision::Detection& detection, bool* first_record) {
  if (*first_record) {
    output << "[\n";
  } else {
    output << ",\n";
  }
  *first_record = false;

  output << "  {\"image_id\": " << image_id << ", "
         << "\"category_id\": " << category_id << ", "
         << "\"bbox\": ["
         << std::fixed << std::setprecision(6)
         << detection.x << ", " << detection.y << ", "
         << detection.width << ", " << detection.height << "], "
         << "\"score\": " << detection.score << "}";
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

  if (app_config.runtime.backend != "onnxruntime" &&
      app_config.runtime.backend != "tensorrt") {
    std::cerr << "Unsupported backend for COCO export: "
              << app_config.runtime.backend << "\n";
    return 1;
  }

  CocoExportConfig export_config;
  std::string error_message;
  if (!LoadCocoExportConfig(config_path, &export_config, &error_message)) {
    std::cerr << "Failed to load COCO export config: " << error_message << "\n";
    return 1;
  }

  const std::filesystem::path images_dir(export_config.images_dir);
  if (!std::filesystem::exists(images_dir) || !std::filesystem::is_directory(images_dir)) {
    std::cerr << "COCO images directory does not exist: " << images_dir << "\n";
    return 1;
  }

  const std::vector<std::filesystem::path> image_paths = CollectImagePaths(images_dir);
  if (image_paths.empty()) {
    std::cerr << "No images were found in: " << images_dir << "\n";
    return 1;
  }

  size_t images_to_process = image_paths.size();
  if (export_config.max_images > 0) {
    images_to_process =
        std::min(image_paths.size(), static_cast<size_t>(export_config.max_images));
  }

  edgevision::SyncRunner runner;
  status = runner.Initialize(app_config);
  if (!status.ok()) {
    std::cerr << "Initialize failed: " << status.message() << "\n";
    return 1;
  }

  const std::filesystem::path prediction_json_path(export_config.prediction_json);
  if (prediction_json_path.has_parent_path()) {
    std::filesystem::create_directories(prediction_json_path.parent_path());
  }

  std::ofstream prediction_output(prediction_json_path);
  if (!prediction_output) {
    std::cerr << "Failed to open prediction JSON for writing: "
              << prediction_json_path << "\n";
    return 1;
  }

  std::cout << "COCO export starting"
            << " | backend=" << app_config.runtime.backend
            << " | images_total=" << image_paths.size()
            << " | max_images=" << export_config.max_images
            << " | images_to_process=" << images_to_process
            << " | prediction_json=" << prediction_json_path << "\n";

  bool first_record = true;
  size_t processed_images = 0;
  size_t exported_detections = 0;

  for (size_t index = 0; index < images_to_process; ++index) {
    const std::filesystem::path& image_path = image_paths[index];
    edgevision::InputFrame input;
    input.source_path = image_path.string();

    edgevision::FrameResult result;
    status = runner.Run(input, &result);
    if (!status.ok()) {
      std::cerr << "Run failed for " << image_path << ": " << status.message() << "\n";
      return 1;
    }

    int64_t image_id = 0;
    if (!ParseCocoImageId(image_path, &image_id, &error_message)) {
      std::cerr << error_message << "\n";
      return 1;
    }

    for (const edgevision::Detection& detection : result.detections) {
      int category_id = 0;
      if (!MapToCocoCategoryId(detection.class_id, &category_id, &error_message)) {
        std::cerr << error_message << " image=" << image_path << "\n";
        return 1;
      }

      WriteDetectionJson(prediction_output, image_id, category_id, detection, &first_record);
      ++exported_detections;
    }

    ++processed_images;
    if (processed_images % 100 == 0 || processed_images == images_to_process) {
      std::cout << "Processed images: " << processed_images
                << "/" << images_to_process << "\n";
    }
  }

  if (first_record) {
    prediction_output << "[]\n";
  } else {
    prediction_output << "\n]\n";
  }
  prediction_output.close();

  std::cout << "COCO export finished"
            << " | backend=" << app_config.runtime.backend
            << " | processed_images=" << processed_images
            << " | total_detections=" << exported_detections
            << " | prediction_json=" << prediction_json_path << "\n";

  return 0;
}
