#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "edgevision/types.hpp"
#include "edgevision/status.hpp"

namespace edgevision {
namespace internal {

struct PreprocessMetadata {
  int original_width = 0;
  int original_height = 0;
  int input_width = 0;
  int input_height = 0;
  int resized_width = 0;
  int resized_height = 0;
  int pad_left = 0;
  int pad_top = 0;
  float scale = 1.0F;
};

struct PreparedInput {
  std::array<int64_t, 4> shape = {1, 3, 0, 0};
  std::vector<float> tensor_values;
  PreprocessMetadata metadata;
  cv::Mat original_image;
  TimingProfile timing;
};

inline std::unordered_map<std::string, cv::Mat>& PreloadedImageCache() {
  static auto* cache = new std::unordered_map<std::string, cv::Mat>();
  return *cache;
}

inline std::mutex& PreloadedImageCacheMutex() {
  static auto* mutex = new std::mutex();
  return *mutex;
}

inline void ClearPreloadedImages() {
  std::lock_guard<std::mutex> lock(PreloadedImageCacheMutex());
  PreloadedImageCache().clear();
}

inline void RegisterPreloadedImage(const std::string& image_path, cv::Mat image) {
  if (image_path.empty() || image.empty()) {
    return;
  }

  std::lock_guard<std::mutex> lock(PreloadedImageCacheMutex());
  PreloadedImageCache()[image_path] = std::move(image);
}

inline bool TryGetPreloadedImage(const std::string& image_path, cv::Mat* image) {
  if (image == nullptr || image_path.empty()) {
    return false;
  }

  std::lock_guard<std::mutex> lock(PreloadedImageCacheMutex());
  const auto it = PreloadedImageCache().find(image_path);
  if (it == PreloadedImageCache().end()) {
    return false;
  }

  *image = it->second;
  return true;
}

inline double DurationMs(std::chrono::steady_clock::time_point start_time,
                         std::chrono::steady_clock::time_point end_time) {
  return std::chrono::duration<double, std::milli>(end_time - start_time).count();
}

inline Status PreprocessLoadedImage(const cv::Mat& image,
                                    const std::string& image_path,
                                    int input_width,
                                    int input_height,
                                    double image_load_ms,
                                    PreparedInput* prepared) {
  if (prepared == nullptr) {
    return Status(StatusCode::kInvalidArgument,
                  "PreparedInput output pointer is null.");
  }

  if (image.empty()) {
    return Status(StatusCode::kNotFound,
                  "Failed to load input image: " + image_path);
  }

  if (input_width <= 0 || input_height <= 0) {
    return Status(StatusCode::kInvalidArgument,
                  "Model input size must be positive.");
  }

  const auto preprocess_start_time = std::chrono::steady_clock::now();
  PreparedInput parsed;
  parsed.original_image = image;
  parsed.metadata.original_width = image.cols;
  parsed.metadata.original_height = image.rows;
  parsed.metadata.input_width = input_width;
  parsed.metadata.input_height = input_height;

  const float width_scale =
      static_cast<float>(input_width) / static_cast<float>(image.cols);
  const float height_scale =
      static_cast<float>(input_height) / static_cast<float>(image.rows);
  parsed.metadata.scale = std::min(width_scale, height_scale);

  parsed.metadata.resized_width =
      std::max(1, static_cast<int>(std::round(image.cols * parsed.metadata.scale)));
  parsed.metadata.resized_height =
      std::max(1, static_cast<int>(std::round(image.rows * parsed.metadata.scale)));

  const auto resize_letterbox_start_time = std::chrono::steady_clock::now();
  cv::Mat resized;
  cv::resize(image, resized,
             cv::Size(parsed.metadata.resized_width, parsed.metadata.resized_height),
             0.0, 0.0, cv::INTER_LINEAR);

  const int pad_width = input_width - parsed.metadata.resized_width;
  const int pad_height = input_height - parsed.metadata.resized_height;
  parsed.metadata.pad_left = std::max(0, pad_width / 2);
  parsed.metadata.pad_top = std::max(0, pad_height / 2);
  const int pad_right = std::max(0, pad_width - parsed.metadata.pad_left);
  const int pad_bottom = std::max(0, pad_height - parsed.metadata.pad_top);

  cv::Mat letterboxed;
  cv::copyMakeBorder(resized, letterboxed, parsed.metadata.pad_top, pad_bottom,
                     parsed.metadata.pad_left, pad_right, cv::BORDER_CONSTANT,
                     cv::Scalar(114, 114, 114));
  const auto resize_letterbox_end_time = std::chrono::steady_clock::now();
  parsed.timing.resize_letterbox_ms =
      DurationMs(resize_letterbox_start_time, resize_letterbox_end_time);

  const auto tensor_pack_start_time = std::chrono::steady_clock::now();
  parsed.shape = {1, 3, input_height, input_width};
  parsed.tensor_values.resize(static_cast<size_t>(3 * input_height * input_width));

  const size_t plane_size = static_cast<size_t>(input_height * input_width);
  const float normalize_scale = 1.0F / 255.0F;
  for (int row = 0; row < input_height; ++row) {
    const cv::Vec3b* src_row = letterboxed.ptr<cv::Vec3b>(row);
    const size_t row_offset = static_cast<size_t>(row) * static_cast<size_t>(input_width);
    for (int col = 0; col < input_width; ++col) {
      const cv::Vec3b& pixel = src_row[col];
      const size_t base_index = row_offset + static_cast<size_t>(col);
      parsed.tensor_values[base_index] =
          static_cast<float>(pixel[2]) * normalize_scale;
      parsed.tensor_values[plane_size + base_index] =
          static_cast<float>(pixel[1]) * normalize_scale;
      parsed.tensor_values[2 * plane_size + base_index] =
          static_cast<float>(pixel[0]) * normalize_scale;
    }
  }
  const auto tensor_pack_end_time = std::chrono::steady_clock::now();
  parsed.timing.normalize_chw_ms = 0.0;
  parsed.timing.tensor_pack_ms =
      DurationMs(tensor_pack_start_time, tensor_pack_end_time);

  const auto preprocess_end_time = std::chrono::steady_clock::now();
  parsed.timing.image_load_ms = image_load_ms;
  parsed.timing.preprocess_ms =
      DurationMs(preprocess_start_time, preprocess_end_time) + image_load_ms;

  *prepared = std::move(parsed);
  return Status::Ok();
}

inline Status LoadAndPreprocessImage(const std::string& image_path,
                                     int input_width,
                                     int input_height,
                                     PreparedInput* prepared) {
  if (prepared == nullptr) {
    return Status(StatusCode::kInvalidArgument,
                  "PreparedInput output pointer is null.");
  }

  if (image_path.empty()) {
    return Status(StatusCode::kInvalidArgument, "Input image path is empty.");
  }

  cv::Mat image;
  if (TryGetPreloadedImage(image_path, &image)) {
    return PreprocessLoadedImage(image, image_path, input_width, input_height, 0.0,
                                 prepared);
  }

  const auto image_load_start_time = std::chrono::steady_clock::now();
  image = cv::imread(image_path, cv::IMREAD_COLOR);
  const auto image_load_end_time = std::chrono::steady_clock::now();
  const double image_load_ms = DurationMs(image_load_start_time, image_load_end_time);
  if (image.empty()) {
    return Status(StatusCode::kNotFound,
                  "Failed to load input image: " + image_path);
  }

  return PreprocessLoadedImage(image, image_path, input_width, input_height,
                               image_load_ms, prepared);
}

}  // namespace internal
}  // namespace edgevision
