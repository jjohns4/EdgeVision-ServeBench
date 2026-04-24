#pragma once

#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "edgevision/status.hpp"
#include "edgevision/types.hpp"

namespace edgevision {
namespace internal {

inline bool IsVisualizationDisabled(const std::string& output_image_path) {
  return output_image_path.empty() ||
         output_image_path == "__edgevision_disable_visualization__";
}

inline cv::Scalar ColorForClassId(int class_id) {
  const int base = std::max(0, class_id);
  return cv::Scalar((37 * base + 23) % 255, (17 * base + 101) % 255,
                    (29 * base + 179) % 255);
}

inline Status SaveAnnotatedResultImage(const cv::Mat& original_image,
                                       const FrameResult& result,
                                       const std::string& output_image_path) {
  if (IsVisualizationDisabled(output_image_path)) {
    return Status::Ok();
  }

  if (original_image.empty()) {
    return Status(StatusCode::kInvalidArgument,
                  "Original image is empty, cannot save result image.");
  }

  cv::Mat annotated = original_image.clone();
  for (const Detection& detection : result.detections) {
    const cv::Scalar color = ColorForClassId(detection.class_id);
    const cv::Rect box(static_cast<int>(std::round(detection.x)),
                       static_cast<int>(std::round(detection.y)),
                       static_cast<int>(std::round(detection.width)),
                       static_cast<int>(std::round(detection.height)));

    cv::rectangle(annotated, box, color, 2);

    std::ostringstream label;
    label << "cls " << detection.class_id << " "
          << std::fixed << std::setprecision(2) << detection.score;

    int baseline = 0;
    const cv::Size label_size =
        cv::getTextSize(label.str(), cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);

    const int label_top = std::max(0, box.y - label_size.height - baseline - 4);
    cv::rectangle(annotated,
                  cv::Point(box.x, label_top),
                  cv::Point(box.x + label_size.width + 6,
                            label_top + label_size.height + baseline + 6),
                  color, cv::FILLED);
    cv::putText(annotated, label.str(),
                cv::Point(box.x + 3, label_top + label_size.height + 1),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1,
                cv::LINE_AA);
  }

  const std::filesystem::path output_path(output_image_path);
  if (output_path.has_parent_path()) {
    std::filesystem::create_directories(output_path.parent_path());
  }

  if (!cv::imwrite(output_image_path, annotated)) {
    return Status(StatusCode::kInternal,
                  "Failed to write annotated result image: " + output_image_path);
  }

  return Status::Ok();
}

}  // namespace internal
}  // namespace edgevision
