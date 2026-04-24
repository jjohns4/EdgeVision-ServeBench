#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <utility>
#include <vector>

#include "edgevision/status.hpp"
#include "edgevision/types.hpp"

#include "../core/pipeline/inference_output.hpp"
#include "../preprocess/image_preprocessor.hpp"

namespace edgevision {
namespace internal {

struct RawDetection {
  int class_id = -1;
  float score = 0.0F;
  float x1 = 0.0F;
  float y1 = 0.0F;
  float x2 = 0.0F;
  float y2 = 0.0F;
};

struct OutputView {
  int64_t candidates = 0;
  int64_t attributes = 0;
  bool candidate_major = true;
  int rank = 0;
};

inline float ClampFloat(float value, float low, float high) {
  return std::max(low, std::min(value, high));
}

inline float ComputeIntersectionOverUnion(const RawDetection& lhs,
                                          const RawDetection& rhs) {
  const float intersection_x1 = std::max(lhs.x1, rhs.x1);
  const float intersection_y1 = std::max(lhs.y1, rhs.y1);
  const float intersection_x2 = std::min(lhs.x2, rhs.x2);
  const float intersection_y2 = std::min(lhs.y2, rhs.y2);

  const float intersection_width = std::max(0.0F, intersection_x2 - intersection_x1);
  const float intersection_height = std::max(0.0F, intersection_y2 - intersection_y1);
  const float intersection_area = intersection_width * intersection_height;

  const float lhs_area = std::max(0.0F, lhs.x2 - lhs.x1) * std::max(0.0F, lhs.y2 - lhs.y1);
  const float rhs_area = std::max(0.0F, rhs.x2 - rhs.x1) * std::max(0.0F, rhs.y2 - rhs.y1);
  const float union_area = lhs_area + rhs_area - intersection_area;

  if (union_area <= std::numeric_limits<float>::epsilon()) {
    return 0.0F;
  }

  return intersection_area / union_area;
}

inline Status BuildOutputView(const InferenceTensorOutput& output, OutputView* view) {
  if (view == nullptr) {
    return Status(StatusCode::kInvalidArgument, "OutputView pointer is null.");
  }

  if (output.shape.size() == 3) {
    const int64_t dim1 = output.shape[1];
    const int64_t dim2 = output.shape[2];

    if (dim1 <= dim2) {
      view->attributes = dim1;
      view->candidates = dim2;
      view->candidate_major = false;
    } else {
      view->attributes = dim2;
      view->candidates = dim1;
      view->candidate_major = true;
    }
    view->rank = 3;
    return Status::Ok();
  }

  if (output.shape.size() == 2) {
    const int64_t dim0 = output.shape[0];
    const int64_t dim1 = output.shape[1];

    if (dim0 <= dim1) {
      view->attributes = dim0;
      view->candidates = dim1;
      view->candidate_major = false;
    } else {
      view->attributes = dim1;
      view->candidates = dim0;
      view->candidate_major = true;
    }
    view->rank = 2;
    return Status::Ok();
  }

  return Status(StatusCode::kInternal,
                "Unsupported YOLO output rank. Expected rank 2 or 3.");
}

inline float ReadOutputValue(const InferenceTensorOutput& output,
                             const OutputView& view,
                             int64_t candidate_index,
                             int64_t attribute_index) {
  if (view.rank == 3) {
    if (view.candidate_major) {
      return output.values[static_cast<size_t>(candidate_index * view.attributes + attribute_index)];
    }
    return output.values[static_cast<size_t>(attribute_index * view.candidates + candidate_index)];
  }

  if (view.candidate_major) {
    return output.values[static_cast<size_t>(candidate_index * view.attributes + attribute_index)];
  }
  return output.values[static_cast<size_t>(attribute_index * view.candidates + candidate_index)];
}

inline RawDetection MapDetectionToOriginalImage(float center_x,
                                                float center_y,
                                                float width,
                                                float height,
                                                int class_id,
                                                float score,
                                                const PreprocessMetadata& metadata) {
  RawDetection detection;
  detection.class_id = class_id;
  detection.score = score;

  const float half_width = width * 0.5F;
  const float half_height = height * 0.5F;

  detection.x1 = (center_x - half_width - static_cast<float>(metadata.pad_left)) /
                 metadata.scale;
  detection.y1 = (center_y - half_height - static_cast<float>(metadata.pad_top)) /
                 metadata.scale;
  detection.x2 = (center_x + half_width - static_cast<float>(metadata.pad_left)) /
                 metadata.scale;
  detection.y2 = (center_y + half_height - static_cast<float>(metadata.pad_top)) /
                 metadata.scale;

  detection.x1 = ClampFloat(detection.x1, 0.0F,
                            static_cast<float>(metadata.original_width - 1));
  detection.y1 = ClampFloat(detection.y1, 0.0F,
                            static_cast<float>(metadata.original_height - 1));
  detection.x2 = ClampFloat(detection.x2, 0.0F,
                            static_cast<float>(metadata.original_width - 1));
  detection.y2 = ClampFloat(detection.y2, 0.0F,
                            static_cast<float>(metadata.original_height - 1));

  return detection;
}

inline std::vector<RawDetection> ApplyClassAwareNms(std::vector<RawDetection> detections,
                                                    float iou_threshold) {
  std::map<int, std::vector<RawDetection>> detections_by_class;
  for (const RawDetection& detection : detections) {
    detections_by_class[detection.class_id].push_back(detection);
  }

  std::vector<RawDetection> kept;
  for (auto& entry : detections_by_class) {
    std::vector<RawDetection>& class_detections = entry.second;
    std::sort(class_detections.begin(), class_detections.end(),
              [](const RawDetection& lhs, const RawDetection& rhs) {
                return lhs.score > rhs.score;
              });

    std::vector<bool> suppressed(class_detections.size(), false);
    for (size_t index = 0; index < class_detections.size(); ++index) {
      if (suppressed[index]) {
        continue;
      }

      kept.push_back(class_detections[index]);
      for (size_t next = index + 1; next < class_detections.size(); ++next) {
        if (suppressed[next]) {
          continue;
        }

        if (ComputeIntersectionOverUnion(class_detections[index],
                                         class_detections[next]) > iou_threshold) {
          suppressed[next] = true;
        }
      }
    }
  }

  std::sort(kept.begin(), kept.end(),
            [](const RawDetection& lhs, const RawDetection& rhs) {
              return lhs.score > rhs.score;
            });
  return kept;
}

inline Status DecodeYoloDetections(const InferenceTensorOutput& output,
                                   const PreprocessMetadata& metadata,
                                   float score_threshold,
                                   float nms_iou_threshold,
                                   std::vector<Detection>* detections) {
  if (detections == nullptr) {
    return Status(StatusCode::kInvalidArgument,
                  "Detection output pointer is null.");
  }

  OutputView view;
  Status status = BuildOutputView(output, &view);
  if (!status.ok()) {
    return status;
  }

  std::vector<RawDetection> decoded;

  if (view.attributes == 6) {
    for (int64_t candidate = 0; candidate < view.candidates; ++candidate) {
      const float x1 = ReadOutputValue(output, view, candidate, 0);
      const float y1 = ReadOutputValue(output, view, candidate, 1);
      const float x2 = ReadOutputValue(output, view, candidate, 2);
      const float y2 = ReadOutputValue(output, view, candidate, 3);
      const float score = ReadOutputValue(output, view, candidate, 4);
      const int class_id = static_cast<int>(ReadOutputValue(output, view, candidate, 5));

      if (score < score_threshold) {
        continue;
      }

      RawDetection detection = MapDetectionToOriginalImage(
          (x1 + x2) * 0.5F, (y1 + y2) * 0.5F, x2 - x1, y2 - y1, class_id, score, metadata);
      if (detection.x2 > detection.x1 && detection.y2 > detection.y1) {
        decoded.push_back(detection);
      }
    }
  } else {
    const bool has_objectness = view.attributes > 84;
    const int64_t class_offset = has_objectness ? 5 : 4;

    if (view.attributes <= class_offset) {
      return Status(StatusCode::kInternal,
                    "YOLO output does not contain class scores.");
    }

    for (int64_t candidate = 0; candidate < view.candidates; ++candidate) {
      const float center_x = ReadOutputValue(output, view, candidate, 0);
      const float center_y = ReadOutputValue(output, view, candidate, 1);
      const float width = ReadOutputValue(output, view, candidate, 2);
      const float height = ReadOutputValue(output, view, candidate, 3);
      const float objectness =
          has_objectness ? ReadOutputValue(output, view, candidate, 4) : 1.0F;

      float best_class_score = 0.0F;
      int best_class_id = -1;
      for (int64_t attribute = class_offset; attribute < view.attributes; ++attribute) {
        const float class_score = ReadOutputValue(output, view, candidate, attribute);
        if (class_score > best_class_score) {
          best_class_score = class_score;
          best_class_id = static_cast<int>(attribute - class_offset);
        }
      }

      const float score = objectness * best_class_score;
      if (score < score_threshold || best_class_id < 0) {
        continue;
      }

      RawDetection detection = MapDetectionToOriginalImage(
          center_x, center_y, width, height, best_class_id, score, metadata);
      if (detection.x2 > detection.x1 && detection.y2 > detection.y1) {
        decoded.push_back(detection);
      }
    }
  }

  const std::vector<RawDetection> kept = ApplyClassAwareNms(std::move(decoded), nms_iou_threshold);

  detections->clear();
  detections->reserve(kept.size());
  for (const RawDetection& detection : kept) {
    Detection parsed;
    parsed.class_id = detection.class_id;
    parsed.score = detection.score;
    parsed.x = detection.x1;
    parsed.y = detection.y1;
    parsed.width = detection.x2 - detection.x1;
    parsed.height = detection.y2 - detection.y1;
    detections->push_back(parsed);
  }

  return Status::Ok();
}

}  // namespace internal
}  // namespace edgevision
