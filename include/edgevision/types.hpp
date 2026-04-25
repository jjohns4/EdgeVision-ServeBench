#pragma once

#include <string>
#include <vector>

namespace edgevision {

struct InputFrame {
  std::string source_path;
};

struct Detection {
  int class_id = -1;
  float score = 0.0F;
  float x = 0.0F;
  float y = 0.0F;
  float width = 0.0F;
  float height = 0.0F;
};

struct TimingProfile {
  double image_load_ms = 0.0;
  double resize_letterbox_ms = 0.0;
  double normalize_chw_ms = 0.0;
  double tensor_pack_ms = 0.0;
  double preprocess_ms = 0.0;
  double inference_ms = 0.0;
  double postprocess_ms = 0.0;
  double visualization_ms = 0.0;
  double total_ms = 0.0;
};

struct FrameResult {
  std::string source_path;
  std::string backend;
  std::string model_name;
  TimingProfile timing;
  std::vector<Detection> detections;
};

}  // namespace edgevision
