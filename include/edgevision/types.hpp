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

struct FrameResult {
  std::string source_path;
  std::string backend;
  std::string model_name;
  std::vector<Detection> detections;
};

}  // namespace edgevision
