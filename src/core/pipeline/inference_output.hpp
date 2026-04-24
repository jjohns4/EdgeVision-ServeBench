#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace edgevision {
namespace internal {

struct InferenceTensorOutput {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<float> values;
};

}  // namespace internal
}  // namespace edgevision
