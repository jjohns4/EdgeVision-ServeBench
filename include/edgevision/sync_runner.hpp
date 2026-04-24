#pragma once

#include <memory>

#include "edgevision/config.hpp"
#include "edgevision/status.hpp"
#include "edgevision/types.hpp"

namespace edgevision {

class SyncRunner {
 public:
  SyncRunner();
  ~SyncRunner();

  SyncRunner(const SyncRunner&) = delete;
  SyncRunner& operator=(const SyncRunner&) = delete;
  SyncRunner(SyncRunner&&) noexcept;
  SyncRunner& operator=(SyncRunner&&) noexcept;

  Status Initialize(const AppConfig& config);
  Status Run(const InputFrame& input, FrameResult* result);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace edgevision
