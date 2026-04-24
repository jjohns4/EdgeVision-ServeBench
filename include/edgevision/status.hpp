#pragma once

#include <string>
#include <utility>

namespace edgevision {

enum class StatusCode {
  kOk = 0,
  kInvalidArgument,
  kNotFound,
  kConfigError,
  kNotInitialized,
  kInternal,
  kUnimplemented,
};

class Status {
 public:
  Status() = default;
  Status(StatusCode code, std::string message)
      : code_(code), message_(std::move(message)) {}

  static Status Ok() { return Status(StatusCode::kOk, ""); }

  bool ok() const { return code_ == StatusCode::kOk; }
  StatusCode code() const { return code_; }
  const std::string& message() const { return message_; }

 private:
  StatusCode code_ = StatusCode::kOk;
  std::string message_;
};

}  // namespace edgevision
