#pragma once

#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

namespace edgevision {
namespace core {

inline std::string make_timestamp() {
  const std::time_t now = std::time(nullptr);
  std::tm local_time{};
  localtime_r(&now, &local_time);

  std::ostringstream timestamp;
  timestamp << std::put_time(&local_time, "%Y%m%d_%H%M%S");
  return timestamp.str();
}

inline std::string sanitize_run_name(std::string value) {
  if (value.empty()) {
    return "unknown";
  }

  for (char& character : value) {
    const bool allowed =
        (character >= 'a' && character <= 'z') ||
        (character >= 'A' && character <= 'Z') ||
        (character >= '0' && character <= '9') ||
        character == '-' || character == '_';
    if (!allowed) {
      character = '_';
    }
  }
  return value;
}

inline void ensure_directory(const std::filesystem::path& path) {
  std::filesystem::create_directories(path);
}

inline bool write_text_file(const std::filesystem::path& path,
                            const std::string& content) {
  if (path.has_parent_path()) {
    ensure_directory(path.parent_path());
  }

  std::ofstream output(path);
  if (!output) {
    return false;
  }

  output << content;
  return static_cast<bool>(output);
}

inline bool copy_config_or_write_fallback(const std::filesystem::path& source_path,
                                          const std::filesystem::path& target_path,
                                          const std::string& fallback_content) {
  if (target_path.has_parent_path()) {
    ensure_directory(target_path.parent_path());
  }

  std::error_code copy_error;
  std::filesystem::copy_file(source_path, target_path,
                             std::filesystem::copy_options::overwrite_existing,
                             copy_error);
  if (!copy_error) {
    return true;
  }

  return write_text_file(target_path, fallback_content);
}

inline std::string json_escape(const std::string& value) {
  std::ostringstream escaped;
  for (const char character : value) {
    switch (character) {
      case '\\':
        escaped << "\\\\";
        break;
      case '"':
        escaped << "\\\"";
        break;
      case '\n':
        escaped << "\\n";
        break;
      case '\r':
        escaped << "\\r";
        break;
      case '\t':
        escaped << "\\t";
        break;
      default:
        escaped << character;
        break;
    }
  }
  return escaped.str();
}

}  // namespace core
}  // namespace edgevision
