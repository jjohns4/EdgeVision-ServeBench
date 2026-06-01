#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "edgevision/core/run_artifacts.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct ClientConfig {
  std::string infer_url;
  std::string metrics_url;
  std::string image_path;
  int total_requests = 50;
  int concurrency = 4;
  int warmup_requests = 5;
  int client_timeout_ms = 5000;
  std::vector<int> sweep_concurrency;
  std::string run_name = "service_smoke";
};

struct ParsedUrl {
  std::string host;
  int port = 80;
  std::string path = "/";
};

struct HttpResponse {
  bool ok = false;
  int status_code = 0;
  std::string body;
  std::string error;
};

struct RequestRecord {
  int request_index = 0;
  std::string request_id;
  int worker_id = -1;
  bool batch_enabled = false;
  std::string batch_id;
  int batch_size = 0;
  int max_batch_size = 0;
  int max_wait_ms = 0;
  std::string status = "error";
  int http_status = 0;
  double total_latency_ms = 0.0;
  double queue_wait_ms = 0.0;
  double batch_wait_ms = 0.0;
  double preprocess_ms = 0.0;
  double inference_ms = 0.0;
  double postprocess_ms = 0.0;
  std::string error;
};

struct LatencyStats {
  double mean = 0.0;
  double min = 0.0;
  double max = 0.0;
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double queue_wait_mean = 0.0;
  double preprocess_mean = 0.0;
  double inference_mean = 0.0;
  double postprocess_mean = 0.0;
};

struct BatchStats {
  bool enabled = false;
  double batch_size_mean = 0.0;
  int batch_size_max = 0;
  double batch_wait_mean_ms = 0.0;
};

struct RunArtifacts {
  std::filesystem::path run_dir;
  std::filesystem::path config_path;
  std::filesystem::path summary_path;
  std::filesystem::path latency_csv_path;
  std::filesystem::path report_path;
};

struct SweepArtifacts {
  std::filesystem::path run_dir;
  std::filesystem::path config_path;
  std::filesystem::path summary_path;
  std::filesystem::path comparison_csv_path;
  std::filesystem::path report_path;
  std::filesystem::path runs_dir;
};

struct MetricsSnapshot {
  bool valid = false;
  bool micro_batching_enabled = false;
  long long requests_total = 0;
  long long requests_ok = 0;
  long long requests_failed = 0;
  long long requests_queue_full = 0;
  long long requests_timeout = 0;
};

struct MetricsDelta {
  bool valid = false;
  long long requests_total = 0;
  long long requests_ok = 0;
  long long requests_failed = 0;
  long long requests_queue_full = 0;
  long long requests_timeout = 0;
};

struct BenchmarkResult {
  ClientConfig config;
  RunArtifacts artifacts;
  std::vector<RequestRecord> records;
  LatencyStats latency;
  BatchStats batch;
  double wall_time_ms = 0.0;
  int requests_ok = 0;
  int requests_failed = 0;
  double success_rate = 0.0;
  double qps = 0.0;
  std::string metrics_before;
  std::string metrics_after;
  std::string metrics_before_warning;
  std::string metrics_after_warning;
  MetricsDelta metrics_delta;
  MetricsSnapshot metrics_before_snapshot;
  MetricsSnapshot metrics_after_snapshot;
};

void PrintUsage(const char* argv0) {
  std::cerr << "Usage: " << argv0 << " <config.yaml>\n";
}

template <typename T>
T ReadScalar(const YAML::Node& node, const char* key, const T& default_value) {
  if (!node || !node[key]) {
    return default_value;
  }
  return node[key].as<T>();
}

bool LoadConfig(const std::string& path,
                ClientConfig* config,
                std::string* error_message) {
  if (config == nullptr || error_message == nullptr) {
    return false;
  }

  try {
    const YAML::Node root = YAML::LoadFile(path);
    ClientConfig parsed;

    const YAML::Node server = root["server"];
    parsed.infer_url = ReadScalar<std::string>(server, "infer_url", parsed.infer_url);
    parsed.metrics_url =
        ReadScalar<std::string>(server, "metrics_url", parsed.metrics_url);

    const YAML::Node request = root["request"];
    parsed.image_path =
        ReadScalar<std::string>(request, "image_path", parsed.image_path);
    parsed.total_requests =
        ReadScalar<int>(request, "total_requests", parsed.total_requests);
    parsed.concurrency =
        ReadScalar<int>(request, "concurrency", parsed.concurrency);
    parsed.warmup_requests =
        ReadScalar<int>(request, "warmup_requests", parsed.warmup_requests);
    parsed.client_timeout_ms =
        ReadScalar<int>(request, "client_timeout_ms", parsed.client_timeout_ms);

    const YAML::Node sweep = root["sweep"];
    if (sweep && sweep["concurrency"]) {
      if (!sweep["concurrency"].IsSequence()) {
        *error_message = "sweep.concurrency must be a sequence.";
        return false;
      }
      for (const YAML::Node& value : sweep["concurrency"]) {
        parsed.sweep_concurrency.push_back(value.as<int>());
      }
    }

    const YAML::Node output = root["output"];
    parsed.run_name = ReadScalar<std::string>(output, "run_name", parsed.run_name);

    if (parsed.infer_url.empty()) {
      *error_message = "server.infer_url is required.";
      return false;
    }
    if (parsed.image_path.empty()) {
      *error_message = "request.image_path is required.";
      return false;
    }
    if (parsed.total_requests <= 0 || parsed.concurrency <= 0 ||
        parsed.warmup_requests < 0 || parsed.client_timeout_ms <= 0) {
      *error_message =
          "request total_requests, concurrency, and client_timeout_ms must be positive.";
      return false;
    }
    for (const int concurrency : parsed.sweep_concurrency) {
      if (concurrency <= 0) {
        *error_message = "sweep.concurrency values must be positive.";
        return false;
      }
    }

    *config = parsed;
    return true;
  } catch (const YAML::BadFile&) {
    *error_message = "Failed to open YAML file: " + path;
    return false;
  } catch (const YAML::Exception& ex) {
    *error_message = ex.what();
    return false;
  }
}

bool ParseHttpUrl(const std::string& url,
                  ParsedUrl* parsed,
                  std::string* error_message) {
  if (parsed == nullptr || error_message == nullptr) {
    return false;
  }

  const std::string prefix = "http://";
  if (url.rfind(prefix, 0) != 0) {
    *error_message = "Only http:// URLs are supported: " + url;
    return false;
  }

  const size_t authority_start = prefix.size();
  const size_t path_start = url.find('/', authority_start);
  const std::string authority =
      path_start == std::string::npos
          ? url.substr(authority_start)
          : url.substr(authority_start, path_start - authority_start);
  if (authority.empty()) {
    *error_message = "URL host is empty: " + url;
    return false;
  }

  ParsedUrl result;
  result.path = path_start == std::string::npos ? "/" : url.substr(path_start);

  const size_t colon = authority.rfind(':');
  if (colon == std::string::npos) {
    result.host = authority;
  } else {
    result.host = authority.substr(0, colon);
    try {
      result.port = std::stoi(authority.substr(colon + 1));
    } catch (const std::exception&) {
      *error_message = "URL port is invalid: " + url;
      return false;
    }
  }

  if (result.host.empty() || result.port <= 0 || result.port > 65535) {
    *error_message = "URL host or port is invalid: " + url;
    return false;
  }

  *parsed = result;
  return true;
}

bool ConnectTcp(const ParsedUrl& url,
                int timeout_ms,
                int* socket_fd,
                std::string* error_message) {
  if (socket_fd == nullptr || error_message == nullptr) {
    return false;
  }

  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;

  addrinfo* results = nullptr;
  const std::string port = std::to_string(url.port);
  const int gai_status =
      getaddrinfo(url.host.c_str(), port.c_str(), &hints, &results);
  if (gai_status != 0) {
    *error_message = std::string("getaddrinfo failed: ") + gai_strerror(gai_status);
    return false;
  }

  int fd = -1;
  for (addrinfo* entry = results; entry != nullptr; entry = entry->ai_next) {
    fd = socket(entry->ai_family, entry->ai_socktype, entry->ai_protocol);
    if (fd < 0) {
      continue;
    }

    timeval timeout{};
    timeout.tv_sec = timeout_ms / 1000;
    timeout.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));

    if (connect(fd, entry->ai_addr, entry->ai_addrlen) == 0) {
      break;
    }

    close(fd);
    fd = -1;
  }

  freeaddrinfo(results);

  if (fd < 0) {
    *error_message = "Failed to connect to " + url.host + ":" + port;
    return false;
  }

  *socket_fd = fd;
  return true;
}

HttpResponse SendHttpRequest(const ParsedUrl& url,
                             const std::string& method,
                             const std::string& body,
                             int timeout_ms) {
  HttpResponse response;

  int fd = -1;
  if (!ConnectTcp(url, timeout_ms, &fd, &response.error)) {
    return response;
  }

  std::ostringstream request;
  request << method << " " << url.path << " HTTP/1.1\r\n"
          << "Host: " << url.host << ":" << url.port << "\r\n"
          << "Connection: close\r\n";
  if (method == "POST") {
    request << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n";
  }
  request << "\r\n" << body;

  const std::string payload = request.str();
  size_t sent = 0;
  while (sent < payload.size()) {
    const ssize_t chunk =
        send(fd, payload.data() + sent, payload.size() - sent, 0);
    if (chunk <= 0) {
      response.error = "Failed to send HTTP request.";
      close(fd);
      return response;
    }
    sent += static_cast<size_t>(chunk);
  }

  std::string raw;
  char buffer[4096];
  while (true) {
    const ssize_t received = recv(fd, buffer, sizeof(buffer), 0);
    if (received > 0) {
      raw.append(buffer, static_cast<size_t>(received));
      continue;
    }
    if (received == 0) {
      break;
    }
    response.error = "Failed to read HTTP response.";
    close(fd);
    return response;
  }
  close(fd);

  const size_t status_end = raw.find("\r\n");
  if (status_end == std::string::npos) {
    response.error = "Malformed HTTP response.";
    return response;
  }

  std::istringstream status_line(raw.substr(0, status_end));
  std::string http_version;
  status_line >> http_version >> response.status_code;
  if (response.status_code <= 0) {
    response.error = "Malformed HTTP status line.";
    return response;
  }

  const size_t body_start = raw.find("\r\n\r\n");
  response.body = body_start == std::string::npos ? "" : raw.substr(body_start + 4);
  response.ok = true;
  return response;
}

std::string JsonEscape(const std::string& value) {
  return edgevision::core::json_escape(value);
}

std::string CsvEscape(const std::string& value) {
  const bool needs_quotes = value.find_first_of(",\"\n\r") != std::string::npos;
  if (!needs_quotes) {
    return value;
  }

  std::ostringstream escaped;
  escaped << '"';
  for (const char character : value) {
    if (character == '"') {
      escaped << "\"\"";
    } else {
      escaped << character;
    }
  }
  escaped << '"';
  return escaped.str();
}

bool ExtractJsonString(const std::string& body,
                       const std::string& key,
                       std::string* value) {
  if (value == nullptr) {
    return false;
  }

  const std::string quoted_key = "\"" + key + "\"";
  const size_t key_pos = body.find(quoted_key);
  if (key_pos == std::string::npos) {
    return false;
  }
  const size_t colon_pos = body.find(':', key_pos + quoted_key.size());
  if (colon_pos == std::string::npos) {
    return false;
  }
  size_t quote_pos = body.find('"', colon_pos + 1);
  if (quote_pos == std::string::npos) {
    return false;
  }
  ++quote_pos;

  std::ostringstream parsed;
  bool escaped = false;
  for (size_t index = quote_pos; index < body.size(); ++index) {
    const char character = body[index];
    if (escaped) {
      parsed << character;
      escaped = false;
      continue;
    }
    if (character == '\\') {
      escaped = true;
      continue;
    }
    if (character == '"') {
      *value = parsed.str();
      return true;
    }
    parsed << character;
  }
  return false;
}

bool ExtractJsonNumberAfter(const std::string& body,
                            size_t start_pos,
                            const std::string& key,
                            double* value) {
  if (value == nullptr) {
    return false;
  }

  const std::string quoted_key = "\"" + key + "\"";
  const size_t key_pos = body.find(quoted_key, start_pos);
  if (key_pos == std::string::npos) {
    return false;
  }
  const size_t colon_pos = body.find(':', key_pos + quoted_key.size());
  if (colon_pos == std::string::npos) {
    return false;
  }

  size_t number_start = colon_pos + 1;
  while (number_start < body.size() &&
         (body[number_start] == ' ' || body[number_start] == '\n' ||
          body[number_start] == '\r' || body[number_start] == '\t')) {
    ++number_start;
  }

  size_t number_end = number_start;
  while (number_end < body.size()) {
    const char character = body[number_end];
    const bool number_char =
        (character >= '0' && character <= '9') || character == '-' ||
        character == '+' || character == '.' || character == 'e' ||
        character == 'E';
    if (!number_char) {
      break;
    }
    ++number_end;
  }

  if (number_end == number_start) {
    return false;
  }

  try {
    *value = std::stod(body.substr(number_start, number_end - number_start));
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

bool ExtractJsonBoolAfter(const std::string& body,
                          size_t start_pos,
                          const std::string& key,
                          bool* value) {
  if (value == nullptr) {
    return false;
  }

  const std::string quoted_key = "\"" + key + "\"";
  const size_t key_pos = body.find(quoted_key, start_pos);
  if (key_pos == std::string::npos) {
    return false;
  }
  const size_t colon_pos = body.find(':', key_pos + quoted_key.size());
  if (colon_pos == std::string::npos) {
    return false;
  }

  size_t value_pos = colon_pos + 1;
  while (value_pos < body.size() &&
         (body[value_pos] == ' ' || body[value_pos] == '\n' ||
          body[value_pos] == '\r' || body[value_pos] == '\t')) {
    ++value_pos;
  }

  if (body.compare(value_pos, 4, "true") == 0) {
    *value = true;
    return true;
  }
  if (body.compare(value_pos, 5, "false") == 0) {
    *value = false;
    return true;
  }
  return false;
}

bool ExtractLatency(const std::string& body,
                    const std::string& key,
                    double* value) {
  const size_t latency_pos = body.find("\"latency_ms\"");
  if (latency_pos == std::string::npos) {
    return false;
  }
  return ExtractJsonNumberAfter(body, latency_pos, key, value);
}

RequestRecord ExecuteInferRequest(int request_index,
                                  const ParsedUrl& infer_url,
                                  const ClientConfig& config) {
  RequestRecord record;
  record.request_index = request_index;

  const std::string body =
      "{\"image_path\":\"" + JsonEscape(config.image_path) + "\"}";
  const auto start = Clock::now();
  const HttpResponse response =
      SendHttpRequest(infer_url, "POST", body, config.client_timeout_ms);
  const auto end = Clock::now();

  record.total_latency_ms =
      std::chrono::duration<double, std::milli>(end - start).count();

  if (!response.ok) {
    record.error = response.error;
    return record;
  }

  record.http_status = response.status_code;
  ExtractJsonString(response.body, "request_id", &record.request_id);
  ExtractJsonString(response.body, "status", &record.status);
  ExtractJsonString(response.body, "error", &record.error);

  if (response.status_code == 200 && record.status == "ok") {
    ExtractJsonBoolAfter(response.body, 0, "enabled", &record.batch_enabled);
    double worker_id = -1.0;
    if (ExtractJsonNumberAfter(response.body, 0, "worker_id", &worker_id)) {
      record.worker_id = static_cast<int>(worker_id);
    }
    double batch_size = 0.0;
    if (ExtractJsonNumberAfter(response.body, 0, "batch_size", &batch_size)) {
      record.batch_size = static_cast<int>(batch_size);
    }
    double max_batch_size = 0.0;
    if (ExtractJsonNumberAfter(response.body, 0, "max_batch_size", &max_batch_size)) {
      record.max_batch_size = static_cast<int>(max_batch_size);
    }
    double max_wait_ms = 0.0;
    if (ExtractJsonNumberAfter(response.body, 0, "max_wait_ms", &max_wait_ms)) {
      record.max_wait_ms = static_cast<int>(max_wait_ms);
    }
    ExtractJsonString(response.body, "batch_id", &record.batch_id);
    ExtractLatency(response.body, "total", &record.total_latency_ms);
    ExtractLatency(response.body, "queue_wait", &record.queue_wait_ms);
    ExtractLatency(response.body, "batch_wait", &record.batch_wait_ms);
    ExtractLatency(response.body, "preprocess", &record.preprocess_ms);
    ExtractLatency(response.body, "inference", &record.inference_ms);
    ExtractLatency(response.body, "postprocess", &record.postprocess_ms);
  } else if (record.error.empty()) {
    record.error = "HTTP " + std::to_string(response.status_code);
  }

  return record;
}

std::string FetchMetrics(const ParsedUrl& metrics_url,
                         int timeout_ms,
                         std::string* warning) {
  if (metrics_url.host.empty()) {
    if (warning != nullptr) {
      *warning = "metrics_url is not configured.";
    }
    return "";
  }

  const HttpResponse response = SendHttpRequest(metrics_url, "GET", "", timeout_ms);
  if (!response.ok) {
    if (warning != nullptr) {
      *warning = response.error;
    }
    return "";
  }
  if (response.status_code != 200) {
    if (warning != nullptr) {
      *warning = "metrics endpoint returned HTTP " +
                 std::to_string(response.status_code);
    }
    return "";
  }
  return response.body;
}

std::vector<RequestRecord> RunRequests(const ParsedUrl& infer_url,
                                       const ClientConfig& config,
                                       int count,
                                       bool warmup) {
  std::vector<RequestRecord> records(static_cast<size_t>(count));
  std::atomic<int> next_index{0};
  const int concurrency = std::min(config.concurrency, count);
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(concurrency));

  for (int worker = 0; worker < concurrency; ++worker) {
    workers.emplace_back([&]() {
      while (true) {
        const int index = next_index.fetch_add(1);
        if (index >= count) {
          break;
        }
        records[static_cast<size_t>(index)] =
            ExecuteInferRequest(warmup ? -(index + 1) : index + 1, infer_url, config);
      }
    });
  }

  for (std::thread& worker : workers) {
    worker.join();
  }
  return records;
}

double Percentile(std::vector<double> values, double percentile) {
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const double scaled_index =
      percentile * static_cast<double>(values.size() - 1);
  const size_t lower = static_cast<size_t>(scaled_index);
  const size_t upper = std::min(values.size() - 1, lower + 1);
  const double fraction = scaled_index - static_cast<double>(lower);
  return values[lower] * (1.0 - fraction) + values[upper] * fraction;
}

LatencyStats BuildLatencyStats(const std::vector<RequestRecord>& records) {
  std::vector<double> latencies;
  double queue_wait_sum = 0.0;
  double preprocess_sum = 0.0;
  double inference_sum = 0.0;
  double postprocess_sum = 0.0;
  for (const RequestRecord& record : records) {
    if (record.http_status == 200 && record.status == "ok") {
      latencies.push_back(record.total_latency_ms);
      queue_wait_sum += record.queue_wait_ms;
      preprocess_sum += record.preprocess_ms;
      inference_sum += record.inference_ms;
      postprocess_sum += record.postprocess_ms;
    }
  }

  LatencyStats stats;
  if (latencies.empty()) {
    return stats;
  }

  stats.mean = std::accumulate(latencies.begin(), latencies.end(), 0.0) /
               static_cast<double>(latencies.size());
  const auto minmax = std::minmax_element(latencies.begin(), latencies.end());
  stats.min = *minmax.first;
  stats.max = *minmax.second;
  stats.p50 = Percentile(latencies, 0.50);
  stats.p95 = Percentile(latencies, 0.95);
  stats.p99 = Percentile(latencies, 0.99);
  const double success_count = static_cast<double>(latencies.size());
  stats.queue_wait_mean = queue_wait_sum / success_count;
  stats.preprocess_mean = preprocess_sum / success_count;
  stats.inference_mean = inference_sum / success_count;
  stats.postprocess_mean = postprocess_sum / success_count;
  return stats;
}

RunArtifacts CreateRunArtifacts(const ClientConfig& config) {
  const std::string run_id =
      edgevision::core::make_timestamp() + "_service_benchmark_" +
      edgevision::core::sanitize_run_name(config.run_name);

  RunArtifacts artifacts;
  artifacts.run_dir = std::filesystem::path("artifacts") / "runs" / run_id;
  for (int suffix = 1; std::filesystem::exists(artifacts.run_dir); ++suffix) {
    artifacts.run_dir =
        std::filesystem::path("artifacts") / "runs" /
        (run_id + "_" + std::to_string(suffix));
  }

  edgevision::core::ensure_directory(artifacts.run_dir);
  artifacts.config_path = artifacts.run_dir / "bench_config.yaml";
  artifacts.summary_path = artifacts.run_dir / "summary.json";
  artifacts.latency_csv_path = artifacts.run_dir / "latency.csv";
  artifacts.report_path = artifacts.run_dir / "report.md";
  return artifacts;
}

SweepArtifacts CreateSweepArtifacts(const ClientConfig& config) {
  const std::string run_id =
      edgevision::core::make_timestamp() + "_service_sweep_" +
      edgevision::core::sanitize_run_name(config.run_name);

  SweepArtifacts artifacts;
  artifacts.run_dir = std::filesystem::path("artifacts") / "runs" / run_id;
  for (int suffix = 1; std::filesystem::exists(artifacts.run_dir); ++suffix) {
    artifacts.run_dir =
        std::filesystem::path("artifacts") / "runs" /
        (run_id + "_" + std::to_string(suffix));
  }

  edgevision::core::ensure_directory(artifacts.run_dir);
  artifacts.config_path = artifacts.run_dir / "sweep_config.yaml";
  artifacts.summary_path = artifacts.run_dir / "sweep_summary.json";
  artifacts.comparison_csv_path = artifacts.run_dir / "comparison.csv";
  artifacts.report_path = artifacts.run_dir / "report.md";
  artifacts.runs_dir = artifacts.run_dir / "runs";
  edgevision::core::ensure_directory(artifacts.runs_dir);
  return artifacts;
}

RunArtifacts CreateSweepRunArtifacts(const SweepArtifacts& sweep_artifacts,
                                     int concurrency) {
  RunArtifacts artifacts;
  artifacts.run_dir =
      sweep_artifacts.runs_dir / ("concurrency_" + std::to_string(concurrency));
  edgevision::core::ensure_directory(artifacts.run_dir);
  artifacts.summary_path = artifacts.run_dir / "summary.json";
  artifacts.latency_csv_path = artifacts.run_dir / "latency.csv";
  return artifacts;
}

void WriteConfigSnapshot(const std::string& source_config,
                         const ClientConfig& config,
                         const RunArtifacts& artifacts) {
  std::ostringstream fallback;
  fallback << "server:\n"
           << "  infer_url: " << config.infer_url << "\n"
           << "  metrics_url: " << config.metrics_url << "\n"
           << "request:\n"
           << "  image_path: " << config.image_path << "\n"
           << "  total_requests: " << config.total_requests << "\n"
           << "  concurrency: " << config.concurrency << "\n"
           << "  warmup_requests: " << config.warmup_requests << "\n"
           << "  client_timeout_ms: " << config.client_timeout_ms << "\n"
           << "output:\n"
           << "  run_name: " << config.run_name << "\n";
  edgevision::core::copy_config_or_write_fallback(
      source_config, artifacts.config_path, fallback.str());
}

void WriteSweepConfigSnapshot(const std::string& source_config,
                              const ClientConfig& config,
                              const SweepArtifacts& artifacts) {
  std::ostringstream fallback;
  fallback << "server:\n"
           << "  infer_url: " << config.infer_url << "\n"
           << "  metrics_url: " << config.metrics_url << "\n"
           << "request:\n"
           << "  image_path: " << config.image_path << "\n"
           << "  total_requests: " << config.total_requests << "\n"
           << "  warmup_requests: " << config.warmup_requests << "\n"
           << "  client_timeout_ms: " << config.client_timeout_ms << "\n"
           << "sweep:\n"
           << "  concurrency: [";
  for (size_t index = 0; index < config.sweep_concurrency.size(); ++index) {
    if (index > 0) {
      fallback << ", ";
    }
    fallback << config.sweep_concurrency[index];
  }
  fallback << "]\n"
           << "output:\n"
           << "  run_name: " << config.run_name << "\n";
  edgevision::core::copy_config_or_write_fallback(
      source_config, artifacts.config_path, fallback.str());
}

bool WriteLatencyCsv(const RunArtifacts& artifacts,
                     const std::vector<RequestRecord>& records) {
  std::ofstream output(artifacts.latency_csv_path);
  if (!output) {
    return false;
  }

  output << "request_index,request_id,worker_id,status,http_status,total_latency_ms,"
         << "queue_wait_ms,batch_wait_ms,preprocess_ms,inference_ms,postprocess_ms,"
         << "batch_enabled,batch_size,batch_id,error\n";
  output << std::fixed << std::setprecision(6);
  for (const RequestRecord& record : records) {
    output << record.request_index << ","
           << CsvEscape(record.request_id) << ","
           << record.worker_id << ","
           << CsvEscape(record.status) << ","
           << record.http_status << ","
           << record.total_latency_ms << ","
           << record.queue_wait_ms << ","
           << record.batch_wait_ms << ","
           << record.preprocess_ms << ","
           << record.inference_ms << ","
           << record.postprocess_ms << ","
           << (record.batch_enabled ? "true" : "false") << ","
           << record.batch_size << ","
           << CsvEscape(record.batch_id) << ","
           << CsvEscape(record.error) << "\n";
  }
  return static_cast<bool>(output);
}

std::string JsonObjectOrNull(const std::string& body) {
  return body.empty() ? "null" : body;
}

bool ExtractMetricCounter(const std::string& body,
                          const std::string& key,
                          long long* value) {
  if (value == nullptr) {
    return false;
  }

  double parsed = 0.0;
  if (!ExtractJsonNumberAfter(body, 0, key, &parsed)) {
    return false;
  }
  *value = static_cast<long long>(parsed);
  return true;
}

BatchStats BuildBatchStats(const std::vector<RequestRecord>& records,
                           bool micro_batching_enabled) {
  BatchStats stats;
  stats.enabled = micro_batching_enabled;

  double batch_size_sum = 0.0;
  double batch_wait_sum = 0.0;
  int success_count = 0;
  for (const RequestRecord& record : records) {
    if (record.http_status == 200 && record.status == "ok" && record.batch_enabled) {
      stats.enabled = true;
      batch_size_sum += static_cast<double>(record.batch_size > 0 ? record.batch_size : 1);
      batch_wait_sum += record.batch_wait_ms;
      stats.batch_size_max = std::max(stats.batch_size_max, record.batch_size);
      ++success_count;
    }
  }

  if (success_count > 0) {
    stats.batch_size_mean = batch_size_sum / static_cast<double>(success_count);
    stats.batch_wait_mean_ms = batch_wait_sum / static_cast<double>(success_count);
  }
  return stats;
}

MetricsSnapshot ParseMetricsSnapshot(const std::string& body) {
  MetricsSnapshot snapshot;
  if (body.empty()) {
    return snapshot;
  }

  bool ok = true;
  ok = ExtractJsonBoolAfter(body, 0, "micro_batching_enabled",
                            &snapshot.micro_batching_enabled) && ok;
  ok = ExtractMetricCounter(body, "requests_total", &snapshot.requests_total) && ok;
  ok = ExtractMetricCounter(body, "requests_ok", &snapshot.requests_ok) && ok;
  ok = ExtractMetricCounter(body, "requests_failed", &snapshot.requests_failed) && ok;
  ok = ExtractMetricCounter(body, "requests_queue_full", &snapshot.requests_queue_full) && ok;
  ok = ExtractMetricCounter(body, "requests_timeout", &snapshot.requests_timeout) && ok;
  snapshot.valid = ok;
  return snapshot;
}

MetricsDelta BuildMetricsDelta(const std::string& before,
                               const std::string& after) {
  const MetricsSnapshot before_snapshot = ParseMetricsSnapshot(before);
  const MetricsSnapshot after_snapshot = ParseMetricsSnapshot(after);
  MetricsDelta delta;
  if (!before_snapshot.valid || !after_snapshot.valid) {
    return delta;
  }

  delta.valid = true;
  delta.requests_total =
      after_snapshot.requests_total - before_snapshot.requests_total;
  delta.requests_ok = after_snapshot.requests_ok - before_snapshot.requests_ok;
  delta.requests_failed =
      after_snapshot.requests_failed - before_snapshot.requests_failed;
  delta.requests_queue_full =
      after_snapshot.requests_queue_full - before_snapshot.requests_queue_full;
  delta.requests_timeout =
      after_snapshot.requests_timeout - before_snapshot.requests_timeout;
  return delta;
}

std::string WriteSummaryJson(const RunArtifacts& artifacts,
                             const ClientConfig& config,
                             const std::vector<RequestRecord>& records,
                             const LatencyStats& stats,
                             const BatchStats& batch,
                             double wall_time_ms,
                             const std::string& metrics_before,
                             const std::string& metrics_after) {
  int requests_ok = 0;
  for (const RequestRecord& record : records) {
    if (record.http_status == 200 && record.status == "ok") {
      ++requests_ok;
    }
  }
  const int requests_failed = static_cast<int>(records.size()) - requests_ok;
  const double success_rate =
      records.empty() ? 0.0 : static_cast<double>(requests_ok) / records.size();
  const double wall_time_seconds = wall_time_ms / 1000.0;
  const double qps =
      wall_time_seconds <= 0.0 ? 0.0 : static_cast<double>(records.size()) / wall_time_seconds;

  std::ostringstream output;
  output << std::fixed << std::setprecision(6)
         << "{\n"
         << "  \"mode\": \"service_benchmark\",\n"
         << "  \"run_name\": \"" << JsonEscape(config.run_name) << "\",\n"
         << "  \"infer_url\": \"" << JsonEscape(config.infer_url) << "\",\n"
         << "  \"metrics_url\": \"" << JsonEscape(config.metrics_url) << "\",\n"
         << "  \"image_path\": \"" << JsonEscape(config.image_path) << "\",\n"
         << "  \"total_requests\": " << config.total_requests << ",\n"
         << "  \"warmup_requests\": " << config.warmup_requests << ",\n"
         << "  \"concurrency\": " << config.concurrency << ",\n"
         << "  \"client_timeout_ms\": " << config.client_timeout_ms << ",\n"
         << "  \"requests_ok\": " << requests_ok << ",\n"
         << "  \"requests_failed\": " << requests_failed << ",\n"
         << "  \"success_rate\": " << success_rate << ",\n"
         << "  \"qps\": " << qps << ",\n"
         << "  \"wall_time_ms\": " << wall_time_ms << ",\n"
         << "  \"micro_batching_enabled\": " << (batch.enabled ? "true" : "false") << ",\n"
         << "  \"batch_summary\": {\n"
         << "    \"batch_enabled\": " << (batch.enabled ? "true" : "false") << ",\n"
         << "    \"batch_size_mean\": " << batch.batch_size_mean << ",\n"
         << "    \"batch_size_max\": " << batch.batch_size_max << ",\n"
         << "    \"batch_wait_mean_ms\": " << batch.batch_wait_mean_ms << "\n"
         << "  },\n"
         << "  \"latency_ms\": {\n"
         << "    \"mean\": " << stats.mean << ",\n"
         << "    \"min\": " << stats.min << ",\n"
         << "    \"max\": " << stats.max << ",\n"
         << "    \"p50\": " << stats.p50 << ",\n"
         << "    \"p95\": " << stats.p95 << ",\n"
         << "    \"p99\": " << stats.p99 << ",\n"
         << "    \"queue_wait_mean\": " << stats.queue_wait_mean << ",\n"
         << "    \"preprocess_mean\": " << stats.preprocess_mean << ",\n"
         << "    \"inference_mean\": " << stats.inference_mean << ",\n"
         << "    \"postprocess_mean\": " << stats.postprocess_mean << "\n"
         << "  },\n"
         << "  \"server_metrics_before\": " << JsonObjectOrNull(metrics_before) << ",\n"
         << "  \"server_metrics_after\": " << JsonObjectOrNull(metrics_after) << ",\n"
         << "  \"latency_csv\": \"" << JsonEscape(artifacts.latency_csv_path.string()) << "\",\n"
         << "  \"report_md\": \"" << JsonEscape(artifacts.report_path.string()) << "\"\n"
         << "}\n";

  return output.str();
}

std::string BuildReport(const RunArtifacts& artifacts,
                        const ClientConfig& config,
                        const std::vector<RequestRecord>& records,
                        const LatencyStats& stats,
                        const BatchStats& batch,
                        double wall_time_ms,
                        const std::string& metrics_before,
                        const std::string& metrics_after,
                        const std::string& metrics_before_warning,
                        const std::string& metrics_after_warning) {
  int requests_ok = 0;
  for (const RequestRecord& record : records) {
    if (record.http_status == 200 && record.status == "ok") {
      ++requests_ok;
    }
  }
  const int requests_failed = static_cast<int>(records.size()) - requests_ok;
  const double success_rate =
      records.empty() ? 0.0 : 100.0 * static_cast<double>(requests_ok) / records.size();
  const double qps = wall_time_ms <= 0.0
                         ? 0.0
                         : 1000.0 * static_cast<double>(records.size()) / wall_time_ms;

  std::ostringstream output;
  output << std::fixed << std::setprecision(3)
         << "# EdgeVision Service Benchmark Report\n\n"
         << "## Run Info\n\n"
         << "| Field | Value |\n"
         << "| --- | --- |\n"
         << "| run_name | " << config.run_name << " |\n"
         << "| infer_url | " << config.infer_url << " |\n"
         << "| metrics_url | " << config.metrics_url << " |\n"
         << "| image_path | " << config.image_path << " |\n"
         << "| total_requests | " << config.total_requests << " |\n"
         << "| warmup_requests | " << config.warmup_requests << " |\n"
         << "| concurrency | " << config.concurrency << " |\n"
         << "| client_timeout_ms | " << config.client_timeout_ms << " |\n\n"
         << "## Request Summary\n\n"
         << "| Metric | Value |\n"
         << "| --- | ---: |\n"
         << "| requests_ok | " << requests_ok << " |\n"
         << "| requests_failed | " << requests_failed << " |\n"
         << "| success_rate | " << success_rate << "% |\n"
         << "| qps | " << qps << " |\n"
         << "| wall_time_ms | " << wall_time_ms << " |\n\n"
         << "## Latency Summary\n\n"
         << "Successful requests only.\n\n"
         << "| Metric | ms |\n"
         << "| --- | ---: |\n"
         << "| mean | " << stats.mean << " |\n"
         << "| min | " << stats.min << " |\n"
         << "| max | " << stats.max << " |\n"
         << "| p50 | " << stats.p50 << " |\n"
         << "| p95 | " << stats.p95 << " |\n"
         << "| p99 | " << stats.p99 << " |\n\n"
         << "## Micro-batching Summary\n\n"
         << "| Field | Value |\n"
         << "| --- | ---: |\n"
         << "| batch_enabled | " << (batch.enabled ? "true" : "false") << " |\n"
         << "| batch_size_mean | " << batch.batch_size_mean << " |\n"
         << "| batch_size_max | " << batch.batch_size_max << " |\n"
         << "| batch_wait_mean_ms | " << batch.batch_wait_mean_ms << " |\n\n"
         << "## Server Metrics Snapshot\n\n";

  if (!metrics_before_warning.empty()) {
    output << "- before warning: " << metrics_before_warning << "\n";
  } else {
    output << "- before: captured\n";
  }
  if (!metrics_after_warning.empty()) {
    output << "- after warning: " << metrics_after_warning << "\n";
  } else {
    output << "- after: captured\n";
  }
  output << "\n"
         << "Raw snapshots are stored in `summary.json`.\n\n"
         << "## Notes\n\n"
         << "- This is request-level HTTP service benchmark, not AsyncRunner pipeline throughput.\n"
         << "- `ev_serve` may use 1, 2, or 4 workers depending on its service config.\n"
         << "- Queue wait may increase when client concurrency exceeds service worker capacity.\n"
         << "- GPU contention can affect latency; do not compare numbers unless GPU is controlled.\n\n";
  if (batch.enabled) {
    output << "- Micro-batching is enabled for this service run. Batch metrics are recorded in latency.csv.\n";
  } else {
    output << "- Micro-batching is not enabled for this service run.\n";
  }

  output << "\n## Artifacts\n\n"
         << "- summary: `" << artifacts.summary_path.string() << "`\n"
         << "- latency_csv: `" << artifacts.latency_csv_path.string() << "`\n"
         << "- config: `" << artifacts.config_path.string() << "`\n";
  return output.str();
}

BenchmarkResult RunBenchmark(const ClientConfig& config,
                             const ParsedUrl& infer_url,
                             const ParsedUrl& metrics_url,
                             const RunArtifacts& artifacts,
                             bool print_progress) {
  BenchmarkResult result;
  result.config = config;
  result.artifacts = artifacts;

  if (print_progress) {
    std::cout << "Benchmark concurrency=" << config.concurrency << "\n"
              << std::flush;
  }

  result.metrics_before =
      FetchMetrics(metrics_url, config.client_timeout_ms,
                   &result.metrics_before_warning);
  if (!result.metrics_before_warning.empty()) {
    std::cerr << "Warning: failed to fetch server metrics before run: "
              << result.metrics_before_warning << "\n";
  }

  if (config.warmup_requests > 0) {
    std::cout << "Warmup: " << config.warmup_requests << " requests\n"
              << std::flush;
    RunRequests(infer_url, config, config.warmup_requests, true);
  }

  const auto wall_start = Clock::now();
  result.records = RunRequests(infer_url, config, config.total_requests, false);
  const auto wall_end = Clock::now();
  result.wall_time_ms =
      std::chrono::duration<double, std::milli>(wall_end - wall_start).count();

  result.metrics_after =
      FetchMetrics(metrics_url, config.client_timeout_ms,
                   &result.metrics_after_warning);
  if (!result.metrics_after_warning.empty()) {
    std::cerr << "Warning: failed to fetch server metrics after run: "
              << result.metrics_after_warning << "\n";
  }

  result.metrics_before_snapshot = ParseMetricsSnapshot(result.metrics_before);
  result.metrics_after_snapshot = ParseMetricsSnapshot(result.metrics_after);
  result.latency = BuildLatencyStats(result.records);
  result.batch = BuildBatchStats(result.records,
                                 result.metrics_after_snapshot.micro_batching_enabled);
  for (const RequestRecord& record : result.records) {
    if (record.http_status == 200 && record.status == "ok") {
      ++result.requests_ok;
    }
  }
  result.requests_failed =
      static_cast<int>(result.records.size()) - result.requests_ok;
  result.success_rate = result.records.empty()
                            ? 0.0
                            : static_cast<double>(result.requests_ok) /
                                  result.records.size();
  result.qps = result.wall_time_ms <= 0.0
                   ? 0.0
                   : 1000.0 * result.records.size() / result.wall_time_ms;
  result.metrics_delta = BuildMetricsDelta(result.metrics_before, result.metrics_after);
  return result;
}

bool WriteBenchmarkArtifacts(const BenchmarkResult& result,
                             bool write_report) {
  if (!WriteLatencyCsv(result.artifacts, result.records)) {
    std::cerr << "Failed to write latency CSV: "
              << result.artifacts.latency_csv_path.string() << "\n";
    return false;
  }

  const std::string summary_json =
      WriteSummaryJson(result.artifacts, result.config, result.records,
                       result.latency, result.batch, result.wall_time_ms,
                       result.metrics_before, result.metrics_after);
  if (!edgevision::core::write_text_file(result.artifacts.summary_path,
                                         summary_json)) {
    std::cerr << "Failed to write summary JSON: "
              << result.artifacts.summary_path.string() << "\n";
    return false;
  }

  if (write_report) {
    const std::string report =
        BuildReport(result.artifacts, result.config, result.records,
                    result.latency, result.batch, result.wall_time_ms,
                    result.metrics_before, result.metrics_after,
                    result.metrics_before_warning,
                    result.metrics_after_warning);
    if (!edgevision::core::write_text_file(result.artifacts.report_path, report)) {
      std::cerr << "Failed to write report: "
                << result.artifacts.report_path.string() << "\n";
      return false;
    }
  }
  return true;
}

std::string DeltaValue(const MetricsDelta& delta, long long value) {
  return delta.valid ? std::to_string(value) : "";
}

bool WriteComparisonCsv(const SweepArtifacts& artifacts,
                        const std::vector<BenchmarkResult>& results) {
  std::ofstream output(artifacts.comparison_csv_path);
  if (!output) {
    return false;
  }

  output << "concurrency,total_requests,requests_ok,requests_failed,success_rate,"
         << "qps,wall_time_ms,latency_mean_ms,latency_min_ms,latency_max_ms,"
         << "latency_p50_ms,latency_p95_ms,latency_p99_ms,queue_wait_mean_ms,"
         << "preprocess_mean_ms,inference_mean_ms,postprocess_mean_ms,"
         << "batch_enabled,batch_size_mean,batch_size_max,batch_wait_mean_ms,"
         << "server_requests_total_delta,server_requests_ok_delta,"
         << "server_requests_failed_delta,server_queue_full_delta,"
         << "server_timeout_delta,summary_json,latency_csv\n";

  output << std::fixed << std::setprecision(6);
  for (const BenchmarkResult& result : results) {
    output << result.config.concurrency << ","
           << result.config.total_requests << ","
           << result.requests_ok << ","
           << result.requests_failed << ","
           << result.success_rate << ","
           << result.qps << ","
           << result.wall_time_ms << ","
           << result.latency.mean << ","
           << result.latency.min << ","
           << result.latency.max << ","
           << result.latency.p50 << ","
           << result.latency.p95 << ","
           << result.latency.p99 << ","
           << result.latency.queue_wait_mean << ","
           << result.latency.preprocess_mean << ","
           << result.latency.inference_mean << ","
           << result.latency.postprocess_mean << ","
           << (result.batch.enabled ? "true" : "false") << ","
           << result.batch.batch_size_mean << ","
           << result.batch.batch_size_max << ","
           << result.batch.batch_wait_mean_ms << ","
           << DeltaValue(result.metrics_delta,
                         result.metrics_delta.requests_total) << ","
           << DeltaValue(result.metrics_delta,
                         result.metrics_delta.requests_ok) << ","
           << DeltaValue(result.metrics_delta,
                         result.metrics_delta.requests_failed) << ","
           << DeltaValue(result.metrics_delta,
                         result.metrics_delta.requests_queue_full) << ","
           << DeltaValue(result.metrics_delta,
                         result.metrics_delta.requests_timeout) << ","
           << CsvEscape(result.artifacts.summary_path.string()) << ","
           << CsvEscape(result.artifacts.latency_csv_path.string()) << "\n";
  }

  return static_cast<bool>(output);
}

std::string BuildSweepSummaryJson(const SweepArtifacts& artifacts,
                                  const ClientConfig& config,
                                  const std::vector<BenchmarkResult>& results) {
  std::ostringstream output;
  output << std::fixed << std::setprecision(6)
         << "{\n"
         << "  \"mode\": \"service_concurrency_sweep\",\n"
         << "  \"run_name\": \"" << JsonEscape(config.run_name) << "\",\n"
         << "  \"infer_url\": \"" << JsonEscape(config.infer_url) << "\",\n"
         << "  \"metrics_url\": \"" << JsonEscape(config.metrics_url) << "\",\n"
         << "  \"image_path\": \"" << JsonEscape(config.image_path) << "\",\n"
         << "  \"total_requests\": " << config.total_requests << ",\n"
         << "  \"warmup_requests\": " << config.warmup_requests << ",\n"
         << "  \"client_timeout_ms\": " << config.client_timeout_ms << ",\n"
         << "  \"runs\": [\n";

  for (size_t index = 0; index < results.size(); ++index) {
    const BenchmarkResult& result = results[index];
    output << "    {\n"
           << "      \"concurrency\": " << result.config.concurrency << ",\n"
           << "      \"requests_ok\": " << result.requests_ok << ",\n"
           << "      \"requests_failed\": " << result.requests_failed << ",\n"
          << "      \"success_rate\": " << result.success_rate << ",\n"
          << "      \"qps\": " << result.qps << ",\n"
          << "      \"micro_batching_enabled\": "
          << (result.batch.enabled ? "true" : "false") << ",\n"
          << "      \"batch_summary\": {\n"
          << "        \"batch_enabled\": " << (result.batch.enabled ? "true" : "false") << ",\n"
          << "        \"batch_size_mean\": " << result.batch.batch_size_mean << ",\n"
          << "        \"batch_size_max\": " << result.batch.batch_size_max << ",\n"
          << "        \"batch_wait_mean_ms\": " << result.batch.batch_wait_mean_ms << "\n"
          << "      },\n"
          << "      \"latency_p95_ms\": " << result.latency.p95 << ",\n"
          << "      \"queue_wait_mean_ms\": " << result.latency.queue_wait_mean << ",\n"
           << "      \"summary_json\": \""
           << JsonEscape(result.artifacts.summary_path.string()) << "\",\n"
           << "      \"latency_csv\": \""
           << JsonEscape(result.artifacts.latency_csv_path.string()) << "\"\n"
           << "    }";
    if (index + 1 < results.size()) {
      output << ",";
    }
    output << "\n";
  }

  output << "  ],\n"
         << "  \"comparison_csv\": \""
         << JsonEscape(artifacts.comparison_csv_path.string()) << "\",\n"
         << "  \"report_md\": \"" << JsonEscape(artifacts.report_path.string()) << "\"\n"
         << "}\n";
  return output.str();
}

std::string BuildSweepReport(const SweepArtifacts& artifacts,
                             const ClientConfig& config,
                             const std::vector<BenchmarkResult>& results) {
  std::ostringstream output;
  output << std::fixed << std::setprecision(3)
         << "# EdgeVision Service Concurrency Sweep Report\n\n"
         << "## Run Info\n\n"
         << "| Field | Value |\n"
         << "| --- | --- |\n"
         << "| run_name | " << config.run_name << " |\n"
         << "| infer_url | " << config.infer_url << " |\n"
         << "| metrics_url | " << config.metrics_url << " |\n"
         << "| image_path | " << config.image_path << " |\n"
         << "| total_requests_per_concurrency | " << config.total_requests << " |\n"
         << "| warmup_requests_per_concurrency | " << config.warmup_requests << " |\n"
         << "| client_timeout_ms | " << config.client_timeout_ms << " |\n\n"
         << "## Sweep Summary Table\n\n"
         << "| Concurrency | OK | Failed | Success % | QPS | Wall ms |\n"
         << "| ---: | ---: | ---: | ---: | ---: | ---: |\n";

  for (const BenchmarkResult& result : results) {
    output << "| " << result.config.concurrency
           << " | " << result.requests_ok
           << " | " << result.requests_failed
           << " | " << result.success_rate * 100.0
           << " | " << result.qps
           << " | " << result.wall_time_ms << " |\n";
  }

  output << "\n## Latency Comparison\n\n"
         << "Successful requests only.\n\n"
         << "| Concurrency | Mean ms | P50 ms | P95 ms | P99 ms | Min ms | Max ms |\n"
         << "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";
  for (const BenchmarkResult& result : results) {
    output << "| " << result.config.concurrency
           << " | " << result.latency.mean
           << " | " << result.latency.p50
           << " | " << result.latency.p95
           << " | " << result.latency.p99
           << " | " << result.latency.min
           << " | " << result.latency.max << " |\n";
  }

  output << "\n## Queue Wait Analysis\n\n"
         << "| Concurrency | Queue Wait Mean ms | Preprocess Mean ms | Inference Mean ms | Postprocess Mean ms |\n"
         << "| ---: | ---: | ---: | ---: | ---: |\n";
  for (const BenchmarkResult& result : results) {
    output << "| " << result.config.concurrency
           << " | " << result.latency.queue_wait_mean
           << " | " << result.latency.preprocess_mean
           << " | " << result.latency.inference_mean
           << " | " << result.latency.postprocess_mean << " |\n";
  }

  output << "\n## Server Metrics Delta\n\n"
         << "| Concurrency | requests_total | requests_ok | requests_failed | queue_full | timeout |\n"
         << "| ---: | ---: | ---: | ---: | ---: | ---: |\n";
  for (const BenchmarkResult& result : results) {
    output << "| " << result.config.concurrency << " | ";
    if (result.metrics_delta.valid) {
      output << result.metrics_delta.requests_total << " | "
             << result.metrics_delta.requests_ok << " | "
             << result.metrics_delta.requests_failed << " | "
             << result.metrics_delta.requests_queue_full << " | "
             << result.metrics_delta.requests_timeout << " |\n";
    } else {
      output << "N/A | N/A | N/A | N/A | N/A |\n";
    }
  }

  bool has_micro_batching = false;
  bool has_zero_success = false;
  bool has_metrics_warning = false;
  for (const BenchmarkResult& result : results) {
    has_micro_batching = has_micro_batching || result.batch.enabled;
    has_zero_success = has_zero_success || result.requests_ok == 0;
    has_metrics_warning = has_metrics_warning ||
                          !result.metrics_before_warning.empty() ||
                          !result.metrics_after_warning.empty();
  }

  output << "\n## Micro-batching Summary\n\n"
         << "| Concurrency | Enabled | Batch size mean | Batch size max | Batch wait mean ms |\n"
         << "| ---: | --- | ---: | ---: | ---: |\n";
  for (const BenchmarkResult& result : results) {
    output << "| " << result.config.concurrency
           << " | " << (result.batch.enabled ? "true" : "false")
           << " | " << result.batch.batch_size_mean
           << " | " << result.batch.batch_size_max
           << " | " << result.batch.batch_wait_mean_ms << " |\n";
  }

  output << "\n## Notes\n\n"
         << "- This is request-level HTTP service benchmark, not AsyncRunner pipeline throughput.\n"
         << "- `ev_serve` may use 1, 2, or 4 workers depending on its service config.\n"
         << "- Queue wait may increase when client concurrency exceeds service worker capacity.\n"
         << "- QPS and latency should only be compared under controlled GPU load.\n";
  if (has_micro_batching) {
    output << "- Micro-batching is enabled for this service run. Batch metrics are recorded in latency.csv.\n";
  } else {
    output << "- Micro-batching is not enabled for this service run.\n";
  }
  if (has_zero_success) {
    output << "- Warning: at least one concurrency run had zero successful requests.\n";
  }
  if (has_metrics_warning) {
    output << "- Warning: at least one server metrics snapshot failed; delta fields may be unavailable.\n";
  }

  output << "\n## Artifacts\n\n"
         << "- sweep_summary: `" << artifacts.summary_path.string() << "`\n"
         << "- comparison_csv: `" << artifacts.comparison_csv_path.string() << "`\n"
         << "- config: `" << artifacts.config_path.string() << "`\n"
         << "- per-run artifacts: `" << artifacts.runs_dir.string() << "/`\n";
  return output.str();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    PrintUsage(argv[0]);
    return 1;
  }

  const std::string config_path = argv[1];
  ClientConfig config;
  std::string error_message;
  if (!LoadConfig(config_path, &config, &error_message)) {
    std::cerr << "Failed to load bench client config: " << error_message << "\n";
    return 1;
  }

  ParsedUrl infer_url;
  if (!ParseHttpUrl(config.infer_url, &infer_url, &error_message)) {
    std::cerr << "Invalid infer_url: " << error_message << "\n";
    return 1;
  }

  ParsedUrl metrics_url;
  if (!config.metrics_url.empty() &&
      !ParseHttpUrl(config.metrics_url, &metrics_url, &error_message)) {
    std::cerr << "Invalid metrics_url: " << error_message << "\n";
    return 1;
  }

  if (!config.sweep_concurrency.empty()) {
    SweepArtifacts artifacts = CreateSweepArtifacts(config);
    WriteSweepConfigSnapshot(config_path, config, artifacts);

    std::cout << "EdgeVision Service Concurrency Sweep\n"
              << "  infer_url: " << config.infer_url << "\n"
              << "  image_path: " << config.image_path << "\n"
              << "  total_requests: " << config.total_requests << "\n"
              << "  warmup_requests: " << config.warmup_requests << "\n"
              << "  output_dir: " << artifacts.run_dir.string() << "\n"
              << "  concurrency:";
    for (const int concurrency : config.sweep_concurrency) {
      std::cout << " " << concurrency;
    }
    std::cout << "\n" << std::flush;

    std::vector<BenchmarkResult> results;
    results.reserve(config.sweep_concurrency.size());
    for (const int concurrency : config.sweep_concurrency) {
      ClientConfig run_config = config;
      run_config.concurrency = concurrency;
      RunArtifacts run_artifacts = CreateSweepRunArtifacts(artifacts, concurrency);
      BenchmarkResult result =
          RunBenchmark(run_config, infer_url, metrics_url, run_artifacts, true);
      if (!WriteBenchmarkArtifacts(result, false)) {
        return 1;
      }
      if (result.requests_ok == 0 && !result.records.empty()) {
        std::string first_error = result.records.front().error;
        if (first_error.empty()) {
          first_error = "no successful responses";
        }
        std::cerr << "Warning: concurrency=" << concurrency
                  << " had no successful requests. First error: "
                  << first_error << "\n";
      }
      results.push_back(std::move(result));
    }

    if (!WriteComparisonCsv(artifacts, results)) {
      std::cerr << "Failed to write comparison CSV: "
                << artifacts.comparison_csv_path.string() << "\n";
      return 1;
    }

    const std::string sweep_summary =
        BuildSweepSummaryJson(artifacts, config, results);
    if (!edgevision::core::write_text_file(artifacts.summary_path,
                                           sweep_summary)) {
      std::cerr << "Failed to write sweep summary: "
                << artifacts.summary_path.string() << "\n";
      return 1;
    }

    const std::string report = BuildSweepReport(artifacts, config, results);
    if (!edgevision::core::write_text_file(artifacts.report_path, report)) {
      std::cerr << "Failed to write sweep report: "
                << artifacts.report_path.string() << "\n";
      return 1;
    }

    std::cout << std::fixed << std::setprecision(3)
              << "Result\n";
    for (const BenchmarkResult& result : results) {
      std::cout << "  concurrency=" << result.config.concurrency
                << " ok/failed=" << result.requests_ok << "/"
                << result.requests_failed
                << " qps=" << result.qps
                << " p95_ms=" << result.latency.p95
                << " queue_wait_mean_ms=" << result.latency.queue_wait_mean
                << "\n";
    }
    std::cout << "Artifacts\n"
              << "  report: " << artifacts.report_path.string() << "\n"
              << "  summary: " << artifacts.summary_path.string() << "\n"
              << "  comparison_csv: "
              << artifacts.comparison_csv_path.string() << "\n";
    return 0;
  }

  RunArtifacts artifacts = CreateRunArtifacts(config);
  WriteConfigSnapshot(config_path, config, artifacts);

  std::cout << "EdgeVision Service Benchmark\n"
            << "  infer_url: " << config.infer_url << "\n"
            << "  image_path: " << config.image_path << "\n"
            << "  total_requests: " << config.total_requests << "\n"
            << "  warmup_requests: " << config.warmup_requests << "\n"
            << "  concurrency: " << config.concurrency << "\n"
            << "  output_dir: " << artifacts.run_dir.string() << "\n"
            << std::flush;

  BenchmarkResult result =
      RunBenchmark(config, infer_url, metrics_url, artifacts, false);
  if (!WriteBenchmarkArtifacts(result, true)) {
    return 1;
  }

  if (result.requests_ok == 0 && !result.records.empty()) {
    std::string first_error = result.records.front().error;
    if (first_error.empty()) {
      first_error = "no successful responses";
    }
    std::cerr << "Warning: no successful requests. First error: "
              << first_error << "\n";
  }

  std::cout << std::fixed << std::setprecision(3)
            << "Result\n"
            << "  ok/failed: " << result.requests_ok << "/"
            << result.requests_failed << "\n"
            << "  qps: " << result.qps << "\n"
            << "  latency_mean_ms: " << result.latency.mean << "\n"
            << "  latency_p95_ms: " << result.latency.p95 << "\n"
            << "Artifacts\n"
            << "  report: " << artifacts.report_path.string() << "\n"
            << "  summary: " << artifacts.summary_path.string() << "\n"
            << "  latency_csv: " << artifacts.latency_csv_path.string() << "\n";

  return 0;
}
