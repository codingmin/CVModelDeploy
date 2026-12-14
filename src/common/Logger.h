#ifndef CVMODELDEPLOY_LOGGER_H_
#define CVMODELDEPLOY_LOGGER_H_

#include <iostream>
#include <mutex>

#include "NvInferRuntime.h"

class MyLogger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity > Severity::kWARNING) {
      return;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    std::cout << "[MyLogger][" << SeverityName(severity) << "] " << msg << std::endl;
  }

 private:
  inline static std::mutex m_mutex;

  static const char* SeverityName(Severity severity) {
    switch (severity) {
      case Severity::kINTERNAL_ERROR: {
        return "INTERNAL_ERROR";
      }
      case Severity::kERROR: {
        return "ERROR";
      }
      case Severity::kWARNING: {
        return "WARNING";
      }
      case Severity::kINFO: {
        return "INFO";
      }
      case Severity::kVERBOSE: {
        return "VERBOSE";
      }
      default: {
        return "UNKNOWN";
      }
    }
  }
};

#endif
