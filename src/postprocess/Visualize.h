#ifndef CVMODELDEPLOY_VISUALIZE_H_
#define CVMODELDEPLOY_VISUALIZE_H_

#include <string>
#include <string_view>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "postprocess/YoloDetect.h"

namespace deploy {

class Visualize {
 public:
  static constexpr int kFont = cv::FONT_HERSHEY_DUPLEX;
  static constexpr double kFontScale = 0.6;

  Visualize() = delete;

  static cv::Scalar ClassColor(int class_index);
  static std::string FormatLabel(const Detection& detection,
                                 const std::vector<std::string_view>& labels);
  static cv::Rect DrawLabel(cv::Mat& image, const std::string& text, cv::Point origin,
                            const cv::Scalar& color);
  static void DrawDetections(cv::Mat& image, const std::vector<Detection>& detections,
                             const std::vector<std::string_view>& labels);
};

}

#endif
