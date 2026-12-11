#include "postprocess/Visualize.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace deploy {

namespace {

int LineWidth(const cv::Mat& image) {
  return std::max(1, std::min(image.rows, image.cols) / 400);
}

int LabelHeight(const cv::Mat& image, const std::string& text) {
  const int line = LineWidth(image);
  int baseline = 0;
  const cv::Size text_size =
      cv::getTextSize(text, Visualize::kFont, Visualize::kFontScale * line, line, &baseline);
  return text_size.height + baseline + line * 2;
}

}

cv::Scalar Visualize::ClassColor(int class_index) {
  static const std::array<cv::Scalar, 6> kPalette{cv::Scalar(0, 0, 255),   cv::Scalar(0, 140, 255),
                                                  cv::Scalar(0, 255, 255), cv::Scalar(0, 200, 0),
                                                  cv::Scalar(255, 255, 0), cv::Scalar(255, 0, 255)};
  return kPalette[static_cast<size_t>(class_index) % kPalette.size()];
}

std::string Visualize::FormatLabel(const Detection& detection,
                                   const std::vector<std::string_view>& labels) {
  std::ostringstream text;
  if (detection.class_index >= 0 && detection.class_index < static_cast<int>(labels.size())) {
    text << labels[detection.class_index];
  } else {
    text << "class " << detection.class_index;
  }
  text << ' ' << std::fixed << std::setprecision(2) << detection.score;
  return text.str();
}

cv::Rect Visualize::DrawLabel(cv::Mat& image, const std::string& text, cv::Point origin,
                              const cv::Scalar& color) {
  if (image.empty()) {
    throw std::runtime_error("Visualize::DrawLabel: image is empty");
  }
  const int line = LineWidth(image);
  double scale = kFontScale * line;
  int baseline = 0;
  cv::Size text_size = cv::getTextSize(text, kFont, scale, line, &baseline);
  while (text_size.width + line * 2 > image.cols && scale > 0.05) {
    scale *= 0.9;
    text_size = cv::getTextSize(text, kFont, scale, line, &baseline);
  }
  const cv::Size box(std::min(text_size.width + line * 2, image.cols),
                     std::min(text_size.height + baseline + line * 2, image.rows));
  origin.x = std::clamp(origin.x, 0, std::max(0, image.cols - box.width));
  origin.y = std::clamp(origin.y, 0, std::max(0, image.rows - box.height));
  cv::rectangle(image, cv::Rect(origin, box), color, cv::FILLED);
  cv::putText(image, text, cv::Point(origin.x + line, origin.y + line + text_size.height), kFont,
              scale, cv::Scalar::all(255), line, cv::LINE_AA);
  return cv::Rect(origin, box);
}

void Visualize::DrawDetections(cv::Mat& image, const std::vector<Detection>& detections,
                               const std::vector<std::string_view>& labels) {
  if (image.empty()) {
    throw std::runtime_error("Visualize::DrawDetections: image is empty");
  }
  const int line = LineWidth(image);
  const cv::Rect bounds(0, 0, image.cols, image.rows);
  for (const Detection& detection : detections) {
    cv::Rect box(static_cast<int>(std::lround(detection.x1)),
                 static_cast<int>(std::lround(detection.y1)), 0, 0);
    box.width = static_cast<int>(std::lround(detection.x2)) - box.x;
    box.height = static_cast<int>(std::lround(detection.y2)) - box.y;
    box &= bounds;
    if (box.empty()) {
      continue;
    }
    const cv::Scalar color = ClassColor(detection.class_index);
    cv::rectangle(image, box, color, line);
    const std::string text = FormatLabel(detection, labels);
    const int above = box.y - LabelHeight(image, text) - line;
    DrawLabel(image, text, cv::Point(box.x, above >= 0 ? above : box.y), color);
  }
}

}
