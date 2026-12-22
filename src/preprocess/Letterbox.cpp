#include "preprocess/Letterbox.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "common/CommonDefine.h"

namespace deploy {

cv::Size Letterbox::ScaledSize(const cv::Size& image, int target, LetterboxInfo& info) {
  if (image.width <= 0 || image.height <= 0) {
    throw std::runtime_error("Letterbox::ScaledSize: image is empty");
  }
  if (target < 1) {
    throw std::runtime_error("Letterbox::ScaledSize: target must be >= 1, got " +
                             std::to_string(target));
  }
  const double ratio = std::min(target / static_cast<double>(image.height),
                                target / static_cast<double>(image.width));
  const int new_w = static_cast<int>(std::nearbyint(image.width * ratio));
  const int new_h = static_cast<int>(std::nearbyint(image.height * ratio));
  if (new_w < 1 || new_h < 1) {
    throw std::runtime_error("Letterbox::ScaledSize: image " + std::to_string(image.width) + "x" +
                             std::to_string(image.height) + " scales down to " +
                             std::to_string(new_w) + "x" + std::to_string(new_h) + " for target " +
                             std::to_string(target));
  }
  info.gain = static_cast<float>(ratio);
  info.left = static_cast<int>(std::nearbyint((target - new_w) / 2.0 - 0.1));
  info.top = static_cast<int>(std::nearbyint((target - new_h) / 2.0 - 0.1));
  return {new_w, new_h};
}

cv::Mat Letterbox::Resize(const cv::Mat& image, int target, LetterboxInfo& info) {
  if (image.empty()) {
    throw std::runtime_error("Letterbox::Resize: image is empty");
  }
  if (target < 1) {
    throw std::runtime_error("Letterbox::Resize: target must be >= 1, got " +
                             std::to_string(target));
  }
  const cv::Size scaled = ScaledSize(image.size(), target, info);

  cv::Mat resized;
  if (scaled.width != image.cols || scaled.height != image.rows) {
    cv::resize(image, resized, scaled, 0, 0, cv::INTER_LINEAR);
  } else {
    resized = image;
  }

  cv::Mat padded;
  cv::copyMakeBorder(resized, padded, info.top, target - scaled.height - info.top, info.left,
                     target - scaled.width - info.left, cv::BORDER_CONSTANT, cv::Scalar::all(114));
  return padded;
}

std::vector<float> Letterbox::ToBlob(const cv::Mat& image) {
  if (image.empty() || image.channels() != kChannelNum) {
    throw std::runtime_error("Letterbox::ToBlob: expected a non-empty 3-channel image, got " +
                             std::to_string(image.channels()) + " channels");
  }
  cv::Mat rgb;
  cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
  cv::Mat f32;
  rgb.convertTo(f32, CV_32FC3);

  const int plane = f32.rows * f32.cols;
  std::vector<float> output(kChannelNum * plane);
  for (int y = 0; y < f32.rows; ++y) {
    const cv::Vec3f* row = f32.ptr<cv::Vec3f>(y);
    const int offset = y * f32.cols;
    for (int x = 0; x < f32.cols; ++x) {
      const cv::Vec3f& value = row[x];
      output[offset + x] = value[0] / 255.0f;
      output[plane + offset + x] = value[1] / 255.0f;
      output[2 * plane + offset + x] = value[2] / 255.0f;
    }
  }
  return output;
}

}
