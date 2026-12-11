#include "preprocess/Letterbox.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "common/CommonDefine.h"

namespace deploy {

cv::Mat Letterbox::Resize(const cv::Mat& image, int target, LetterboxInfo& info) {
  if (image.empty()) {
    throw std::runtime_error("Letterbox::Resize: image is empty");
  }
  if (target < 1) {
    throw std::runtime_error("Letterbox::Resize: target must be >= 1, got " +
                             std::to_string(target));
  }
  const double ratio =
      std::min(target / static_cast<double>(image.rows), target / static_cast<double>(image.cols));
  const int new_w = static_cast<int>(std::nearbyint(image.cols * ratio));
  const int new_h = static_cast<int>(std::nearbyint(image.rows * ratio));
  const int left = static_cast<int>(std::nearbyint((target - new_w) / 2.0 - 0.1));
  const int top = static_cast<int>(std::nearbyint((target - new_h) / 2.0 - 0.1));

  cv::Mat resized;
  if (new_w != image.cols || new_h != image.rows) {
    cv::resize(image, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
  } else {
    resized = image;
  }
  info.gain = static_cast<float>(ratio);
  info.left = left;
  info.top = top;

  cv::Mat padded;
  cv::copyMakeBorder(resized, padded, top, target - new_h - top, left, target - new_w - left,
                     cv::BORDER_CONSTANT, cv::Scalar::all(114));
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
