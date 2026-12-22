#ifndef CVMODELDEPLOY_LETTERBOX_H_
#define CVMODELDEPLOY_LETTERBOX_H_

#include <vector>

#include <opencv2/core.hpp>

#include "common/LetterboxInfo.h"

namespace deploy {

class Letterbox {
 public:
  Letterbox() = delete;

  static cv::Size ScaledSize(const cv::Size& image, int target, LetterboxInfo& info);
  static cv::Mat Resize(const cv::Mat& image, int target, LetterboxInfo& info);
  static std::vector<float> ToBlob(const cv::Mat& image);
};

}

#endif
