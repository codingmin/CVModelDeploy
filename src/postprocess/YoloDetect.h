#ifndef CVMODELDEPLOY_YOLO_DETECT_H_
#define CVMODELDEPLOY_YOLO_DETECT_H_

#include <span>
#include <vector>

#include <opencv2/core.hpp>

#include "common/LetterboxInfo.h"

namespace deploy {

struct Detection {
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
  float score = 0.0f;
  int class_index = -1;
};

class YoloDetect {
 public:
  static constexpr int kBoxRows = 4;
  static constexpr int kMaxNms = 30000;

  YoloDetect() = delete;

  static std::vector<Detection> Decode(std::span<const float> output, int num_classes,
                                       int num_anchors, const LetterboxInfo& letterbox,
                                       cv::Size original_size, float conf_threshold,
                                       float iou_threshold, int max_det);

  static std::string ToLabelFile(const std::vector<Detection>& detections, cv::Size original_size);
};

}

#endif
