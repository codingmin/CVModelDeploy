#include "postprocess/YoloDetect.h"

#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace deploy {

namespace {

void CheckArguments(std::span<const float> output, int num_classes, int num_anchors,
                    float conf_threshold, float iou_threshold, int max_det) {
  if (num_classes < 1 || num_anchors < 1) {
    throw std::invalid_argument("YoloDetect::Decode: num_classes and num_anchors must be >= 1");
  }
  const size_t expect =
      (static_cast<size_t>(num_classes) + YoloDetect::kBoxRows) * static_cast<size_t>(num_anchors);
  if (output.size() != expect) {
    throw std::invalid_argument("YoloDetect::Decode: output has " + std::to_string(output.size()) +
                                " elements, expected " + std::to_string(expect) + " for [1, " +
                                std::to_string(num_classes + YoloDetect::kBoxRows) + ", " +
                                std::to_string(num_anchors) + "]");
  }
  if (!(conf_threshold >= 0.0f && conf_threshold <= 1.0f) ||
      !(iou_threshold >= 0.0f && iou_threshold <= 1.0f)) {
    throw std::invalid_argument("YoloDetect::Decode: thresholds must be between 0 and 1");
  }
  if (max_det < 1) {
    throw std::invalid_argument("YoloDetect::Decode: max_det must be >= 1");
  }
}

std::vector<Detection> SelectCandidates(std::span<const float> output, int num_classes,
                                        int num_anchors, float conf_threshold) {
  const float* boxes = output.data();
  const float* scores = output.data() + static_cast<size_t>(YoloDetect::kBoxRows) * num_anchors;
  std::vector<float> best_scores(scores, scores + num_anchors);
  std::vector<int> best_classes(static_cast<size_t>(num_anchors), 0);
  for (int class_index = 1; class_index < num_classes; ++class_index) {
    const float* row = scores + static_cast<size_t>(class_index) * num_anchors;
    for (int anchor = 0; anchor < num_anchors; ++anchor) {
      if (row[anchor] > best_scores[anchor]) {
        best_scores[anchor] = row[anchor];
        best_classes[anchor] = class_index;
      }
    }
  }
  std::vector<Detection> candidates;
  for (int anchor = 0; anchor < num_anchors; ++anchor) {
    if (best_scores[anchor] <= conf_threshold) {
      continue;
    }
    const float cx = boxes[anchor];
    const float cy = boxes[num_anchors + anchor];
    const float w = boxes[2 * static_cast<size_t>(num_anchors) + anchor];
    const float h = boxes[3 * static_cast<size_t>(num_anchors) + anchor];
    candidates.push_back({cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, best_scores[anchor],
                          best_classes[anchor]});
  }
  return candidates;
}

float IntersectionOverUnion(const Detection& a, const Detection& b) {
  const float w = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
  const float h = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
  const float inter = w * h;
  if (inter == 0.0f) {
    return 0.0f;
  }
  const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
  const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (area_a + area_b - inter);
}

std::vector<Detection> Suppress(const std::vector<Detection>& candidates, float iou_threshold,
                                int max_det) {
  std::vector<Detection> kept;
  std::vector<char> suppressed(candidates.size(), 0);
  for (size_t i = 0; i < candidates.size() && static_cast<int>(kept.size()) < max_det; ++i) {
    if (suppressed[i]) {
      continue;
    }
    kept.push_back(candidates[i]);
    for (size_t j = i + 1; j < candidates.size(); ++j) {
      if (suppressed[j] || candidates[j].class_index != candidates[i].class_index) {
        continue;
      }
      if (IntersectionOverUnion(candidates[i], candidates[j]) > iou_threshold) {
        suppressed[j] = 1;
      }
    }
  }
  return kept;
}

void MapToOriginal(std::vector<Detection>& detections, const LetterboxInfo& letterbox,
                   cv::Size original_size) {
  const float width = static_cast<float>(original_size.width);
  const float height = static_cast<float>(original_size.height);
  for (Detection& detection : detections) {
    detection.x1 = std::clamp((detection.x1 - letterbox.left) / letterbox.gain, 0.0f, width);
    detection.y1 = std::clamp((detection.y1 - letterbox.top) / letterbox.gain, 0.0f, height);
    detection.x2 = std::clamp((detection.x2 - letterbox.left) / letterbox.gain, 0.0f, width);
    detection.y2 = std::clamp((detection.y2 - letterbox.top) / letterbox.gain, 0.0f, height);
  }
}

}

std::vector<Detection> YoloDetect::Decode(std::span<const float> output, int num_classes,
                                          int num_anchors, const LetterboxInfo& letterbox,
                                          cv::Size original_size, float conf_threshold,
                                          float iou_threshold, int max_det) {
  CheckArguments(output, num_classes, num_anchors, conf_threshold, iou_threshold, max_det);
  std::vector<Detection> candidates =
      SelectCandidates(output, num_classes, num_anchors, conf_threshold);
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const Detection& a, const Detection& b) { return a.score > b.score; });
  if (candidates.size() > static_cast<size_t>(kMaxNms)) {
    candidates.resize(kMaxNms);
  }
  std::vector<Detection> kept = Suppress(candidates, iou_threshold, max_det);
  MapToOriginal(kept, letterbox, original_size);
  return kept;
}

std::string YoloDetect::ToLabelFile(const std::vector<Detection>& detections,
                                    cv::Size original_size) {
  if (original_size.width <= 0 || original_size.height <= 0) {
    throw std::invalid_argument("YoloDetect::ToLabelFile: original_size must be positive");
  }
  const float width = static_cast<float>(original_size.width);
  const float height = static_cast<float>(original_size.height);
  std::ostringstream text;
  text << std::fixed << std::setprecision(5);
  for (const Detection& detection : detections) {
    text << detection.class_index << ' ' << (detection.x1 + detection.x2) / 2.0f / width << ' '
         << (detection.y1 + detection.y2) / 2.0f / height << ' '
         << (detection.x2 - detection.x1) / width << ' ' << (detection.y2 - detection.y1) / height
         << ' ' << detection.score << '\n';
  }
  return text.str();
}

}
