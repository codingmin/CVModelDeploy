#ifndef CVMODELDEPLOY_IMAGE_PREPROCESS_H_
#define CVMODELDEPLOY_IMAGE_PREPROCESS_H_

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace deploy {

class ImagePreprocess {
 public:
  ImagePreprocess() = delete;

  static std::vector<float> PreprocessImage(const std::string& image_path, int target_h,
                                            int target_w);
  static std::vector<float> PreprocessImage(const cv::Mat& input, int target_h, int target_w,
                                            bool normalize = true);
};

}

#endif
