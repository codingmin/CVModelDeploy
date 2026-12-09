#ifndef LLMDEPLOY_MODEL_DEPLOY_IMP_HELPER_H_
#define LLMDEPLOY_MODEL_DEPLOY_IMP_HELPER_H_

#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

namespace deploy {

class ModelDeployImpHelper {
 public:
  ModelDeployImpHelper() = delete;

  static std::vector<float> PreprocessImage(const std::string& image_path, int target_h,
                                            int target_w);

  static std::vector<float> PreprocessImage(const cv::Mat& input, int target_h, int target_w,
                                            bool normalize = true);
};

}

#endif
