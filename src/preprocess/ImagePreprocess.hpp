#ifndef LLMDEPLOY_IMAGE_PREPROCESS_HPP_
#define LLMDEPLOY_IMAGE_PREPROCESS_HPP_

#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "common/CommonDefine.h"

namespace deploy {

class ImagePreprocess {
 public:
  ImagePreprocess() = delete;

  static std::vector<float> PreprocessImage(const std::string& image_path, int target_h,
                                            int target_w) {
    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
      throw std::runtime_error("ImagePreprocess::PreprocessImage: Failed to read image: " +
                               image_path);
    }
    return PreprocessImage(img, target_h, target_w);
  }

  static std::vector<float> PreprocessImage(const cv::Mat& input, int target_h, int target_w,
                                            bool normalize = true) {
    cv::Mat resized;
    cv::resize(input, resized, cv::Size(target_w, target_h));

    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    cv::Mat f32;
    rgb.convertTo(f32, CV_32FC3);

    if (normalize) {
      f32 /= 255.0f;
      const cv::Scalar mean{0.485f, 0.456f, 0.406f};
      const cv::Scalar std_dev{0.229f, 0.224f, 0.225f};
      f32 = (f32 - mean) / std_dev;
    }
    std::vector<float> output(kChannelNum * target_h * target_w, 0.0f);
    float* r_plane = output.data() + 0 * target_h * target_w;
    float* g_plane = output.data() + 1 * target_h * target_w;
    float* b_plane = output.data() + 2 * target_h * target_w;

    for (int y = 0; y < target_h; ++y) {
      const cv::Vec3f* row = f32.ptr<cv::Vec3f>(y);
      for (int x = 0; x < target_w; ++x) {
        const cv::Vec3f& value = row[x];
        r_plane[y * target_w + x] = value[0];
        g_plane[y * target_w + x] = value[1];
        b_plane[y * target_w + x] = value[2];
      }
    }
    return output;
  }
};

}

#endif
