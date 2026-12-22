#ifndef CVMODELDEPLOY_MODEL_HELPER_H_
#define CVMODELDEPLOY_MODEL_HELPER_H_

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "deploy/ModelDeploy.h"
#include "model/IModel.h"

namespace deploy {

TensorInfo RequireImageInput(const ModelDeploy& model);
void RequireClassOutputShape(const std::vector<int64_t>& shape);
void RequireDetectionOutputShape(const std::vector<int64_t>& shape);
std::vector<float> InferFloat(ModelDeploy& model, const std::vector<float>& blob,
                              const std::vector<int64_t>& shape);
// Spans the model's pinned output buffer, valid until the next inference on the model.
std::span<const float> InferFloatSpan(ModelDeploy& model, const std::vector<float>& blob,
                                      const std::vector<int64_t>& shape);
std::span<const float> InferFloatSpan(ModelDeploy& model, const TensorView& input);
cv::Mat ToCvMatBgr(const ImageView& view, bool own_copy = false);
void ValidateSaveDir(const std::filesystem::path& dir, const std::string& name = "save_dir");
std::string SaveAnnotated(const std::filesystem::path& dir, const std::string& source_id,
                          const std::function<cv::Mat()>& annotate);
std::string SaveText(const std::filesystem::path& dir, const std::string& source_id,
                     const std::string& text);

}

#endif
