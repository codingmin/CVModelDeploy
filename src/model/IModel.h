#ifndef CVMODELDEPLOY_I_MODEL_H_
#define CVMODELDEPLOY_I_MODEL_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace deploy {

enum class PixelFormat { kBGR8, kRGB8 };

struct ImageView {
  const uint8_t* data = nullptr;
  int width = 0;
  int height = 0;
  int channels = 3;
  size_t step = 0;
  PixelFormat format = PixelFormat::kBGR8;
};

struct ImageInput {
  ImageView image;
  std::string source_id;
};

struct FrameBase {
  virtual ~FrameBase();
};

struct ResultBase {
  virtual ~ResultBase();
  virtual std::string Format() const = 0;
};

class IModel {
 public:
  IModel() = default;
  virtual ~IModel();

  IModel(const IModel&) = delete;
  IModel& operator=(const IModel&) = delete;
  IModel(IModel&&) = delete;
  IModel& operator=(IModel&&) = delete;

  virtual std::unique_ptr<FrameBase> PrepareFrame(const ImageInput& input) const = 0;
  virtual std::unique_ptr<ResultBase> RunFrame(FrameBase& frame) = 0;
};

}

#endif
