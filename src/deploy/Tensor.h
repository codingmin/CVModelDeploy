#ifndef CVMODELDEPLOY_TENSOR_H_
#define CVMODELDEPLOY_TENSOR_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace deploy {

enum class DType { kF32, kF16, kI8, kI32, kI64, kBool };

inline size_t SizeOf(DType dtype) {
  switch (dtype) {
    case DType::kF32:
      return 4;
    case DType::kF16:
      return 2;
    case DType::kI8:
      return 1;
    case DType::kI32:
      return 4;
    case DType::kI64:
      return 8;
    case DType::kBool:
      return 1;
    default:
      return 0;
  }
}

inline std::string ToString(DType dtype) {
  switch (dtype) {
    case DType::kF32:
      return "f32";
    case DType::kF16:
      return "f16";
    case DType::kI8:
      return "i8";
    case DType::kI32:
      return "i32";
    case DType::kI64:
      return "i64";
    case DType::kBool:
      return "bool";
    default:
      return "unknown";
  }
}

inline std::string ToString(const std::vector<int64_t>& shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      text += ",";
    }
    text += std::to_string(shape[i]);
  }
  text += "]";
  return text;
}

inline size_t NumElements(const std::vector<int64_t>& shape) {
  size_t count = 1;
  for (int64_t dim : shape) {
    count *= static_cast<size_t>(dim);
  }
  return count;
}

struct TensorInfo {
  std::string name;
  DType dtype = DType::kF32;
  std::vector<int64_t> shape;
};

struct TensorView {
  DType dtype = DType::kF32;
  std::vector<int64_t> shape;
  const void* data = nullptr;
  // data is device memory; an input view with this set skips the host staging copy (see
  // ModelDeploy::DeviceInputView).
  bool on_device = false;
};

struct Tensor {
  DType dtype = DType::kF32;
  std::vector<int64_t> shape;
  std::vector<std::byte> data;

  size_t SizeBytes() const { return NumElements(shape) * SizeOf(dtype); }
};

inline void CheckTensor(const Tensor& tensor) {
  if (tensor.data.size() != tensor.SizeBytes()) {
    throw std::runtime_error("CheckTensor: data size " + std::to_string(tensor.data.size()) +
                             " does not match shape " + ToString(tensor.shape) + " of dtype " +
                             ToString(tensor.dtype));
  }
}

template <class T>
struct DTypeOf;

template <>
struct DTypeOf<float> : std::integral_constant<DType, DType::kF32> {};

template <>
struct DTypeOf<int8_t> : std::integral_constant<DType, DType::kI8> {};

template <>
struct DTypeOf<int32_t> : std::integral_constant<DType, DType::kI32> {};

template <>
struct DTypeOf<int64_t> : std::integral_constant<DType, DType::kI64> {};

template <class T>
concept TensorElement = requires { DTypeOf<T>::value; };

template <TensorElement T>
TensorView MakeTensorView(const std::vector<T>& values, std::vector<int64_t> shape) {
  if (values.size() != NumElements(shape)) {
    throw std::invalid_argument("MakeTensorView: " + std::to_string(values.size()) +
                                " elements do not fit shape " + ToString(shape));
  }
  return {DTypeOf<T>::value, std::move(shape), values.data()};
}

template <TensorElement T>
std::vector<T> FromTensor(const Tensor& tensor) {
  CheckTensor(tensor);
  if (tensor.dtype != DTypeOf<T>::value) {
    throw std::runtime_error("FromTensor: tensor of dtype " + ToString(tensor.dtype) +
                             " cannot be read as " + ToString(DTypeOf<T>::value));
  }
  std::vector<T> values(NumElements(tensor.shape));
  if (!values.empty()) {
    std::memcpy(values.data(), tensor.data.data(), tensor.data.size());
  }
  return values;
}

}

#endif
