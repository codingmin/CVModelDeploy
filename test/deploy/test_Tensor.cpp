#include "deploy/Tensor.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

template <deploy::TensorElement T>
deploy::Tensor MakeTensor(std::vector<int64_t> shape, const std::vector<T>& values) {
  deploy::Tensor tensor;
  tensor.dtype = deploy::DTypeOf<T>::value;
  tensor.shape = std::move(shape);
  const auto* first = reinterpret_cast<const std::byte*>(values.data());
  tensor.data.assign(first, first + values.size() * sizeof(T));
  return tensor;
}

template <class Action>
std::string CatchRuntimeError(Action&& action) {
  try {
    action();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return {};
}

TEST(TensorTest, SizeOfMatchesTypeWidth) {
  EXPECT_EQ(deploy::SizeOf(deploy::DType::kF32), 4u);
  EXPECT_EQ(deploy::SizeOf(deploy::DType::kF16), 2u);
  EXPECT_EQ(deploy::SizeOf(deploy::DType::kI8), 1u);
  EXPECT_EQ(deploy::SizeOf(deploy::DType::kI32), 4u);
  EXPECT_EQ(deploy::SizeOf(deploy::DType::kI64), 8u);
  EXPECT_EQ(deploy::SizeOf(deploy::DType::kBool), 1u);
  EXPECT_EQ(deploy::SizeOf(static_cast<deploy::DType>(99)), 0u);
}

TEST(TensorTest, ToStringDescribesDtypeAndShape) {
  EXPECT_EQ(deploy::ToString(deploy::DType::kF32), "f32");
  EXPECT_EQ(deploy::ToString(deploy::DType::kF16), "f16");
  EXPECT_EQ(deploy::ToString(deploy::DType::kI8), "i8");
  EXPECT_EQ(deploy::ToString(deploy::DType::kI32), "i32");
  EXPECT_EQ(deploy::ToString(deploy::DType::kI64), "i64");
  EXPECT_EQ(deploy::ToString(deploy::DType::kBool), "bool");
  EXPECT_EQ(deploy::ToString(static_cast<deploy::DType>(99)), "unknown");
  EXPECT_EQ(deploy::ToString((std::vector<int64_t>{1, 3, 224, 224})), "[1,3,224,224]");
  EXPECT_EQ(deploy::ToString(std::vector<int64_t>{}), "[]");
}

TEST(TensorTest, NumElementsMultipliesDims) {
  EXPECT_EQ((deploy::NumElements({1, 3, 224, 224})), 150528u);
  EXPECT_EQ(deploy::NumElements({5}), 5u);
  EXPECT_EQ(deploy::NumElements({}), 1u);
}

TEST(TensorTest, TensorSizeBytesFollowsDtype) {
  EXPECT_EQ((MakeTensor({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}).SizeBytes()), 24u);
  EXPECT_EQ((MakeTensor({2, 3}, std::vector<int64_t>{1, 2, 3, 4, 5, 6}).SizeBytes()), 48u);
  EXPECT_EQ(MakeTensor({6}, std::vector<int8_t>{1, 2, 3, 4, 5, 6}).SizeBytes(), 6u);
}

TEST(TensorTest, TensorViewDefaultsToHostMemory) {
  deploy::TensorView view;
  EXPECT_EQ(view.dtype, deploy::DType::kF32);
  EXPECT_EQ(view.data, nullptr);
  EXPECT_TRUE(view.shape.empty());
  EXPECT_FALSE(view.on_device);
}

TEST(TensorTest, MakeTensorViewBorrowsCallerBuffer) {
  const std::vector<float> values(6, 1.0f);
  const deploy::TensorView view = deploy::MakeTensorView(values, {1, 3, 2});
  EXPECT_EQ(view.dtype, deploy::DType::kF32);
  EXPECT_EQ(view.shape, (std::vector<int64_t>{1, 3, 2}));
  EXPECT_EQ(view.data, static_cast<const void*>(values.data()));
  EXPECT_FALSE(view.on_device);
}

TEST(TensorTest, MakeTensorViewRejectsSizeMismatch) {
  const std::vector<float> values(5, 1.0f);
  EXPECT_THROW((deploy::MakeTensorView(values, {2, 3})), std::invalid_argument);
  EXPECT_NO_THROW((deploy::MakeTensorView(values, {5})));
}

TEST(TensorTest, FromTensorRoundTripsEveryDtype) {
  const std::vector<float> floats{1.5f, -2.0f, 3.25f, 0.0f, 7.0f, -8.0f};
  EXPECT_EQ(deploy::FromTensor<float>(MakeTensor({2, 3}, floats)), floats);
  const std::vector<int8_t> int8s{1, -2, 3, -4, 5, -6};
  EXPECT_EQ(deploy::FromTensor<int8_t>(MakeTensor({6}, int8s)), int8s);
  const std::vector<int32_t> int32s{1, -2, 3, -4, 5, -6};
  EXPECT_EQ(deploy::FromTensor<int32_t>(MakeTensor({6}, int32s)), int32s);
  const std::vector<int64_t> int64s{1, -2, 3, -4, 5, -6};
  EXPECT_EQ(deploy::FromTensor<int64_t>(MakeTensor({6}, int64s)), int64s);
}

TEST(TensorTest, FromTensorRejectsDtypeMismatch) {
  deploy::Tensor half;
  half.dtype = deploy::DType::kF16;
  half.shape = {6};
  half.data.assign(12, std::byte{0});
  const std::string message = CatchRuntimeError([&] { (void)deploy::FromTensor<float>(half); });
  EXPECT_NE(message.find("cannot be read as f32"), std::string::npos);
}

TEST(TensorTest, FromTensorRejectsBrokenTensor) {
  deploy::Tensor tensor = MakeTensor({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6});
  tensor.data.pop_back();
  EXPECT_THROW((void)deploy::FromTensor<float>(tensor), std::runtime_error);
}

}
