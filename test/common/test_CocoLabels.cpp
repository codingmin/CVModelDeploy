#include "common/CocoLabels.h"

#include <cstdint>
#include <string_view>

#include <gtest/gtest.h>

namespace {

constexpr std::uint64_t kCocoLabelTableHash = 0x556D773ECB9503C4;

consteval std::uint64_t CocoLabelTableHash() {
  constexpr std::uint64_t kOffset = 1469598103934665603ULL;
  constexpr std::uint64_t kPrime = 1099511628211ULL;
  std::uint64_t hash = kOffset;
  for (const std::string_view label : coco_labels) {
    for (const char c : label) {
      hash ^= static_cast<unsigned char>(c);
      hash *= kPrime;
    }
    hash ^= 0xFF;
    hash *= kPrime;
  }
  return hash;
}

static_assert(coco_labels.size() == 80);
static_assert(CocoLabelTableHash() == kCocoLabelTableHash);
static_assert(coco_labels[0] == std::string_view("person"));
static_assert(coco_labels[79] == std::string_view("toothbrush"));

TEST(CocoLabelsTest, LabelTableMatchesCocoClassOrder) {
  EXPECT_EQ(coco_labels[0], "person");
  EXPECT_EQ(coco_labels[1], "bicycle");
  EXPECT_EQ(coco_labels[2], "car");
  EXPECT_EQ(coco_labels[5], "bus");
  EXPECT_EQ(coco_labels[7], "truck");
  EXPECT_EQ(coco_labels[15], "cat");
  EXPECT_EQ(coco_labels[16], "dog");
  EXPECT_EQ(coco_labels[56], "chair");
  EXPECT_EQ(coco_labels[57], "couch");
  EXPECT_EQ(coco_labels[60], "dining table");
  EXPECT_EQ(coco_labels[63], "laptop");
  EXPECT_EQ(coco_labels[67], "cell phone");
  EXPECT_EQ(coco_labels[79], "toothbrush");
}

TEST(CocoLabelsTest, LabelTableHasNoEmptyEntry) {
  for (const std::string_view label : coco_labels) {
    EXPECT_FALSE(label.empty());
  }
}

}
