#include "common/ImagenetLabels.h"

#include <cstdint>
#include <string_view>

#include <gtest/gtest.h>

namespace {

constexpr std::uint64_t kLabelTableHash = 0xB465FC9156573872;

consteval std::uint64_t LabelTableHash() {
  constexpr std::uint64_t kOffset = 1469598103934665603ULL;
  constexpr std::uint64_t kPrime = 1099511628211ULL;
  std::uint64_t hash = kOffset;
  for (const std::string_view label : imagenet_zh_labels) {
    for (const char c : label) {
      hash ^= static_cast<unsigned char>(c);
      hash *= kPrime;
    }
    hash ^= 0xFF;
    hash *= kPrime;
  }
  return hash;
}

static_assert(imagenet_zh_labels.size() == 1000);
static_assert(LabelTableHash() == kLabelTableHash);
static_assert(!imagenet_zh_labels.front().empty());
static_assert(!imagenet_zh_labels.back().empty());
static_assert(imagenet_zh_labels[0] == std::string_view("tench, Tinca tinca"));
static_assert(imagenet_zh_labels[999] ==
              std::string_view("toilet tissue, toilet paper, bathroom tissue"));

TEST(ImagenetLabelsTest, LabelTableMatchesImageNetClassOrder) {
  EXPECT_EQ(imagenet_zh_labels[0], "tench, Tinca tinca");
  EXPECT_EQ(imagenet_zh_labels[1], "goldfish, Carassius auratus");
  EXPECT_EQ(imagenet_zh_labels[389], "barracouta, snoek");
  EXPECT_EQ(imagenet_zh_labels[392], "rock beauty, Holocanthus tricolor");
  EXPECT_EQ(imagenet_zh_labels[410], "apiary, bee house");
  EXPECT_EQ(imagenet_zh_labels[425], "barn");
  EXPECT_EQ(imagenet_zh_labels[426], "barometer");
  EXPECT_EQ(imagenet_zh_labels[468], "cab, hack, taxi, taxicab");
  EXPECT_EQ(imagenet_zh_labels[876], "tub, vat");
  EXPECT_EQ(imagenet_zh_labels[999], "toilet tissue, toilet paper, bathroom tissue");
}

TEST(ImagenetLabelsTest, LabelTableWrappedEntriesKeepInnerSpaces) {
  EXPECT_EQ(imagenet_zh_labels[180],
            "American Staffordshire terrier, Staffordshire terrier, "
            "American pit bull terrier, pit bull terrier");
  EXPECT_EQ(imagenet_zh_labels[319],
            "dragonfly, darning needle, devil's darning needle, sewing "
            "needle, snake feeder, snake doctor, mosquito hawk, skeeter hawk");
  EXPECT_EQ(imagenet_zh_labels[349],
            "bighorn, bighorn sheep, cimarron, Rocky Mountain bighorn, "
            "Rocky Mountain sheep, Ovis canadensis");
  EXPECT_EQ(imagenet_zh_labels[412],
            "ashcan, trash can, garbage can, wastebin, ash bin, ash-bin, "
            "ashbin, dustbin, trash barrel, trash bin");
  EXPECT_EQ(imagenet_zh_labels[480],
            "cash machine, cash dispenser, automated teller machine, "
            "automatic teller machine, automated teller, automatic "
            "teller, ATM");
}

TEST(ImagenetLabelsTest, LabelTableHasNoEmptyEntry) {
  for (const std::string_view label : imagenet_zh_labels) {
    EXPECT_FALSE(label.empty());
  }
}

}
