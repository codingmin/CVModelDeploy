#include "common/Sha256.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

struct Vector {
  std::string data;
  const char* digest;
};

const Vector kVectors[] = {
    {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
    {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
    {std::string(55, 'a'), "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"},
    {std::string(56, 'a'), "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"},
    {std::string(64, 'a'), "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"},
    {std::string(1000, 'a'), "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"},
};

std::string Binary(size_t repeat) {
  std::string data;
  for (size_t r = 0; r < repeat; ++r) {
    for (int i = 0; i < 256; ++i) {
      data += static_cast<char>(i);
    }
  }
  return data;
}

}

TEST(Sha256Test, MatchesKnownVectors) {
  for (const Vector& vector : kVectors) {
    EXPECT_EQ(Sha256Hex(vector.data), vector.digest) << "length " << vector.data.size();
  }
  EXPECT_EQ(Sha256Hex(Binary(5)),
            "d414b085826eb06778483ba35564dc849e643359f69ed9747878ba6e54985bed");
  EXPECT_EQ(Sha256Hex(std::string(3u << 20, 'x')).size(), 64u);
}

TEST(Sha256Test, ChunkedUpdatesMatchOneShot) {
  const std::string data = Binary(1000);
  for (size_t chunk : {size_t{1}, size_t{7}, size_t{63}, size_t{64}, size_t{65}, size_t{4096}}) {
    Sha256 sha;
    for (size_t offset = 0; offset < data.size(); offset += chunk) {
      sha.Update(data.data() + offset, std::min(chunk, data.size() - offset));
    }
    EXPECT_EQ(sha.Hex(), Sha256Hex(data)) << "chunk " << chunk;
  }
}

TEST(Sha256Test, FileDigestMatchesContentDigest) {
  const std::filesystem::path file =
      std::filesystem::temp_directory_path() / "cvmodeldeploy_sha256_test.bin";
  const std::string data = Binary(700);
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
  }
  EXPECT_EQ(Sha256FileHex(file), Sha256Hex(data));
  EXPECT_THROW((void)Sha256FileHex(file.string() + ".missing"), std::runtime_error);
  std::filesystem::remove(file);
}
