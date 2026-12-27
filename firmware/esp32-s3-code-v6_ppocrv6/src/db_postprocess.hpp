#pragma once

#include <cstdint>

namespace db
{
constexpr int kSize = 512;
constexpr int kThreshold = 26;
constexpr int kMaxBoxes = 128;

struct Box
{
  float cx, cy;
  float width, height;
  float cosine, sine;
  float score;
};

bool initialize();
int detect(const int8_t *map, Box (&boxes)[kMaxBoxes]);
}
