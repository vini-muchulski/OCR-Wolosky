#pragma once

#include <cstddef>
#include <cstdint>

namespace ppocr
{
constexpr int kHeight = 48;
constexpr int kWidth = 320;
constexpr int kSteps = 40;
constexpr int kClasses = 6906;

bool initialize(size_t &arena_bytes);
int16_t *input();
void run(char *text);
}
