#pragma once

#include <cstdint>
#include <string>
#include "dl_model_base.hpp"

struct Line
{
  float x0, y0, x1, y1;
  float confidence;
  std::string text;
};

struct Pipeline
{
  static constexpr int frame_bytes = 512 * 512;
  dl::Model &det;
  dl::Model &rec;
  const char *vocab;
  Line lines[64]{};
  int count = 0;
  int64_t det_us = 0, rec_us = 0, total_us = 0;
  uint8_t *http_frame = nullptr;

  bool run(const uint8_t *gray);
};

void decode_ctc(Line &line, const char *vocab, const int16_t *logits, int steps);
void start_server(Pipeline &pipeline);
