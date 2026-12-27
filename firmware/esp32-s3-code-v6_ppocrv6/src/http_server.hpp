#pragma once

#include "db_postprocess.hpp"
#include "recognizer.hpp"

struct OcrContext
{
  static constexpr int kMaxCropsPerLine = 4;
  uint8_t rgb[db::kSize * db::kSize * 3];
  db::Box boxes[db::kMaxBoxes];
  char text[db::kMaxBoxes][ppocr::kSteps * 5 + 1];
  int first_crop[db::kMaxBoxes + 1];
  int count;
  uint32_t input_hash, map_hash;
  size_t det_arena, rec_arena;
  int64_t prepare_us, det_us, db_us, rec_us;
};

bool run_ocr(OcrContext &ctx);
void start_server(OcrContext &ctx);
