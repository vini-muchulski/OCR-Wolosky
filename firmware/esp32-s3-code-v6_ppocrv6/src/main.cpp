#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <vector>

#include "http_server.hpp"
#include "dl_model_base.hpp"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "recognizer.hpp"

extern "C" {
extern const char detector_model[];
}

namespace
{
using db::kSize;
constexpr int kPixels = kSize * kSize;
dl::Model *model;

void print_memory(const char *stage)
{
  constexpr auto internal = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
  constexpr auto psram = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
  printf("%s | SRAM livre/min=%zu/%zu B | PSRAM livre/min=%zu/%zu B | maior bloco PSRAM=%zu B\n",
         stage, heap_caps_get_free_size(internal), heap_caps_get_minimum_free_size(internal),
         heap_caps_get_free_size(psram), heap_caps_get_minimum_free_size(psram),
         heap_caps_get_largest_free_block(psram));
}

void prepare_detector(const uint8_t *rgb, int8_t *dst)
{
  constexpr float mean[] = {0.485f, 0.456f, 0.406f};
  constexpr float stddev[] = {0.229f, 0.224f, 0.225f};
  int8_t lut[3][256];
  for (int c = 0; c < 3; ++c)
    for (int v = 0; v < 256; ++v)
    {
      const float normalized = (v / 255.0f - mean[c]) / stddev[c];
      lut[c][v] = static_cast<int8_t>(std::clamp(std::floor(normalized * 64 + 0.5f), -128.0f, 127.0f));
    }

  for (int i = 0; i < kPixels * 3; i += 3)
  {
    dst[i] = lut[0][rgb[i + 2]];
    dst[i + 1] = lut[1][rgb[i + 1]];
    dst[i + 2] = lut[2][rgb[i]];
  }
}

void prepare_line(const uint8_t *rgb, const db::Box &box, int16_t *dst)
{
  constexpr int height = ppocr::kHeight;
  constexpr int width = ppocr::kWidth;
  const int used = std::min(width, int(std::ceil(height * box.width / box.height)));
  std::fill_n(dst, height * width * 3, 0);
  for (int y = 0; y < height; ++y)
  {
    const float v = ((y + 0.5f) / height - 0.5f) * box.height;
    for (int x = 0; x < used; ++x)
    {
      const float u = ((x + 0.5f) / used - 0.5f) * box.width;
      const float sx = std::clamp(box.cx + u * box.cosine - v * box.sine, 0.0f, float(kSize - 1));
      const float sy = std::clamp(box.cy + u * box.sine + v * box.cosine, 0.0f, float(kSize - 1));
      const int x0 = int(sx), y0 = int(sy);
      const int x1 = std::min(x0 + 1, kSize - 1), y1 = std::min(y0 + 1, kSize - 1);
      const float fx = sx - x0, fy = sy - y0;
      const auto *row0 = rgb + 3 * y0 * kSize;
      const auto *row1 = rgb + 3 * y1 * kSize;
      for (int c = 0; c < 3; ++c)
      {
        const float a = (1 - fx) * row0[x0 * 3 + c] + fx * row0[x1 * 3 + c];
        const float b = (1 - fx) * row1[x0 * 3 + c] + fx * row1[x1 * 3 + c];
        const int value = int(std::nearbyint((1 - fy) * a + fy * b));
        dst[(y * width + x) * 3 + 2 - c] = (value * 32768 + 127) / 255 - 16384;
      }
    }
  }
}

int column_contrast(const uint8_t *rgb, const db::Box &box, int x)
{
  const float u = x + 0.5f - box.width * 0.5f;
  const int radius = int(box.height * 0.4f);
  int low = 255, high = 0;
  for (int v = -radius; v <= radius; ++v)
  {
    const int sx = std::clamp(int(box.cx + u * box.cosine - v * box.sine + 0.5f), 0, kSize - 1);
    const int sy = std::clamp(int(box.cy + u * box.sine + v * box.cosine + 0.5f), 0, kSize - 1);
    const auto *pixel = rgb + 3 * (sy * kSize + sx);
    const int gray = (77 * pixel[0] + 150 * pixel[1] + 29 * pixel[2]) >> 8;
    low = std::min(low, gray);
    high = std::max(high, gray);
  }
  return high - low;
}

float find_gap(const uint8_t *rgb, const db::Box &box, float target)
{
  const int left = int(target - 2 * box.height);
  const int right = int(target + 2 * box.height);
  const int min_gap = std::max(2, int(std::ceil(0.12f * box.height)));
  float best = 0, best_score = -INFINITY;
  int start = left;
  for (int x = left; x <= right; ++x)
  {
    if (x < right && column_contrast(rgb, box, x) <= 32)
      continue;
    const int width = x - start;
    const float center = (start + x) * 0.5f;
    const float score = width - 0.1f * std::abs(center - target);
    if (width >= min_gap && score > best_score)
    {
      best = center;
      best_score = score;
    }
    start = x + 1;
  }
  return best;
}

void recognize_line(OcrContext &ctx, int index)
{
  const auto &box = ctx.boxes[index];
  const float aspect = box.width / box.height;
  int crop = ctx.first_crop[index];
  const int available = db::kMaxBoxes - crop - (ctx.count - index - 1);
  const int requested = aspect > 14 ? int(std::ceil(aspect / 12)) : 1;
  const int parts = std::min({requested, OcrContext::kMaxCropsPerLine, available});
  float start = 0;
  for (int i = 1; i <= parts; ++i)
  {
    const float end = i == parts ? box.width : find_gap(ctx.rgb, box, box.width * i / parts);
    if (end <= start)
      continue;
    db::Box segment = box;
    const float offset = (start + end - box.width) * 0.5f;
    segment.cx += offset * box.cosine;
    segment.cy += offset * box.sine;
    segment.width = end - start;
    prepare_line(ctx.rgb, segment, ppocr::input());
    ppocr::run(ctx.text[crop++]);
    start = end;
  }
  ctx.first_crop[index + 1] = crop;
}

uint32_t fnv1a(const int8_t *bytes, int length)
{
  uint32_t hash = 2166136261u;
  for (int i = 0; i < length; ++i)
    hash = (hash ^ static_cast<uint8_t>(bytes[i])) * 16777619u;
  return hash;
}
}

bool run_ocr(OcrContext &ctx)
{
  auto *input = model->get_input()->get_element_ptr<int8_t>();
  const int64_t start = esp_timer_get_time();
  prepare_detector(ctx.rgb, input);
  const int64_t prepared = esp_timer_get_time();
  ctx.input_hash = fnv1a(input, kPixels * 3);
  const int64_t before_det = esp_timer_get_time();
  model->run(dl::RUNTIME_MODE_MULTI_CORE);
  const int64_t after_det = esp_timer_get_time();
  const int8_t *map = model->get_output()->get_element_ptr<int8_t>();
  ctx.count = db::detect(map, ctx.boxes);
  const int64_t after_db = esp_timer_get_time();
  if (ctx.count < 0)
    return false;

  ctx.first_crop[0] = 0;
  for (int i = 0; i < ctx.count; ++i)
    recognize_line(ctx, i);
  ctx.rec_us = esp_timer_get_time() - after_db;
  ctx.prepare_us = prepared - start;
  ctx.det_us = after_det - before_det;
  ctx.db_us = after_db - after_det;
  ctx.map_hash = fnv1a(map, kPixels);
  return true;
}

extern "C" void app_main()
{
  printf("\nPP-OCRv6 Det W8A8 + Rec W16A16 | HTTP | 512x512 | MULTI_CORE\n");
  print_memory("Antes dos modelos");
  const int64_t start = esp_timer_get_time();
  static dl::Model detector(detector_model, fbs::MODEL_LOCATION_IN_FLASH_RODATA, 0,
                            dl::MEMORY_MANAGER_GREEDY, nullptr, false);
  printf("Carga DET: %" PRId64 " us\n", esp_timer_get_time() - start);
  print_memory("Apos carga DET");
  if (!detector.is_built())
  {
    printf("ERRO: falha ao construir o detector ESP-DL\n");
    return;
  }

  auto *input = detector.get_input();
  auto *output = detector.get_output();
  if (!input || !output ||
      input->get_dtype() != dl::DATA_TYPE_INT8 || output->get_dtype() != dl::DATA_TYPE_INT8 ||
      input->get_shape() != std::vector<int>{1, kSize, kSize, 3} ||
      output->get_shape() != std::vector<int>{1, kSize, kSize, 1} ||
      input->get_exponent() != -6 || output->get_exponent() != -7)
  {
    printf("ERRO: tensores incompativeis com o detector W8A8 512\n");
    return;
  }

  const auto arena = detector.get_memory_info().at("variable");
  printf("Arena DET | SRAM=%zu B | PSRAM=%zu B\n", arena.internal, arena.psram);

  size_t rec_arena = 0;
  const int64_t rec_start = esp_timer_get_time();
  if (!ppocr::initialize(rec_arena))
  {
    print_memory("Falha na carga REC");
    return;
  }
  printf("Carga REC: %" PRId64 " us | Arena REC=%zu B\n", esp_timer_get_time() - rec_start, rec_arena);
  print_memory("DET e REC residentes");

  auto *ctx = static_cast<OcrContext *>(heap_caps_calloc(1, sizeof(OcrContext), MALLOC_CAP_SPIRAM));
  if (!ctx || !db::initialize())
  {
    printf("ERRO: sem PSRAM para imagem, resultados ou DBPostProcess\n");
    print_memory("Falha na reserva");
    return;
  }
  model = &detector;
  ctx->det_arena = arena.internal + arena.psram;
  ctx->rec_arena = rec_arena;
  print_memory("Buffers OCR reservados");
  start_server(*ctx);
  print_memory("Apos inicio da rede");
}
