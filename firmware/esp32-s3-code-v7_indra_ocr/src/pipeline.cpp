#include "pipeline.hpp"
#include "rec_mask.hpp"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include "esp_timer.h"

namespace
{
constexpr int side = 512;
constexpr int grid = 256;
constexpr int classes = 1698;

int16_t ink(int pixel)
{
  return static_cast<int16_t>(((255 - pixel) * 16384 + 127) / 255);
}

float distance_px(int16_t raw)
{
  const float z = raw / 512.0f;
  return 8 * (std::max(z, 0.0f) + std::log1p(std::exp(-std::abs(z))));
}

bool detect_lines(Pipeline &pipeline, int16_t *raw)
{
  pipeline.count = 0;
  for (int seed = 0; seed < grid * grid; ++seed)
  {
    if (raw[3 * seed] <= 0)
      continue;
    int head = -1, area = 0, left = grid, right = 0;
    float top = 0, bottom = 0;
    auto visit = [&](int index) {
      auto *pixel = raw + 3 * index;
      if (pixel[0] <= 0)
        return;
      const int x = index % grid;
      const int y = 2 * (index / grid) + 1;
      left = std::min(left, x);
      right = std::max(right, x + 1);
      top += y - distance_px(pixel[1]);
      bottom += y + distance_px(pixel[2]);
      ++area;
      pixel[0] = 0;
      pixel[1] = static_cast<int16_t>(head);
      pixel[2] = head < 0;
      head = index;
    };
    visit(seed);
    while (head >= 0)
    {
      const int i = head;
      head = raw[3 * i + 2] ? -1 : static_cast<uint16_t>(raw[3 * i + 1]);
      if (i % grid) visit(i - 1);
      if (i % grid != grid - 1) visit(i + 1);
      if (i >= grid) visit(i - grid);
      if (i < grid * (grid - 1)) visit(i + grid);
    }
    if (area < 2)
      continue;
    if (pipeline.count == int(std::size(pipeline.lines)))
      return false;
    top /= area;
    bottom /= area;
    const float extra = 0.15f * std::max(1.0f, bottom - top);
    pipeline.lines[pipeline.count++] = {std::max(0.0f, 2 * left - extra), std::max(0.0f, top),
                                        std::min(512.0f, 2 * right + extra), std::min(512.0f, bottom), 0, {}};
  }
  auto *lines = pipeline.lines;
  std::sort(lines, lines + pipeline.count, [](const Line &a, const Line &b) {
    return a.y0 + a.y1 < b.y0 + b.y1;
  });
  for (int start = 0; start < pipeline.count;)
  {
    int end = start + 1;
    while (end < pipeline.count && lines[end].y0 + lines[end].y1 < 2 * lines[start].y1)
      ++end;
    std::sort(lines + start, lines + end, [](const Line &a, const Line &b) { return a.x0 < b.x0; });
    start = end;
  }
  return true;
}

bool dark_line(const uint8_t *gray, const Line &line)
{
  int hist[256]{};
  int n = 0;
  for (int y = int(line.y0); y <= int(line.y1) && y < side; ++y)
    for (int x = int(line.x0); x <= int(line.x1) && x < side; ++x)
    {
      ++hist[gray[y * side + x]];
      ++n;
    }
  if (!n)
    return false;
  auto percentile = [&](float q) {
    float rank = q * (n - 1);
    int lo = 0;
    while (lo < 255 && rank >= hist[lo])
      rank -= hist[lo++];
    int hi = lo;
    if (rank > hist[lo] - 1)
    {
      while (hi < 255 && !hist[++hi]) {}
    }
    return lo + (hi - lo) * (rank - std::floor(rank));
  };
  const float median = percentile(0.5f);
  return percentile(0.98f) - median > 2 * (median - percentile(0.02f)) + 8;
}

int prepare_line(dl::Model &rec, const uint8_t *gray, const Line &line)
{
  const float h = std::max(1.0f, line.y1 - line.y0);
  const int x0 = std::floor(line.x0 - 0.3f * h);
  const int y0 = std::floor(line.y0 - 1.6f * h);
  const int w = int(std::ceil(line.x1 + 0.3f * h)) - x0;
  const int height = int(std::ceil(line.y1 + 1.6f * h)) - y0;
  const int width = std::clamp(int(std::nearbyint(w * 96.0 / height)), 8, 640);
  const bool dark = dark_line(gray, line);
  const auto pixel = [&](int x, int y) {
    x = x0 + std::clamp(x, 0, w - 1);
    y = y0 + std::clamp(y, 0, height - 1);
    if (x < 0 || y < 0 || x >= side || y >= side)
      return 255;
    int value = gray[y * side + x];
    return dark ? 255 - value : value;
  };
  auto *dst = rec.get_input("x")->get_element_ptr<int16_t>();
  std::fill_n(dst, 96 * 640, 0);
  const float dx = float(w) / width, dy = float(height) / 96;
  for (int y = 0; y < 96; ++y)
    for (int x = 0; x < width; ++x)
    {
      float value = 0;
      if (height > 96 && dx >= 1)
      {
        const float l = x * dx, r = (x + 1) * dx, t = y * dy, b = (y + 1) * dy;
        for (int j = int(t); j < b; ++j)
          for (int i = int(l); i < r; ++i)
            value += pixel(i, j) * (std::min(r, i + 1.f) - std::max(l, float(i))) *
                     (std::min(b, j + 1.f) - std::max(t, float(j)));
        value /= dx * dy;
      }
      else
      {
        const float u = (x + 0.5f) * dx - 0.5f, v = (y + 0.5f) * dy - 0.5f;
        const int i = std::floor(u), j = std::floor(v);
        const float a = u - i, b = v - j;
        value = (1 - b) * ((1 - a) * pixel(i, j) + a * pixel(i + 1, j)) +
                b * ((1 - a) * pixel(i, j + 1) + a * pixel(i + 1, j + 1));
      }
      dst[640 * y + x] = ink(std::clamp(int(std::nearbyint(value)), 0, 255));
    }
  const int steps = (width + 3) / 4;
  auto *mask = rec.get_input("mask")->get_element_ptr<int16_t>();
  std::fill_n(mask, steps, 16384);
  std::fill(mask + steps, mask + 160, 0);
  return steps;
}
}

void decode_ctc(Line &line, const char *vocab, const int16_t *logits, int steps)
{
  const auto *offsets = reinterpret_cast<const uint16_t *>(vocab);
  const auto *tokens = vocab + classes * sizeof(uint16_t);
  int last = 0, count = 0;
  float confidence = 0;
  line.text.clear();
  for (int t = 0; t < steps; ++t, logits += classes)
  {
    const int id = std::max_element(logits, logits + classes) - logits;
    if (id && id != last)
    {
      float sum = 0;
      for (int c = 0; c < classes; ++c)
        sum += std::exp((logits[c] - logits[id]) * 0.5f);
      confidence += 1 / sum;
      ++count;
      line.text += tokens + offsets[id];
    }
    last = id;
  }
  line.confidence = count ? confidence / count : 0;
  if (line.confidence < 0.5f)
    line.text.clear();
}

bool Pipeline::run(const uint8_t *gray)
{
  const int64_t start = esp_timer_get_time();
  auto *input = det.get_input("x")->get_element_ptr<int16_t>();
  for (int i = 0; i < side * side; ++i)
    input[i] = ink(gray[i]);
  const int64_t before_det = esp_timer_get_time();
  det.run(dl::RUNTIME_MODE_MULTI_CORE);
  det_us = esp_timer_get_time() - before_det;
  if (!detect_lines(*this, det.get_output("raw")->get_element_ptr<int16_t>()))
  {
    printf("ERRO: mais de 64 regioes\n");
    return false;
  }
  if (gray == http_frame)
  {
    std::memcpy(input, gray, frame_bytes);
    gray = reinterpret_cast<const uint8_t *>(input);
  }
  rec_us = 0;
  for (int i = 0; i < count; ++i)
  {
    const int steps = prepare_line(rec, gray, lines[i]);
    indra::valid_steps = steps;
    const int64_t before_rec = esp_timer_get_time();
    rec.run(dl::RUNTIME_MODE_MULTI_CORE);
    rec_us += esp_timer_get_time() - before_rec;
    decode_ctc(lines[i], vocab, rec.get_output("logits")->get_element_ptr<int16_t>(), steps);
  }
  total_us = esp_timer_get_time() - start;
  printf("OCR | linhas=%d | DET=%" PRId64 " us | REC=%" PRId64 " us | total=%" PRId64 " us\n",
         count, det_us, rec_us, total_us);
  for (int i = 0; i < count; ++i)
    printf("L%02d (%.3f): %s\n", i + 1, lines[i].confidence, lines[i].text.c_str());
  return true;
}
