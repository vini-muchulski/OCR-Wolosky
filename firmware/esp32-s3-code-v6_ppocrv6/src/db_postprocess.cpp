#include "db_postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "esp_heap_caps.h"

namespace db
{
namespace
{
constexpr int kPixels = kSize * kSize;
constexpr int kQueueSize = 4096;

struct Point
{
  int x, y;
};

struct Workspace
{
  uint8_t mask[kPixels / 8];
  int queue[kQueueSize];
  int left[kSize], right[kSize];
  Point points[2 * kSize], hull[4 * kSize];

  bool take(int index)
  {
    auto &byte = mask[index / 8];
    const int bit = 1 << (index % 8);
    if (!(byte & bit))
      return false;
    byte &= ~bit;
    return true;
  }

  int component(int start)
  {
    int head = 0, tail = 0;
    queue[tail++] = start;
    const int top = start / kSize;
    int bottom = top;
    left[top] = kSize;
    right[top] = -1;
    while (head < tail)
    {
      const int index = queue[head++ % kQueueSize];
      const int x = index % kSize, y = index / kSize;
      if (y > bottom)
      {
        bottom = y;
        left[y] = kSize;
        right[y] = -1;
      }
      left[y] = std::min(left[y], x);
      right[y] = std::max(right[y], x);
      for (int row = std::max(top, y - 1); row <= std::min(kSize - 1, y + 1); ++row)
      {
        for (int col = std::max(0, x - 1); col <= std::min(kSize - 1, x + 1); ++col)
        {
          const int next = row * kSize + col;
          if (!take(next))
            continue;
          if (tail - head == kQueueSize)
            return -1;
          queue[tail++ % kQueueSize] = next;
        }
      }
    }

    int count = 0;
    for (int y = top; y <= bottom; ++y)
    {
      points[count++] = {left[y], y};
      if (right[y] != left[y])
        points[count++] = {right[y], y};
    }
    return count;
  }

  int convex_hull(int count)
  {
    int n = 0;
    for (int pass = 0; pass < 2; ++pass)
    {
      const int base = n;
      for (int j = 0; j < count; ++j)
      {
        const Point p = points[pass ? count - 1 - j : j];
        while (n >= base + 2)
        {
          const Point a = hull[n - 2], b = hull[n - 1];
          if ((b.x - a.x) * (p.y - a.y) > (b.y - a.y) * (p.x - a.x))
            break;
          --n;
        }
        hull[n++] = p;
      }
      --n;
    }
    return n;
  }
};

Workspace *work;

Box minimum_box(const Point *hull, int count)
{
  Box best{};
  float area = INFINITY;
  for (int i = 0; i < count; ++i)
  {
    const Point a = hull[i], b = hull[(i + 1) % count];
    float c = b.x - a.x, s = b.y - a.y;
    if (std::abs(s) > std::abs(c))
    {
      std::swap(c, s);
      s = -s;
    }
    const float norm = std::copysign(std::sqrt(c * c + s * s), c);
    c /= norm;
    s /= norm;
    float u0 = INFINITY, u1 = -INFINITY, v0 = INFINITY, v1 = -INFINITY;
    for (int j = 0; j < count; ++j)
    {
      const float u = hull[j].x * c + hull[j].y * s;
      const float v = hull[j].y * c - hull[j].x * s;
      u0 = std::min(u0, u);
      u1 = std::max(u1, u);
      v0 = std::min(v0, v);
      v1 = std::max(v1, v);
    }
    const float w = u1 - u0, h = v1 - v0;
    if (w * h < area)
    {
      area = w * h;
      const float u = (u0 + u1) * 0.5f, v = (v0 + v1) * 0.5f;
      best = {u * c - v * s, u * s + v * c, w, h, c, s, 0};
    }
  }
  return best;
}

float box_score(const int8_t *map, const Box &box)
{
  const float half_w = box.width * 0.5f, half_h = box.height * 0.5f;
  const float dx = half_w * box.cosine + half_h * std::abs(box.sine);
  const float dy = half_h * box.cosine + half_w * std::abs(box.sine);
  int sum = 0, count = 0;
  for (int y = std::max(0, int(box.cy - dy)); y < kSize && y <= box.cy + dy; ++y)
  {
    for (int x = std::max(0, int(box.cx - dx)); x < kSize && x <= box.cx + dx; ++x)
    {
      const float u = (x - box.cx) * box.cosine + (y - box.cy) * box.sine;
      const float v = (y - box.cy) * box.cosine - (x - box.cx) * box.sine;
      if (std::abs(u) <= half_w + 0.001f && std::abs(v) <= half_h + 0.001f)
      {
        sum += map[y * kSize + x];
        ++count;
      }
    }
  }
  return count ? sum / (128.0f * count) : 0;
}
}

bool initialize()
{
  work = static_cast<Workspace *>(heap_caps_malloc(sizeof(Workspace), MALLOC_CAP_SPIRAM));
  return work != nullptr;
}

int detect(const int8_t *map, Box (&boxes)[kMaxBoxes])
{
  std::memset(work->mask, 0, sizeof(work->mask));
  for (int i = 0; i < kPixels; ++i)
    if (map[i] >= kThreshold)
      work->mask[i / 8] |= 1 << (i % 8);

  int count = 0;
  for (int i = 0; i < kPixels; ++i)
  {
    if (!work->take(i))
      continue;
    const int points = work->component(i);
    if (points < 0)
    {
      printf("ERRO: fila de componentes cheia\n");
      return -1;
    }
    if (points < 3)
      continue;
    const int vertices = work->convex_hull(points);
    if (vertices < 3)
      continue;
    Box box = minimum_box(work->hull, vertices);
    if (std::min(box.width, box.height) < 3)
      continue;
    box.score = box_score(map, box);
    if (box.score < 0.4f)
      continue;
    const float expansion = 1.4f * box.width * box.height / (box.width + box.height);
    box.width += expansion;
    box.height += expansion;
    if (std::min(box.width, box.height) < 5)
      continue;
    if (count == kMaxBoxes)
    {
      printf("ERRO: limite de caixas excedido\n");
      return -1;
    }
    boxes[count++] = box;
  }
  std::sort(boxes, boxes + count, [](const Box &a, const Box &b) {
    return a.cy == b.cy ? a.cx < b.cx : a.cy < b.cy;
  });
  return count;
}
}
