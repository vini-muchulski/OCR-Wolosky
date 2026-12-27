#include "recognizer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "dl_model_base.hpp"

extern "C" {
extern const char ocr_model[];
extern const char ocr_vocab[][5];
}

namespace ppocr
{
static dl::Model *model;
static dl::TensorBase *in;
static dl::TensorBase *out;

bool initialize(size_t &arena_bytes)
{
  static dl::Model recognizer(ocr_model, fbs::MODEL_LOCATION_IN_FLASH_RODATA, 0,
                              dl::MEMORY_MANAGER_GREEDY, nullptr, false);
  if (!recognizer.is_built())
  {
    printf("ERRO: falha ao construir o modelo ESP-DL\n");
    return false;
  }

  in = recognizer.get_input();
  out = recognizer.get_output();
  if (!in || !out ||
      in->get_dtype() != dl::DATA_TYPE_INT16 || out->get_dtype() != dl::DATA_TYPE_INT16 ||
      in->get_shape() != std::vector<int>{1, kHeight, kWidth, 3} ||
      out->get_shape() != std::vector<int>{1, kSteps, kClasses} ||
      in->get_exponent() != -14 || out->get_exponent() != -8)
  {
    printf("ERRO: tensores incompatíveis com o PP-OCRv6 W16A16 exportado\n");
    return false;
  }

  const auto memory = recognizer.get_memory_info().at("variable");
  arena_bytes = memory.internal + memory.psram;
  model = &recognizer;
  return true;
}

int16_t *input()
{
  return in->get_element_ptr<int16_t>();
}

void run(char *text)
{
  model->run(dl::RUNTIME_MODE_MULTI_CORE);
  const int16_t *logits = out->get_element_ptr<int16_t>();
  int previous = 0;
  for (int t = 0; t < kSteps; ++t)
  {
    const int16_t *row = logits + t * kClasses;
    const int token = std::max_element(row, row + kClasses) - row;
    if (token != 0 && token != previous)
    {
      const size_t bytes = strnlen(ocr_vocab[token], 4);
      std::memcpy(text, ocr_vocab[token], bytes);
      text += bytes;
    }
    previous = token;
  }
  *text = '\0';
}
}
