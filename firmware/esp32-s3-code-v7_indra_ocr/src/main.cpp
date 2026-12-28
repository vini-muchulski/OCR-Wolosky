#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdio>
#include <map>
#include <string>

#include "dl_model_base.hpp"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "pipeline.hpp"
#include "rec_mask.hpp"
#include "det_resize.hpp"

extern "C" const char indra_model[];
extern "C" const int16_t indra_test[];
extern "C" const uint32_t indra_test_size;
extern "C" const char indra_rec[];
extern "C" const char indra_extra[];
extern "C" const uint32_t indra_extra_size;

namespace
{
void print_memory(const char *stage)
{
  constexpr auto internal = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
  constexpr auto psram = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
  printf("%s | SRAM livre/min=%zu/%zu B | PSRAM livre/min=%zu/%zu B | maior bloco PSRAM=%zu B\n",
         stage, heap_caps_get_free_size(internal), heap_caps_get_minimum_free_size(internal),
         heap_caps_get_free_size(psram), heap_caps_get_minimum_free_size(psram),
         heap_caps_get_largest_free_block(psram));
}

void print_tensors(const char *label, const std::map<std::string, dl::TensorBase *> &tensors)
{
  for (const auto &[name, tensor] : tensors)
  {
    const auto dtype = tensor->get_dtype();
    const char *type = dtype == dl::DATA_TYPE_INT8 ? "INT8" : dtype == dl::DATA_TYPE_INT16 ? "INT16" : "outro";
    printf("%s %s | %s | shape", label, name.c_str(), type);
    for (int dim : tensor->get_shape())
      printf(" %d", dim);
    printf(" | expoente=%d\n", tensor->get_exponent());
  }
}

bool matches(dl::TensorBase *tensor, const std::vector<int> &shape, int exponent)
{
  return tensor && tensor->get_dtype() == dl::DATA_TYPE_INT16 &&
         tensor->get_shape() == shape && tensor->get_exponent() == exponent;
}

void compare(const int16_t *actual, const int16_t *expected, int count, int steps)
{
  int different = 0, maximum = 0;
  int64_t sum = 0;
  for (int i = 0; i < count; ++i)
  {
    const int delta = std::abs(int(actual[i]) - int(expected[i]));
    different += delta != 0;
    maximum = std::max(maximum, delta);
    sum += delta;
  }
  printf("INT16 | diferentes=%d/%d | MAE=%.6f | max=%d\n", different, count, double(sum) / count, maximum);
  if (steps)
  {
    int errors = 0, blanks = 0, expected_blanks = 0;
    for (int i = 0; i < steps; ++i)
    {
      const auto *a = actual + i * 1698;
      const auto *b = expected + i * 1698;
      const int id = std::max_element(a, a + 1698) - a;
      const int ref = std::max_element(b, b + 1698) - b;
      errors += id != ref;
      blanks += id == 0;
      expected_blanks += ref == 0;
    }
    printf("REC | argmax divergente=%d/%d | blank ESP32=%d ESP-PPQ=%d\n", errors, steps, blanks, expected_blanks);
  }
}

struct Probe
{
  char name[16];
  int32_t exponent, count;
  int16_t expected[512];
};
static_assert(sizeof(Probe) == 1048);

uint32_t probe_bytes()
{
  uint32_t bytes;
  std::memcpy(&bytes, indra_extra + 12, sizeof(bytes));
  return bytes;
}

void print_reading(const int16_t *actual, const int16_t *reference, int steps)
{
  const char *vocab = indra_extra + 16 + probe_bytes();
  Line a{}, b{};
  decode_ctc(a, vocab, actual, steps);
  decode_ctc(b, vocab, reference, steps);
  printf("REC | ESP-PPQ='%s' (%.4f) | ESP32-S3='%s' (%.4f) | texto igual=%s\n",
         b.text.c_str(), b.confidence, a.text.c_str(), a.confidence, a.text == b.text ? "SIM" : "NAO");
}

void trace_model(dl::Model &model, bool rec)
{
  auto *x = model.get_input("x");
  dl::TensorBase input(x->get_shape(), indra_test, -14, dl::DATA_TYPE_INT16, false);
  std::map<std::string, dl::TensorBase *> inputs{{"x", &input}};
  const auto *mask_data = indra_test + x->get_size();
  dl::TensorBase mask({1, 1, 160}, mask_data, -14, dl::DATA_TYPE_INT16, false);
  if (rec)
    inputs.emplace("mask", &mask);
  const auto *expected = mask_data + (rec ? 160 : 0);
  const int steps = rec ? std::count(mask_data, expected, 16384) : 0;
  indra::valid_steps = steps;
  auto *out = model.get_output(rec ? "logits" : "raw");
  model.run(inputs, dl::RUNTIME_MODE_SINGLE_CORE);
  printf("%s SINGLE_CORE | ", rec ? "REC" : "DET");
  compare(out->get_element_ptr<int16_t>(), expected, out->get_size(), steps);
  if (rec)
    print_reading(out->get_element_ptr<int16_t>(), expected, steps);
  for (size_t pos = 16; pos + sizeof(Probe) <= 16 + probe_bytes(); pos += sizeof(Probe))
  {
    const auto &probe = *reinterpret_cast<const Probe *>(indra_extra + pos);
    auto *tensor = model.get_intermediate(probe.name);
    if (!tensor || tensor->get_size() != probe.count || tensor->get_exponent() != probe.exponent ||
        tensor->get_dtype() != dl::DATA_TYPE_INT16)
    {
      printf("Sonda %s indisponivel ou incompativel\n", probe.name);
      continue;
    }
    dl::TensorBase capture(tensor->get_shape(), nullptr, probe.exponent, dl::DATA_TYPE_INT16, true,
                           MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    auto *data = capture.get_element_ptr<int16_t>();
    if (!data)
    {
      printf("Sem PSRAM para %s\n", probe.name);
      continue;
    }
    model.run(inputs, dl::RUNTIME_MODE_MULTI_CORE, {{probe.name, &capture}});
    if (rec && std::strcmp(probe.name, "_1c8") == 0 && probe.count == 56 * 160)
    {
      int nonzero = 0;
      for (int c = 0; c < 56; ++c)
        for (int t = steps; t < 160; ++t)
          nonzero += data[c * 160 + t] != 0;
      printf("REC _1c8 | padding nao nulo=%d/%d\n", nonzero, 56 * (160 - steps));
    }
    int16_t sample[512];
    for (int i = 0; i < 512; ++i)
      sample[i] = data[(i * 7919 + 17) % probe.count];
    printf("%s MULTI_CORE %s exp=%d | ", rec ? "REC" : "DET", probe.name, int(probe.exponent));
    compare(sample, probe.expected, 512, 0);
  }
}

bool valid_model(dl::Model &model, bool rec)
{
  auto *x = model.get_input("x");
  if (rec)
    return matches(x, {1, 1, 96, 640}, -14) && matches(model.get_input("mask"), {1, 1, 160}, -14) &&
           matches(model.get_output("logits"), {1, 160, 1698}, -1);
  return matches(x, {1, 512, 512, 1}, -14) && matches(model.get_output("raw"), {1, 256, 256, 3}, -9);
}

void benchmark(dl::Model &model, const int16_t *fixture, size_t bytes)
{
  const bool rec = model.get_inputs().count("mask") != 0;
  auto *x = model.get_input("x");
  auto *mask = rec ? model.get_input("mask") : nullptr;
  auto *out = model.get_output(rec ? "logits" : "raw");
  if (!valid_model(model, rec) || bytes != size_t(x->get_bytes() + (rec ? mask->get_bytes() : 0) + out->get_bytes()))
  {
    printf("ERRO: modelo e referencia W16A16 incompativeis\n");
    return;
  }

  const auto *mask_data = fixture + x->get_size();
  const auto *expected = mask_data + (rec ? mask->get_size() : 0);
  const int steps = rec ? std::count(mask_data, expected, 16384) : 0;
  indra::valid_steps = steps;
  printf("%s W16A16 | email.jpeg | MULTI_CORE\n", rec ? "REC L01" : "DET");
  int64_t total = 0;
  for (int i = 1; i <= 4; ++i)
  {
    std::memcpy(x->get_element_ptr(), fixture, x->get_bytes());
    if (rec)
      std::memcpy(mask->get_element_ptr(), mask_data, mask->get_bytes());
    const int64_t start = esp_timer_get_time();
    model.run(dl::RUNTIME_MODE_MULTI_CORE);
    const int64_t elapsed = esp_timer_get_time() - start;
    if (i > 1)
      total += elapsed;
    printf("Inferencia %d: %" PRId64 " us\n", i, elapsed);
    print_memory("Apos inferencia");
    compare(out->get_element_ptr<int16_t>(), expected, out->get_size(), steps);
  }
  printf("Media sem aquecimento (3 execucoes): %" PRId64 " us\n", total / 3);
  if (rec && indra_extra_size > 16 + probe_bytes())
    print_reading(out->get_element_ptr<int16_t>(), expected, steps);
}
}

extern "C" void app_main()
{
  const std::string mode(indra_extra);
  if (indra_extra_size < 16 || probe_bytes() > indra_extra_size - 16 || probe_bytes() % sizeof(Probe))
  {
    printf("ERRO: regenere a referencia com prepare_model.py\n");
    return;
  }
  printf("\nIndra Tiny | ESP32-S3 | %s\n", mode.c_str());
  print_memory("Antes da carga");
  indra::register_mask_ops();
  indra::register_detector_resize();
  const int64_t start = esp_timer_get_time();
  static dl::Model model(indra_model, fbs::MODEL_LOCATION_IN_FLASH_RODATA, 0,
                         dl::MEMORY_MANAGER_GREEDY, nullptr, true);
  printf("Carga: %" PRId64 " us\n", esp_timer_get_time() - start);
  print_memory("Apos carga");
  if (indra::resize_ops)
    printf("DET | Resize INT16 2x=%d\n", indra::resize_ops);
  if (indra::mask_ops)
    printf("REC | Mul com mascara explicita=%d\n", indra::mask_ops);
  indra::transposed_masks.clear();
  if (!model.is_built())
  {
    printf("ERRO: falha ao construir o modelo ESP-DL\n");
    return;
  }

  const auto arena = model.get_memory_info().at("variable");
  printf("Arena ESP-DL | SRAM=%zu B | PSRAM=%zu B\n", arena.internal, arena.psram);
  print_tensors("Entrada", model.get_inputs());
  print_tensors("Saida", model.get_outputs());
  if (mode == "test" || mode == "trace")
  {
    benchmark(model, indra_test, indra_test_size);
    const bool is_rec = model.get_inputs().count("mask") != 0;
    if (mode == "trace" && valid_model(model, is_rec) && indra_test_size == (is_rec ? 666560u : 917504u))
      trace_model(model, is_rec);
    return;
  }
  if (mode != "resident" && mode != "offline" && mode != "http")
    return;

  const auto rec_start = esp_timer_get_time();
  static dl::Model rec(indra_rec, fbs::MODEL_LOCATION_IN_FLASH_RODATA, 0,
                       dl::MEMORY_MANAGER_GREEDY, nullptr, true);
  printf("Carga REC: %" PRId64 " us\n", esp_timer_get_time() - rec_start);
  print_memory("Apos carga REC");
  printf("REC | Mul com mascara explicita=%d\n", indra::mask_ops);
  indra::transposed_masks.clear();
  if (!rec.is_built() || !valid_model(model, false) || !valid_model(rec, true))
  {
    printf("ERRO: carga ou contrato DET + REC W16A16\n");
    return;
  }
  printf("Arena REC | PSRAM=%zu B\n", rec.get_memory_info().at("variable").psram);
  if (mode == "resident")
  {
    constexpr size_t det_bytes = (512 * 512 + 256 * 256 * 3) * sizeof(int16_t);
    if (indra_test_size > det_bytes)
    {
      benchmark(model, indra_test, det_bytes);
      benchmark(rec, indra_test + det_bytes / sizeof(int16_t), indra_test_size - det_bytes);
    }
    return;
  }
  static Pipeline pipeline{model, rec, indra_extra + 16};
  if (mode == "offline" && indra_test_size == 512 * 512)
  {
    pipeline.run(reinterpret_cast<const uint8_t *>(indra_test));
    print_memory("Apos OCR");
  }
  else if (mode == "http")
  {
    start_server(pipeline);
    print_memory("Apos inicio da rede");
  }
}
