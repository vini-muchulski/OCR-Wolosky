#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "recognizer.hpp"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_netif.h"
#include "esp_nn_multicore.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/task.h"
#include "nvs_flash.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

const char *ssid = "internet_Vini";
const char *password = "diversao";
const int serverPort = 80;

extern "C" {
extern const uint8_t yunet_model[];
extern const uint32_t yunet_model_bytes;
extern const uint32_t ocr_model_bytes;
}

constexpr const char *kAppName = "OCR-Wolosky YuNet-N INT8 + PP-OCRv6 W16A16";

constexpr int kDetInputWidth = 640;
constexpr int kDetInputHeight = 640;
constexpr int kDetInputChannels = 3;
constexpr size_t kDetImageSize = kDetInputWidth * kDetInputHeight * kDetInputChannels;
constexpr int kDetNumCandidates = 8400;
constexpr int kDetPreNmsTopK = 1000;
constexpr int kDetMaxDetections = 256;
constexpr float kDetConfThreshold = 0.25f;
constexpr float kDetNmsThreshold = 0.35f;
constexpr size_t kDetArenaSize = 3424 * 1024;
constexpr size_t kMaxWordBytes = ppocr::kSteps * 4 + 1;

struct Detection
{
  float x1;
  float y1;
  float x2;
  float y2;
  float score;
};

struct DetectorTensors
{
  TfLiteTensor *input;
  TfLiteTensor *cls[3];
  TfLiteTensor *bbox[3];
  TfLiteTensor *obj[3];
};

struct AppContext
{
  uint8_t *image_buffer;
  tflite::MicroInterpreter *detector;
  DetectorTensors tensors;
  Detection *candidates;
  int *order;
  uint8_t *suppressed;
  Detection *detections;
  char *word_texts;
  int16_t rec_lut[256];
  float det_input_scale;
  int32_t det_input_zero_point;
  size_t det_arena_used;
  size_t rec_arena_used;
  bool initialized;
};

struct InferenceResult
{
  bool success = false;
  char error_message[128] = {0};
  size_t detections_count = 0;
  uint32_t input_hash = 0;
  uint32_t cls_hash = 0;
  uint32_t bbox_hash = 0;
  uint32_t obj_hash = 0;
  int64_t det_load_us = 0;
  int64_t input_copy_us = 0;
  int64_t det_inference_us = 0;
  int64_t det_postprocess_us = 0;
  int64_t rec_load_us = 0;
  int64_t rec_inference_us = 0;
  int64_t total_processing_us = 0;
  size_t internal_after = 0;
  size_t psram_after = 0;
};

static AppContext app_ctx = {};
static tflite::MicroMutableOpResolver<8> op_resolver;
static bool op_resolver_ready = false;
static EventGroupHandle_t s_wifi_event_group;
static char g_escaped_text[kMaxWordBytes * 6 + 1];
static char g_chunk_buf[kMaxWordBytes * 6 + 256];

#define WIFI_CONNECTED_BIT BIT0
#define WIFI_FAIL_BIT BIT1

static uint32_t fnv1a_32(const void *data, size_t size, uint32_t hash = 2166136261u)
{
  const uint8_t *bytes = static_cast<const uint8_t *>(data);
  for (size_t i = 0; i < size; ++i)
  {
    hash ^= bytes[i];
    hash *= 16777619u;
  }
  return hash;
}

static void set_error(InferenceResult &result, const char *msg)
{
  snprintf(result.error_message, sizeof(result.error_message), "%s", msg);
  result.success = false;
}

static void *allocate_psram(size_t size)
{
  void *ptr = heap_caps_malloc(size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!ptr)
  {
    ptr = malloc(size);
  }
  return ptr;
}

static void *allocate_arena(size_t size)
{
  void *ptr = heap_caps_aligned_alloc(16, size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!ptr)
  {
    ptr = heap_caps_aligned_alloc(16, size, MALLOC_CAP_8BIT);
  }
  return ptr;
}

static void wifi_event_handler(void *arg, esp_event_base_t event_base,
                               int32_t event_id, void *event_data)
{
  if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START)
  {
    esp_wifi_connect();
  }
  else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED)
  {
    printf("WiFi desconectado - tentando reconectar...\n");
    esp_wifi_connect();
  }
  else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP)
  {
    ip_event_got_ip_t *event = static_cast<ip_event_got_ip_t *>(event_data);
    printf("WiFi conectado! IP: " IPSTR " Porta: %d\n",
           IP2STR(&event->ip_info.ip), serverPort);
    xEventGroupSetBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
  }
}

static bool connect_wifi()
{
  printf("=== Conectando ao WiFi ===\n");
  printf("SSID: %s\n", ssid);

  ESP_ERROR_CHECK(esp_netif_init());
  ESP_ERROR_CHECK(esp_event_loop_create_default());
  esp_netif_create_default_wifi_sta();

  wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
  ESP_ERROR_CHECK(esp_wifi_init(&cfg));

  esp_event_handler_instance_t instance_any_id;
  esp_event_handler_instance_t instance_got_ip;
  ESP_ERROR_CHECK(esp_event_handler_instance_register(
      WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, &instance_any_id));
  ESP_ERROR_CHECK(esp_event_handler_instance_register(
      IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, &instance_got_ip));

  wifi_config_t wifi_config = {};
  strncpy(reinterpret_cast<char *>(wifi_config.sta.ssid), ssid, sizeof(wifi_config.sta.ssid));
  strncpy(reinterpret_cast<char *>(wifi_config.sta.password), password, sizeof(wifi_config.sta.password));
  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
  ESP_ERROR_CHECK(esp_wifi_start());

  EventBits_t bits = xEventGroupWaitBits(s_wifi_event_group,
                                         WIFI_CONNECTED_BIT | WIFI_FAIL_BIT,
                                         pdFALSE, pdFALSE, pdMS_TO_TICKS(30000));
  if (bits & WIFI_CONNECTED_BIT)
  {
    return true;
  }
  printf("Falha na conexão WiFi (timeout)\n");
  return false;
}

static void print_mem_telemetry()
{
  printf("Free heap (geral): %u bytes\n",
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_8BIT)));
  printf("Free PSRAM: %u bytes\n",
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
  printf("Free INTERNAL: %u bytes\n",
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
  printf("Largest PSRAM block: %u bytes\n",
         static_cast<unsigned>(heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM)));
}

static bool init_op_resolver()
{
  if (op_resolver_ready)
  {
    return true;
  }
  if (op_resolver.AddConv2D() != kTfLiteOk ||
      op_resolver.AddDepthwiseConv2D() != kTfLiteOk ||
      op_resolver.AddPad() != kTfLiteOk ||
      op_resolver.AddMaxPool2D() != kTfLiteOk ||
      op_resolver.AddResizeNearestNeighbor() != kTfLiteOk ||
      op_resolver.AddAdd() != kTfLiteOk ||
      op_resolver.AddMean() != kTfLiteOk ||
      op_resolver.AddReshape() != kTfLiteOk)
  {
    printf("ERRO: Falha ao registrar operadores TFLM\n");
    return false;
  }
  op_resolver_ready = true;
  return true;
}

static bool validate_detector_tensors(tflite::MicroInterpreter &interpreter, DetectorTensors &tensors)
{
  TfLiteTensor *in = interpreter.input(0);
  if (!in || !in->dims || in->dims->size != 4 || in->type != kTfLiteInt8)
  {
    printf("ERRO: Tensor de entrada do detector inválido\n");
    return false;
  }
  if (in->dims->data[0] != 1 ||
      in->dims->data[1] != kDetInputHeight ||
      in->dims->data[2] != kDetInputWidth ||
      in->dims->data[3] != kDetInputChannels ||
      in->bytes != kDetImageSize)
  {
    printf("ERRO: Shape de entrada do detector incompatível\n");
    return false;
  }
  if (std::fabs(in->params.scale - (1.0f / 255.0f)) > 1e-6f ||
      in->params.zero_point != -128 ||
      interpreter.outputs_size() != 9)
  {
    printf("ERRO: Quantização ou saídas do detector incompatíveis\n");
    return false;
  }

  tensors.input = in;
  const int output_indices[3][3] = {{2, 1, 5}, {8, 0, 7}, {3, 6, 4}};
  for (int level = 0; level < 3; ++level)
  {
    TfLiteTensor **slots[3] = {&tensors.cls[level], &tensors.bbox[level], &tensors.obj[level]};
    const int stride = 8 << level;
    const int h = kDetInputHeight / stride;
    const int w = kDetInputWidth / stride;
    for (int kind = 0; kind < 3; ++kind)
    {
      TfLiteTensor *out = interpreter.output(output_indices[kind][level]);
      const int ch = (kind == 1) ? 4 : 1;
      if (!out || !out->dims || out->type != kTfLiteInt8 ||
          out->dims->size != 4 || out->dims->data[0] != 1 ||
          out->dims->data[1] != h || out->dims->data[2] != w ||
          out->dims->data[3] != ch ||
          out->bytes != static_cast<size_t>(h * w * ch) ||
          !std::isfinite(out->params.scale) || out->params.scale <= 0.0f)
      {
        printf("ERRO: Saída do detector inválida (level=%d kind=%d)\n", level, kind);
        return false;
      }
      *slots[kind] = out;
    }
  }
  return true;
}

static bool init_detector(uint8_t *arena, uint8_t *weights)
{
  memcpy(weights, yunet_model, yunet_model_bytes);
  const tflite::Model *model = tflite::GetModel(weights);
  if (!model || model->version() != TFLITE_SCHEMA_VERSION)
  {
    printf("ERRO: FlatBuffer do detector inválido\n");
    return false;
  }

  static tflite::MicroInterpreter interpreter(model, op_resolver, arena, kDetArenaSize);
  interpreter.SetModelBuffer(weights, yunet_model_bytes);
  if (interpreter.AllocateTensors() != kTfLiteOk)
  {
    printf("ERRO: AllocateTensors do detector falhou (arena=%u B)\n",
           static_cast<unsigned>(kDetArenaSize));
    return false;
  }

  DetectorTensors &tensors = app_ctx.tensors;
  if (!validate_detector_tensors(interpreter, tensors))
  {
    return false;
  }

  app_ctx.detector = &interpreter;
  app_ctx.det_arena_used = interpreter.arena_used_bytes();
  app_ctx.det_input_scale = tensors.input->params.scale;
  app_ctx.det_input_zero_point = tensors.input->params.zero_point;
  printf("Detector validado | modelo=%u B | arena=%u/%u B\n",
         static_cast<unsigned>(yunet_model_bytes),
         static_cast<unsigned>(app_ctx.det_arena_used),
         static_cast<unsigned>(kDetArenaSize));
  return true;
}

static bool initialize_app()
{
  printf("=== Inicializando %s ===\n", kAppName);

  if (!init_op_resolver())
  {
    return false;
  }

  auto *arena = static_cast<uint8_t *>(allocate_arena(kDetArenaSize));
  app_ctx.image_buffer = static_cast<uint8_t *>(allocate_psram(kDetImageSize));
  auto *weights = static_cast<uint8_t *>(allocate_arena(yunet_model_bytes));
  app_ctx.candidates = static_cast<Detection *>(
      allocate_psram(kDetNumCandidates * sizeof(Detection)));
  app_ctx.order = static_cast<int *>(allocate_psram(kDetNumCandidates * sizeof(int)));
  app_ctx.suppressed = static_cast<uint8_t *>(allocate_psram(kDetNumCandidates));
  app_ctx.detections = static_cast<Detection *>(
      allocate_psram(kDetMaxDetections * sizeof(Detection)));
  app_ctx.word_texts = static_cast<char *>(
      allocate_psram(kDetMaxDetections * kMaxWordBytes));
  if (!app_ctx.image_buffer || !arena || !weights ||
      !app_ctx.candidates || !app_ctx.order || !app_ctx.suppressed ||
      !app_ctx.detections || !app_ctx.word_texts)
  {
    printf("ERRO: Falha ao alocar buffers permanentes em PSRAM\n");
    return false;
  }

  if (!init_detector(arena, weights) || !ppocr::initialize(app_ctx.rec_arena_used))
  {
    return false;
  }
  for (int i = 0; i < 256; ++i)
  {
    app_ctx.rec_lut[i] = static_cast<int16_t>((i * 32768 + 127) / 255 - 16384);
  }

  app_ctx.initialized = true;
  printf("=== Inicialização concluída ===\n");
  print_mem_telemetry();
  return true;
}

static inline float tensor_value(const TfLiteTensor *tensor, int index)
{
  return (static_cast<int>(tensor->data.int8[index]) - tensor->params.zero_point) * tensor->params.scale;
}

static inline float clamped_sigmoid(float x)
{
  const float c = std::max(-60.0f, std::min(60.0f, x));
  return 1.0f / (1.0f + std::exp(-c));
}

static float box_iou(const Detection &a, const Detection &b)
{
  const float w = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
  const float h = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
  const float inter = w * h;
  const float total = (a.x2 - a.x1) * (a.y2 - a.y1) +
                      (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return total > 0.0f ? inter / total : 0.0f;
}

static bool postprocess_detections(const DetectorTensors &tensors, size_t *out_count)
{
  Detection *candidates = app_ctx.candidates;
  int *order = app_ctx.order;
  uint8_t *suppressed = app_ctx.suppressed;

  int count = 0;
  for (int level = 0; level < 3; ++level)
  {
    const int stride = 8 << level;
    const int width = kDetInputWidth / stride;
    const int height = kDetInputHeight / stride;
    const int cells = width * height;
    for (int i = 0; i < cells; ++i)
    {
      const float cls = tensor_value(tensors.cls[level], i);
      const float obj = tensor_value(tensors.obj[level], i);
      const float score = clamped_sigmoid(cls) * clamped_sigmoid(obj);
      if (score < kDetConfThreshold)
      {
        continue;
      }
      const TfLiteTensor *bbox = tensors.bbox[level];
      const float cx = (static_cast<float>(i % width) + tensor_value(bbox, i * 4)) * stride;
      const float cy = (static_cast<float>(i / width) + tensor_value(bbox, i * 4 + 1)) * stride;
      const float bw = std::exp(std::max(-20.0f, std::min(20.0f, tensor_value(bbox, i * 4 + 2)))) * stride;
      const float bh = std::exp(std::max(-20.0f, std::min(20.0f, tensor_value(bbox, i * 4 + 3)))) * stride;
      Detection box = {
          std::max(0.0f, std::min(static_cast<float>(kDetInputWidth), cx - bw * 0.5f)),
          std::max(0.0f, std::min(static_cast<float>(kDetInputHeight), cy - bh * 0.5f)),
          std::max(0.0f, std::min(static_cast<float>(kDetInputWidth), cx + bw * 0.5f)),
          std::max(0.0f, std::min(static_cast<float>(kDetInputHeight), cy + bh * 0.5f)),
          score};
      if (box.x2 <= box.x1 || box.y2 <= box.y1)
      {
        continue;
      }
      candidates[count] = box;
      order[count] = count;
      ++count;
    }
  }

  std::sort(order, order + count, [candidates](int a, int b) {
    const float sa = candidates[a].score;
    const float sb = candidates[b].score;
    return sa == sb ? a < b : sa > sb;
  });

  count = std::min(count, kDetPreNmsTopK);
  memset(suppressed, 0, kDetNumCandidates);
  size_t kept = 0;
  for (int i = 0; i < count && kept < kDetMaxDetections; ++i)
  {
    const int idx = order[i];
    if (suppressed[idx])
    {
      continue;
    }
    const Detection &box = candidates[idx];
    app_ctx.detections[kept++] = box;
    for (int j = i + 1; j < count; ++j)
    {
      const int other = order[j];
      if (!suppressed[other] && box_iou(box, candidates[other]) > kDetNmsThreshold)
      {
        suppressed[other] = 1;
      }
    }
  }

  *out_count = kept;
  return true;
}

static int half_gap(float gap)
{
  return std::max(0, static_cast<int>(gap * 0.5f));
}

static void prepare_word_input(const uint8_t *image_rgb, const Detection &box, size_t count, int16_t *dst)
{
  constexpr int rec_h = ppocr::kHeight;
  constexpr int rec_w = ppocr::kWidth;
  std::fill_n(dst, rec_h * rec_w * 3, 0);

  const int x1 = static_cast<int>(std::floor(box.x1));
  const int y1 = static_cast<int>(std::floor(box.y1));
  const int x2 = static_cast<int>(std::ceil(box.x2));
  const int y2 = static_cast<int>(std::ceil(box.y2));
  const int pad_x = static_cast<int>(std::round((y2 - y1) * 0.15f));
  const int pad_y = static_cast<int>(std::round((y2 - y1) * 0.05f));
  int left = std::max(0, x1 - pad_x);
  int right = std::min(kDetInputWidth, x2 + pad_x);
  int top = std::max(0, y1 - pad_y);
  int bottom = std::min(kDetInputHeight, y2 + pad_y);

  for (size_t i = 0; i < count; ++i)
  {
    const Detection &other = app_ctx.detections[i];
    if (other.y1 >= y2 || other.y2 <= y1)
    {
      continue;
    }
    if (other.x1 < x1)
    {
      left = std::max(left, x1 - half_gap(x1 - other.x2));
    }
    if (other.x2 > x2)
    {
      right = std::min(right, x2 + half_gap(other.x1 - x2));
    }
  }

  for (size_t i = 0; i < count; ++i)
  {
    const Detection &other = app_ctx.detections[i];
    if (other.x1 >= right || other.x2 <= left)
    {
      continue;
    }
    if (other.y1 < y1)
    {
      top = std::max(top, y1 - half_gap(y1 - other.y2));
    }
    if (other.y2 > y2)
    {
      bottom = std::min(bottom, y2 + half_gap(other.y1 - y2));
    }
  }

  const int crop_w = right - left;
  const int crop_h = bottom - top;

  const int rw = std::min(rec_w, (crop_w * rec_h + crop_h - 1) / crop_h);

  const float scale_x = static_cast<float>(crop_w) / static_cast<float>(rw);
  const float scale_y = static_cast<float>(crop_h) / static_cast<float>(rec_h);

  for (int dy = 0; dy < rec_h; ++dy)
  {
    const float sy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
    const float sy_clamped = std::max(0.0f, std::min(static_cast<float>(crop_h - 1), sy));
    const int y0 = static_cast<int>(std::floor(sy_clamped));
    const int y1 = std::min(crop_h - 1, y0 + 1);
    const float fy = sy_clamped - static_cast<float>(y0);
    const float wy0 = 1.0f - fy;

    const uint8_t *row0 = image_rgb + (static_cast<size_t>(top + y0) * kDetInputWidth + left) * 3;
    const uint8_t *row1 = image_rgb + (static_cast<size_t>(top + y1) * kDetInputWidth + left) * 3;
    int16_t *out_row = dst + static_cast<size_t>(dy) * rec_w * 3;

    for (int dx = 0; dx < rw; ++dx)
    {
      const float sx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
      const float sx_clamped = std::max(0.0f, std::min(static_cast<float>(crop_w - 1), sx));
      const int x0 = static_cast<int>(std::floor(sx_clamped));
      const int x1 = std::min(crop_w - 1, x0 + 1);
      const float fx = sx_clamped - static_cast<float>(x0);
      const float wx0 = 1.0f - fx;

      const uint8_t *p00 = row0 + x0 * 3;
      const uint8_t *p01 = row0 + x1 * 3;
      const uint8_t *p10 = row1 + x0 * 3;
      const uint8_t *p11 = row1 + x1 * 3;

      for (int c = 0; c < 3; ++c)
      {
        const float top_v = wx0 * p00[c] + fx * p01[c];
        const float bot_v = wx0 * p10[c] + fx * p11[c];
        const int pix = std::max(0, std::min(255, static_cast<int>(std::nearbyintf(wy0 * top_v + fy * bot_v))));
        out_row[dx * 3 + (2 - c)] = app_ctx.rec_lut[pix];
      }
    }
  }
}

static bool run_detector_stage(const uint8_t *image_rgb, InferenceResult &result)
{
  result.det_load_us = 0;

  const DetectorTensors &tensors = app_ctx.tensors;

  const int64_t t_copy = esp_timer_get_time();
  for (size_t i = 0; i < kDetImageSize; ++i)
  {
    tensors.input->data.int8[i] = static_cast<int8_t>(static_cast<int>(image_rgb[i]) - 128);
  }
  result.input_hash = fnv1a_32(tensors.input->data.raw, tensors.input->bytes);
  result.input_copy_us = esp_timer_get_time() - t_copy;

  const int64_t t_inf = esp_timer_get_time();
  const TfLiteStatus status = app_ctx.detector->Invoke();
  result.det_inference_us = esp_timer_get_time() - t_inf;

  if (status != kTfLiteOk)
  {
    set_error(result, "Falha na inferência do detector");
    return false;
  }

  const int64_t t_post = esp_timer_get_time();
  result.cls_hash = result.bbox_hash = result.obj_hash = 2166136261u;
  for (int level = 0; level < 3; ++level)
  {
    result.cls_hash = fnv1a_32(tensors.cls[level]->data.raw, tensors.cls[level]->bytes, result.cls_hash);
    result.bbox_hash = fnv1a_32(tensors.bbox[level]->data.raw, tensors.bbox[level]->bytes, result.bbox_hash);
    result.obj_hash = fnv1a_32(tensors.obj[level]->data.raw, tensors.obj[level]->bytes, result.obj_hash);
  }
  postprocess_detections(tensors, &result.detections_count);
  result.det_postprocess_us = esp_timer_get_time() - t_post;
  return true;
}

static void run_recognizer_stage(const uint8_t *image_rgb, InferenceResult &result)
{
  if (result.detections_count == 0)
  {
    return;
  }

  const int64_t start = esp_timer_get_time();
  for (size_t i = 0; i < result.detections_count; ++i)
  {
    prepare_word_input(image_rgb, app_ctx.detections[i], result.detections_count, ppocr::input());
    ppocr::run(app_ctx.word_texts + i * kMaxWordBytes);
  }
  result.rec_inference_us = esp_timer_get_time() - start;
}

static InferenceResult run_ocr_pipeline(const uint8_t *image_rgb)
{
  InferenceResult result{};
  if (!app_ctx.initialized)
  {
    set_error(result, "Modelos não inicializados");
    return result;
  }

  const int64_t total_start = esp_timer_get_time();
  if (run_detector_stage(image_rgb, result))
  {
    run_recognizer_stage(image_rgb, result);
    result.success = true;
  }
  result.total_processing_us = esp_timer_get_time() - total_start;
  result.internal_after = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  result.psram_after = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  return result;
}

static void escape_json_string(const char *src, char *dst, size_t dst_size)
{
  size_t out = 0;
  for (size_t i = 0; src[i] != '\0' && out + 7 < dst_size; ++i)
  {
    const unsigned char c = static_cast<unsigned char>(src[i]);
    if (c == '"' || c == '\\')
    {
      dst[out++] = '\\';
      dst[out++] = static_cast<char>(c);
    }
    else if (c == '\b')
    {
      dst[out++] = '\\';
      dst[out++] = 'b';
    }
    else if (c == '\f')
    {
      dst[out++] = '\\';
      dst[out++] = 'f';
    }
    else if (c == '\n')
    {
      dst[out++] = '\\';
      dst[out++] = 'n';
    }
    else if (c == '\r')
    {
      dst[out++] = '\\';
      dst[out++] = 'r';
    }
    else if (c == '\t')
    {
      dst[out++] = '\\';
      dst[out++] = 't';
    }
    else if (c < 0x20)
    {
      out += static_cast<size_t>(snprintf(dst + out, dst_size - out, "\\u%04x", c));
    }
    else
    {
      dst[out++] = static_cast<char>(c);
    }
  }
  dst[out] = '\0';
}

static void build_status_json(char *buf, size_t len)
{
  snprintf(buf, len,
           "{\"success\":%s,\"model_initialized\":%s,"
           "\"input_shape\":[1,%d,%d,%d],\"input_dtype\":\"int8\","
           "\"input_width\":%d,\"input_height\":%d,"
           "\"input_bytes\":%u,\"input_scale\":%.12g,\"input_zero_point\":%ld,"
           "\"num_candidates\":%d,\"transport_dtype\":\"uint8\","
           "\"recognizer_input_shape\":[1,%d,%d,%d],"
           "\"recognizer_input_dtype\":\"int16\",\"recognizer_color\":\"BGR\","
           "\"recognizer_time_steps\":%d,"
           "\"recognizer_vocab_size\":%d,"
           "\"detector_arena_used\":%u,\"detector_arena_capacity\":%u,"
           "\"recognizer_arena_used\":%u,\"recognizer_arena_capacity\":%u,"
           "\"detector_model_bytes\":%u,\"recognizer_model_bytes\":%u,"
           "\"dual_core\":%s,"
           "\"heap_free\":%u,\"psram_free\":%u}",
           app_ctx.initialized ? "true" : "false",
           app_ctx.initialized ? "true" : "false",
           kDetInputHeight, kDetInputWidth, kDetInputChannels,
           kDetInputWidth, kDetInputHeight,
           static_cast<unsigned>(kDetImageSize),
           static_cast<double>(app_ctx.det_input_scale),
           static_cast<long>(app_ctx.det_input_zero_point),
           kDetNumCandidates,
           ppocr::kHeight, ppocr::kWidth, 3,
           ppocr::kSteps, ppocr::kClasses,
           static_cast<unsigned>(app_ctx.det_arena_used),
           static_cast<unsigned>(kDetArenaSize),
           static_cast<unsigned>(app_ctx.rec_arena_used),
           static_cast<unsigned>(app_ctx.rec_arena_used),
           static_cast<unsigned>(yunet_model_bytes),
           static_cast<unsigned>(ocr_model_bytes),
           esp_nn_dual_core_active() ? "true" : "false",
           static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_8BIT)),
           static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
}

static void build_error_json(const InferenceResult &res, char *buf, size_t len)
{
  snprintf(buf, len, "{\"success\":false,\"error_message\":\"%s\"}",
           res.error_message);
}

static esp_err_t status_handler(httpd_req_t *req)
{
  char body[768];
  build_status_json(body, sizeof(body));
  httpd_resp_set_type(req, "application/json; charset=utf-8");
  httpd_resp_sendstr(req, body);
  return ESP_OK;
}

static esp_err_t root_handler(httpd_req_t *req)
{
  char body[512];
  snprintf(body, sizeof(body),
           "<!DOCTYPE html><html><body><h1>%s API</h1>"
           "<p><b>POST /predict_bin</b>: %u bytes RGB uint8 NHWC (%dx%d)</p>"
           "<p>Executa YuNet-N + PP-OCRv6 W16A16 e retorna caixas e textos em JSON.</p>"
           "<p><b>GET /status</b></p></body></html>",
           kAppName, static_cast<unsigned>(kDetImageSize),
           kDetInputWidth, kDetInputHeight);
  httpd_resp_set_type(req, "text/html; charset=utf-8");
  httpd_resp_sendstr(req, body);
  return ESP_OK;
}

static esp_err_t predict_bin_handler(httpd_req_t *req)
{
  InferenceResult res{};

  if (req->content_len != kDetImageSize)
  {
    set_error(res, "Content-Length inválido");
    char body[256];
    build_error_json(res, body, sizeof(body));
    httpd_resp_set_type(req, "application/json; charset=utf-8");
    httpd_resp_sendstr(req, body);
    return ESP_OK;
  }

  if (!app_ctx.initialized || !app_ctx.image_buffer)
  {
    set_error(res, "Modelos não inicializados");
    char body[256];
    build_error_json(res, body, sizeof(body));
    httpd_resp_set_type(req, "application/json; charset=utf-8");
    httpd_resp_sendstr(req, body);
    return ESP_OK;
  }

  const int64_t t_rx0 = esp_timer_get_time();
  size_t remaining = req->content_len;
  size_t off = 0;
  bool rx_ok = true;
  int timeouts = 0;
  while (remaining > 0)
  {
    int r = httpd_req_recv(req, reinterpret_cast<char *>(app_ctx.image_buffer) + off, remaining);
    if (r == HTTPD_SOCK_ERR_TIMEOUT)
    {
      if (++timeouts > 3)
      {
        rx_ok = false;
        break;
      }
      continue;
    }
    if (r <= 0)
    {
      rx_ok = false;
      break;
    }
    off += static_cast<size_t>(r);
    remaining -= static_cast<size_t>(r);
  }
  const int64_t rx_us = esp_timer_get_time() - t_rx0;

  if (!rx_ok)
  {
    set_error(res, "Falha na recepção da imagem");
    char body[256];
    build_error_json(res, body, sizeof(body));
    httpd_resp_set_type(req, "application/json; charset=utf-8");
    httpd_resp_sendstr(req, body);
    return ESP_OK;
  }

  printf("RX ok em %lld us\n", static_cast<long long>(rx_us));
  res = run_ocr_pipeline(app_ctx.image_buffer);
  printf("OCR %s | det=%u | det_inf=%.3fs | rec_inf=%.3fs | total=%.3fs | psram_free=%u\n",
         res.success ? "OK" : "ERRO",
         static_cast<unsigned>(res.detections_count),
         static_cast<double>(res.det_inference_us) / 1000000.0,
         static_cast<double>(res.rec_inference_us) / 1000000.0,
         static_cast<double>(res.total_processing_us) / 1000000.0,
         static_cast<unsigned>(res.psram_after));

  if (!res.success)
  {
    char body[256];
    build_error_json(res, body, sizeof(body));
    httpd_resp_set_type(req, "application/json; charset=utf-8");
    httpd_resp_sendstr(req, body);
    return ESP_OK;
  }

  snprintf(g_chunk_buf, sizeof(g_chunk_buf),
           "{\"success\":true,\"input_width\":%d,\"input_height\":%d,\"num_detections\":%u,"
           "\"input_fnv1a\":\"%08x\",\"cls_fnv1a\":\"%08x\",\"bbox_fnv1a\":\"%08x\",\"obj_fnv1a\":\"%08x\","
           "\"receive_us\":%lld,\"detector_load_us\":%lld,\"input_copy_us\":%lld,"
           "\"detector_inference_us\":%lld,\"detector_postprocess_us\":%lld,"
           "\"recognizer_load_us\":%lld,\"recognizer_inference_us\":%lld,"
           "\"total_processing_us\":%lld,"
           "\"detector_arena_used\":%u,\"detector_arena_capacity\":%u,"
           "\"recognizer_arena_used\":%u,\"recognizer_arena_capacity\":%u,"
           "\"detector_model_bytes\":%u,\"recognizer_model_bytes\":%u,"
           "\"internal_free\":%u,\"psram_free\":%u,\"detections\":[",
           kDetInputWidth, kDetInputHeight,
           static_cast<unsigned>(res.detections_count),
           static_cast<unsigned>(res.input_hash),
           static_cast<unsigned>(res.cls_hash),
           static_cast<unsigned>(res.bbox_hash),
           static_cast<unsigned>(res.obj_hash),
           static_cast<long long>(rx_us),
           static_cast<long long>(res.det_load_us),
           static_cast<long long>(res.input_copy_us),
           static_cast<long long>(res.det_inference_us),
           static_cast<long long>(res.det_postprocess_us),
           static_cast<long long>(res.rec_load_us),
           static_cast<long long>(res.rec_inference_us),
           static_cast<long long>(res.total_processing_us),
           static_cast<unsigned>(app_ctx.det_arena_used),
           static_cast<unsigned>(kDetArenaSize),
           static_cast<unsigned>(app_ctx.rec_arena_used),
           static_cast<unsigned>(app_ctx.rec_arena_used),
           static_cast<unsigned>(yunet_model_bytes),
           static_cast<unsigned>(ocr_model_bytes),
           static_cast<unsigned>(res.internal_after),
           static_cast<unsigned>(res.psram_after));

  httpd_resp_set_type(req, "application/json; charset=utf-8");
  esp_err_t status = httpd_resp_sendstr_chunk(req, g_chunk_buf);
  if (status != ESP_OK)
  {
    return status;
  }

  for (size_t i = 0; i < res.detections_count; ++i)
  {
    const Detection &box = app_ctx.detections[i];
    const char *word = app_ctx.word_texts + i * kMaxWordBytes;
    escape_json_string(word, g_escaped_text, sizeof(g_escaped_text));
    snprintf(g_chunk_buf, sizeof(g_chunk_buf),
             "%s{\"x1\":%.4f,\"y1\":%.4f,\"x2\":%.4f,\"y2\":%.4f,\"score\":%.6f,\"text\":\"%s\"}",
             i ? "," : "", box.x1, box.y1, box.x2, box.y2, box.score, g_escaped_text);
    status = httpd_resp_sendstr_chunk(req, g_chunk_buf);
    if (status != ESP_OK)
    {
      return status;
    }
  }

  status = httpd_resp_sendstr_chunk(req, "]}");
  if (status != ESP_OK)
  {
    return status;
  }
  return httpd_resp_send_chunk(req, nullptr, 0);
}

static void start_server()
{
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.server_port = serverPort;
  cfg.stack_size = 16384;
  cfg.max_uri_handlers = 8;
  cfg.max_resp_headers = 32;
  cfg.recv_wait_timeout = 30;
  cfg.send_wait_timeout = 30;
  cfg.core_id = 0;

  httpd_handle_t server = NULL;
  if (httpd_start(&server, &cfg) != ESP_OK)
  {
    printf("ERRO: Falha ao iniciar servidor HTTP\n");
    return;
  }

  httpd_uri_t uri_predict = {
      .uri = "/predict_bin",
      .method = HTTP_POST,
      .handler = predict_bin_handler,
      .user_ctx = NULL};
  httpd_uri_t uri_status = {
      .uri = "/status",
      .method = HTTP_GET,
      .handler = status_handler,
      .user_ctx = NULL};
  httpd_uri_t uri_root = {
      .uri = "/",
      .method = HTTP_GET,
      .handler = root_handler,
      .user_ctx = NULL};
  httpd_register_uri_handler(server, &uri_predict);
  httpd_register_uri_handler(server, &uri_status);
  httpd_register_uri_handler(server, &uri_root);

  printf("=== Servidor HTTP iniciado ===\n");
}

extern "C" void app_main()
{
  esp_err_t nvs_ret = nvs_flash_init();
  if (nvs_ret == ESP_ERR_NVS_NO_FREE_PAGES ||
      nvs_ret == ESP_ERR_NVS_NEW_VERSION_FOUND)
  {
    ESP_ERROR_CHECK(nvs_flash_erase());
    nvs_ret = nvs_flash_init();
  }
  ESP_ERROR_CHECK(nvs_ret);

  s_wifi_event_group = xEventGroupCreate();

  printf("\n=== %s WiFi API (ESP-IDF) ===\n", kAppName);
  esp_nn_dual_core_enable();
  printf("ESP-NN dual-core: %s\n", esp_nn_dual_core_active() ? "ativo" : "inativo");
  print_mem_telemetry();

  connect_wifi();

  if (!initialize_app())
  {
    printf("Falha na inicialização dos modelos! Parando.\n");
    while (true)
    {
      vTaskDelay(pdMS_TO_TICKS(1000));
    }
  }

  start_server();
}
