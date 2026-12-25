#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>

#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/task.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_http_server.h"
#include "nvs_flash.h"
#include "esp_heap_caps.h"
#include "esp_ota_ops.h"
#include "esp_partition.h"
#include "esp_flash.h"
#include "esp_timer.h"
#include "esp_littlefs.h"

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/tflite_bridge/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

const char *ssid = "internet_Vini";
const char *password = "diversao";
const int serverPort = 80;

constexpr const char *kModelName = "YuNet INT8";
constexpr const char *kModelPath = "/littlefs/yunet_n_detector_int8.tflite";
constexpr const char *kMountPath = "/littlefs";

struct Detection
{
  float x1;
  float y1;
  float x2;
  float y2;
  float score;
};

struct ModelContext
{
  tflite::ErrorReporter *error_reporter;
  const tflite::Model *model;
  tflite::MicroInterpreter *interpreter;
  TfLiteTensor *input_tensor;
  TfLiteTensor *output_cls[3];
  TfLiteTensor *output_bbox[3];
  TfLiteTensor *output_obj[3];
  Detection *candidates;
  int *order;
  uint8_t *suppressed;
  Detection *detections;
  uint8_t *tensor_arena;
  uint8_t *model_buffer;
  size_t model_bytes;
  bool initialized;

  static constexpr int kInputWidth = 320;
  static constexpr int kInputHeight = 320;
  static constexpr int kInputChannels = 3;
  static constexpr int kNumCandidates = 2100;
  static constexpr int kMaxDetections = 100;
  static constexpr float kConfThreshold = 0.2f;
  static constexpr float kNmsThreshold = 0.45f;
  static constexpr int kImageSize = kInputWidth * kInputHeight * kInputChannels;
  static constexpr int kTensorArenaSize = 4 * 1024 * 1024;
};

ModelContext model_ctx = {};

struct InferenceResult
{
  bool success = false;
  char error_message[128] = {0};
  size_t detections_count = 0;
  uint32_t input_hash = 0;
  uint32_t cls_hash = 0;
  uint32_t bbox_hash = 0;
  uint32_t obj_hash = 0;
  int64_t input_copy_us = 0;
  int64_t inference_us = 0;
  int64_t postprocess_us = 0;
  int64_t total_processing_us = 0;
  size_t internal_before = 0;
  size_t internal_after = 0;
  size_t psram_before = 0;
  size_t psram_after = 0;
  size_t min_free_internal = 0;
  size_t min_free_psram = 0;
};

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

void cleanup_model();
bool connect_wifi();
bool initialize_model_ctx();
InferenceResult run_inference(const uint8_t *image_data);
void print_mem_telemetry();
void print_model_memory_report(size_t internal_before,
                               size_t internal_after,
                               size_t psram_before,
                               size_t psram_after);

static EventGroupHandle_t s_wifi_event_group;
#define WIFI_CONNECTED_BIT BIT0
#define WIFI_FAIL_BIT BIT1
#define MAXIMUM_RETRY 30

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
    ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
    printf("WiFi conectado! IP: " IPSTR " Porta: %d\n",
           IP2STR(&event->ip_info.ip), serverPort);
    xEventGroupSetBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
  }
}

bool connect_wifi()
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
      WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL,
      &instance_any_id));
  ESP_ERROR_CHECK(esp_event_handler_instance_register(
      IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL,
      &instance_got_ip));

  wifi_config_t wifi_config = {};
  strncpy((char *)wifi_config.sta.ssid, ssid, sizeof(wifi_config.sta.ssid));
  strncpy((char *)wifi_config.sta.password, password,
          sizeof(wifi_config.sta.password));
  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
  ESP_ERROR_CHECK(esp_wifi_start());

  EventBits_t bits = xEventGroupWaitBits(s_wifi_event_group,
                                         WIFI_CONNECTED_BIT | WIFI_FAIL_BIT,
                                         pdFALSE, pdFALSE,
                                         pdMS_TO_TICKS(30000));
  if (bits & WIFI_CONNECTED_BIT)
  {
    return true;
  }
  printf("Falha na conexão WiFi (timeout)\n");
  return false;
}

void cleanup_model()
{
  free(model_ctx.candidates);
  free(model_ctx.order);
  free(model_ctx.suppressed);
  free(model_ctx.detections);
  model_ctx.candidates = nullptr;
  model_ctx.order = nullptr;
  model_ctx.suppressed = nullptr;
  model_ctx.detections = nullptr;
  if (model_ctx.model_buffer)
  {
    free(model_ctx.model_buffer);
    model_ctx.model_buffer = nullptr;
  }
  if (model_ctx.tensor_arena)
  {
    free(model_ctx.tensor_arena);
    model_ctx.tensor_arena = nullptr;
  }
  model_ctx.initialized = false;
}

void *allocate_memory(size_t size)
{
  void *ptr = heap_caps_malloc(size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (ptr == nullptr)
  {
    ptr = malloc(size);
  }
  return ptr;
}

void print_mem_telemetry()
{
  printf("Free heap (geral): %u bytes\n",
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_8BIT)));
  printf("Free PSRAM: %u bytes\n",
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
  printf("Free INTERNAL: %u bytes\n",
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
  printf("Largest INTERNAL block: %u bytes\n",
         static_cast<unsigned>(
             heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL)));
}

void print_model_memory_report(size_t internal_before,
                               size_t internal_after,
                               size_t psram_before,
                               size_t psram_after)
{
  uint32_t flash_bytes = 0;
  esp_flash_get_size(NULL, &flash_bytes);
  const esp_partition_t *running_partition = esp_ota_get_running_partition();
  const size_t app_partition_bytes =
      running_partition ? running_partition->size : 0;
  const size_t arena_used = model_ctx.interpreter->arena_used_bytes();
  const size_t arena_allocated =
      heap_caps_get_allocated_size(model_ctx.tensor_arena);

  printf("\n=== Relatório de memória do modelo ===\n");
  printf("Modelo TFLite no littlefs: %u bytes (%.2f MiB)\n",
         static_cast<unsigned>(model_ctx.model_bytes),
         model_ctx.model_bytes / (1024.0f * 1024.0f));
  printf("Cópia do modelo em RAM/PSRAM: %u bytes\n",
         static_cast<unsigned>(model_ctx.model_bytes));
  printf("Partição da aplicação: %u bytes\n",
         static_cast<unsigned>(app_partition_bytes));
  if (app_partition_bytes > 0)
  {
    printf("Tamanho do modelo equivale a %.2f%% da capacidade da partição da aplicação\n",
           100.0f * model_ctx.model_bytes / app_partition_bytes);
  }
  printf("Flash física do ESP32: %u bytes\n",
         static_cast<unsigned>(flash_bytes));

  printf("Tensor arena usada: %u bytes\n",
         static_cast<unsigned>(arena_used));
  printf("Tensor arena alocada: %u bytes | limite configurado: %u bytes\n",
         static_cast<unsigned>(arena_allocated),
         static_cast<unsigned>(ModelContext::kTensorArenaSize));
  printf("Memória interna consumida na inicialização: %d bytes\n",
         static_cast<int>(internal_before) -
             static_cast<int>(internal_after));
  printf("PSRAM consumida na inicialização: %d bytes\n",
         static_cast<int>(psram_before) -
             static_cast<int>(psram_after));
  printf("Buffer HTTP temporário por imagem: %u bytes\n",
         static_cast<unsigned>(ModelContext::kImageSize));
  printf("=== Fim do relatório de memória ===\n");
}

bool load_model()
{
  printf("[1] Carregando modelo do littlefs...\n");
  FILE *f = fopen(kModelPath, "rb");
  if (!f)
  {
    printf("ERRO: Falha ao abrir %s (rode 'pio run -t uploadfs')\n",
           kModelPath);
    return false;
  }

  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (sz <= 0)
  {
    fclose(f);
    printf("ERRO: Modelo vazio\n");
    return false;
  }

  model_ctx.model_buffer = static_cast<uint8_t *>(allocate_memory(sz));
  if (!model_ctx.model_buffer)
  {
    fclose(f);
    printf("ERRO: Falha ao alocar %ld bytes para o modelo\n", sz);
    return false;
  }

  size_t rd = fread(model_ctx.model_buffer, 1, sz, f);
  fclose(f);
  if (rd != (size_t)sz)
  {
    printf("ERRO: Leitura incompleta (%u/%ld)\n",
           static_cast<unsigned>(rd), sz);
    return false;
  }
  model_ctx.model_bytes = static_cast<size_t>(sz);

  model_ctx.model = tflite::GetModel(model_ctx.model_buffer);
  if (model_ctx.model == nullptr)
  {
    printf("ERRO: Falha ao carregar modelo\n");
    return false;
  }

  if (model_ctx.model->version() != TFLITE_SCHEMA_VERSION)
  {
    printf("ERRO: Versão incompatível: %u vs %u\n",
           static_cast<unsigned>(model_ctx.model->version()),
           TFLITE_SCHEMA_VERSION);
    return false;
  }

  printf("Modelo carregado com sucesso (%ld bytes)\n", sz);
  return true;
}

bool initialize_interpreter()
{
  printf("[2] Inicializando interpretador...\n");

  model_ctx.tensor_arena = static_cast<uint8_t *>(
      allocate_memory(ModelContext::kTensorArenaSize));

  if (model_ctx.tensor_arena == nullptr)
  {
    printf("ERRO: Falha na alocação de %d bytes\n",
           ModelContext::kTensorArenaSize);
    return false;
  }

  static tflite::MicroMutableOpResolver<6> op_resolver;
  if (op_resolver.AddConv2D() != kTfLiteOk ||
      op_resolver.AddDepthwiseConv2D() != kTfLiteOk ||
      op_resolver.AddPad() != kTfLiteOk ||
      op_resolver.AddMaxPool2D() != kTfLiteOk ||
      op_resolver.AddResizeNearestNeighbor() != kTfLiteOk ||
      op_resolver.AddAdd() != kTfLiteOk)
  {
    printf("ERRO: Falha ao registrar operadores\n");
    return false;
  }

  static tflite::MicroInterpreter static_interpreter(
      model_ctx.model, op_resolver, model_ctx.tensor_arena,
      ModelContext::kTensorArenaSize);
  model_ctx.interpreter = &static_interpreter;

  TfLiteStatus allocate_status = model_ctx.interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk)
  {
    printf("ERRO: AllocateTensors falhou (código: %d)\n", allocate_status);
    return false;
  }

  model_ctx.input_tensor = model_ctx.interpreter->input(0);

  if (model_ctx.input_tensor == nullptr || model_ctx.input_tensor->dims == nullptr)
  {
    printf("ERRO: Ponteiros de tensor nulos\n");
    return false;
  }

  if (model_ctx.input_tensor->dims->size != 4)
  {
    printf("ERRO: Tensor de entrada não é NHWC\n");
    return false;
  }
  const int in_h = model_ctx.input_tensor->dims->data[1];
  const int in_w = model_ctx.input_tensor->dims->data[2];
  const int in_c = model_ctx.input_tensor->dims->data[3];
  if (model_ctx.input_tensor->type != kTfLiteInt8)
  {
    printf("ERRO: Tipo de entrada não suportado\n");
    return false;
  }
  if (model_ctx.input_tensor->dims->data[0] != 1 ||
      in_h != ModelContext::kInputHeight ||
      in_w != ModelContext::kInputWidth ||
      in_c != ModelContext::kInputChannels)
  {
    printf("ERRO: Shape de entrada inesperada: %dx%dx%d (esperado %dx%dx%d)\n",
           in_w, in_h, in_c,
           ModelContext::kInputWidth, ModelContext::kInputHeight,
           ModelContext::kInputChannels);
    return false;
  }
  if (model_ctx.input_tensor->bytes != ModelContext::kImageSize)
  {
    printf("ERRO: Tamanho do tensor de entrada inesperado\n");
    return false;
  }

  if (model_ctx.input_tensor->params.scale != 1.0f / 255.0f ||
      model_ctx.input_tensor->params.zero_point != -128 ||
      model_ctx.interpreter->outputs_size() != 9)
  {
    printf("ERRO: Contrato YuNet incompatível\n");
    return false;
  }

  const int output_indices[3][3] = {{2, 1, 5}, {8, 0, 7}, {3, 6, 4}};
  for (int level = 0; level < 3; ++level)
  {
    TfLiteTensor **slots[] = {&model_ctx.output_cls[level],
                             &model_ctx.output_bbox[level],
                             &model_ctx.output_obj[level]};
    const int stride = 8 << level;
    for (int kind = 0; kind < 3; ++kind)
    {
      TfLiteTensor *out = model_ctx.interpreter->output(output_indices[kind][level]);
      const int channels = kind == 1 ? 4 : 1;
      if (!out || !out->dims || out->type != kTfLiteInt8 ||
          out->dims->size != 4 || out->dims->data[0] != 1 ||
          out->dims->data[1] != ModelContext::kInputHeight / stride ||
          out->dims->data[2] != ModelContext::kInputWidth / stride ||
          out->dims->data[3] != channels ||
          out->bytes != static_cast<size_t>(ModelContext::kInputHeight / stride *
                                           (ModelContext::kInputWidth / stride) * channels) ||
          !std::isfinite(out->params.scale) || out->params.scale <= 0)
      {
        printf("ERRO: Saída YuNet inválida\n");
        return false;
      }
      *slots[kind] = out;
    }
  }

  model_ctx.candidates = static_cast<Detection *>(allocate_memory(ModelContext::kNumCandidates * sizeof(Detection)));
  model_ctx.order = static_cast<int *>(allocate_memory(ModelContext::kNumCandidates * sizeof(int)));
  model_ctx.suppressed = static_cast<uint8_t *>(allocate_memory(ModelContext::kNumCandidates));
  model_ctx.detections = static_cast<Detection *>(allocate_memory(ModelContext::kMaxDetections * sizeof(Detection)));
  if (!model_ctx.candidates || !model_ctx.order ||
      !model_ctx.suppressed || !model_ctx.detections)
    return false;

  const char *input_type_name =
      model_ctx.input_tensor->type == kTfLiteInt8 ? "int8" : "uint8";
  printf("Entrada: %dx%dx%d type=%s scale=%.9f zero_point=%ld\n",
         in_w, in_h, in_c, input_type_name,
         model_ctx.input_tensor->params.scale,
         (long)model_ctx.input_tensor->params.zero_point);
  printf("Arena usada: %u/%d bytes\n",
         static_cast<unsigned>(model_ctx.interpreter->arena_used_bytes()),
         ModelContext::kTensorArenaSize);
  printf("Interpretador inicializado com sucesso\n");
  return true;
}

bool initialize_model_ctx()
{
  printf("=== Inicializando Modelo %s ===\n", kModelName);

  static tflite::MicroErrorReporter micro_error_reporter;
  model_ctx.error_reporter = &micro_error_reporter;

  if (!load_model())
  {
    return false;
  }

  if (!initialize_interpreter())
  {
    cleanup_model();
    return false;
  }

  model_ctx.initialized = true;
  printf("=== Modelo inicializado com sucesso ===\n");
  return true;
}

void load_input_quantized(const uint8_t *src)
{
  for (size_t i = 0; i < model_ctx.input_tensor->bytes; ++i)
    model_ctx.input_tensor->data.int8[i] = static_cast<int8_t>(static_cast<int>(src[i]) - 128);
}

static float tensor_value(const TfLiteTensor *tensor, int index)
{
  return (static_cast<int>(tensor->data.int8[index]) - tensor->params.zero_point) * tensor->params.scale;
}

static float box_iou(const Detection &a, const Detection &b)
{
  const float w = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
  const float h = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
  const float intersection = w * h;
  const float total = (a.x2 - a.x1) * (a.y2 - a.y1) +
                      (b.x2 - b.x1) * (b.y2 - b.y1) - intersection;
  return total > 0 ? intersection / total : 0.0f;
}

static size_t postprocess()
{
  int count = 0;
  for (int level = 0; level < 3; ++level)
  {
    const int stride = 8 << level;
    const int width = ModelContext::kInputWidth / stride;
    const int height = ModelContext::kInputHeight / stride;
    for (int i = 0; i < width * height; ++i)
    {
      const float cls = tensor_value(model_ctx.output_cls[level], i);
      const float obj = tensor_value(model_ctx.output_obj[level], i);
      const float score = 1.0f / (1.0f + expf(-cls)) / (1.0f + expf(-obj));
      if (score < ModelContext::kConfThreshold)
        continue;
      const TfLiteTensor *bbox = model_ctx.output_bbox[level];
      const float cx = (i % width + tensor_value(bbox, i * 4)) * stride;
      const float cy = (i / width + tensor_value(bbox, i * 4 + 1)) * stride;
      const float w = expf(tensor_value(bbox, i * 4 + 2)) * stride;
      const float h = expf(tensor_value(bbox, i * 4 + 3)) * stride;
      Detection &box = model_ctx.candidates[count];
      box = {std::max(0.0f, std::min(float(ModelContext::kInputWidth), cx - w * 0.5f)),
             std::max(0.0f, std::min(float(ModelContext::kInputHeight), cy - h * 0.5f)),
             std::max(0.0f, std::min(float(ModelContext::kInputWidth), cx + w * 0.5f)),
             std::max(0.0f, std::min(float(ModelContext::kInputHeight), cy + h * 0.5f)), score};
      if (box.x2 <= box.x1 || box.y2 <= box.y1)
        continue;
      model_ctx.order[count] = count;
      ++count;
    }
  }
  std::sort(model_ctx.order, model_ctx.order + count, [](int a, int b) {
    const float sa = model_ctx.candidates[a].score;
    const float sb = model_ctx.candidates[b].score;
    return sa == sb ? a < b : sa > sb;
  });
  count = std::min(count, 1000);
  memset(model_ctx.suppressed, 0, ModelContext::kNumCandidates);
  size_t kept = 0;
  for (int i = 0; i < count && kept < ModelContext::kMaxDetections; ++i)
  {
    const int index = model_ctx.order[i];
    if (model_ctx.suppressed[index])
      continue;
    const Detection &box = model_ctx.candidates[index];
    model_ctx.detections[kept++] = box;
    for (int j = i + 1; j < count; ++j)
    {
      const int other = model_ctx.order[j];
      if (!model_ctx.suppressed[other] && box_iou(box, model_ctx.candidates[other]) > ModelContext::kNmsThreshold)
        model_ctx.suppressed[other] = 1;
    }
  }
  return kept;
}

InferenceResult run_inference(const uint8_t *image_data)
{
  InferenceResult result{};
  if (!model_ctx.initialized)
  {
    set_error(result, "Modelo não inicializado");
    return result;
  }

  result.internal_before = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  result.psram_before = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  const int64_t total_start = esp_timer_get_time();

  const int64_t input_start = esp_timer_get_time();
  load_input_quantized(image_data);
  result.input_hash = fnv1a_32(model_ctx.input_tensor->data.raw,
                              model_ctx.input_tensor->bytes);
  result.input_copy_us = esp_timer_get_time() - input_start;

  const int64_t inference_start = esp_timer_get_time();
  const TfLiteStatus invoke_status = model_ctx.interpreter->Invoke();
  result.inference_us = esp_timer_get_time() - inference_start;

  if (invoke_status != kTfLiteOk)
  {
    set_error(result, "Falha na inferência");
    result.internal_after = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    result.psram_after = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    return result;
  }

  const int64_t postprocess_start = esp_timer_get_time();
  result.cls_hash = result.bbox_hash = result.obj_hash = 2166136261u;
  for (int level = 0; level < 3; ++level)
  {
    const TfLiteTensor *cls = model_ctx.output_cls[level];
    const TfLiteTensor *bbox = model_ctx.output_bbox[level];
    const TfLiteTensor *obj = model_ctx.output_obj[level];
    result.cls_hash = fnv1a_32(cls->data.raw, cls->bytes, result.cls_hash);
    result.bbox_hash = fnv1a_32(bbox->data.raw, bbox->bytes, result.bbox_hash);
    result.obj_hash = fnv1a_32(obj->data.raw, obj->bytes, result.obj_hash);
  }
  result.detections_count = postprocess();
  result.success = true;
  result.postprocess_us = esp_timer_get_time() - postprocess_start;
  result.total_processing_us = esp_timer_get_time() - total_start;
  result.internal_after = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  result.psram_after = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  result.min_free_internal =
      heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
  result.min_free_psram = heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM);
  return result;
}

static void build_status_json(char *buf, size_t len)
{
  const TfLiteTensor *in = model_ctx.input_tensor;
  snprintf(buf, len,
           "{\"success\":%s,\"model_initialized\":%s,"
           "\"input_shape\":[1,320,320,3],\"input_dtype\":\"int8\","
           "\"input_width\":320,\"input_height\":320,"
           "\"input_bytes\":%d,\"input_scale\":%.12g,\"input_zero_point\":%ld,"
           "\"num_candidates\":2100,\"transport_dtype\":\"uint8\",\"output_shapes\":[[1,20,20,4],[1,20,20,1],[1,40,40,1],[1,40,40,1],[1,10,10,1],[1,10,10,1],[1,20,20,1],[1,10,10,4],[1,40,40,4]],\"heap_free\":%u}",
           model_ctx.initialized ? "true" : "false",
           model_ctx.initialized ? "true" : "false", ModelContext::kImageSize,
           in ? in->params.scale : 0.0, in ? (long)in->params.zero_point : 0L,
           static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_8BIT)));
}

static void build_error_json(const InferenceResult &res, char *buf, size_t len)
{
  snprintf(buf, len, "{\"success\":false,\"error_message\":\"%s\"}",
           res.error_message);
}

static esp_err_t status_handler(httpd_req_t *req)
{
  char body[512];
  build_status_json(body, sizeof(body));
  httpd_resp_set_type(req, "application/json");
  httpd_resp_sendstr(req, body);
  return ESP_OK;
}

static esp_err_t root_handler(httpd_req_t *req)
{
  char body[512];
  snprintf(body, sizeof(body),
           "<!DOCTYPE html><html><body><h1>%s API</h1>"
           "<p><b>POST /predict_bin</b>: %d bytes RGB uint8 NHWC</p>"
           "<p>Entrada RGB 320x320. Retorna caixas e scores YuNet em JSON.</p>"
           "<p><b>GET /status</b></p></body></html>",
           kModelName, ModelContext::kImageSize);
  httpd_resp_set_type(req, "text/html");
  httpd_resp_sendstr(req, body);
  return ESP_OK;
}

static esp_err_t predict_bin_handler(httpd_req_t *req)
{
  InferenceResult res{};

  if (req->content_len != ModelContext::kImageSize)
  {
    set_error(res, "Content-Length inválido");
    char body[512];
    build_error_json(res, body, sizeof(body));
    httpd_resp_set_type(req, "application/json");
    httpd_resp_sendstr(req, body);
    return ESP_OK;
  }

  uint8_t *img = static_cast<uint8_t *>(
      allocate_memory(ModelContext::kImageSize));
  if (!img)
  {
    set_error(res, "Falha de memória");
    char body[512];
    build_error_json(res, body, sizeof(body));
    httpd_resp_set_type(req, "application/json");
    httpd_resp_sendstr(req, body);
    return ESP_OK;
  }

  const int64_t t_rx0 = esp_timer_get_time();
  int remaining = req->content_len;
  size_t off = 0;
  bool rx_ok = true;
  while (remaining > 0)
  {
    int r = httpd_req_recv(req, reinterpret_cast<char *>(img) + off,
                           static_cast<size_t>(remaining));
    if (r == HTTPD_SOCK_ERR_TIMEOUT)
    {
      rx_ok = false;
      break;
    }
    if (r <= 0)
    {
      rx_ok = false;
      break;
    }
    off += static_cast<size_t>(r);
    remaining -= r;
  }
  const int64_t rx_us = esp_timer_get_time() - t_rx0;

  if (!rx_ok)
  {
    set_error(res, "Falha na recepção da imagem");
    char body[512];
    build_error_json(res, body, sizeof(body));
    httpd_resp_set_type(req, "application/json");
    httpd_resp_sendstr(req, body);
    free(img);
    return ESP_OK;
  }

  printf("RX ok em %lld us\n", static_cast<long long>(rx_us));
  printf("Mem pré-inferência | heap: %u | psram: %u | internal: %u\n",
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_8BIT)),
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));

  const int64_t t_inf0 = esp_timer_get_time();
  res = run_inference(img);
  printf("Processamento completo em %lld ms\n",
         static_cast<long long>((esp_timer_get_time() - t_inf0) / 1000));
  printf("Tempos | cópia: %lldus | inferência: %.6f s | pós: %lldus | total: %lldus\n",
         static_cast<long long>(res.input_copy_us),
         static_cast<double>(res.inference_us) / 1000000.0,
         static_cast<long long>(res.postprocess_us),
         static_cast<long long>(res.total_processing_us));
  printf("Hashes FNV-1a | input: %08x | cls: %08x | bbox: %08x | obj: %08x\n",
         static_cast<unsigned>(res.input_hash),
         static_cast<unsigned>(res.cls_hash),
         static_cast<unsigned>(res.bbox_hash),
         static_cast<unsigned>(res.obj_hash));
  printf("Mem pós-inferência | heap: %u | psram: %u | internal: %u\n",
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_8BIT)),
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));

  free(img);

  if (!res.success)
  {
    char body[512];
    build_error_json(res, body, sizeof(body));
    httpd_resp_set_type(req, "application/json");
    httpd_resp_sendstr(req, body);
    return ESP_OK;
  }

  char body[1024];
  snprintf(body, sizeof(body),
           "{\"success\":true,\"input_width\":320,\"input_height\":320,\"num_detections\":%u,"
           "\"input_fnv1a\":\"%08x\",\"cls_fnv1a\":\"%08x\",\"bbox_fnv1a\":\"%08x\",\"obj_fnv1a\":\"%08x\","
           "\"receive_us\":%lld,\"input_copy_us\":%lld,\"inference_us\":%lld,"
           "\"postprocess_us\":%lld,\"total_processing_us\":%lld,"
           "\"arena_used\":%u,\"arena_capacity\":%u,\"model_bytes\":%u,"
           "\"internal_free\":%u,\"psram_free\":%u,\"detections\":[",
           (unsigned)res.detections_count,
           (unsigned)res.input_hash, (unsigned)res.cls_hash,
           (unsigned)res.bbox_hash, (unsigned)res.obj_hash,
           (long long)rx_us, (long long)res.input_copy_us,
           (long long)res.inference_us, (long long)res.postprocess_us,
           (long long)res.total_processing_us,
           (unsigned)model_ctx.interpreter->arena_used_bytes(),
           (unsigned)ModelContext::kTensorArenaSize, (unsigned)model_ctx.model_bytes,
           (unsigned)res.internal_after, (unsigned)res.psram_after);
  httpd_resp_set_type(req, "application/json");
  esp_err_t status = httpd_resp_sendstr_chunk(req, body);
  if (status != ESP_OK)
    return status;
  for (size_t i = 0; i < res.detections_count; ++i)
  {
    const Detection &box = model_ctx.detections[i];
    snprintf(body, sizeof(body),
             "%s{\"x1\":%.4f,\"y1\":%.4f,\"x2\":%.4f,\"y2\":%.4f,\"score\":%.6f}",
             i ? "," : "", box.x1, box.y1, box.x2, box.y2, box.score);
    status = httpd_resp_sendstr_chunk(req, body);
    if (status != ESP_OK)
      return status;
  }
  status = httpd_resp_sendstr_chunk(req, "]}");
  if (status != ESP_OK)
    return status;
  return httpd_resp_send_chunk(req, nullptr, 0);
}

static void start_server()
{
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.server_port = serverPort;
  cfg.stack_size = 16384;
  cfg.max_uri_handlers = 8;
  cfg.max_resp_headers = 32;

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

static void init_littlefs()
{
  printf("=== Montando LittleFS ===\n");
  esp_vfs_littlefs_conf_t conf = {
      .base_path = kMountPath,
      .partition_label = "littlefs",
      .partition = NULL,
      .format_if_mount_failed = true,
      .read_only = false,
      .dont_mount = false,
      .grow_on_mount = false,
  };

  esp_err_t ret = esp_vfs_littlefs_register(&conf);
  if (ret != ESP_OK)
  {
    printf("ERRO: Falha ao montar littlefs (%d)\n", ret);
    return;
  }

  size_t total = 0;
  size_t used = 0;
  esp_littlefs_info(conf.partition_label, &total, &used);
  printf("LittleFS montado: %u bytes total, %u bytes usados\n",
         static_cast<unsigned>(total),
         static_cast<unsigned>(used));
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

  printf("\n=== %s TensorFlow Lite WiFi API (ESP-IDF) ===\n", kModelName);
  printf("Free heap inicial: %u bytes\n",
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_8BIT)));
  printf("PSRAM disponível: %u bytes\n",
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
  print_mem_telemetry();

  init_littlefs();

  connect_wifi();

  const size_t internal_before_model =
      heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  const size_t psram_before_model =
      heap_caps_get_free_size(MALLOC_CAP_SPIRAM);

  if (!initialize_model_ctx())
  {
    printf("Falha na inicialização do modelo! Parando.\n");
    while (true)
    {
      vTaskDelay(pdMS_TO_TICKS(1000));
    }
  }

  const size_t internal_after_model =
      heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  const size_t psram_after_model =
      heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  print_model_memory_report(internal_before_model,
                            internal_after_model,
                            psram_before_model,
                            psram_after_model);

  start_server();
}
