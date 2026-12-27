#include "http_server.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string_view>

#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "nvs_flash.h"

#if __has_include("wifi_config.hpp")
#include "wifi_config.hpp"
#endif

namespace
{
constexpr auto kPsram = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
constexpr auto kInternal = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;

void wifi_event(void *, esp_event_base_t base, int32_t id, void *data)
{
  if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED)
  {
    const auto *event = static_cast<wifi_event_sta_disconnected_t *>(data);
    printf("WiFi desconectado (motivo %d), reconectando...\n", int(event->reason));
    esp_wifi_connect();
  }
  else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START)
    esp_wifi_connect();
  else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP)
  {
    const auto *event = static_cast<ip_event_got_ip_t *>(data);
    printf("WiFi conectado! IP: " IPSTR " Porta: 80\n", IP2STR(&event->ip_info.ip));
  }
}

bool start_wifi()
{
  ESP_ERROR_CHECK(nvs_flash_init());
  ESP_ERROR_CHECK(esp_netif_init());
  ESP_ERROR_CHECK(esp_event_loop_create_default());
  if (!esp_netif_create_default_wifi_sta())
    return false;
  wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
  ESP_ERROR_CHECK(esp_wifi_init(&init));
  ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event, nullptr));
  ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event, nullptr));
  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
  wifi_config_t config{};
#if __has_include("wifi_config.hpp")
  static_assert(sizeof(kWifiSsid) - 1 <= sizeof(config.sta.ssid));
  static_assert(sizeof(kWifiPassword) - 1 <= sizeof(config.sta.password));
  std::memcpy(config.sta.ssid, kWifiSsid, sizeof(kWifiSsid) - 1);
  std::memcpy(config.sta.password, kWifiPassword, sizeof(kWifiPassword) - 1);
  ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &config));
#else
  ESP_ERROR_CHECK(esp_wifi_get_config(WIFI_IF_STA, &config));
#endif
  if (!config.sta.ssid[0])
  {
    printf("Sem rede salva. Configure src/wifi_config.hpp e recompile.\n");
    return false;
  }
  ESP_ERROR_CHECK(esp_wifi_start());
  return true;
}

esp_err_t root(httpd_req_t *req)
{
  httpd_resp_set_type(req, "text/plain; charset=utf-8");
  return httpd_resp_sendstr(req, "OCR-Wolosky v6\nGET /status\nPOST /predict_bin RGB888 512x512\n");
}

esp_err_t status(httpd_req_t *req)
{
  const auto &ctx = *static_cast<OcrContext *>(req->user_ctx);
  char body[1024];
  std::snprintf(body, sizeof(body),
                "{\"success\":true,\"model_initialized\":true,\"dual_core\":true,"
                "\"input_shape\":[1,512,512,3],\"input_width\":512,\"input_height\":512,"
                "\"transport_dtype\":\"uint8\",\"transport_color\":\"RGB\",\"input_bytes\":%zu,"
                "\"input_dtype\":\"int8\",\"input_color\":\"BGR\",\"input_scale\":0.015625,\"input_zero_point\":0,"
                "\"recognizer_input_shape\":[1,48,320,3],\"recognizer_input_dtype\":\"int16\","
                "\"recognizer_color\":\"BGR\",\"recognizer_time_steps\":40,\"recognizer_vocab_size\":6906,"
                "\"detector_arena_used\":%zu,\"recognizer_arena_used\":%zu,"
                "\"internal_free\":%zu,\"psram_free\":%zu,\"largest_psram_block\":%zu}",
                sizeof(ctx.rgb), ctx.det_arena, ctx.rec_arena, heap_caps_get_free_size(kInternal),
                heap_caps_get_free_size(kPsram), heap_caps_get_largest_free_block(kPsram));
  httpd_resp_set_type(req, "application/json; charset=utf-8");
  return httpd_resp_sendstr(req, body);
}

esp_err_t fail(httpd_req_t *req, const char *code, const char *message)
{
  char body[160];
  std::snprintf(body, sizeof(body), "{\"success\":false,\"error_message\":\"%s\"}", message);
  httpd_resp_set_status(req, code);
  httpd_resp_sendstr(req, body);
  return ESP_FAIL;
}

char *escape_text(char *out, std::string_view text)
{
  for (unsigned char c : text)
  {
    if (c < 32)
    {
      std::snprintf(out, 7, "\\u%04x", unsigned(c));
      out += 6;
    }
    else
    {
      if (c == '"' || c == '\\')
        *out++ = '\\';
      *out++ = char(c);
    }
  }
  return out;
}

esp_err_t send_region(httpd_req_t *req, const OcrContext &ctx, int index)
{
  const auto &box = ctx.boxes[index];
  float xy[8];
  float left = db::kSize, top = db::kSize, right = 0, bottom = 0;
  for (int i = 0; i < 4; ++i)
  {
    const float u = (i == 0 || i == 3 ? -0.5f : 0.5f) * box.width;
    const float v = (i < 2 ? -0.5f : 0.5f) * box.height;
    const float x = std::clamp(box.cx + u * box.cosine - v * box.sine, 0.0f, float(db::kSize - 1));
    const float y = std::clamp(box.cy + u * box.sine + v * box.cosine, 0.0f, float(db::kSize - 1));
    xy[2 * i] = x;
    xy[2 * i + 1] = y;
    left = std::min(left, x);
    right = std::max(right, x);
    top = std::min(top, y);
    bottom = std::max(bottom, y);
  }

  const int first = ctx.first_crop[index], last = ctx.first_crop[index + 1];
  constexpr size_t prefix_size = 384;
  char chunk[prefix_size + OcrContext::kMaxCropsPerLine * sizeof(ctx.text[0]) * 6];
  const int n = std::snprintf(chunk, prefix_size,
      "%s{\"x1\":%.2f,\"y1\":%.2f,\"x2\":%.2f,\"y2\":%.2f,"
      "\"points\":[[%.2f,%.2f],[%.2f,%.2f],[%.2f,%.2f],[%.2f,%.2f]],"
      "\"score\":%.6f,\"crops\":%d,\"text\":\"",
      index ? "," : "", left, top, right, bottom, xy[0], xy[1], xy[2], xy[3],
      xy[4], xy[5], xy[6], xy[7], box.score, last - first);
  if (n < 0 || size_t(n) >= prefix_size)
    return ESP_FAIL;
  char *out = chunk + n;
  for (int i = first; i < last; ++i)
  {
    std::string_view part(ctx.text[i]);
    if (last - first > 1)
    {
      while (!part.empty() && part.front() == ' ')
        part.remove_prefix(1);
      while (!part.empty() && part.back() == ' ')
        part.remove_suffix(1);
    }
    if (part.empty())
      continue;
    if (out != chunk + n)
      *out++ = ' ';
    out = escape_text(out, part);
  }
  *out++ = '"';
  *out++ = '}';
  return httpd_resp_send_chunk(req, chunk, out - chunk);
}

esp_err_t predict(httpd_req_t *req)
{
  auto &ctx = *static_cast<OcrContext *>(req->user_ctx);
  httpd_resp_set_type(req, "application/json; charset=utf-8");
  if (req->content_len != sizeof(ctx.rgb))
    return fail(req, "400 Bad Request", "Esperados 786432 bytes RGB888 512x512");

  const int64_t start = esp_timer_get_time();
  size_t received = 0;
  while (received < sizeof(ctx.rgb))
  {
    const int n = httpd_req_recv(req, reinterpret_cast<char *>(ctx.rgb) + received, sizeof(ctx.rgb) - received);
    if (n == HTTPD_SOCK_ERR_TIMEOUT || esp_timer_get_time() - start > 30000000)
      return fail(req, "408 Request Timeout", "Tempo de recepcao excedido");
    if (n <= 0)
      return ESP_FAIL;
    received += n;
  }
  const int64_t rx = esp_timer_get_time() - start;
  if (!run_ocr(ctx))
    return fail(req, "500 Internal Server Error", "Falha no DBPostProcess");

  const int64_t total = ctx.prepare_us + ctx.det_us + ctx.db_us + ctx.rec_us;
  const size_t free_psram = heap_caps_get_free_size(kPsram);
  const int crops = ctx.first_crop[ctx.count];
  printf("OCR OK | linhas=%d | recortes=%d | RX=%" PRId64 " us | DET=%" PRId64 " us | REC=%" PRId64
         " us | total=%" PRId64 " us | PSRAM=%zu B\n", ctx.count, crops, rx, ctx.det_us, ctx.rec_us, total, free_psram);
  char header[1024];
  const int n = std::snprintf(header, sizeof(header),
      "{\"success\":true,\"input_width\":512,\"input_height\":512,\"num_detections\":%d,"
      "\"num_crops\":%d,\"input_fnv1a\":\"%08" PRIx32 "\",\"map_fnv1a\":\"%08" PRIx32 "\","
      "\"receive_us\":%" PRId64 ",\"input_copy_us\":%" PRId64 ",\"detector_inference_us\":%" PRId64 ","
      "\"detector_postprocess_us\":%" PRId64 ",\"recognizer_inference_us\":%" PRId64 ","
      "\"total_processing_us\":%" PRId64 ",\"detector_arena_used\":%zu,\"recognizer_arena_used\":%zu,"
      "\"internal_free\":%zu,\"internal_min\":%zu,\"psram_free\":%zu,\"psram_min\":%zu,"
      "\"largest_psram_block\":%zu,\"detections\":[",
      ctx.count, crops, ctx.input_hash, ctx.map_hash, rx, ctx.prepare_us, ctx.det_us, ctx.db_us, ctx.rec_us, total,
      ctx.det_arena, ctx.rec_arena, heap_caps_get_free_size(kInternal), heap_caps_get_minimum_free_size(kInternal),
      free_psram, heap_caps_get_minimum_free_size(kPsram), heap_caps_get_largest_free_block(kPsram));
  if (n < 0 || size_t(n) >= sizeof(header) || httpd_resp_send_chunk(req, header, n) != ESP_OK)
    return ESP_FAIL;
  for (int i = 0; i < ctx.count; ++i)
    if (send_region(req, ctx, i) != ESP_OK)
      return ESP_FAIL;
  if (httpd_resp_sendstr_chunk(req, "]}") != ESP_OK)
    return ESP_FAIL;
  return httpd_resp_send_chunk(req, nullptr, 0);
}
}

void start_server(OcrContext &ctx)
{
  if (!start_wifi())
    return;
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.stack_size = 16384;
  config.core_id = 0;
  config.recv_wait_timeout = 30;
  config.send_wait_timeout = 30;
  config.lru_purge_enable = true;
  httpd_handle_t server = nullptr;
  ESP_ERROR_CHECK(httpd_start(&server, &config));
  const auto route = [&](const char *path, httpd_method_t method, esp_err_t (*handler)(httpd_req_t *)) {
    httpd_uri_t uri{};
    uri.uri = path;
    uri.method = method;
    uri.handler = handler;
    uri.user_ctx = &ctx;
    ESP_ERROR_CHECK(httpd_register_uri_handler(server, &uri));
  };
  route("/", HTTP_GET, root);
  route("/status", HTTP_GET, status);
  route("/predict_bin", HTTP_POST, predict);
  printf("Servidor HTTP iniciado\n");
}
