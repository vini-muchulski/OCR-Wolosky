#include "pipeline.hpp"

#include <string>
#include <cinttypes>
#include <cstdio>
#include <cstring>

#include "esp_event.h"
#include "esp_check.h"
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

esp_err_t start_wifi()
{
  ESP_RETURN_ON_ERROR(nvs_flash_init(), "indra", "NVS");
  ESP_RETURN_ON_ERROR(esp_netif_init(), "indra", "netif");
  ESP_RETURN_ON_ERROR(esp_event_loop_create_default(), "indra", "event loop");
  if (!esp_netif_create_default_wifi_sta())
    return ESP_ERR_NO_MEM;
  wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
  ESP_RETURN_ON_ERROR(esp_wifi_init(&init), "indra", "WiFi init");
  ESP_RETURN_ON_ERROR(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event, nullptr), "indra", "WiFi event");
  ESP_RETURN_ON_ERROR(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event, nullptr), "indra", "IP event");
  ESP_RETURN_ON_ERROR(esp_wifi_set_mode(WIFI_MODE_STA), "indra", "WiFi STA");
  wifi_config_t config{};
#if __has_include("wifi_config.hpp")
  static_assert(sizeof(kWifiSsid) - 1 <= sizeof(config.sta.ssid));
  static_assert(sizeof(kWifiPassword) - 1 <= sizeof(config.sta.password));
  std::memcpy(config.sta.ssid, kWifiSsid, sizeof(kWifiSsid) - 1);
  std::memcpy(config.sta.password, kWifiPassword, sizeof(kWifiPassword) - 1);
  ESP_RETURN_ON_ERROR(esp_wifi_set_storage(WIFI_STORAGE_RAM), "indra", "WiFi storage");
  ESP_RETURN_ON_ERROR(esp_wifi_set_config(WIFI_IF_STA, &config), "indra", "WiFi config");
#else
  ESP_RETURN_ON_ERROR(esp_wifi_get_config(WIFI_IF_STA, &config), "indra", "WiFi config");
#endif
  if (!config.sta.ssid[0])
  {
    printf("Sem rede salva. Configure src/wifi_config.hpp e recompile.\n");
    return ESP_ERR_INVALID_STATE;
  }
  return esp_wifi_start();
}

constexpr size_t frame_size = Pipeline::frame_bytes;

esp_err_t status(httpd_req_t *req)
{
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_sendstr(req, "{\"model\":\"indra-w16a16\",\"format\":\"gray8\",\"size\":512}");
}

std::string escaped(const std::string &text)
{
  std::string result;
  for (unsigned char c : text)
  {
    if (c < 32)
    {
      char code[7];
      snprintf(code, sizeof(code), "\\u%04x", unsigned(c));
      result += code;
    }
    else
    {
      if (c == '"' || c == '\\')
        result += '\\';
      result += char(c);
    }
  }
  return result;
}

esp_err_t predict(httpd_req_t *req)
{
  if (req->content_len != frame_size)
  {
    httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Esperado GRAY8 512x512");
    return ESP_FAIL;
  }
  const auto start = esp_timer_get_time();
  auto &ocr = *static_cast<Pipeline *>(req->user_ctx);
  size_t received = 0;
  while (received < frame_size)
  {
    int n = httpd_req_recv(req, reinterpret_cast<char *>(ocr.http_frame + received), frame_size - received);
    if (n <= 0)
      return ESP_FAIL;
    received += n;
  }
  const auto rx = esp_timer_get_time() - start;
  if (!ocr.run(ocr.http_frame))
    return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Limite de 64 regioes excedido");

  httpd_resp_set_type(req, "application/json; charset=utf-8");
  char buffer[512];
  snprintf(buffer, sizeof(buffer),
           "{\"success\":true,\"num_detections\":%d,\"receive_us\":%" PRId64
           ",\"detector_inference_us\":%" PRId64 ",\"recognizer_inference_us\":%" PRId64
           ",\"total_processing_us\":%" PRId64 ",\"psram_free\":%zu,\"internal_free\":%zu,\"detections\":[",
           ocr.count, rx, ocr.det_us, ocr.rec_us, ocr.total_us,
           heap_caps_get_free_size(kPsram), heap_caps_get_free_size(kInternal));
  if (httpd_resp_sendstr_chunk(req, buffer) != ESP_OK)
    return ESP_FAIL;
  for (int i = 0; i < ocr.count; ++i)
  {
    const Line &line = ocr.lines[i];
    snprintf(buffer, sizeof(buffer), "%s{\"box\":[%.2f,%.2f,%.2f,%.2f],\"confidence\":%.5f,\"text\":\"",
             i ? "," : "", line.x0, line.y0, line.x1, line.y1, line.confidence);
    std::string item = buffer + escaped(line.text) + "\"}";
    if (httpd_resp_sendstr_chunk(req, item.c_str()) != ESP_OK)
      return ESP_FAIL;
  }
  if (httpd_resp_sendstr_chunk(req, "]}") != ESP_OK)
    return ESP_FAIL;
  return httpd_resp_send_chunk(req, nullptr, 0);
}
}

void start_server(Pipeline &ctx)
{
  auto *rx = ctx.rec.get_output("logits");
  auto *scratch = ctx.det.get_input("x");
  if (!rx || !scratch || rx->get_bytes() < Pipeline::frame_bytes || scratch->get_bytes() < Pipeline::frame_bytes ||
      !rx->get_element_ptr() || !scratch->get_element_ptr())
  {
    printf("ERRO: tensores insuficientes para GRAY8 512x512\n");
    return;
  }
  ctx.http_frame = rx->get_element_ptr<uint8_t>();
  printf("HTTP GRAY8 | %zu B | RX em logits REC, recortes na entrada DET\n", frame_size);
  const esp_err_t wifi = start_wifi();
  if (wifi != ESP_OK)
  {
    printf("ERRO WiFi: %s\n", esp_err_to_name(wifi));
    return;
  }
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.stack_size = 16384;
  config.core_id = 0;
  config.recv_wait_timeout = 30;
  config.send_wait_timeout = 30;
  config.lru_purge_enable = true;
  httpd_handle_t server = nullptr;
  const esp_err_t started = httpd_start(&server, &config);
  if (started != ESP_OK)
  {
    printf("ERRO HTTP: %s\n", esp_err_to_name(started));
    return;
  }
  const auto route = [&](const char *path, httpd_method_t method, esp_err_t (*handler)(httpd_req_t *)) {
    httpd_uri_t uri{};
    uri.uri = path;
    uri.method = method;
    uri.handler = handler;
    uri.user_ctx = &ctx;
    return httpd_register_uri_handler(server, &uri);
  };
  if (route("/status", HTTP_GET, status) != ESP_OK || route("/predict_bin", HTTP_POST, predict) != ESP_OK)
  {
    printf("ERRO: falha ao registrar rotas HTTP\n");
    httpd_stop(server);
    return;
  }
  printf("Servidor HTTP iniciado\n");
}
