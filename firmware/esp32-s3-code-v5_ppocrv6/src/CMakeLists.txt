idf_component_register(
    SRCS "main.cpp" "recognizer.cpp" "fixture.S"
    PRIV_REQUIRES esp_timer esp_http_server esp_wifi esp_netif esp_event nvs_flash esp-nn tflite-lib)

target_compile_options(${COMPONENT_LIB} PRIVATE
    "$<$<COMPILE_LANGUAGE:ASM>:-Wa,-I,${PROJECT_DIR}>")
