set(V5_DIR "${CMAKE_CURRENT_LIST_DIR}/../../esp32-s3-code-v5_ppocrv6")

idf_component_register(
    SRCS "main.cpp" "http_server.cpp" "db_postprocess.cpp" "fixture.S" "${V5_DIR}/src/recognizer.cpp"
    PRIV_INCLUDE_DIRS "${V5_DIR}/src"
    PRIV_REQUIRES esp_timer esp_http_server esp_wifi esp_netif esp_event nvs_flash)

target_compile_options(${COMPONENT_LIB} PRIVATE
    "$<$<COMPILE_LANGUAGE:ASM>:-Wa,-I,${PROJECT_DIR},-I,${V5_DIR}/data>")
