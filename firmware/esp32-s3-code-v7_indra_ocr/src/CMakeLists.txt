set(MODEL_FILE "${PROJECT_DIR}/data/model.espdl")
set(TEST_FILE "${PROJECT_DIR}/data/test.bin")
set(REC_FILE "${PROJECT_DIR}/data/rec.espdl")
set(EXTRA_FILE "${PROJECT_DIR}/data/extra.bin")
if(NOT EXISTS "${MODEL_FILE}" OR NOT EXISTS "${TEST_FILE}" OR NOT EXISTS "${REC_FILE}" OR NOT EXISTS "${EXTRA_FILE}")
    message(FATAL_ERROR "Selecione um modelo com python/prepare_model.py antes do build.")
endif()

idf_component_register(
    SRCS "main.cpp" "model.S" "pipeline.cpp" "http_server.cpp"
    PRIV_REQUIRES esp_timer esp_http_server esp_wifi esp_netif esp_event nvs_flash)

set_source_files_properties(model.S PROPERTIES OBJECT_DEPENDS "${MODEL_FILE};${TEST_FILE};${REC_FILE};${EXTRA_FILE}")
target_compile_options(${COMPONENT_LIB} PRIVATE
    "$<$<COMPILE_LANGUAGE:ASM>:-Wa,-I,${PROJECT_DIR}>")
