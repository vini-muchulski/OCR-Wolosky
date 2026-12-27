cmake_minimum_required(VERSION 3.16.0)

list(APPEND EXTRA_COMPONENT_DIRS
    "${CMAKE_CURRENT_LIST_DIR}/../components/esp-nn"
    "${CMAKE_CURRENT_LIST_DIR}/../components/tflite-lib")

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(ocr_ppocrv6_w16a16)
