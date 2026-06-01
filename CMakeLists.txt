cmake_minimum_required(VERSION 3.16)

project(EdgeVision-SDK VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}" CACHE PATH "TensorRT installation root")
set(TENSORRT_LIB_DIR "$ENV{TENSORRT_LIB_DIR}" CACHE PATH "TensorRT library directory")
set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "ONNX Runtime installation root")
set(ONNXRUNTIME_LIB_DIR "$ENV{ONNXRUNTIME_LIB_DIR}" CACHE PATH "ONNX Runtime library directory")

if(TENSORRT_ROOT AND NOT TENSORRT_LIB_DIR)
  set(TENSORRT_LIB_DIR "${TENSORRT_ROOT}/lib" CACHE PATH "TensorRT library directory" FORCE)
endif()

if(ONNXRUNTIME_ROOT AND NOT ONNXRUNTIME_LIB_DIR)
  set(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_ROOT}/lib" CACHE PATH "ONNX Runtime library directory" FORCE)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
find_package(yaml-cpp REQUIRED)

find_path(TENSORRT_INCLUDE_DIR
  NAMES NvInfer.h
  HINTS
    "${TENSORRT_ROOT}"
  PATH_SUFFIXES
    include)

find_library(TENSORRT_LIBRARY
  NAMES nvinfer
  HINTS
    "${TENSORRT_LIB_DIR}"
    "${TENSORRT_ROOT}/lib"
    "${TENSORRT_ROOT}/targets/x86_64-linux-gnu/lib")

find_library(TENSORRT_PLUGIN_LIBRARY
  NAMES nvinfer_plugin
  HINTS
    "${TENSORRT_LIB_DIR}"
    "${TENSORRT_ROOT}/lib"
    "${TENSORRT_ROOT}/targets/x86_64-linux-gnu/lib")

find_path(ONNXRUNTIME_INCLUDE_DIR
  NAMES onnxruntime_cxx_api.h
  HINTS
    "${ONNXRUNTIME_ROOT}"
  PATH_SUFFIXES
    include)

find_library(ONNXRUNTIME_LIBRARY
  NAMES onnxruntime
  HINTS
    "${ONNXRUNTIME_LIB_DIR}"
    "${ONNXRUNTIME_ROOT}/lib")

find_path(CUDART_INCLUDE_DIR
  NAMES cuda_runtime_api.h
  HINTS
    /usr
    /usr/local/cuda
    /usr/local/cuda-11.8
  PATH_SUFFIXES
    include
    targets/x86_64-linux/include)

find_library(CUDART_LIBRARY
  NAMES cudart
  HINTS
    /usr/lib/x86_64-linux-gnu
    /usr/local/cuda/lib64
    /usr/local/cuda-11.8/targets/x86_64-linux/lib)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
  message(FATAL_ERROR "TensorRT was not found. Set TENSORRT_ROOT and optionally TENSORRT_LIB_DIR.")
endif()

if(NOT TENSORRT_PLUGIN_LIBRARY)
  message(FATAL_ERROR "TensorRT plugin library was not found. Set TENSORRT_LIB_DIR to the directory containing libnvinfer_plugin.")
endif()

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
  message(FATAL_ERROR "ONNX Runtime was not found. Set ONNXRUNTIME_ROOT and optionally ONNXRUNTIME_LIB_DIR.")
endif()

if(NOT CUDART_INCLUDE_DIR OR NOT CUDART_LIBRARY)
  message(FATAL_ERROR "CUDA runtime was not found. Install CUDA runtime libraries or set standard CUDA library paths.")
endif()

add_library(edgevision_tensorrt INTERFACE)
target_include_directories(edgevision_tensorrt INTERFACE
  "${TENSORRT_INCLUDE_DIR}"
  "${CUDART_INCLUDE_DIR}")
target_link_libraries(edgevision_tensorrt INTERFACE
  "${TENSORRT_LIBRARY}"
  "${TENSORRT_PLUGIN_LIBRARY}"
  "${CUDART_LIBRARY}")

add_library(edgevision_onnxruntime INTERFACE)
target_include_directories(edgevision_onnxruntime INTERFACE "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(edgevision_onnxruntime INTERFACE "${ONNXRUNTIME_LIBRARY}")

add_library(edgevision_sdk
  src/core/config.cpp
  src/runners/sync_runner.cpp
  src/runners/async_runner.cpp)

target_include_directories(edgevision_sdk
  PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
  PRIVATE
    "${OpenCV_INCLUDE_DIRS}")

target_link_libraries(edgevision_sdk
  PRIVATE
    ${OpenCV_LIBS}
    yaml-cpp
    edgevision_tensorrt
    edgevision_onnxruntime)

target_compile_features(edgevision_sdk PUBLIC cxx_std_17)

add_executable(ev_detect_image
  apps/ev_detect_image/main.cpp)

target_link_libraries(ev_detect_image PRIVATE edgevision_sdk)

add_executable(ev_benchmark
  apps/ev_benchmark/main.cpp)

target_include_directories(ev_benchmark PRIVATE "${OpenCV_INCLUDE_DIRS}")
target_link_libraries(ev_benchmark
  PRIVATE
    edgevision_sdk
    yaml-cpp)

add_executable(ev_async_benchmark
  apps/ev_async_benchmark/main.cpp)

target_link_libraries(ev_async_benchmark
  PRIVATE
    edgevision_sdk
    yaml-cpp)

add_executable(ev_serve
  apps/ev_serve/main.cpp)

target_include_directories(ev_serve
  PRIVATE
    "${PROJECT_SOURCE_DIR}"
    "${OpenCV_INCLUDE_DIRS}")
target_link_libraries(ev_serve
  PRIVATE
    edgevision_sdk
    edgevision_tensorrt
    yaml-cpp)

add_executable(ev_bench_client
  apps/ev_bench_client/main.cpp)

target_link_libraries(ev_bench_client
  PRIVATE
    yaml-cpp)

target_include_directories(ev_bench_client
  PRIVATE
    "${PROJECT_SOURCE_DIR}/include")

add_executable(ev_batch_sanity
  apps/ev_batch_sanity/main.cpp)

target_include_directories(ev_batch_sanity
  PRIVATE
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_SOURCE_DIR}/src"
    "${OpenCV_INCLUDE_DIRS}")

target_link_libraries(ev_batch_sanity
  PRIVATE
    edgevision_sdk
    edgevision_tensorrt
    ${OpenCV_LIBS}
    yaml-cpp)

set_target_properties(edgevision_sdk ev_detect_image ev_benchmark ev_async_benchmark ev_serve ev_bench_client ev_batch_sanity PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")

message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT library: ${TENSORRT_LIBRARY}")
message(STATUS "TensorRT plugin library: ${TENSORRT_PLUGIN_LIBRARY}")
message(STATUS "CUDA runtime include: ${CUDART_INCLUDE_DIR}")
message(STATUS "CUDA runtime library: ${CUDART_LIBRARY}")
message(STATUS "ONNX Runtime include: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "ONNX Runtime library: ${ONNXRUNTIME_LIBRARY}")
