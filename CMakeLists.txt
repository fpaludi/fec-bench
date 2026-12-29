cmake_minimum_required(VERSION 3.24)
project(fec_bench VERSION 0.1.0 LANGUAGES CXX)

option(FEC_BENCH_BUILD_PYTHON "Build the pybind11 module" ON)
option(FEC_BENCH_BUILD_TESTS "Build the Catch2 unit tests" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)

add_library(fec_bench_core STATIC
  src/galois_field.cpp
  src/gf_poly.cpp
  src/gf_matrix.cpp
  src/block_code.cpp
  src/linear_block_code.cpp
  src/hamming_code.cpp
  src/cyclic_code.cpp
  src/bch_code.cpp
  src/reed_solomon_code.cpp
  src/modified_codes.cpp
  src/modulation.cpp
  src/channel.cpp
  src/simulator.cpp
)
target_include_directories(fec_bench_core PUBLIC include)
target_compile_options(fec_bench_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(fec_bench_core PUBLIC Threads::Threads)

if(FEC_BENCH_BUILD_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core python/bindings.cpp)
  target_link_libraries(_core PRIVATE fec_bench_core)
  install(TARGETS _core DESTINATION fec_bench)
endif()

if(FEC_BENCH_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.7.1
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(Catch2)
  enable_testing()
  add_executable(fec_bench_tests
    tests/cpp/test_galois.cpp
    tests/cpp/test_linear_codes.cpp
    tests/cpp/test_bch_rs.cpp
    tests/cpp/test_link.cpp)
  target_link_libraries(fec_bench_tests PRIVATE fec_bench_core Catch2::Catch2WithMain)
  target_compile_options(fec_bench_tests PRIVATE -Wall -Wextra)
  include(${Catch2_SOURCE_DIR}/extras/Catch.cmake)
  catch_discover_tests(fec_bench_tests)
endif()
