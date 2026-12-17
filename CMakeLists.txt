cmake_minimum_required(VERSION 3.20)
project(carle_v2x LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(carle
    src/codec.cpp
    src/bitstream.cpp
    src/hybrid.cpp
)
target_include_directories(carle PUBLIC include)

add_executable(test_carle tests/test_carle.cpp)
target_link_libraries(test_carle PRIVATE carle)

add_executable(carle_benchmark src/benchmark.cpp)
target_link_libraries(carle_benchmark PRIVATE carle)

enable_testing()
add_test(NAME carle_unit_tests COMMAND test_carle)
