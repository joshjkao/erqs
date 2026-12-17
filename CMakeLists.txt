cmake_minimum_required(VERSION 3.31)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
project(erqs LANGUAGES CXX)

add_compile_options(
  -fopenmp
  -Wall
  -Wextra
  -Wpedantic
  -Wshadow
  -Wnon-virtual-dtor
  -Wold-style-cast
  -Wunused
  -Woverloaded-virtual
  -Wconversion
  -Wsign-conversion
  # -Wnull-dereference
  -Wformat=2
  $<$<NOT:$<CONFIG:Debug>>:-Werror>
)

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address)
endif()

add_subdirectory(liberqs)

find_package(OpenMP REQUIRED)
find_package(NLopt REQUIRED)

# executable for benchmarking stuff
add_executable(benchmark benchmark.cpp)
target_link_libraries(benchmark PRIVATE erqs NLopt::nlopt)

# executable for testing stuff
add_executable(main main.cpp)
target_link_libraries(main PRIVATE erqs NLopt::nlopt)

include(FetchContent)
FetchContent_Declare(
  cxxopts
  GIT_REPOSITORY https://github.com/jarro2783/cxxopts.git
  GIT_TAG v3.3.1
)
FetchContent_MakeAvailable(cxxopts)

option(ERQS_BUILD_RANDOMTESTS "Build randomized stress and benchmark executables" OFF)
if(ERQS_BUILD_RANDOMTESTS)
  add_executable(randomtest_inner randomtest_inner.cpp)
  target_link_libraries(randomtest_inner PRIVATE erqs NLopt::nlopt cxxopts::cxxopts)

  add_executable(randomtest_simplify randomtest_simplify.cpp)
  target_link_libraries(randomtest_simplify PRIVATE erqs NLopt::nlopt cxxopts::cxxopts)

  add_executable(randomtest_expectation randomtest_expectation.cpp)
  target_link_libraries(randomtest_expectation PRIVATE erqs NLopt::nlopt cxxopts::cxxopts)

  add_executable(randomtest_policy randomtest_policy.cpp)
  target_link_libraries(randomtest_policy PRIVATE erqs NLopt::nlopt cxxopts::cxxopts OpenMP::OpenMP_CXX)

  add_executable(randomtest_io randomtest_io.cpp)
  target_link_libraries(randomtest_io PRIVATE erqs NLopt::nlopt cxxopts::cxxopts)

  add_executable(randomtest_dense_skew randomtest_dense_skew.cpp)
  target_link_libraries(randomtest_dense_skew PRIVATE erqs NLopt::nlopt cxxopts::cxxopts OpenMP::OpenMP_CXX)
endif()

# find_package(argparse REQUIRED)

# executable for optimizing
add_executable(opt opt.cpp)
target_link_libraries(opt PRIVATE erqs NLopt::nlopt cxxopts::cxxopts)

# Controlled structural experiments share the optimizer update kernel.
add_executable(opt_diagnostics opt_diagnostics.cpp)
target_link_libraries(opt_diagnostics PRIVATE erqs NLopt::nlopt cxxopts::cxxopts)

# tests
enable_testing()
include(FetchContent)
find_package(GTest QUIET)
if(NOT GTest_FOUND)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(googletest)
endif()
add_executable(tests tests.cpp)
target_link_libraries(tests PRIVATE GTest::gtest_main erqs NLopt::nlopt)
include(GoogleTest)
gtest_discover_tests(tests)

# Compile the optimizer's focused tests against the same update implementation.
add_executable(opt_tests opt.cpp)
target_compile_definitions(opt_tests PRIVATE ERQS_OPT_TESTING)
target_link_libraries(opt_tests PRIVATE GTest::gtest_main erqs NLopt::nlopt cxxopts::cxxopts)
gtest_discover_tests(opt_tests)

add_executable(opt_diagnostics_tests opt_diagnostics.cpp)
target_compile_definitions(opt_diagnostics_tests PRIVATE ERQS_DIAGNOSTICS_TESTING)
target_link_libraries(opt_diagnostics_tests PRIVATE GTest::gtest_main erqs NLopt::nlopt cxxopts::cxxopts)
gtest_discover_tests(opt_diagnostics_tests)
