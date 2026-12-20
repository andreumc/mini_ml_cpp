cmake_minimum_required(VERSION 3.20)
project(mini_ml VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ML_OPENMP "Habilitar paralelismo con OpenMP" ON)
option(ML_BUILD_TESTS "Compilar tests unitarios con CTest" ON)
option(ML_BUILD_BENCHMARKS "Compilar benchmarks" OFF)

# Perfiles (Debug, Sanitize, Release, Bench)
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g3 -fno-omit-frame-pointer")

set(CMAKE_CXX_FLAGS_SANITIZE "-O1 -g3 -fno-omit-frame-pointer -fno-optimize-sibling-calls -fsanitize=address,undefined")
set(CMAKE_EXE_LINKER_FLAGS_SANITIZE "-fsanitize=address,undefined")

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -fno-math-errno -DNDEBUG")
set(CMAKE_CXX_FLAGS_BENCH "-O3 -march=native -fno-math-errno -DNDEBUG")

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(mini_ml_lib STATIC
    src/mini_ml.cpp
)
target_include_directories(mini_ml_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(mini_ml_lib PUBLIC Eigen3::Eigen)

string(TOLOWER "${CMAKE_BUILD_TYPE}" _ml_build_type)
if(ML_OPENMP AND NOT _ml_build_type STREQUAL "sanitize")
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(mini_ml_lib PUBLIC OpenMP::OpenMP_CXX)
  else()
    target_compile_options(mini_ml_lib PRIVATE -Wno-unknown-pragmas)
  endif()
else()
  target_compile_options(mini_ml_lib PRIVATE -Wno-unknown-pragmas)
endif()

set(ML_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wformat=2)
target_compile_options(mini_ml_lib PRIVATE ${ML_WARNINGS})

add_executable(mini_ml src/main.cpp)
target_link_libraries(mini_ml PRIVATE mini_ml_lib)
target_compile_options(mini_ml PRIVATE ${ML_WARNINGS})

if(ML_BUILD_TESTS)
  enable_testing()
  add_executable(test_smoke test/test_smoke.cpp)
  target_link_libraries(test_smoke PRIVATE mini_ml_lib)
  target_compile_options(test_smoke PRIVATE ${ML_WARNINGS})
  add_test(NAME test_smoke COMMAND test_smoke)
endif()

if(ML_BUILD_BENCHMARKS)
  add_executable(bench_basic bench/bench_basic.cpp)
  target_link_libraries(bench_basic PRIVATE mini_ml_lib)
  target_compile_options(bench_basic PRIVATE ${ML_WARNINGS})
endif()
