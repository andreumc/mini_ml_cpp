cmake_minimum_required(VERSION 3.20)
project(mini_ml VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ML_OPENMP "Habilitar paralelismo con OpenMP" ON)
option(ML_BUILD_TESTS "Compilar tests unitarios con CTest" ON)
option(ML_BUILD_EXAMPLES "Compilar ejemplos" ON)
option(ML_BUILD_BENCHMARKS "Compilar benchmarks" OFF)

# Perfiles (Debug, Sanitize, Release, Bench)
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g3 -fno-omit-frame-pointer")

set(CMAKE_CXX_FLAGS_SANITIZE "-O1 -g3 -fno-omit-frame-pointer -fno-optimize-sibling-calls -fsanitize=address,undefined")
set(CMAKE_EXE_LINKER_FLAGS_SANITIZE "-fsanitize=address,undefined")

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -fno-math-errno -DNDEBUG")
set(CMAKE_CXX_FLAGS_BENCH "-O3 -march=native -fno-math-errno -DNDEBUG")

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

set(ML_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wformat=2)

# Capa core (tipos y utilidades header-only)
add_library(mini_ml_core INTERFACE)
add_library(mini_ml::core ALIAS mini_ml_core)
target_include_directories(mini_ml_core INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(mini_ml_core INTERFACE Eigen3::Eigen)

string(TOLOWER "${CMAKE_BUILD_TYPE}" _ml_build_type)
set(_ml_use_openmp OFF)
if(ML_OPENMP AND NOT _ml_build_type STREQUAL "sanitize")
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(mini_ml_core INTERFACE OpenMP::OpenMP_CXX)
    set(_ml_use_openmp ON)
  endif()
endif()

# Capa autograd (tensor y grafo dinámico header-only)
add_library(mini_ml_autograd INTERFACE)
add_library(mini_ml::autograd ALIAS mini_ml_autograd)
target_link_libraries(mini_ml_autograd INTERFACE mini_ml::core)

# Capa optim (optimizadores y schedulers header-only)
add_library(mini_ml_optim INTERFACE)
add_library(mini_ml::optim ALIAS mini_ml_optim)
target_link_libraries(mini_ml_optim INTERFACE mini_ml::autograd)

# Capa nn (modelos y entrenamiento)
add_library(mini_ml_nn STATIC
    src/nn/sequential.cpp
)
add_library(mini_ml::nn ALIAS mini_ml_nn)
target_link_libraries(mini_ml_nn PUBLIC mini_ml::core)
target_compile_options(mini_ml_nn PRIVATE ${ML_WARNINGS})
if(NOT _ml_use_openmp)
  target_compile_options(mini_ml_nn PRIVATE -Wno-unknown-pragmas)
endif()

# Target paraguas
add_library(mini_ml_lib INTERFACE)
add_library(mini_ml::mini_ml ALIAS mini_ml_lib)
target_link_libraries(mini_ml_lib INTERFACE
    mini_ml::core
    mini_ml::autograd
    mini_ml::optim
    mini_ml::nn
)

add_executable(mini_ml src/main.cpp)
target_link_libraries(mini_ml PRIVATE mini_ml::mini_ml)
target_compile_options(mini_ml PRIVATE ${ML_WARNINGS})

if(ML_BUILD_TESTS)
  enable_testing()

  add_executable(test_smoke test/test_smoke.cpp)
  target_link_libraries(test_smoke PRIVATE mini_ml::mini_ml)
  target_compile_options(test_smoke PRIVATE ${ML_WARNINGS})
  add_test(NAME test_smoke COMMAND test_smoke)

  add_executable(test_precision test/test_precision.cpp)
  target_link_libraries(test_precision PRIVATE mini_ml::mini_ml)
  target_compile_options(test_precision PRIVATE ${ML_WARNINGS})
  add_test(NAME test_precision COMMAND test_precision)

  add_executable(test_activations test/test_activations.cpp)
  target_link_libraries(test_activations PRIVATE mini_ml::mini_ml)
  target_compile_options(test_activations PRIVATE ${ML_WARNINGS})
  add_test(NAME test_activations COMMAND test_activations)

  add_executable(test_losses test/test_losses.cpp)
  target_link_libraries(test_losses PRIVATE mini_ml::mini_ml)
  target_compile_options(test_losses PRIVATE ${ML_WARNINGS})
  add_test(NAME test_losses COMMAND test_losses)

  add_executable(test_gradcheck test/test_gradcheck.cpp)
  target_link_libraries(test_gradcheck PRIVATE mini_ml::mini_ml)
  target_compile_options(test_gradcheck PRIVATE ${ML_WARNINGS})
  add_test(NAME test_gradcheck COMMAND test_gradcheck)

  add_executable(test_tensor test/test_tensor.cpp)
  target_link_libraries(test_tensor PRIVATE mini_ml::mini_ml)
  target_compile_options(test_tensor PRIVATE ${ML_WARNINGS})
  add_test(NAME test_tensor COMMAND test_tensor)

  add_executable(test_autograd_ops test/test_autograd_ops.cpp)
  target_link_libraries(test_autograd_ops PRIVATE mini_ml::mini_ml)
  target_compile_options(test_autograd_ops PRIVATE ${ML_WARNINGS})
  add_test(NAME test_autograd_ops COMMAND test_autograd_ops)

  add_executable(test_autograd_graph test/test_autograd_graph.cpp)
  target_link_libraries(test_autograd_graph PRIVATE mini_ml::mini_ml)
  target_compile_options(test_autograd_graph PRIVATE ${ML_WARNINGS})
  add_test(NAME test_autograd_graph COMMAND test_autograd_graph)

  add_executable(test_optim test/test_optim.cpp)
  target_link_libraries(test_optim PRIVATE mini_ml::mini_ml)
  target_compile_options(test_optim PRIVATE ${ML_WARNINGS})
  add_test(NAME test_optim COMMAND test_optim)
endif()

if(ML_BUILD_EXAMPLES)
  add_executable(example_autograd_dot examples/autograd_dot.cpp)
  target_link_libraries(example_autograd_dot PRIVATE mini_ml::mini_ml)
  target_compile_options(example_autograd_dot PRIVATE ${ML_WARNINGS})
endif()

if(ML_BUILD_BENCHMARKS)
  add_executable(bench_basic bench/bench_basic.cpp)
  target_link_libraries(bench_basic PRIVATE mini_ml::mini_ml)
  target_compile_options(bench_basic PRIVATE ${ML_WARNINGS})
endif()
