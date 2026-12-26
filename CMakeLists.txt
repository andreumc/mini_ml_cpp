cmake_minimum_required(VERSION 3.20)
project(myelin VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MYELIN_OPENMP "Habilitar paralelismo con OpenMP" ON)
option(MYELIN_BUILD_TESTS "Compilar tests unitarios con CTest" ON)
option(MYELIN_BUILD_EXAMPLES "Compilar ejemplos" ON)
option(MYELIN_BUILD_BENCHMARKS "Compilar benchmarks" OFF)

# Perfiles (Debug, Sanitize, Release, Bench)
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g3 -fno-omit-frame-pointer")

set(CMAKE_CXX_FLAGS_SANITIZE "-O1 -g3 -fno-omit-frame-pointer -fno-optimize-sibling-calls -fsanitize=address,undefined")
set(CMAKE_EXE_LINKER_FLAGS_SANITIZE "-fsanitize=address,undefined")

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -fno-math-errno -DNDEBUG")
set(CMAKE_CXX_FLAGS_BENCH "-O3 -march=native -fno-math-errno -DNDEBUG")

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

set(MYELIN_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wformat=2)

# Capa core (tipos y utilidades header-only)
add_library(myelin_core INTERFACE)
add_library(myelin::core ALIAS myelin_core)
target_include_directories(myelin_core INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(myelin_core INTERFACE Eigen3::Eigen)

string(TOLOWER "${CMAKE_BUILD_TYPE}" _myelin_build_type)
set(_myelin_use_openmp OFF)
if(MYELIN_OPENMP AND NOT _myelin_build_type STREQUAL "sanitize")
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(myelin_core INTERFACE OpenMP::OpenMP_CXX)
    set(_myelin_use_openmp ON)
  endif()
endif()

# Capa autograd (tensor y grafo dinámico header-only)
add_library(myelin_autograd INTERFACE)
add_library(myelin::autograd ALIAS myelin_autograd)
target_link_libraries(myelin_autograd INTERFACE myelin::core)

# Capa optim (optimizadores y schedulers header-only)
add_library(myelin_optim INTERFACE)
add_library(myelin::optim ALIAS myelin_optim)
target_link_libraries(myelin_optim INTERFACE myelin::autograd)

# Capa nn (modelos y entrenamiento)
add_library(myelin_nn STATIC
    src/nn/sequential.cpp
)
add_library(myelin::nn ALIAS myelin_nn)
target_link_libraries(myelin_nn PUBLIC myelin::core)
target_compile_options(myelin_nn PRIVATE ${MYELIN_WARNINGS})
if(NOT _myelin_use_openmp)
  target_compile_options(myelin_nn PRIVATE -Wno-unknown-pragmas)
endif()

# Target paraguas
add_library(myelin_lib INTERFACE)
add_library(myelin::myelin ALIAS myelin_lib)
target_link_libraries(myelin_lib INTERFACE
    myelin::core
    myelin::autograd
    myelin::optim
    myelin::nn
)

add_executable(myelin src/main.cpp)
target_link_libraries(myelin PRIVATE myelin::myelin)
target_compile_options(myelin PRIVATE ${MYELIN_WARNINGS})

if(MYELIN_BUILD_TESTS)
  enable_testing()

  add_executable(test_smoke test/test_smoke.cpp)
  target_link_libraries(test_smoke PRIVATE myelin::myelin)
  target_compile_options(test_smoke PRIVATE ${MYELIN_WARNINGS})
  add_test(NAME test_smoke COMMAND test_smoke)

  add_executable(test_precision test/test_precision.cpp)
  target_link_libraries(test_precision PRIVATE myelin::myelin)
  target_compile_options(test_precision PRIVATE ${MYELIN_WARNINGS})
  add_test(NAME test_precision COMMAND test_precision)

  add_executable(test_activations test/test_activations.cpp)
  target_link_libraries(test_activations PRIVATE myelin::myelin)
  target_compile_options(test_activations PRIVATE ${MYELIN_WARNINGS})
  add_test(NAME test_activations COMMAND test_activations)

  add_executable(test_losses test/test_losses.cpp)
  target_link_libraries(test_losses PRIVATE myelin::myelin)
  target_compile_options(test_losses PRIVATE ${MYELIN_WARNINGS})
  add_test(NAME test_losses COMMAND test_losses)

  add_executable(test_gradcheck test/test_gradcheck.cpp)
  target_link_libraries(test_gradcheck PRIVATE myelin::myelin)
  target_compile_options(test_gradcheck PRIVATE ${MYELIN_WARNINGS})
  add_test(NAME test_gradcheck COMMAND test_gradcheck)

  add_executable(test_tensor test/test_tensor.cpp)
  target_link_libraries(test_tensor PRIVATE myelin::myelin)
  target_compile_options(test_tensor PRIVATE ${MYELIN_WARNINGS})
  add_test(NAME test_tensor COMMAND test_tensor)

  add_executable(test_autograd_ops test/test_autograd_ops.cpp)
  target_link_libraries(test_autograd_ops PRIVATE myelin::myelin)
  target_compile_options(test_autograd_ops PRIVATE ${MYELIN_WARNINGS})
  add_test(NAME test_autograd_ops COMMAND test_autograd_ops)

  add_executable(test_autograd_graph test/test_autograd_graph.cpp)
  target_link_libraries(test_autograd_graph PRIVATE myelin::myelin)
  target_compile_options(test_autograd_graph PRIVATE ${MYELIN_WARNINGS})
  add_test(NAME test_autograd_graph COMMAND test_autograd_graph)

  add_executable(test_optim test/test_optim.cpp)
  target_link_libraries(test_optim PRIVATE myelin::myelin)
  target_compile_options(test_optim PRIVATE ${MYELIN_WARNINGS})
  add_test(NAME test_optim COMMAND test_optim)

  add_executable(test_scheduler test/test_scheduler.cpp)
  target_link_libraries(test_scheduler PRIVATE myelin::myelin)
  target_compile_options(test_scheduler PRIVATE ${MYELIN_WARNINGS})
  add_test(NAME test_scheduler COMMAND test_scheduler)
endif()

if(MYELIN_BUILD_EXAMPLES)
  add_executable(example_autograd_dot examples/autograd_dot.cpp)
  target_link_libraries(example_autograd_dot PRIVATE myelin::myelin)
  target_compile_options(example_autograd_dot PRIVATE ${MYELIN_WARNINGS})
endif()

if(MYELIN_BUILD_BENCHMARKS)
  add_executable(bench_basic bench/bench_basic.cpp)
  target_link_libraries(bench_basic PRIVATE myelin::myelin)
  target_compile_options(bench_basic PRIVATE ${MYELIN_WARNINGS})
endif()
