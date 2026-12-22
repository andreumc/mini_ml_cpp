#include <mini_ml/mini_ml.hpp>
#include <Eigen/Dense>
#include <chrono>
#include <iomanip>
#include <iostream>

using mini_ml::Activation;
using mini_ml::Loss;
using mini_ml::Matrix;
using mini_ml::Optimizer;
using mini_ml::SequentialModel;
using mini_ml::TrainingConfig;

void benchmark_matmul(Eigen::Index N) {
  std::cout << "=== 1. Benchmark GEMM (" << N << " x " << N
            << " float32) ===\n";

  Matrix A = Matrix::Random(N, N);
  Matrix B = Matrix::Random(N, N);
  Matrix C(N, N);

  // Warm-up (despierta hilos de OpenMP y calienta cachés)
  C.noalias() = A * B;

  constexpr int runs = 5;
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int r = 0; r < runs; ++r) {
    C.noalias() = A * B;
  }
  auto t1 = std::chrono::high_resolution_clock::now();

  double elapsed_sec = std::chrono::duration<double>(t1 - t0).count() / runs;
  double flops = 2.0 * static_cast<double>(N) * N * N;
  double gflops = (flops / elapsed_sec) / 1e9;

  std::cout << std::fixed << std::setprecision(2)
            << "Tiempo medio: " << (elapsed_sec * 1000.0) << " ms\n"
            << "Rendimiento:  " << gflops << " GFLOPS\n"
            << "Checksum:     " << C(0, 0) << "\n\n";
}

void benchmark_neural_net() {
  std::cout << "=== 2. Entrenamiento Red Neuronal Densa ===\n";

  constexpr uint32_t samples = 4096;
  constexpr uint32_t in_features = 512;
  constexpr uint32_t out_features = 64;

  // Datos sintéticos: objetivo no lineal y = sin(X * W_true)
  Matrix X = Matrix::Random(samples, in_features);
  Matrix W_true = Matrix::Random(in_features, out_features) * 0.1f;
  Matrix y = (X * W_true).array().sin().matrix();

  SequentialModel model;
  model.add_layer(in_features, 1024, Activation::ReLU);
  model.add_layer(1024, 512, Activation::ReLU);
  model.add_layer(512, out_features, Activation::Linear);

  TrainingConfig cfg;
  cfg.loss = Loss::MSE;
  cfg.optimizer = Optimizer::Adam;
  cfg.learning_rate = 0.001f;
  cfg.epochs = 30;
  cfg.batch_size = 256; // Prueba también 0 para comparar full-batch
  cfg.verbose = true;

  auto t0 = std::chrono::high_resolution_clock::now();
  model.fit(X, y, cfg);
  auto t1 = std::chrono::high_resolution_clock::now();

  double total_sec = std::chrono::duration<double>(t1 - t0).count();
  Matrix preds = model.predict(X.topRows(5));

  std::cout << std::fixed << std::setprecision(3)
            << "\nTiempo total entrenamiento: " << total_sec << " s\n"
            << "Muestra pred[0, 0..3]: " << preds.row(0).head(4) << "\n"
            << "Muestra real[0, 0..3]: " << y.row(0).head(4) << "\n";
}

int main() {
  std::cout << "Hilos OpenMP activos en Eigen: " << Eigen::nbThreads()
            << "\n\n";

  benchmark_matmul(8192);
  benchmark_neural_net();

  return 0;
}
