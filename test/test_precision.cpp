#include <cmath>
#include <iostream>
#include <type_traits>

#include <mini_ml/mini_ml.hpp>

using mini_ml::Activation;
using mini_ml::Loss;
using mini_ml::Matrixd;
using mini_ml::Matrixf;
using mini_ml::Optimizer;
using mini_ml::ScalarTraits;
using mini_ml::SequentialModeld;
using mini_ml::SequentialModelf;
using mini_ml::TrainingConfigd;
using mini_ml::TrainingConfigf;

namespace {

int g_failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
}

void test_types_and_traits() {
  static_assert(std::is_same_v<Matrixf::Scalar, float>);
  static_assert(std::is_same_v<Matrixd::Scalar, double>);
  static_assert(Matrixf::IsRowMajor == 1);
  static_assert(Matrixd::IsRowMajor == 1);

  check(ScalarTraits<double>::bce_eps <
            static_cast<double>(ScalarTraits<float>::bce_eps),
        "bce_eps en double debe ser menor que en float");
}

void test_linear_precision_float_vs_double() {
  // Base ortogonal centrada: MSE(w, b) = (w1-2)^2 + (w2+3)^2 + (b-1)^2
  // Con SGD (lr=0.1) el error decrece como 0.8^k -> en 250 épocas ~1e-24
  Matrixf Xf(4, 2);
  Xf << -1.0f, -1.0f,
        -1.0f,  1.0f,
         1.0f, -1.0f,
         1.0f,  1.0f;

  Matrixf yf(4, 1);
  for (Eigen::Index i = 0; i < 4; ++i) {
    yf(i, 0) = 2.0f * Xf(i, 0) - 3.0f * Xf(i, 1) + 1.0f;
  }

  Matrixd Xd = Xf.cast<double>();
  Matrixd yd = yf.cast<double>();

  SequentialModelf model_f;
  model_f.add_layer(2, 1, Activation::Linear);
  TrainingConfigf cfg_f;
  cfg_f.loss = Loss::MSE;
  cfg_f.optimizer = Optimizer::SGD;
  cfg_f.learning_rate = 0.1f;
  cfg_f.epochs = 250;
  cfg_f.batch_size = 0;
  cfg_f.seed = 7;
  cfg_f.verbose = false;
  model_f.fit(Xf, yf, cfg_f);

  const Matrixf preds_f = model_f.predict(Xf);
  const float mse_f =
      (preds_f - yf).squaredNorm() / static_cast<float>(yf.size());
  check(std::isfinite(mse_f) && mse_f < 1e-10f,
        "float32 debe converger en regresión lineal (MSE < 1e-10)");

  SequentialModeld model_d;
  model_d.add_layer(2, 1, Activation::Linear);
  TrainingConfigd cfg_d;
  cfg_d.loss = Loss::MSE;
  cfg_d.optimizer = Optimizer::SGD;
  cfg_d.learning_rate = 0.1;
  cfg_d.epochs = 250;
  cfg_d.batch_size = 0;
  cfg_d.seed = 7;
  cfg_d.verbose = false;
  model_d.fit(Xd, yd, cfg_d);

  const Matrixd preds_d = model_d.predict(Xd);
  const double mse_d =
      (preds_d - yd).squaredNorm() / static_cast<double>(yd.size());
  check(std::isfinite(mse_d) && mse_d < 1e-20,
        "float64 debe superar el suelo de float32 (MSE < 1e-20)");
  check(mse_d < static_cast<double>(mse_f) || mse_d < 1e-20,
        "MSE en double debe reflejar precisión doble real");
}

void test_double_xor_and_reproducibility() {
  Matrixd X(4, 2);
  X << 0.0, 0.0,
       0.0, 1.0,
       1.0, 0.0,
       1.0, 1.0;

  Matrixd y(4, 1);
  y << 0.0, 1.0, 1.0, 0.0;

  TrainingConfigd cfg;
  cfg.loss = Loss::BinaryCrossEntropy;
  cfg.optimizer = Optimizer::Adam;
  cfg.learning_rate = 0.03;
  cfg.epochs = 600;
  cfg.batch_size = 3; // Fuerza resto de 1 muestra por época
  cfg.seed = 42;
  cfg.verbose = false;

  SequentialModeld m1;
  m1.add_layer(2, 8, Activation::ReLU);
  m1.add_layer(8, 1, Activation::Sigmoid);
  m1.fit(X, y, cfg);

  SequentialModeld m2;
  m2.add_layer(2, 8, Activation::ReLU);
  m2.add_layer(8, 1, Activation::Sigmoid);
  m2.fit(X, y, cfg);

  const Matrixd p1 = m1.predict(X);
  const Matrixd p2 = m2.predict(X);

  for (Eigen::Index i = 0; i < 4; ++i) {
    check(std::isfinite(p1(i, 0)), "predicción double finita en XOR");
    check((p1(i, 0) > 0.5) == (y(i, 0) > 0.5),
          "clasificación XOR en double correcta");
    check(p1(i, 0) == p2(i, 0),
          "misma semilla en double debe dar resultados idénticos");
  }
}

} // namespace

int main() {
  test_types_and_traits();
  test_linear_precision_float_vs_double();
  test_double_xor_and_reproducibility();

  if (g_failures > 0) {
    std::cerr << "test_precision: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_precision: OK\n";
  return 0;
}
