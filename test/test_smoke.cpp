#include <cmath>
#include <iostream>
#include <stdexcept>

#include <mini_ml/mini_ml.hpp>

using mini_ml::Activation;
using mini_ml::Loss;
using mini_ml::Matrix;
using mini_ml::Optimizer;
using mini_ml::SequentialModel;
using mini_ml::TrainingConfig;

namespace {

int g_failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
}

template <typename Fn> void check_throws_invalid_arg(Fn &&fn, const char *msg) {
  bool caught = false;
  try {
    fn();
  } catch (const std::invalid_argument &) {
    caught = true;
  } catch (...) {
    caught = false;
  }
  check(caught, msg);
}

void test_adam_minibatch_remainder() {
  // 10 muestras con batch_size = 3 -> último batch de tamaño 1
  Matrix X(10, 2);
  Matrix y(10, 1);
  for (Eigen::Index i = 0; i < 10; ++i) {
    const float x1 = static_cast<float>(i) * 0.2f;
    const float x2 = static_cast<float>(9 - i) * 0.15f;
    X(i, 0) = x1;
    X(i, 1) = x2;
    y(i, 0) = 2.0f * x1 - 3.0f * x2 + 1.0f;
  }

  SequentialModel model;
  model.add_layer(2, 1, Activation::Linear);

  TrainingConfig cfg;
  cfg.loss = Loss::MSE;
  cfg.optimizer = Optimizer::Adam;
  cfg.learning_rate = 0.02f;
  cfg.epochs = 800;
  cfg.batch_size = 3;
  cfg.seed = 42;
  cfg.verbose = false;

  model.fit(X, y, cfg);

  const Matrix preds = model.predict(X);
  const float mse = (preds - y).squaredNorm() / static_cast<float>(y.size());
  check(std::isfinite(mse), "MSE debe ser finito con Adam y resto de batch");
  check(mse < 1e-2f, "Regresión lineal con Adam mini-batch debe converger");
}

void test_xor_minibatch_and_fullbatch() {
  Matrix X(4, 2);
  X << 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f;

  Matrix y(4, 1);
  y << 0.0f, 1.0f, 1.0f, 0.0f;

  // batch_size = 3 fuerza resto de 1 muestra por época
  SequentialModel model_mb;
  model_mb.add_layer(2, 8, Activation::ReLU);
  model_mb.add_layer(8, 1, Activation::Sigmoid);

  TrainingConfig cfg;
  cfg.loss = Loss::BinaryCrossEntropy;
  cfg.optimizer = Optimizer::Adam;
  cfg.learning_rate = 0.03f;
  cfg.epochs = 600;
  cfg.batch_size = 3;
  cfg.seed = 42;
  cfg.verbose = false;

  model_mb.fit(X, y, cfg);
  const Matrix preds_mb = model_mb.predict(X);
  for (Eigen::Index i = 0; i < 4; ++i) {
    const bool pred_cls = preds_mb(i, 0) > 0.5f;
    const bool true_cls = y(i, 0) > 0.5f;
    check(std::isfinite(preds_mb(i, 0)), "Predicción XOR mini-batch finita");
    check(pred_cls == true_cls, "Clasificación XOR mini-batch correcta");
  }

  // Segundo modelo independiente (full-batch)
  SequentialModel model_fb;
  model_fb.add_layer(2, 8, Activation::ReLU);
  model_fb.add_layer(8, 1, Activation::Sigmoid);
  cfg.batch_size = 0;
  model_fb.fit(X, y, cfg);
  const Matrix preds_fb = model_fb.predict(X);
  for (Eigen::Index i = 0; i < 4; ++i) {
    const bool pred_cls = preds_fb(i, 0) > 0.5f;
    const bool true_cls = y(i, 0) > 0.5f;
    check(pred_cls == true_cls, "Clasificación XOR full-batch correcta");
  }
}

void test_validations() {
  SequentialModel model;
  model.add_layer(2, 1, Activation::Linear);

  Matrix X(2, 2);
  X << 0.0f, 1.0f, 1.0f, 0.0f;
  Matrix y(2, 1);
  y << 1.0f, 2.0f;

  TrainingConfig cfg;
  cfg.verbose = false;
  cfg.epochs = 0;
  check_throws_invalid_arg([&]() { model.fit(X, y, cfg); },
                           "epochs == 0 debe lanzar invalid_argument");

  cfg.epochs = 10;
  cfg.learning_rate = 0.0f;
  check_throws_invalid_arg([&]() { model.fit(X, y, cfg); },
                           "learning_rate <= 0 debe lanzar invalid_argument");

  Matrix empty_X(0, 2);
  Matrix empty_y(0, 1);
  cfg.learning_rate = 0.01f;
  check_throws_invalid_arg([&]() { model.fit(empty_X, empty_y, cfg); },
                           "X vacío en fit debe lanzar invalid_argument");

  model.fit(X, y, cfg);
  Matrix bad_X(2, 3);
  bad_X.setZero();
  check_throws_invalid_arg([&]() { (void)model.predict(bad_X); },
                           "X con columnas inválidas en predict debe lanzar");

  const Matrix empty_pred = model.predict(empty_X);
  check(empty_pred.rows() == 0 && empty_pred.cols() == 1,
        "predict con 0 filas debe devolver matriz (0, out_dim)");
}

} // namespace

int main() {
  test_adam_minibatch_remainder();
  test_xor_minibatch_and_fullbatch();
  test_validations();

  if (g_failures > 0) {
    std::cerr << "test_smoke: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_smoke: OK\n";
  return 0;
}
