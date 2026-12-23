#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include <mini_ml/core/activations.hpp>
#include <mini_ml/core/losses.hpp>
#include <mini_ml/mini_ml.hpp>

using mini_ml::Activation;
using mini_ml::activation_forward;
using mini_ml::Loss;
using mini_ml::loss_and_grad;
using mini_ml::loss_value;
using mini_ml::Matrixd;
using mini_ml::MatrixT;
using mini_ml::Optimizer;
using mini_ml::SequentialModeld;
using mini_ml::TrainingConfigd;

namespace {

int g_failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
}

template <typename Scalar> bool approx(Scalar a, Scalar b, Scalar tol) {
  return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tol;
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

template <typename Scalar> void test_regression_losses(Scalar tol) {
  using Mat = MatrixT<Scalar>;
  Mat y_true(2, 2);
  y_true << static_cast<Scalar>(1.0), static_cast<Scalar>(-2.0),
            static_cast<Scalar>(0.5), static_cast<Scalar>(3.0);

  // diff = [0.5, -2.0; 0.0, 1.5]
  Mat y_pred(2, 2);
  y_pred << static_cast<Scalar>(1.5), static_cast<Scalar>(-4.0),
            static_cast<Scalar>(0.5), static_cast<Scalar>(4.5);

  Mat d_loss(2, 2);

  // MSE: (0.25 + 4.0 + 0 + 2.25) / 4 = 1.625
  const Scalar mse = loss_and_grad<Scalar>(y_true, y_pred, Loss::MSE, d_loss);
  check(approx(mse, static_cast<Scalar>(1.625), tol), "MSE valor incorrecto");
  check(approx(mse, loss_value<Scalar>(y_true, y_pred, Loss::MSE), tol),
        "MSE loss_value difiere de loss_and_grad");

  // MAE: (0.5 + 2.0 + 0.0 + 1.5) / 4 = 1.0
  const Scalar mae = loss_and_grad<Scalar>(y_true, y_pred, Loss::MAE, d_loss);
  check(approx(mae, static_cast<Scalar>(1.0), tol), "MAE valor incorrecto");
  check(approx(d_loss(0, 0), static_cast<Scalar>(0.25), tol),
        "MAE grad positivo incorrecto");
  check(approx(d_loss(0, 1), static_cast<Scalar>(-0.25), tol),
        "MAE grad negativo incorrecto");
  check(approx(d_loss(1, 0), Scalar{0}, tol), "MAE grad en cero debe ser 0");

  // Huber (delta = 1.0):
  // |r|=0.5 -> 0.125; |r|=2.0 -> 1.5; |r|=0.0 -> 0; |r|=1.5 -> 1.0
  // media = 2.625 / 4 = 0.65625
  const Scalar huber =
      loss_and_grad<Scalar>(y_true, y_pred, Loss::Huber, d_loss, Scalar{1});
  check(approx(huber, static_cast<Scalar>(0.65625), tol),
        "Huber (delta=1) valor incorrecto");
  check(approx(d_loss(0, 0), static_cast<Scalar>(0.5 / 4.0), tol),
        "Huber grad zona cuadrática incorrecto");
  check(approx(d_loss(0, 1), static_cast<Scalar>(-1.0 / 4.0), tol),
        "Huber grad zona lineal negativa incorrecto");
  check(approx(d_loss(1, 1), static_cast<Scalar>(1.0 / 4.0), tol),
        "Huber grad zona lineal positiva incorrecto");

  // Huber con delta personalizado (delta = 0.5)
  // |r|=0.5 -> 0.125; |r|=2.0 -> 0.5*(2-0.25)=0.875; |r|=0 -> 0; |r|=1.5 -> 0.625
  // media = 1.625 / 4 = 0.40625
  const Scalar huber_custom = loss_value<Scalar>(
      y_true, y_pred, Loss::Huber, static_cast<Scalar>(0.5));
  check(approx(huber_custom, static_cast<Scalar>(0.40625), tol),
        "Huber con delta personalizado incorrecto");
}

template <typename Scalar> void test_classification_losses(Scalar tol) {
  using Mat = MatrixT<Scalar>;

  // Equivalencia BCEWithLogits(z, y) == BCE(sigmoid(z), y)
  Mat logits_bin(3, 1);
  logits_bin << static_cast<Scalar>(-1.2), static_cast<Scalar>(0.3),
                static_cast<Scalar>(2.1);
  Mat y_bin(3, 1);
  y_bin << static_cast<Scalar>(0.0), static_cast<Scalar>(1.0),
           static_cast<Scalar>(1.0);

  const Mat probs_bin =
      activation_forward<Scalar>(logits_bin, Activation::Sigmoid);
  const Scalar bce_ref =
      loss_value<Scalar>(y_bin, probs_bin, Loss::BinaryCrossEntropy);
  const Scalar bce_fused =
      loss_value<Scalar>(y_bin, logits_bin, Loss::BCEWithLogits);
  check(approx(bce_fused, bce_ref, tol),
        "BCEWithLogits debe coincidir con BCE(sigmoid(z))");

  // Equivalencia SoftmaxCrossEntropy(z, y) == -sum(y * log(softmax(z))) / N
  Mat logits_mc(2, 3);
  logits_mc << static_cast<Scalar>(1.2), static_cast<Scalar>(-0.4),
               static_cast<Scalar>(0.7), static_cast<Scalar>(-2.0),
               static_cast<Scalar>(0.5), static_cast<Scalar>(1.5);
  Mat y_mc(2, 3);
  y_mc << static_cast<Scalar>(1.0), static_cast<Scalar>(0.0),
          static_cast<Scalar>(0.0), static_cast<Scalar>(0.0),
          static_cast<Scalar>(0.0), static_cast<Scalar>(1.0);

  const Mat probs_mc =
      activation_forward<Scalar>(logits_mc, Activation::Softmax);
  const Scalar ce_ref = -(y_mc.array() * probs_mc.array().log()).sum() /
                        static_cast<Scalar>(y_mc.rows());
  const Scalar ce_fused =
      loss_value<Scalar>(y_mc, logits_mc, Loss::SoftmaxCrossEntropy);
  check(approx(ce_fused, ce_ref, tol),
        "SoftmaxCrossEntropy debe coincidir con -mean(sum(y*log(softmax)))");

  // Invarianza a desplazamiento constante por fila (+1000)
  Mat logits_shifted = logits_mc.array() + static_cast<Scalar>(1000.0);
  Mat grad_base(2, 3);
  Mat grad_shifted(2, 3);
  const Scalar l1 = loss_and_grad<Scalar>(
      y_mc, logits_mc, Loss::SoftmaxCrossEntropy, grad_base);
  const Scalar l2 = loss_and_grad<Scalar>(
      y_mc, logits_shifted, Loss::SoftmaxCrossEntropy, grad_shifted);
  check(approx(l1, l2, tol),
        "SoftmaxCrossEntropy debe ser invariante a shift grande");
  check((grad_base - grad_shifted).cwiseAbs().maxCoeff() <= tol,
        "Gradiente SoftmaxCrossEntropy debe ser invariante a shift grande");
}

template <typename Scalar> void test_extreme_stability(Scalar tol) {
  using Mat = MatrixT<Scalar>;

  // BCEWithLogits con logits extremos (±1000)
  Mat z_ext(1, 4);
  z_ext << static_cast<Scalar>(-1000.0), static_cast<Scalar>(1000.0),
           static_cast<Scalar>(-1000.0), static_cast<Scalar>(1000.0);
  Mat y_ext(1, 4);
  y_ext << static_cast<Scalar>(0.0), static_cast<Scalar>(1.0),
           static_cast<Scalar>(1.0), static_cast<Scalar>(0.0);

  Mat d_ext(1, 4);
  const Scalar l_bce =
      loss_and_grad<Scalar>(y_ext, z_ext, Loss::BCEWithLogits, d_ext);
  // (0 + 0 + 1000 + 1000) / 4 = 500
  check(approx(l_bce, static_cast<Scalar>(500.0), tol),
        "BCEWithLogits con extremos ±1000 debe dar 500 sin overflow");
  for (Eigen::Index c = 0; c < 4; ++c) {
    check(std::isfinite(d_ext(0, c)),
          "Gradiente BCEWithLogits con extremos debe ser finito");
  }

  // SoftmaxCrossEntropy con logits extremos (±1000)
  Mat z_mc(2, 3);
  z_mc << static_cast<Scalar>(1000.0), static_cast<Scalar>(-1000.0),
          static_cast<Scalar>(0.0), static_cast<Scalar>(-1000.0),
          static_cast<Scalar>(1000.0), static_cast<Scalar>(-500.0);
  Mat y_mc(2, 3);
  y_mc << static_cast<Scalar>(1.0), static_cast<Scalar>(0.0),
          static_cast<Scalar>(0.0), static_cast<Scalar>(0.0),
          static_cast<Scalar>(1.0), static_cast<Scalar>(0.0);

  Mat d_mc(2, 3);
  const Scalar l_ce =
      loss_and_grad<Scalar>(y_mc, z_mc, Loss::SoftmaxCrossEntropy, d_mc);
  check(approx(l_ce, Scalar{0}, tol),
        "SoftmaxCrossEntropy acertado con ±1000 debe dar 0 sin NaN");
  check(d_mc.allFinite(),
        "Gradiente SoftmaxCrossEntropy con extremos debe ser finito");
}

void test_gradcheck_double() {
  constexpr double h = 1e-6;
  constexpr double tol = 1e-7;
  constexpr double delta = 0.75;

  // Caso general para MSE, MAE, Huber, BCEWithLogits y SoftmaxCrossEntropy
  // (evitando diff == 0 para que MAE sea diferenciable en todos los puntos)
  Matrixd y_true(2, 3);
  y_true << 0.7, 0.2, 0.1,
            0.1, 0.3, 0.6;

  Matrixd y_pred(2, 3);
  y_pred << 1.8, -0.4, 0.35,
           -0.9,  0.5, 1.9;

  const Loss general_losses[] = {
      Loss::MSE,
      Loss::MAE,
      Loss::Huber,
      Loss::BCEWithLogits,
      Loss::SoftmaxCrossEntropy,
  };

  for (Loss lt : general_losses) {
    Matrixd grad(y_pred.rows(), y_pred.cols());
    (void)loss_and_grad<double>(y_true, y_pred, lt, grad, delta);

    double max_err = 0.0;
    for (Eigen::Index r = 0; r < y_pred.rows(); ++r) {
      for (Eigen::Index c = 0; c < y_pred.cols(); ++c) {
        Matrixd yp_pos = y_pred;
        Matrixd yp_neg = y_pred;
        yp_pos(r, c) += h;
        yp_neg(r, c) -= h;

        const double lp = loss_value<double>(y_true, yp_pos, lt, delta);
        const double ln = loss_value<double>(y_true, yp_neg, lt, delta);
        const double num_grad = (lp - ln) / (2.0 * h);
        const double err = std::abs(grad(r, c) - num_grad);
        if (err > max_err) {
          max_err = err;
        }
      }
    }
    check(max_err < tol, "Gradiente de loss no coincide con gradcheck");
  }

  // BinaryCrossEntropy requiere probabilidades estrictamente en (0, 1)
  Matrixd p_pred(2, 2);
  p_pred << 0.2, 0.85,
            0.65, 0.3;
  Matrixd y_bin(2, 2);
  y_bin << 0.0, 1.0,
           1.0, 0.0;

  Matrixd grad_bce(2, 2);
  (void)loss_and_grad<double>(y_bin, p_pred, Loss::BinaryCrossEntropy,
                              grad_bce);
  double max_err_bce = 0.0;
  for (Eigen::Index r = 0; r < p_pred.rows(); ++r) {
    for (Eigen::Index c = 0; c < p_pred.cols(); ++c) {
      Matrixd p_pos = p_pred;
      Matrixd p_neg = p_pred;
      p_pos(r, c) += h;
      p_neg(r, c) -= h;
      const double lp =
          loss_value<double>(y_bin, p_pos, Loss::BinaryCrossEntropy);
      const double ln =
          loss_value<double>(y_bin, p_neg, Loss::BinaryCrossEntropy);
      const double err = std::abs(grad_bce(r, c) - (lp - ln) / (2.0 * h));
      if (err > max_err_bce) {
        max_err_bce = err;
      }
    }
  }
  check(max_err_bce < tol, "Gradiente BCE no coincide con gradcheck");
}

void test_validations() {
  Matrixd a = Matrixd::Ones(2, 3);
  Matrixd b = Matrixd::Ones(2, 2);
  Matrixd d_bad(3, 3);

  check_throws_invalid_arg(
      [&]() { (void)loss_value<double>(a, b, Loss::MSE); },
      "Dimensiones distintas en loss_value deben lanzar invalid_argument");

  check_throws_invalid_arg(
      [&]() { (void)loss_and_grad<double>(a, a, Loss::MSE, d_bad); },
      "d_loss con forma incorrecta debe lanzar invalid_argument");

  Matrixd empty_m(0, 2);
  check_throws_invalid_arg(
      [&]() { (void)loss_value<double>(empty_m, empty_m, Loss::MSE); },
      "Matrices vacías en loss_value deben lanzar invalid_argument");

  check_throws_invalid_arg(
      [&]() { (void)loss_value<double>(a, a, Loss::Huber, 0.0); },
      "huber_delta == 0 debe lanzar invalid_argument");

  check_throws_invalid_arg(
      [&]() {
        (void)loss_value<double>(a, a, Loss::Huber,
                                 std::numeric_limits<double>::quiet_NaN());
      },
      "huber_delta NaN debe lanzar invalid_argument");

  // SequentialModel debe rechazar pérdidas con logits sobre salida no lineal
  Matrixd X(2, 2);
  X << 0.0, 1.0, 1.0, 0.0;
  Matrixd y1(2, 1);
  y1 << 0.0, 1.0;

  SequentialModeld bad_bce;
  bad_bce.add_layer(2, 1, Activation::Sigmoid);
  TrainingConfigd cfg;
  cfg.loss = Loss::BCEWithLogits;
  cfg.epochs = 10;
  cfg.verbose = false;
  check_throws_invalid_arg(
      [&]() { bad_bce.fit(X, y1, cfg); },
      "BCEWithLogits con salida Sigmoid debe lanzar invalid_argument");

  Matrixd y3(2, 3);
  y3 << 1.0, 0.0, 0.0, 0.0, 1.0, 0.0;
  SequentialModeld bad_ce;
  bad_ce.add_layer(2, 3, Activation::Softmax);
  cfg.loss = Loss::SoftmaxCrossEntropy;
  check_throws_invalid_arg(
      [&]() { bad_ce.fit(X, y3, cfg); },
      "SoftmaxCrossEntropy con salida Softmax debe lanzar invalid_argument");
}

void test_sequential_with_fused_losses() {
  // 1) XOR con BCEWithLogits + capa de salida Linear
  Matrixd X_xor(4, 2);
  X_xor << 0.0, 0.0,
           0.0, 1.0,
           1.0, 0.0,
           1.0, 1.0;
  Matrixd y_xor(4, 1);
  y_xor << 0.0, 1.0, 1.0, 0.0;

  SequentialModeld xor_model;
  xor_model.add_layer(2, 8, Activation::Tanh);
  xor_model.add_layer(8, 1, Activation::Linear);

  TrainingConfigd cfg;
  cfg.loss = Loss::BCEWithLogits;
  cfg.optimizer = Optimizer::Adam;
  cfg.learning_rate = 0.05;
  cfg.epochs = 400;
  cfg.batch_size = 0;
  cfg.seed = 42;
  cfg.verbose = false;

  xor_model.fit(X_xor, y_xor, cfg);
  const Matrixd xor_logits = xor_model.predict(X_xor);
  for (Eigen::Index i = 0; i < 4; ++i) {
    check(std::isfinite(xor_logits(i, 0)), "Logit XOR finito");
    check((xor_logits(i, 0) > 0.0) == (y_xor(i, 0) > 0.5),
          "XOR con BCEWithLogits debe clasificar correctamente");
  }

  // 2) Clasificación multiclase (3 clusters separables) con SoftmaxCrossEntropy
  Matrixd X_mc(6, 2);
  X_mc << -2.0, -2.0,
          -1.8, -2.2,
           2.0, -2.0,
           2.2, -1.7,
           0.0,  2.2,
          -0.2,  2.0;

  Matrixd y_mc(6, 3);
  y_mc << 1.0, 0.0, 0.0,
          1.0, 0.0, 0.0,
          0.0, 1.0, 0.0,
          0.0, 1.0, 0.0,
          0.0, 0.0, 1.0,
          0.0, 0.0, 1.0;

  SequentialModeld mc_model;
  mc_model.add_layer(2, 3, Activation::Linear);

  cfg.loss = Loss::SoftmaxCrossEntropy;
  cfg.learning_rate = 0.05;
  cfg.epochs = 300;
  mc_model.fit(X_mc, y_mc, cfg);

  const Matrixd mc_logits = mc_model.predict(X_mc);
  for (Eigen::Index i = 0; i < X_mc.rows(); ++i) {
    Eigen::Index pred_cls = 0;
    Eigen::Index true_cls = 0;
    mc_logits.row(i).maxCoeff(&pred_cls);
    y_mc.row(i).maxCoeff(&true_cls);
    check(pred_cls == true_cls,
          "Multiclase con SoftmaxCrossEntropy debe acertar todas las muestras");
  }

  // 3) Regresión con Huber
  Matrixd X_reg(5, 1);
  X_reg << -2.0, -1.0, 0.0, 1.0, 2.0;
  Matrixd y_reg(5, 1);
  y_reg << -3.0, -1.0, 1.0, 3.0, 5.0; // y = 2x + 1

  SequentialModeld reg_model;
  reg_model.add_layer(1, 1, Activation::Linear);
  cfg.loss = Loss::Huber;
  cfg.huber_delta = 1.0;
  cfg.learning_rate = 0.05;
  cfg.epochs = 400;
  reg_model.fit(X_reg, y_reg, cfg);

  const Matrixd reg_preds = reg_model.predict(X_reg);
  const double err = (reg_preds - y_reg).cwiseAbs().maxCoeff();
  check(std::isfinite(err) && err < 1e-2,
        "Regresión lineal con Huber debe converger");
}

} // namespace

int main() {
  test_regression_losses<float>(1e-5f);
  test_regression_losses<double>(1e-12);
  test_classification_losses<float>(1e-5f);
  test_classification_losses<double>(1e-12);
  test_extreme_stability<float>(1e-4f);
  test_extreme_stability<double>(1e-12);
  test_gradcheck_double();
  test_validations();
  test_sequential_with_fused_losses();

  if (g_failures > 0) {
    std::cerr << "test_losses: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_losses: OK\n";
  return 0;
}
