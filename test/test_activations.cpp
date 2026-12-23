#include <cmath>
#include <iostream>
#include <stdexcept>

#include <mini_ml/core/activations.hpp>
#include <mini_ml/mini_ml.hpp>

using mini_ml::Activation;
using mini_ml::activation_backward;
using mini_ml::activation_forward;
using mini_ml::Loss;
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

template <typename Scalar> void test_forward_values(Scalar tol) {
  using Mat = MatrixT<Scalar>;
  Mat Z(2, 3);
  Z << static_cast<Scalar>(-2.0), static_cast<Scalar>(0.0),
      static_cast<Scalar>(1.5), static_cast<Scalar>(3.0),
      static_cast<Scalar>(-0.5), static_cast<Scalar>(0.25);

  // Linear
  const Mat lin = activation_forward<Scalar>(Z, Activation::Linear);
  check((lin - Z).cwiseAbs().maxCoeff() <= tol, "Linear forward incorrecto");

  // ReLU
  const Mat relu = activation_forward<Scalar>(Z, Activation::ReLU);
  for (Eigen::Index r = 0; r < Z.rows(); ++r) {
    for (Eigen::Index c = 0; c < Z.cols(); ++c) {
      const Scalar exp_v = (Z(r, c) > Scalar{0}) ? Z(r, c) : Scalar{0};
      check(approx(relu(r, c), exp_v, tol), "ReLU forward incorrecto");
    }
  }

  // LeakyReLU con alpha personalizado
  const Scalar alpha = static_cast<Scalar>(0.2);
  const Mat lrelu =
      activation_forward<Scalar>(Z, Activation::LeakyReLU, alpha);
  for (Eigen::Index r = 0; r < Z.rows(); ++r) {
    for (Eigen::Index c = 0; c < Z.cols(); ++c) {
      const Scalar exp_v =
          (Z(r, c) > Scalar{0}) ? Z(r, c) : alpha * Z(r, c);
      check(approx(lrelu(r, c), exp_v, tol), "LeakyReLU forward incorrecto");
    }
  }

  // Sigmoid
  const Mat sig = activation_forward<Scalar>(Z, Activation::Sigmoid);
  for (Eigen::Index r = 0; r < Z.rows(); ++r) {
    for (Eigen::Index c = 0; c < Z.cols(); ++c) {
      const Scalar exp_v = Scalar{1} / (Scalar{1} + std::exp(-Z(r, c)));
      check(approx(sig(r, c), exp_v, tol), "Sigmoid forward incorrecto");
    }
  }

  // Tanh
  const Mat th = activation_forward<Scalar>(Z, Activation::Tanh);
  for (Eigen::Index r = 0; r < Z.rows(); ++r) {
    for (Eigen::Index c = 0; c < Z.cols(); ++c) {
      check(approx(th(r, c), std::tanh(Z(r, c)), tol),
            "Tanh forward incorrecto");
    }
  }

  // Softmax: suma por fila == 1 e invarianza a traslación constante
  const Mat sm = activation_forward<Scalar>(Z, Activation::Softmax);
  const Mat sm_shift = activation_forward<Scalar>(
      (Z.array() + static_cast<Scalar>(1000.0)).matrix(), Activation::Softmax);
  for (Eigen::Index r = 0; r < Z.rows(); ++r) {
    check(approx(sm.row(r).sum(), Scalar{1}, tol),
          "Softmax fila no suma 1");
    for (Eigen::Index c = 0; c < Z.cols(); ++c) {
      check(approx(sm(r, c), sm_shift(r, c), tol),
            "Softmax no es invariante a shift grande");
    }
  }
}

template <typename Scalar> void test_extreme_stability(Scalar tol) {
  using Mat = MatrixT<Scalar>;
  Mat Z(1, 4);
  Z << static_cast<Scalar>(-1000.0), static_cast<Scalar>(-50.0),
      static_cast<Scalar>(50.0), static_cast<Scalar>(1000.0);

  const Mat sig = activation_forward<Scalar>(Z, Activation::Sigmoid);
  check(approx(sig(0, 0), Scalar{0}, tol), "Sigmoid(-1000) debe ser 0");
  check(approx(sig(0, 3), Scalar{1}, tol), "Sigmoid(1000) debe ser 1");

  const Mat th = activation_forward<Scalar>(Z, Activation::Tanh);
  check(approx(th(0, 0), Scalar{-1}, tol), "Tanh(-1000) debe ser -1");
  check(approx(th(0, 3), Scalar{1}, tol), "Tanh(1000) debe ser 1");

  const Mat sm = activation_forward<Scalar>(Z, Activation::Softmax);
  for (Eigen::Index c = 0; c < Z.cols(); ++c) {
    check(std::isfinite(sm(0, c)), "Softmax con extremos debe ser finito");
  }
  check(approx(sm.sum(), Scalar{1}, tol), "Softmax con extremos debe sumar 1");
}

void test_backward_gradcheck_double() {
  Matrixd Z(2, 3);
  Z << -1.3, 0.4, 1.7,
        0.8, -0.5, 2.1;

  Matrixd dA(2, 3);
  dA << 0.7, -1.2, 0.3,
       -0.4,  0.9, 1.5;

  constexpr double h = 1e-6;
  constexpr double tol = 1e-7;
  constexpr double alpha = 0.15;

  const Activation acts[] = {
      Activation::ReLU,    Activation::LeakyReLU, Activation::Sigmoid,
      Activation::Tanh,    Activation::Softmax,   Activation::Linear,
  };

  for (Activation act : acts) {
    const Matrixd A = activation_forward<double>(Z, act, alpha);
    const Matrixd dZ = activation_backward<double>(Z, A, dA, act, alpha);

    double max_err = 0.0;
    for (Eigen::Index r = 0; r < Z.rows(); ++r) {
      for (Eigen::Index c = 0; c < Z.cols(); ++c) {
        Matrixd Z_pos = Z;
        Matrixd Z_neg = Z;
        Z_pos(r, c) += h;
        Z_neg(r, c) -= h;

        const Matrixd A_pos = activation_forward<double>(Z_pos, act, alpha);
        const Matrixd A_neg = activation_forward<double>(Z_neg, act, alpha);

        const double loss_pos = (A_pos.array() * dA.array()).sum();
        const double loss_neg = (A_neg.array() * dA.array()).sum();
        const double num_grad = (loss_pos - loss_neg) / (2.0 * h);
        const double err = std::abs(dZ(r, c) - num_grad);
        if (err > max_err) {
          max_err = err;
        }
      }
    }
    check(max_err < tol, "Backward no coincide con diferencias finitas");
  }
}

void test_views_empty_and_errors() {
  Matrixd Z = Matrixd::Ones(4, 3);
  Matrixd out = Matrixd::Zero(4, 3);
  activation_forward<double>(Z.topRows(2), Activation::Tanh, out.topRows(2));
  check(approx(out(0, 0), std::tanh(1.0), 1e-12),
        "Vista topRows debe escribir en out");
  check(out(2, 0) == 0.0, "Filas fuera de la vista no deben modificarse");

  Matrixd empty_in(0, 3);
  Matrixd empty_out = activation_forward<double>(empty_in, Activation::Softmax);
  check(empty_out.rows() == 0 && empty_out.cols() == 3,
        "Entrada vacía debe devolver salida vacía (0, C)");

  bool caught = false;
  try {
    Matrixd bad_out(2, 2);
    activation_forward<double>(Z, Activation::ReLU, bad_out);
  } catch (const std::invalid_argument &) {
    caught = true;
  }
  check(caught, "Dimensiones incompatibles deben lanzar invalid_argument");
}

void test_sequential_with_new_activations() {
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
  cfg.epochs = 500;
  cfg.batch_size = 0;
  cfg.seed = 42;
  cfg.verbose = false;

  for (Activation hidden : {Activation::LeakyReLU, Activation::Tanh}) {
    SequentialModeld model;
    model.add_layer(2, 8, hidden);
    model.add_layer(8, 1, Activation::Sigmoid);
    model.fit(X, y, cfg);

    const Matrixd preds = model.predict(X);
    for (Eigen::Index i = 0; i < 4; ++i) {
      check(std::isfinite(preds(i, 0)) &&
                ((preds(i, 0) > 0.5) == (y(i, 0) > 0.5)),
            "XOR debe converger con LeakyReLU y Tanh");
    }
  }
}

} // namespace

int main() {
  test_forward_values<float>(1e-5f);
  test_forward_values<double>(1e-12);
  test_extreme_stability<float>(1e-6f);
  test_extreme_stability<double>(1e-12);
  test_backward_gradcheck_double();
  test_views_empty_and_errors();
  test_sequential_with_new_activations();

  if (g_failures > 0) {
    std::cerr << "test_activations: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_activations: OK\n";
  return 0;
}
