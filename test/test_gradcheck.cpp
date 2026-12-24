#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include <mini_ml/core/activations.hpp>
#include <mini_ml/core/gradcheck.hpp>
#include <mini_ml/core/losses.hpp>

using mini_ml::Activation;
using mini_ml::activation_backward;
using mini_ml::activation_forward;
using mini_ml::check_gradient;
using mini_ml::GradCheckConfig;
using mini_ml::GradCheckResult;
using mini_ml::Loss;
using mini_ml::loss_and_grad;
using mini_ml::loss_value;
using mini_ml::Matrixd;
using mini_ml::RowVectord;
using mini_ml::Vectord;

namespace {

int g_failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
}

void check_grad_ok(const GradCheckResult &res, const char *msg) {
  if (!res.passed) {
    std::cerr << "FAIL: " << msg << " (worst=(" << res.worst_row << ", "
              << res.worst_col << "), analytic=" << res.worst_analytic
              << ", numeric=" << res.worst_numeric
              << ", max_abs_err=" << res.max_abs_error
              << ", max_rel_err=" << res.max_rel_error << ")\n";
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

void test_polynomial_and_failure_detection() {
  Matrixd X(2, 3);
  X << -1.2, 0.5, 2.0,
        0.7, -0.8, 1.3;
  const Matrixd X_orig = X;

  auto f = [&]() {
    return (X.array().cube() - 2.0 * X.array().square() + 0.5 * X.array()).sum();
  };

  Matrixd analytic =
      (3.0 * X.array().square() - 4.0 * X.array() + 0.5).matrix();

  const GradCheckResult ok = check_gradient(X, analytic, f);
  check_grad_ok(ok, "Gradiente polinómico exacto debe pasar gradcheck");
  check(ok.max_abs_error < 1e-8, "Error absoluto polinómico debe ser < 1e-8");
  check((X.array() == X_orig.array()).all(),
        "check_gradient debe restaurar los valores exactos de param");

  // Introducimos un bug deliberado en (1, 2)
  Matrixd wrong = analytic;
  wrong(1, 2) += 1e-2;
  const GradCheckResult bad = check_gradient(X, wrong, f);
  check(!bad.passed, "Gradiente corrompido debe fallar gradcheck");
  check(bad.worst_row == 1 && bad.worst_col == 2,
        "gradcheck debe señalar exactamente la coordenada errónea (1, 2)");

  // Escalas mixtas: (0, 0) pasa con abs_err=5e-4 (escala 1000), (1, 1) falla con
  // abs_err=1e-4 (escala 0). worst_row/worst_col debe señalar la coordenada que
  // realmente falla.
  Matrixd M(2, 2);
  M << 1.0, 2.0,
       3.0, 4.0;
  Matrixd weights(2, 2);
  weights << 1000.0, 1.0,
                1.0, 0.0;
  auto f_mixed = [&]() { return (M.array() * weights.array()).sum(); };
  Matrixd g_mixed = weights;
  g_mixed(0, 0) += 5e-4; // tol = 1e-6 + 1e-5 * 1000 = 1e-2 -> pasa
  g_mixed(1, 1) += 1e-4; // tol = 1e-6 + 1e-5 * 1e-4 -> falla
  const GradCheckResult mixed_res = check_gradient(M, g_mixed, f_mixed);
  check(!mixed_res.passed, "Escalas mixtas con entrada fallida debe fallar");
  check(mixed_res.worst_row == 1 && mixed_res.worst_col == 1,
        "worst_row/col debe apuntar a la entrada que viola la tolerancia");

  // Soporte de RowVectord (sesgos)
  RowVectord b(4);
  b << -0.5, 0.2, 1.1, -1.7;
  auto fb = [&]() { return (b.array().sin() + 0.5 * b.array().square()).sum(); };
  RowVectord grad_b = (b.array().cos() + b.array()).matrix();
  const GradCheckResult ok_b = check_gradient(b, grad_b, fb);
  check_grad_ok(ok_b, "gradcheck debe funcionar sobre RowVectord");

  // Soporte de Vectord (vectores columna)
  Vectord v(3);
  v << 0.4, -1.3, 0.9;
  auto fv = [&]() { return (v.array().exp() - 0.25 * v.array().square()).sum(); };
  Vectord grad_v = (v.array().exp() - 0.5 * v.array()).matrix();
  const GradCheckResult ok_v = check_gradient(v, grad_v, fv);
  check_grad_ok(ok_v, "gradcheck debe funcionar sobre Vectord");
}

void test_activations_via_gradcheck() {
  Matrixd Z(2, 3);
  Z << -1.4, 0.6, 1.8,
        0.9, -0.7, 2.2;

  Matrixd upstream(2, 3);
  upstream << 0.5, -1.1, 0.4,
             -0.3,  0.8, 1.2;

  constexpr double alpha = 0.15;
  const Activation acts[] = {
      Activation::ReLU,    Activation::LeakyReLU, Activation::Sigmoid,
      Activation::Tanh,    Activation::Softmax,   Activation::Linear,
  };

  for (Activation act : acts) {
    const Matrixd A = activation_forward<double>(Z, act, alpha);
    const Matrixd dZ = activation_backward<double>(Z, A, upstream, act, alpha);

    const GradCheckResult res = check_gradient(Z, dZ, [&]() {
      const Matrixd out = activation_forward<double>(Z, act, alpha);
      return (out.array() * upstream.array()).sum();
    });
    check_grad_ok(res, "Activación debe pasar check_gradient");
  }
}

void test_losses_via_gradcheck() {
  constexpr double delta = 0.75;

  Matrixd y_true(2, 3);
  y_true << 0.6, 0.3, 0.1,
            0.2, 0.2, 0.6;

  Matrixd y_pred(2, 3);
  y_pred << 1.6, -0.5, 0.45,
           -0.8,  0.7, 1.7;

  const Loss losses[] = {
      Loss::MSE,
      Loss::MAE,
      Loss::Huber,
      Loss::BCEWithLogits,
      Loss::SoftmaxCrossEntropy,
  };

  for (Loss lt : losses) {
    Matrixd d_loss(y_pred.rows(), y_pred.cols());
    (void)loss_and_grad<double>(y_true, y_pred, lt, d_loss, delta);

    const GradCheckResult res = check_gradient(y_pred, d_loss, [&]() {
      return loss_value<double>(y_true, y_pred, lt, delta);
    });
    check_grad_ok(res, "Pérdida debe pasar check_gradient");
  }

  // BinaryCrossEntropy sobre probabilidades en (0, 1)
  Matrixd p(2, 2);
  p << 0.25, 0.8,
       0.7, 0.35;
  Matrixd yb(2, 2);
  yb << 0.0, 1.0,
        1.0, 0.0;
  Matrixd d_bce(2, 2);
  (void)loss_and_grad<double>(yb, p, Loss::BinaryCrossEntropy, d_bce);
  const GradCheckResult res_bce = check_gradient(p, d_bce, [&]() {
    return loss_value<double>(yb, p, Loss::BinaryCrossEntropy);
  });
  check_grad_ok(res_bce, "BinaryCrossEntropy debe pasar check_gradient");
}

void test_two_layer_mlp_chain() {
  // Verifica la cadena completa (X, W1, b1, W2, b2) en dos configuraciones:
  // 1) Tanh + SoftmaxCrossEntropy (multiclase)
  // 2) LeakyReLU + BCEWithLogits (binaria)
  Matrixd X(2, 3);
  X <<  0.8, -0.4,  0.5,
       -0.5,  0.9, -0.3;

  Matrixd W1(3, 4);
  W1 <<  0.6, -0.5,  0.4, -0.7,
        -0.3,  0.8, -0.6,  0.5,
         0.5,  0.3, -0.4,  0.6;

  RowVectord b1(4);
  b1 << 0.2, -0.3, 0.4, -0.1;

  // --- Caso 1: 3 -> 4 (Tanh) -> 3 (Linear) + SoftmaxCrossEntropy ---
  {
    Matrixd W2(4, 3);
    W2 <<  0.4, -0.2,  0.5,
          -0.6,  0.7, -0.1,
           0.3,  0.2, -0.8,
          -0.5,  0.4,  0.6;
    RowVectord b2(3);
    b2 << -0.1, 0.2, 0.05;

    Matrixd y(2, 3);
    y << 1.0, 0.0, 0.0,
         0.0, 0.0, 1.0;

    auto forward_loss = [&]() {
      const Matrixd Z1 = (X * W1).rowwise() + b1;
      const Matrixd A1 = activation_forward<double>(Z1, Activation::Tanh);
      const Matrixd Z2 = (A1 * W2).rowwise() + b2;
      return loss_value<double>(y, Z2, Loss::SoftmaxCrossEntropy);
    };

    const Matrixd Z1 = (X * W1).rowwise() + b1;
    const Matrixd A1 = activation_forward<double>(Z1, Activation::Tanh);
    const Matrixd Z2 = (A1 * W2).rowwise() + b2;

    Matrixd dZ2(Z2.rows(), Z2.cols());
    (void)loss_and_grad<double>(y, Z2, Loss::SoftmaxCrossEntropy, dZ2);

    const Matrixd dW2 = A1.transpose() * dZ2;
    const RowVectord db2 = dZ2.colwise().sum();
    const Matrixd dA1 = dZ2 * W2.transpose();
    const Matrixd dZ1 =
        activation_backward<double>(Z1, A1, dA1, Activation::Tanh);
    const Matrixd dW1 = X.transpose() * dZ1;
    const RowVectord db1 = dZ1.colwise().sum();
    const Matrixd dX = dZ1 * W1.transpose();

    check_grad_ok(check_gradient(W2, dW2, forward_loss), "MLP1 dW2");
    check_grad_ok(check_gradient(b2, db2, forward_loss), "MLP1 db2");
    check_grad_ok(check_gradient(W1, dW1, forward_loss), "MLP1 dW1");
    check_grad_ok(check_gradient(b1, db1, forward_loss), "MLP1 db1");
    check_grad_ok(check_gradient(X, dX, forward_loss), "MLP1 dX");
  }

  // --- Caso 2: 3 -> 4 (LeakyReLU) -> 1 (Linear) + BCEWithLogits ---
  {
    Matrixd W2(4, 1);
    W2 << 0.5, -0.7, 0.3, 0.8;
    RowVectord b2(1);
    b2 << -0.2;

    Matrixd y(2, 1);
    y << 1.0, 0.0;

    auto forward_loss = [&]() {
      const Matrixd Z1 = (X * W1).rowwise() + b1;
      const Matrixd A1 = activation_forward<double>(Z1, Activation::LeakyReLU);
      const Matrixd Z2 = (A1 * W2).rowwise() + b2;
      return loss_value<double>(y, Z2, Loss::BCEWithLogits);
    };

    const Matrixd Z1 = (X * W1).rowwise() + b1;
    const Matrixd A1 = activation_forward<double>(Z1, Activation::LeakyReLU);
    const Matrixd Z2 = (A1 * W2).rowwise() + b2;

    Matrixd dZ2(Z2.rows(), Z2.cols());
    (void)loss_and_grad<double>(y, Z2, Loss::BCEWithLogits, dZ2);

    const Matrixd dW2 = A1.transpose() * dZ2;
    const RowVectord db2 = dZ2.colwise().sum();
    const Matrixd dA1 = dZ2 * W2.transpose();
    const Matrixd dZ1 =
        activation_backward<double>(Z1, A1, dA1, Activation::LeakyReLU);
    const Matrixd dW1 = X.transpose() * dZ1;
    const RowVectord db1 = dZ1.colwise().sum();
    const Matrixd dX = dZ1 * W1.transpose();

    check_grad_ok(check_gradient(W2, dW2, forward_loss), "MLP2 dW2");
    check_grad_ok(check_gradient(b2, db2, forward_loss), "MLP2 db2");
    check_grad_ok(check_gradient(W1, dW1, forward_loss), "MLP2 dW1");
    check_grad_ok(check_gradient(b1, db1, forward_loss), "MLP2 db1");
    check_grad_ok(check_gradient(X, dX, forward_loss), "MLP2 dX");
  }
}

void test_validations_and_edge_cases() {
  Matrixd X = Matrixd::Ones(2, 2);
  Matrixd bad_grad = Matrixd::Ones(2, 3);
  auto fn = [&]() { return X.squaredNorm(); };

  check_throws_invalid_arg(
      [&]() { (void)check_gradient(X, bad_grad, fn); },
      "Dimensiones distintas deben lanzar invalid_argument");

  GradCheckConfig bad_eps;
  bad_eps.eps = 0.0;
  check_throws_invalid_arg(
      [&]() { (void)check_gradient(X, X, fn, bad_eps); },
      "eps <= 0 debe lanzar invalid_argument");

  GradCheckConfig bad_tol;
  bad_tol.atol = -1e-6;
  check_throws_invalid_arg(
      [&]() { (void)check_gradient(X, X, fn, bad_tol); },
      "atol < 0 debe lanzar invalid_argument");

  Matrixd nan_grad = 2.0 * X;
  nan_grad(0, 1) = std::numeric_limits<double>::quiet_NaN();
  const GradCheckResult nan_res = check_gradient(X, nan_grad, fn);
  check(!nan_res.passed && nan_res.worst_row == 0 && nan_res.worst_col == 1,
        "Gradiente NaN debe fallar e indicar su posición");

  // Función que devuelve NaN debe fallar con seguridad
  const GradCheckResult nan_fn_res = check_gradient(
      X, 2.0 * X, []() { return std::numeric_limits<double>::quiet_NaN(); });
  check(!nan_fn_res.passed && nan_fn_res.worst_row == 0 &&
            nan_fn_res.worst_col == 0,
        "Función que devuelve NaN debe fallar e indicar su posición");

  // Seguridad frente a excepciones: param debe restaurarse si f() lanza
  Matrixd X_throw(2, 2);
  X_throw << 1.25, -2.5,
             3.75,  0.5;
  const Matrixd X_throw_orig = X_throw;
  bool threw = false;
  try {
    int calls = 0;
    (void)check_gradient(X_throw, 2.0 * X_throw, [&]() {
      if (++calls == 3) {
        throw std::runtime_error("fallo simulado en f");
      }
      return X_throw.squaredNorm();
    });
  } catch (const std::runtime_error &) {
    threw = true;
  }
  check(threw, "Excepción lanzada por f() debe propagarse");
  check((X_throw.array() == X_throw_orig.array()).all(),
        "param debe restaurarse exactamente incluso si f() lanza excepción");

  Matrixd empty_m(0, 2);
  const GradCheckResult empty_res =
      check_gradient(empty_m, empty_m, []() { return 0.0; });
  check(empty_res.passed, "Matriz vacía debe devolver passed=true");
}

} // namespace

int main() {
  test_polynomial_and_failure_detection();
  test_activations_via_gradcheck();
  test_losses_via_gradcheck();
  test_two_layer_mlp_chain();
  test_validations_and_edge_cases();

  if (g_failures > 0) {
    std::cerr << "test_gradcheck: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_gradcheck: OK\n";
  return 0;
}
