#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include <mini_ml/mini_ml.hpp>

using mini_ml::add_row_bias;
using mini_ml::bce_with_logits_loss;
using mini_ml::matmul;
using mini_ml::Matrixd;
using mini_ml::Matrixf;
using mini_ml::Tensord;
using mini_ml::Tensorf;
using mini_ml::optim::AdamConfigd;
using mini_ml::optim::Adamd;
using mini_ml::optim::AdamWd;
using mini_ml::optim::AdamWf;
using mini_ml::optim::clip_grad_norm;
using mini_ml::optim::clip_grad_value;
using mini_ml::optim::RMSpropConfigd;
using mini_ml::optim::RMSpropd;
using mini_ml::optim::SGDConfigd;
using mini_ml::optim::SGDd;

namespace {

int g_failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
}

bool approx(double a, double b, double tol = 1e-12) {
  return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tol;
}

template <typename Exc, typename Fn>
void check_throws(Fn &&fn, const char *msg) {
  bool caught = false;
  try {
    fn();
  } catch (const Exc &) {
    caught = true;
  } catch (...) {
    caught = false;
  }
  check(caught, msg);
}

void test_sgd_variants() {
  // 1) SGD clásico + weight decay (2 pasos sobre w=2.0, g=0.5)
  {
    Tensord w = Tensord::full(1, 1, 2.0, true);
    SGDConfigd cfg;
    cfg.learning_rate = 0.1;
    cfg.weight_decay = 0.05;
    SGDd opt({w}, cfg);

    // Paso 1: d_p = 0.5 + 0.05*2.0 = 0.6 -> w = 2.0 - 0.06 = 1.94
    w.accumulate_grad(Matrixd::Constant(1, 1, 0.5));
    opt.step();
    check(approx(w.item(), 1.94), "SGD + weight_decay paso 1 incorrecto");
    check(opt.step_count() == 1, "step_count debe ser 1");

    opt.zero_grad();
    check(w.const_grad().isZero(), "zero_grad debe limpiar gradiente");
  }

  // 2) SGD con momentum + dampening (fórmula exacta de PyTorch)
  {
    Tensord w = Tensord::full(1, 1, 1.0, true);
    SGDConfigd cfg;
    cfg.learning_rate = 0.1;
    cfg.momentum = 0.9;
    cfg.dampening = 0.2;
    SGDd opt({w}, cfg);

    // Paso 1: v1 = g1 = 0.5 -> w = 1.0 - 0.1*0.5 = 0.95
    w.accumulate_grad(Matrixd::Constant(1, 1, 0.5));
    opt.step();
    check(approx(w.item(), 0.95), "SGD momentum paso 1 incorrecto");

    // Paso 2: g2 = 1.0 -> v2 = 0.9*0.5 + (1-0.2)*1.0 = 1.25
    //         w = 0.95 - 0.1*1.25 = 0.825
    opt.zero_grad();
    w.accumulate_grad(Matrixd::Constant(1, 1, 1.0));
    opt.step();
    check(approx(w.item(), 0.825), "SGD momentum+dampening paso 2 incorrecto");
  }

  // 3) SGD con Nesterov
  {
    Tensord w = Tensord::full(1, 1, 1.0, true);
    SGDConfigd cfg;
    cfg.learning_rate = 0.1;
    cfg.momentum = 0.9;
    cfg.nesterov = true;
    SGDd opt({w}, cfg);

    // Paso 1: v1 = 0.5, d_p = 0.5 + 0.9*0.5 = 0.95 -> w = 1.0 - 0.095 = 0.905
    w.accumulate_grad(Matrixd::Constant(1, 1, 0.5));
    opt.step();
    check(approx(w.item(), 0.905), "SGD Nesterov paso 1 incorrecto");

    // Paso 2: g2 = 1.0, v2 = 0.9*0.5 + 1.0 = 1.45
    //         d_p = 1.0 + 0.9*1.45 = 2.305 -> w = 0.905 - 0.2305 = 0.6745
    opt.zero_grad();
    w.accumulate_grad(Matrixd::Constant(1, 1, 1.0));
    opt.step();
    check(approx(w.item(), 0.6745), "SGD Nesterov paso 2 incorrecto");
  }
}

void test_rmsprop_variants() {
  // 1) RMSprop estándar
  {
    Tensord w = Tensord::full(1, 1, 1.0, true);
    RMSpropConfigd cfg;
    cfg.learning_rate = 0.1;
    cfg.alpha = 0.9;
    cfg.eps = 1e-8;
    RMSpropd opt({w}, cfg);

    // Paso 1: g=2.0 -> sq = 0.1*4 = 0.4 -> w = 1.0 - 0.1*(2.0 / (sqrt(0.4)+1e-8))
    w.accumulate_grad(Matrixd::Constant(1, 1, 2.0));
    opt.step();
    const double expected = 1.0 - 0.1 * (2.0 / (std::sqrt(0.4) + 1e-8));
    check(approx(w.item(), expected), "RMSprop estándar paso 1 incorrecto");
  }

  // 2) RMSprop centered + momentum
  {
    Tensord w = Tensord::full(1, 1, 1.0, true);
    RMSpropConfigd cfg;
    cfg.learning_rate = 0.1;
    cfg.alpha = 0.9;
    cfg.eps = 1e-8;
    cfg.momentum = 0.5;
    cfg.centered = true;
    RMSpropd opt({w}, cfg);

    // Paso 1: g=2.0 -> sq = 0.4, g_avg = 0.2, var = 0.4 - 0.04 = 0.36
    //         denom = 0.6 + 1e-8, buf = 2.0 / denom -> w = 1.0 - 0.1*buf
    w.accumulate_grad(Matrixd::Constant(1, 1, 2.0));
    opt.step();
    const double denom1 = std::sqrt(0.36) + 1e-8;
    const double buf1 = 2.0 / denom1;
    const double w1 = 1.0 - 0.1 * buf1;
    check(approx(w.item(), w1), "RMSprop centered+momentum paso 1 incorrecto");
  }
}

void test_adam_and_adamw() {
  // Comparación directa: Adam (L2 acoplado) vs AdamW (desacoplado)
  const double lr = 0.1;
  const double b1 = 0.9;
  const double b2 = 0.999;
  const double eps = 1e-8;
  const double wd = 0.2;
  const double w0 = 3.0;
  const double g0 = 0.5;

  // Adam acoplado
  Tensord w_adam = Tensord::full(1, 1, w0, true);
  AdamConfigd cfg;
  cfg.learning_rate = lr;
  cfg.beta1 = b1;
  cfg.beta2 = b2;
  cfg.eps = eps;
  cfg.weight_decay = wd;
  cfg.decoupled_weight_decay = false;
  Adamd opt_adam({w_adam}, cfg);
  w_adam.accumulate_grad(Matrixd::Constant(1, 1, g0));
  opt_adam.step();

  const double g_coupled = g0 + wd * w0; // 1.1
  const double m1_a = (1.0 - b1) * g_coupled;
  const double v1_a = (1.0 - b2) * g_coupled * g_coupled;
  const double expected_adam =
      w0 - lr * ((m1_a / (1.0 - b1)) / (std::sqrt(v1_a / (1.0 - b2)) + eps));
  check(approx(w_adam.item(), expected_adam),
        "Adam (weight decay acoplado) paso 1 incorrecto");

  // AdamW desacoplado
  Tensord w_adamw = Tensord::full(1, 1, w0, true);
  AdamWd opt_adamw({w_adamw}, lr, b1, b2, eps, wd);
  check(opt_adamw.decoupled_weight_decay(),
        "AdamW debe activar decoupled_weight_decay=true");
  w_adamw.accumulate_grad(Matrixd::Constant(1, 1, g0));
  opt_adamw.step();

  const double m1_w = (1.0 - b1) * g0;
  const double v1_w = (1.0 - b2) * g0 * g0;
  const double expected_adamw =
      w0 * (1.0 - lr * wd) -
      lr * ((m1_w / (1.0 - b1)) / (std::sqrt(v1_w / (1.0 - b2)) + eps));
  check(approx(w_adamw.item(), expected_adamw),
        "AdamW (weight decay desacoplado) paso 1 incorrecto");

  // Con gradiente cero: AdamW sigue decayendo pesos, Adam sin wd previo no
  Tensord w_zero_g = Tensord::full(1, 1, 2.0, true);
  AdamWd opt_zero_g({w_zero_g}, 0.1, 0.9, 0.999, 1e-8, 0.5);
  w_zero_g.accumulate_grad(Matrixd::Zero(1, 1));
  opt_zero_g.step();
  check(approx(w_zero_g.item(), 2.0 * (1.0 - 0.1 * 0.5)),
        "AdamW debe aplicar weight decay desacoplado incluso con gradiente 0");
}

void test_gradient_clipping() {
  // 1) clip_grad_norm con dos tensores: [3, 0] y [0, 4] -> norma total = 5
  {
    Tensord a = Tensord::zeros(1, 2, true);
    Tensord b = Tensord::zeros(1, 2, true);
    Matrixd ga(1, 2);
    ga << 3.0, 0.0;
    Matrixd gb(1, 2);
    gb << 0.0, 4.0;
    a.accumulate_grad(ga);
    b.accumulate_grad(gb);

    std::vector<Tensord> params = {a, b};
    const double norm_before = clip_grad_norm(params, 2.5, 1e-12);
    check(approx(norm_before, 5.0, 1e-11),
          "clip_grad_norm debe devolver la norma previa exacta (5.0)");

    const double norm_after = std::sqrt(a.const_grad().squaredNorm() +
                                        b.const_grad().squaredNorm());
    check(approx(norm_after, 2.5, 1e-9),
          "Norma tras clip_grad_norm debe ser max_norm (2.5)");
    check(approx(a.const_grad()(0, 0), 1.5, 1e-9) &&
              approx(b.const_grad()(0, 1), 2.0, 1e-9),
          "clip_grad_norm debe escalar proporcionalmente preservando dirección");

    // Si norma <= max_norm no debe modificar nada
    const double norm_noop = clip_grad_norm(params, 10.0);
    check(approx(norm_noop, 2.5, 1e-9), "Norma en no-op incorrecta");
    check(approx(a.const_grad()(0, 0), 1.5, 1e-9),
          "clip_grad_norm no debe alterar gradientes bajo el umbral");
  }

  // 2) clip_grad_value y sobrecarga sobre Optimizer
  {
    Tensord a = Tensord::zeros(1, 3, true);
    Matrixd ga(1, 3);
    ga << -5.0, 0.5, 3.0;
    a.accumulate_grad(ga);

    SGDd opt({a}, 0.01);
    clip_grad_value(opt, 1.0);
    check(approx(a.const_grad()(0, 0), -1.0) &&
              approx(a.const_grad()(0, 1), 0.5) &&
              approx(a.const_grad()(0, 2), 1.0),
          "clip_grad_value debe saturar en [-clip_value, clip_value]");
  }

  // 3) float32 con gradiente enorme (evita overflow en norma al cuadrado)
  {
    Tensorf big = Tensorf::zeros(1, 2, true);
    Matrixf g(1, 2);
    g << 3e20f, 4e20f;
    big.accumulate_grad(g);
    std::vector<Tensorf> params = {big};
    const float norm_before = clip_grad_norm(params, 1.0f);
    check(std::isfinite(norm_before),
          "clip_grad_norm en float32 no debe desbordar con gradientes grandes");
    check(big.const_grad().allFinite(),
          "Gradientes recortados en float32 deben quedar finitos");
  }
}

void test_frozen_and_autograd_xor_convergence() {
  // Parámetro congelado y parámetro sin gradiente no deben alterarse
  {
    Tensord frozen = Tensord::full(1, 1, 5.0, false);
    Tensord unused = Tensord::full(1, 1, 7.0, true);
    Tensord active = Tensord::full(1, 1, 2.0, true);
    frozen.accumulate_grad(Matrixd::Constant(1, 1, 10.0));
    active.accumulate_grad(Matrixd::Constant(1, 1, 1.0));

    AdamWd opt({frozen, unused, active}, 0.1, 0.9, 0.999, 1e-8, 0.1);
    opt.step();
    check(frozen.item() == 5.0, "Parámetro congelado no debe modificarse");
    check(unused.item() == 7.0,
          "Parámetro sin gradiente no debe modificarse");
    check(active.item() < 2.0, "Parámetro activo debe actualizarse");
  }

  // Entrenamiento completo de XOR con autograd + AdamW (float32)
  Matrixf mX(4, 2);
  mX << 0.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 0.0f,
        1.0f, 1.0f;
  Matrixf mY(4, 1);
  mY << 0.0f, 1.0f, 1.0f, 0.0f;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
  auto rand_mat = [&](Eigen::Index r, Eigen::Index c) {
    return Matrixf::NullaryExpr(r, c, [&]() { return dist(rng); });
  };

  Tensorf X = Tensorf::from_matrix(mX, false);
  Tensorf Y = Tensorf::from_matrix(mY, false);
  Tensorf W1 = Tensorf::from_matrix(rand_mat(2, 8), true);
  Tensorf b1 = Tensorf::zeros(1, 8, true);
  Tensorf W2 = Tensorf::from_matrix(rand_mat(8, 1), true);
  Tensorf b2 = Tensorf::zeros(1, 1, true);

  AdamWf opt({W1, b1, W2, b2}, 0.05f, 0.9f, 0.999f, 1e-8f, 1e-4f);

  float final_loss = 0.0f;
  for (int epoch = 0; epoch < 400; ++epoch) {
    opt.zero_grad();
    Tensorf h = mini_ml::tanh(add_row_bias(matmul(X, W1), b1));
    Tensorf logits = add_row_bias(matmul(h, W2), b2);
    Tensorf loss = bce_with_logits_loss(Y, logits);
    final_loss = loss.item();
    loss.backward();
    clip_grad_norm(opt, 5.0f);
    opt.step();
  }

  check(std::isfinite(final_loss) && final_loss < 0.05f,
        "XOR con autograd + AdamW + clipping debe converger (loss < 0.05)");

  mini_ml::NoGradGuard ng;
  Tensorf preds =
      add_row_bias(matmul(mini_ml::tanh(add_row_bias(matmul(X, W1), b1)), W2),
                   b2);
  for (Eigen::Index i = 0; i < 4; ++i) {
    check((preds(i, 0) > 0.0f) == (mY(i, 0) > 0.5f),
          "Clasificación XOR con AdamW incorrecta");
  }
}

void test_validations() {
  Tensord w = Tensord::ones(2, 2, true);

  // Duplicados
  check_throws<std::invalid_argument>(
      [&]() { SGDd opt({w, w}, 0.01); },
      "Parámetros duplicados deben lanzar invalid_argument");

  // LR inválido en constructor y setter
  check_throws<std::invalid_argument>(
      [&]() { SGDd opt({w}, -0.01); },
      "learning_rate negativo debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      [&]() {
        SGDd opt({w}, 0.01);
        opt.set_learning_rate(std::numeric_limits<double>::quiet_NaN());
      },
      "set_learning_rate(NaN) debe lanzar invalid_argument");

  // Nesterov inválido
  check_throws<std::invalid_argument>(
      [&]() { SGDd opt({w}, 0.01, 0.0, 0.0, true); },
      "Nesterov con momentum == 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      [&]() { SGDd opt({w}, 0.01, 0.9, 0.0, true, 0.1); },
      "Nesterov con dampening != 0 debe lanzar invalid_argument");

  // RMSprop inválido
  check_throws<std::invalid_argument>(
      [&]() { RMSpropd opt({w}, 0.01, 1.5); },
      "RMSprop alpha > 1 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      [&]() { RMSpropd opt({w}, 0.01, 0.99, 0.0); },
      "RMSprop eps == 0 debe lanzar invalid_argument");

  // Adam / AdamW inválido
  check_throws<std::invalid_argument>(
      [&]() { Adamd opt({w}, 0.001, 1.0, 0.999); },
      "Adam beta1 == 1 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      [&]() { AdamWd opt({w}, 0.001, 0.9, 0.999, 1e-8, -0.01); },
      "AdamW weight_decay < 0 debe lanzar invalid_argument");

  // Clipping inválido
  std::vector<Tensord> params = {w};
  check_throws<std::invalid_argument>(
      [&]() { (void)clip_grad_norm(params, -1.0); },
      "clip_grad_norm con max_norm < 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      [&]() { clip_grad_value(params, -0.5); },
      "clip_grad_value con clip_value < 0 debe lanzar invalid_argument");
}

} // namespace

int main() {
  test_sgd_variants();
  test_rmsprop_variants();
  test_adam_and_adamw();
  test_gradient_clipping();
  test_frozen_and_autograd_xor_convergence();
  test_validations();

  if (g_failures > 0) {
    std::cerr << "test_optim: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_optim: OK\n";
  return 0;
}
