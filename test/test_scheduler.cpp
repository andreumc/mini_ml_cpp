#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>

#include <myelin/myelin.hpp>

using myelin::add_row_bias;
using myelin::bce_with_logits_loss;
using myelin::matmul;
using myelin::Matrixf;
using myelin::Tensord;
using myelin::Tensorf;
using myelin::optim::AdamWf;
using myelin::optim::ConstantLRd;
using myelin::optim::CosineAnnealingLRd;
using myelin::optim::CosineAnnealingLRf;
using myelin::optim::ExponentialLRd;
using myelin::optim::LinearWarmupLRd;
using myelin::optim::LRSchedulerd;
using myelin::optim::SGDd;
using myelin::optim::StepLRd;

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

void test_constant_lr() {
  Tensord w = Tensord::ones(1, 1, true);

  // 1) Constante puro por defecto
  {
    SGDd opt({w}, 0.1);
    ConstantLRd sched(opt);
    check(approx(opt.learning_rate(), 0.1), "ConstantLR por defecto paso 0");
    for (int i = 0; i < 5; ++i) {
      sched.step();
      check(approx(opt.learning_rate(), 0.1),
            "ConstantLR por defecto debe mantenerse constante");
    }
  }

  // 2) Factor permanente (total_iters == 0)
  {
    SGDd opt({w}, 0.2);
    ConstantLRd sched(opt, 0.5, 0);
    check(approx(opt.learning_rate(), 0.1),
          "ConstantLR factor=0.5 debe fijar 0.1 en paso 0");
    sched.step(10);
    check(approx(opt.learning_rate(), 0.1),
          "ConstantLR con total_iters=0 mantiene factor en cualquier paso");
  }

  // 3) Modo PyTorch con total_iters > 0
  {
    SGDd opt({w}, 0.4);
    ConstantLRd sched(opt, 0.25, 3);
    check(approx(opt.learning_rate(), 0.1), "ConstantLR paso 0 == 0.1");
    sched.step(); // paso 1
    check(approx(opt.learning_rate(), 0.1), "ConstantLR paso 1 == 0.1");
    sched.step(); // paso 2
    check(approx(opt.learning_rate(), 0.1), "ConstantLR paso 2 == 0.1");
    sched.step(); // paso 3 -> vuelve a base_lr
    check(approx(opt.learning_rate(), 0.4),
          "ConstantLR paso 3 debe restaurar base_lr");
    check(sched.last_step() == 3, "last_step debe ser 3");
  }
}

void test_step_lr() {
  Tensord w = Tensord::ones(1, 1, true);
  SGDd opt({w}, 1.0);
  StepLRd sched(opt, 3, 0.5);

  check(approx(opt.learning_rate(), 1.0), "StepLR paso 0 == 1.0");
  sched.step(); // 1
  sched.step(); // 2
  check(approx(opt.learning_rate(), 1.0), "StepLR paso 2 == 1.0");
  sched.step(); // 3
  check(approx(opt.learning_rate(), 0.5), "StepLR paso 3 == 0.5");
  sched.step(); // 4
  sched.step(); // 5
  check(approx(opt.learning_rate(), 0.5), "StepLR paso 5 == 0.5");
  sched.step(); // 6
  check(approx(opt.learning_rate(), 0.25), "StepLR paso 6 == 0.25");

  // Consulta pura lr_at sin modificar estado
  check(approx(sched.lr_at(9), 0.125), "StepLR lr_at(9) == 0.125");
  check(sched.last_step() == 6 && approx(opt.learning_rate(), 0.25),
        "lr_at no debe mutar el estado");

  // Salto directo y reset
  sched.step(12);
  check(approx(opt.learning_rate(), 0.0625), "StepLR step(12) == 0.0625");
  sched.reset();
  check(sched.last_step() == 0 && approx(opt.learning_rate(), 1.0),
        "reset debe volver al paso 0 y base_lr");
}

void test_exponential_lr() {
  Tensord w = Tensord::ones(1, 1, true);
  SGDd opt({w}, 0.5);
  ExponentialLRd sched(opt, 0.9);

  check(approx(opt.learning_rate(), 0.5), "ExponentialLR paso 0 == 0.5");
  for (std::size_t t = 1; t <= 10; ++t) {
    sched.step();
    const double expected = 0.5 * std::pow(0.9, static_cast<double>(t));
    check(approx(opt.learning_rate(), expected),
          "ExponentialLR paso exacto incorrecto");
  }

  // Sin deriva acumulativa en pasos grandes
  sched.step(50);
  check(approx(opt.learning_rate(), 0.5 * std::pow(0.9, 50.0)),
        "ExponentialLR paso 50 debe coincidir con fórmula analítica");
}

void test_linear_warmup_lr() {
  Tensord w = Tensord::ones(1, 1, true);

  // 1) Desde start_factor = 0.0
  {
    SGDd opt({w}, 0.1);
    LinearWarmupLRd sched(opt, 4, 0.0);
    check(approx(opt.learning_rate(), 0.0), "Warmup start=0 paso 0 == 0.0");
    sched.step(); // 1
    check(approx(opt.learning_rate(), 0.025), "Warmup start=0 paso 1 == 0.025");
    sched.step(); // 2
    check(approx(opt.learning_rate(), 0.05), "Warmup start=0 paso 2 == 0.05");
    sched.step(); // 3
    check(approx(opt.learning_rate(), 0.075), "Warmup start=0 paso 3 == 0.075");
    sched.step(); // 4
    check(approx(opt.learning_rate(), 0.1), "Warmup start=0 paso 4 == 0.1");
    sched.step(); // 5
    check(approx(opt.learning_rate(), 0.1),
          "Warmup tras warmup_steps debe mantenerse en base_lr");
  }

  // 2) Desde start_factor = 0.2
  {
    SGDd opt({w}, 0.1);
    LinearWarmupLRd sched(opt, 4, 0.2);
    check(approx(opt.learning_rate(), 0.02), "Warmup start=0.2 paso 0 == 0.02");
    sched.step(2);
    check(approx(opt.learning_rate(), 0.06), "Warmup start=0.2 paso 2 == 0.06");
    sched.step(4);
    check(approx(opt.learning_rate(), 0.1), "Warmup start=0.2 paso 4 == 0.1");
  }
}

void test_cosine_annealing_lr() {
  Tensord w = Tensord::ones(1, 1, true);

  // 1) Cosine sin warmup con clamp_after_t_max = true
  {
    SGDd opt({w}, 0.1);
    CosineAnnealingLRd sched(opt, 10, 0.01);

    check(approx(opt.learning_rate(), 0.1), "Cosine paso 0 == base_lr");
    sched.step(5);
    check(approx(opt.learning_rate(), 0.055),
          "Cosine punto medio == (base_lr + eta_min) / 2");
    sched.step(10);
    check(approx(opt.learning_rate(), 0.01), "Cosine en t_max == eta_min");
    sched.step(25);
    check(approx(opt.learning_rate(), 0.01),
          "Cosine con clamp debe quedarse en eta_min tras t_max");
  }

  // 2) Cosine periódico (clamp_after_t_max = false)
  {
    SGDd opt({w}, 0.1);
    CosineAnnealingLRd sched(opt, 10, 0.01, 0, 0.0, false);

    sched.step(10);
    check(approx(opt.learning_rate(), 0.01), "Cosine periódico t_max == eta_min");
    sched.step(20);
    check(approx(opt.learning_rate(), 0.1),
          "Cosine periódico en 2*t_max debe volver a base_lr");
  }

  // 3) Cosine + warmup lineal (polimorfismo a través de LRSchedulerd)
  {
    SGDd opt({w}, 0.1);
    std::unique_ptr<LRSchedulerd> sched =
        std::make_unique<CosineAnnealingLRd>(opt, 14, 0.01, 4, 0.2);

    check(approx(opt.learning_rate(), 0.02),
          "Warmup+Cosine paso 0 == 0.2 * base_lr");
    sched->step(2);
    check(approx(opt.learning_rate(), 0.06),
          "Warmup+Cosine paso 2 == mitad del warmup");
    sched->step(4);
    check(approx(opt.learning_rate(), 0.1),
          "Warmup+Cosine en warmup_steps == base_lr");
    sched->step(9); // 5 de 10 pasos de decaimiento
    check(approx(opt.learning_rate(), 0.055),
          "Warmup+Cosine en mitad del coseno == 0.055");
    sched->step(14);
    check(approx(opt.learning_rate(), 0.01),
          "Warmup+Cosine en t_max == eta_min");
    sched->step(20);
    check(approx(opt.learning_rate(), 0.01),
          "Warmup+Cosine clamped tras t_max == eta_min");
  }
}

void test_xor_training_with_cosine_warmup() {
  Matrixf mX(4, 2);
  mX << 0.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 0.0f,
        1.0f, 1.0f;
  Matrixf mY(4, 1);
  mY << 0.0f, 1.0f, 1.0f, 0.0f;

  std::mt19937 rng(7);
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

  constexpr std::size_t kEpochs = 400;
  AdamWf opt({W1, b1, W2, b2}, 0.08f, 0.9f, 0.999f, 1e-8f, 1e-4f);
  CosineAnnealingLRf sched(opt, kEpochs, 0.005f, 20, 0.1f);

  check(approx(opt.learning_rate(), 0.008, 1e-6),
        "XOR Cosine+Warmup debe iniciar en 0.1 * base_lr");

  float final_loss = 0.0f;
  for (std::size_t epoch = 0; epoch < kEpochs; ++epoch) {
    opt.zero_grad();
    Tensorf h = myelin::tanh(add_row_bias(matmul(X, W1), b1));
    Tensorf logits = add_row_bias(matmul(h, W2), b2);
    Tensorf loss = bce_with_logits_loss(Y, logits);
    final_loss = loss.item();
    loss.backward();
    opt.step();
    sched.step();
  }

  check(approx(opt.learning_rate(), 0.005, 1e-6),
        "XOR Cosine+Warmup debe terminar en eta_min");
  check(std::isfinite(final_loss) && final_loss < 0.05f,
        "XOR con AdamW + CosineAnnealingLR+Warmup debe converger");
}

void test_validations() {
  Tensord w = Tensord::ones(1, 1, true);
  SGDd opt({w}, 0.1);
  const double nan = std::numeric_limits<double>::quiet_NaN();

  check_throws<std::invalid_argument>(
      [&]() { ConstantLRd s(opt, -0.1); },
      "ConstantLR factor < 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      [&]() { ConstantLRd s(opt, nan); },
      "ConstantLR factor NaN debe lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      [&]() { StepLRd s(opt, 0, 0.5); },
      "StepLR step_size == 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      [&]() { StepLRd s(opt, 5, -0.5); },
      "StepLR gamma < 0 debe lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      [&]() { ExponentialLRd s(opt, 0.0); },
      "ExponentialLR gamma == 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      [&]() { ExponentialLRd s(opt, -0.9); },
      "ExponentialLR gamma < 0 debe lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      [&]() { LinearWarmupLRd s(opt, 0, 0.1); },
      "LinearWarmupLR warmup_steps == 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      [&]() { LinearWarmupLRd s(opt, 5, 1.5); },
      "LinearWarmupLR start_factor > 1 debe lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      [&]() { CosineAnnealingLRd s(opt, 0, 0.0); },
      "CosineAnnealingLR t_max == 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      [&]() { CosineAnnealingLRd s(opt, 10, 0.2); },
      "CosineAnnealingLR eta_min > base_lr debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      [&]() { CosineAnnealingLRd s(opt, 10, -0.01); },
      "CosineAnnealingLR eta_min < 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      [&]() { CosineAnnealingLRd s(opt, 10, 0.0, 10); },
      "CosineAnnealingLR warmup_steps >= t_max debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      [&]() { CosineAnnealingLRd s(opt, 10, 0.0, 3, -0.1); },
      "CosineAnnealingLR warmup_start_factor < 0 debe lanzar invalid_argument");
}

} // namespace

int main() {
  test_constant_lr();
  test_step_lr();
  test_exponential_lr();
  test_linear_warmup_lr();
  test_cosine_annealing_lr();
  test_xor_training_with_cosine_warmup();
  test_validations();

  if (g_failures > 0) {
    std::cerr << "test_scheduler: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_scheduler: OK\n";
  return 0;
}
