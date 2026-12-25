#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include <mini_ml/mini_ml.hpp>

using mini_ml::activate;
using mini_ml::Activation;
using mini_ml::add_row_bias;
using mini_ml::bce_loss;
using mini_ml::bce_with_logits_loss;
using mini_ml::check_gradient;
using mini_ml::compute_loss;
using mini_ml::export_dot;
using mini_ml::GradModeGuard;
using mini_ml::huber_loss;
using mini_ml::is_grad_enabled;
using mini_ml::leaky_relu;
using mini_ml::Loss;
using mini_ml::mae_loss;
using mini_ml::matmul;
using mini_ml::Matrixd;
using mini_ml::Matrixf;
using mini_ml::mean;
using mini_ml::mse_loss;
using mini_ml::NoGradGuard;
using mini_ml::relu;
using mini_ml::sigmoid;
using mini_ml::softmax;
using mini_ml::softmax_cross_entropy_loss;
using mini_ml::sum;
using mini_ml::Tensord;
using mini_ml::Tensorf;
using mini_ml::transpose;
using mini_ml::write_dot_file;

namespace {

int g_failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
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

std::size_t count_occurrences(const std::string &text,
                              const std::string &needle) {
  std::size_t count = 0;
  std::size_t pos = 0;
  while ((pos = text.find(needle, pos)) != std::string::npos) {
    ++count;
    pos += needle.size();
  }
  return count;
}

struct ScopedFileRemover {
  std::string path;
  ~ScopedFileRemover() { std::remove(path.c_str()); }
};

void test_no_grad_guard() {
  check(is_grad_enabled(), "El registro de gradientes debe iniciar activado");

  Tensord x = Tensord::full(2, 2, 1.5, true);
  Tensord y = Tensord::full(2, 2, 0.5, false);
  Tensord bias = Tensord::full(1, 2, 0.25, true);
  const double expected_mse = mse_loss(y, relu(x + x)).item();

  {
    NoGradGuard ng1;
    check(!is_grad_enabled(), "NoGradGuard debe desactivar gradientes");

    // Cobertura de los 10 operadores básicos + activación + pérdida
    Tensord t_add = x + x;
    Tensord t_sub = x - y;
    Tensord t_neg = -x;
    Tensord t_mul = x * y;
    Tensord t_ms = 2.0 * x;
    Tensord t_mm = matmul(x, x);
    Tensord t_tr = transpose(x);
    Tensord t_bias = add_row_bias(x, bias);
    Tensord t_sum = sum(x);
    Tensord t_mean = mean(x);
    Tensord t_act = relu(t_add);
    Tensord t_loss = mse_loss(y, t_act);

    check(!t_add.requires_grad() && t_add.is_leaf(),
          "add en NoGradGuard no debe registrar grafo");
    check(!t_sub.requires_grad() && t_sub.is_leaf(),
          "sub en NoGradGuard no debe registrar grafo");
    check(!t_neg.requires_grad() && t_neg.is_leaf(),
          "neg en NoGradGuard no debe registrar grafo");
    check(!t_mul.requires_grad() && t_mul.is_leaf(),
          "mul en NoGradGuard no debe registrar grafo");
    check(!t_ms.requires_grad() && t_ms.is_leaf(),
          "mul_scalar en NoGradGuard no debe registrar grafo");
    check(!t_mm.requires_grad() && t_mm.is_leaf(),
          "matmul en NoGradGuard no debe registrar grafo");
    check(!t_tr.requires_grad() && t_tr.is_leaf(),
          "transpose en NoGradGuard no debe registrar grafo");
    check(!t_bias.requires_grad() && t_bias.is_leaf(),
          "add_row_bias en NoGradGuard no debe registrar grafo");
    check(!t_sum.requires_grad() && t_sum.is_leaf(),
          "sum en NoGradGuard no debe registrar grafo");
    check(!t_mean.requires_grad() && t_mean.is_leaf(),
          "mean en NoGradGuard no debe registrar grafo");
    check(!t_act.requires_grad() && t_act.is_leaf(),
          "Activación en NoGradGuard no debe registrar grafo");
    check(!t_loss.requires_grad() && t_loss.is_leaf(),
          "Pérdida en NoGradGuard no debe registrar grafo");
    check(std::abs(t_loss.item() - expected_mse) < 1e-12,
          "El valor de pérdida en NoGradGuard debe coincidir con el modo grad");

    // Ámbito anidado + re-habilitación explícita temporal
    {
      NoGradGuard ng2;
      check(!is_grad_enabled(), "NoGradGuard anidado debe seguir desactivado");
      {
        GradModeGuard enable(true);
        check(is_grad_enabled(), "GradModeGuard(true) debe reactivar");
        Tensord c = sigmoid(x);
        check(c.requires_grad() && !c.is_leaf(),
              "Operación bajo GradModeGuard(true) debe registrar grafo");
      }
      check(!is_grad_enabled(),
            "Al salir de GradModeGuard(true) debe restaurarse false");
    }
    check(!is_grad_enabled(),
          "Al salir del NoGradGuard interno debe seguir desactivado");
  }

  check(is_grad_enabled(), "Al salir de NoGradGuard debe restaurarse true");

  // Restauración segura ante excepciones
  try {
    NoGradGuard ng_exc;
    check(!is_grad_enabled(), "NoGradGuard activo antes de lanzar");
    throw std::runtime_error("test");
  } catch (const std::runtime_error &) {
  }
  check(is_grad_enabled(),
        "NoGradGuard debe restaurar el estado aunque se lance una excepción");
}

void test_fused_activations_gradcheck() {
  Matrixd mZ(2, 3);
  mZ << -1.3, 0.4, 1.7, 0.8, -0.6, 2.1;

  Matrixd mW(2, 3);
  mW << 0.7, -1.1, 0.3, -0.4, 0.9, 1.4;

  const Activation acts[] = {
      Activation::ReLU,    Activation::LeakyReLU, Activation::Sigmoid,
      Activation::Tanh,    Activation::Softmax,   Activation::Linear,
  };

  constexpr double alpha = 0.15;

  for (Activation act : acts) {
    Tensord z = Tensord::from_matrix(mZ, true);
    Tensord w = Tensord::from_matrix(mW, false);

    auto forward = [&]() { return sum(activate(z, act, alpha) * w); };

    Tensord out = forward();
    out.backward();

    const auto res = check_gradient(z.matrix(), z.const_grad(),
                                    [&]() { return forward().item(); });
    check(res.passed, "Activación fusionada falló gradcheck");
  }

  // Estabilidad en extremos (±1000) y helpers directos (forward + backward)
  Matrixd mExt(1, 3);
  mExt << -1000.0, 0.0, 1000.0;
  Tensord ext = Tensord::from_matrix(mExt, true);
  Tensord s_out = sigmoid(ext);
  Tensord t_out = mini_ml::tanh(ext);
  Tensord sm_out = softmax(ext);
  check(s_out.const_view().allFinite() && t_out.const_view().allFinite() &&
            sm_out.const_view().allFinite(),
        "Activaciones en extremos ±1000 deben ser finitas");
  sum(s_out + t_out + sm_out).backward();
  check(ext.const_grad().allFinite(),
        "Gradientes de activaciones en extremos ±1000 deben ser finitos");

  // Comprobación en float32 y deducción de leaky_alpha sin conflicto de tipo
  Matrixf mZf(1, 3);
  mZf << -2.0f, 0.5f, 1.5f;
  Tensorf zf = Tensorf::from_matrix(mZf, true);
  Tensorf af = leaky_relu(zf, 0.2);
  sum(af).backward();
  check(std::abs(zf.const_grad()(0, 0) - 0.2f) < 1e-6f &&
            std::abs(zf.const_grad()(0, 1) - 1.0f) < 1e-6f,
        "leaky_relu en float32 produjo gradiente incorrecto");

  // Tensores vacíos en activaciones (forward + backward bajo UBSan)
  for (Activation act : {Activation::ReLU, Activation::Sigmoid,
                         Activation::Tanh, Activation::Softmax}) {
    Tensord empty_z = Tensord::zeros(0, 3, true);
    Tensord empty_a = activate(empty_z, act);
    Matrixd empty_g(0, 3);
    empty_a.backward(empty_g);
    check(empty_z.has_grad() && empty_z.const_grad().rows() == 0,
          "Activación sobre tensor vacío debe completar backward sin errores");
  }
}

void test_fused_losses_gradcheck() {
  Matrixd mY(2, 3);
  mY << 0.6, 0.3, 0.1, 0.1, 0.2, 0.7;

  Matrixd mPred(2, 3);
  mPred << 1.5, -0.4, 0.55, -0.8, 0.6, 1.8;

  constexpr double delta = 0.75;
  const Loss losses[] = {
      Loss::MSE,
      Loss::MAE,
      Loss::Huber,
      Loss::BCEWithLogits,
      Loss::SoftmaxCrossEntropy,
  };

  for (Loss lt : losses) {
    Tensord y_true = Tensord::from_matrix(mY, false);
    Tensord y_pred = Tensord::from_matrix(mPred, true);

    auto forward = [&]() { return compute_loss(y_true, y_pred, lt, delta); };

    Tensord l = forward();
    l.backward();

    check(!y_true.has_grad(), "y_true no debe acumular gradiente");
    const auto res = check_gradient(y_pred.matrix(), y_pred.const_grad(),
                                    [&]() { return forward().item(); });
    check(res.passed, "Pérdida fusionada falló gradcheck");
  }

  // BinaryCrossEntropy sobre probabilidades en (0, 1)
  {
    Matrixd mP(2, 2);
    mP << 0.25, 0.8, 0.7, 0.35;
    Matrixd mYb(2, 2);
    mYb << 0.0, 1.0, 1.0, 0.0;

    Tensord y_true = Tensord::from_matrix(mYb, false);
    Tensord y_pred = Tensord::from_matrix(mP, true);
    auto forward = [&]() { return bce_loss(y_true, y_pred); };
    Tensord l = forward();
    l.backward();
    check(check_gradient(y_pred.matrix(), y_pred.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "bce_loss falló gradcheck");
  }

  // Pérdida compuesta (verifica escalado por grad_out(0, 0) en backward)
  {
    Tensord y_true = Tensord::from_matrix(mY, false);
    Tensord y_pred = Tensord::from_matrix(mPred, true);
    auto forward = [&]() {
      return 0.7 * mse_loss(y_true, y_pred) +
             0.3 * huber_loss(y_true, y_pred, delta) +
             0.2 * mae_loss(y_true, y_pred);
    };
    Tensord total = forward();
    total.backward();
    check(check_gradient(y_pred.matrix(), y_pred.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "Pérdida compuesta ponderada falló gradcheck");
  }

  // Pérdida con y_pred sin requires_grad no construye grafo
  {
    Tensord y_true = Tensord::from_matrix(mY, false);
    Tensord y_pred = Tensord::from_matrix(mPred, false);
    Tensord l = mse_loss(y_true, y_pred);
    check(!l.requires_grad() && l.is_leaf(),
          "compute_loss sin requires_grad en y_pred no debe registrar grafo");
  }

  // Deducción en float32 para huber_loss con literal double
  {
    Tensorf yt = Tensorf::zeros(2, 2, false);
    Tensorf yp = Tensorf::full(2, 2, 1.0f, true);
    Tensorf hl = huber_loss(yt, yp, 0.5);
    hl.backward();
    check(yp.has_grad() && yp.const_grad().allFinite(),
          "huber_loss en float32 debe producir gradiente finito");
  }

  // Validaciones de errores
  Tensord bad_y = Tensord::ones(2, 2, true);
  Tensord pred = Tensord::ones(2, 2, true);
  check_throws<std::invalid_argument>(
      [&]() { (void)mse_loss(bad_y, pred); },
      "compute_loss debe rechazar y_true con requires_grad=true");

  check_throws<std::invalid_argument>(
      [&]() { (void)mse_loss(Tensord::zeros(0, 2, false),
                             Tensord::zeros(0, 2, true)); },
      "compute_loss debe rechazar tensores vacíos");

  check_throws<std::invalid_argument>(
      [&]() { (void)mse_loss(Tensord::ones(2, 3, false),
                             Tensord::ones(3, 2, true)); },
      "compute_loss debe rechazar dimensiones incompatibles");

  check_throws<std::invalid_argument>(
      [&]() { (void)huber_loss(Tensord::ones(2, 2, false), pred, 0.0); },
      "huber_loss debe rechazar delta <= 0");
}

void test_mlp_autograd_end_to_end() {
  Matrixd mX(2, 3);
  mX << 0.7, -0.4, 0.5, -0.6, 0.9, -0.2;

  Matrixd mW1(3, 4);
  mW1 << 0.5, -0.4, 0.3, -0.6, -0.2, 0.7, -0.5, 0.4, 0.4, 0.2, -0.3, 0.5;
  Matrixd mb1(1, 4);
  mb1 << 0.15, -0.2, 0.3, -0.1;

  // Caso 1: Tanh + SoftmaxCrossEntropy
  {
    Matrixd mW2(4, 3);
    mW2 << 0.3, -0.2, 0.5, -0.5, 0.6, -0.1, 0.2, 0.3, -0.7, -0.4, 0.4, 0.5;
    Matrixd mb2(1, 3);
    mb2 << -0.1, 0.2, 0.05;
    Matrixd mY(2, 3);
    mY << 1.0, 0.0, 0.0, 0.0, 0.0, 1.0;

    Tensord X = Tensord::from_matrix(mX, true);
    Tensord W1 = Tensord::from_matrix(mW1, true);
    Tensord b1 = Tensord::from_matrix(mb1, true);
    Tensord W2 = Tensord::from_matrix(mW2, true);
    Tensord b2 = Tensord::from_matrix(mb2, true);
    Tensord Y = Tensord::from_matrix(mY, false);

    auto forward = [&]() {
      Tensord h = mini_ml::tanh(add_row_bias(matmul(X, W1), b1));
      Tensord logits = add_row_bias(matmul(h, W2), b2);
      return softmax_cross_entropy_loss(Y, logits);
    };

    Tensord l = forward();
    l.backward();

    check(check_gradient(X.matrix(), X.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "MLP SoftmaxCE: gradcheck X");
    check(check_gradient(W1.matrix(), W1.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "MLP SoftmaxCE: gradcheck W1");
    check(check_gradient(b1.matrix(), b1.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "MLP SoftmaxCE: gradcheck b1");
    check(check_gradient(W2.matrix(), W2.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "MLP SoftmaxCE: gradcheck W2");
    check(check_gradient(b2.matrix(), b2.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "MLP SoftmaxCE: gradcheck b2");
  }

  // Caso 2: LeakyReLU + BCEWithLogits
  {
    Matrixd mW2(4, 1);
    mW2 << 0.4, -0.6, 0.25, 0.7;
    Matrixd mb2(1, 1);
    mb2 << -0.15;
    Matrixd mY(2, 1);
    mY << 1.0, 0.0;

    Tensord X = Tensord::from_matrix(mX, true);
    Tensord W1 = Tensord::from_matrix(mW1, true);
    Tensord b1 = Tensord::from_matrix(mb1, true);
    Tensord W2 = Tensord::from_matrix(mW2, true);
    Tensord b2 = Tensord::from_matrix(mb2, true);
    Tensord Y = Tensord::from_matrix(mY, false);

    auto forward = [&]() {
      Tensord h = leaky_relu(add_row_bias(matmul(X, W1), b1), 0.1);
      Tensord logits = add_row_bias(matmul(h, W2), b2);
      return bce_with_logits_loss(Y, logits);
    };

    Tensord l = forward();
    l.backward();

    check(check_gradient(X.matrix(), X.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "MLP BCEWithLogits: gradcheck X");
    check(check_gradient(W1.matrix(), W1.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "MLP BCEWithLogits: gradcheck W1");
    check(check_gradient(b1.matrix(), b1.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "MLP BCEWithLogits: gradcheck b1");
    check(check_gradient(W2.matrix(), W2.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "MLP BCEWithLogits: gradcheck W2");
    check(check_gradient(b2.matrix(), b2.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "MLP BCEWithLogits: gradcheck b2");
  }
}

void test_dot_export() {
  Tensord x = Tensord::ones(2, 3, true);
  Tensord w = Tensord::ones(3, 2, true);
  Tensord b = Tensord::zeros(1, 2, true);
  Tensord y = Tensord::ones(2, 2, false);

  Tensord h = mini_ml::tanh(add_row_bias(matmul(x, w), b));
  Tensord loss = bce_with_logits_loss(y, h);

  const std::string dot = export_dot(loss, "mlp_step");
  check(dot.find("digraph mlp_step {") != std::string::npos,
        "DOT debe incluir cabecera digraph con nombre");
  check(dot.find("BCEWithLogitsLoss") != std::string::npos,
        "DOT debe incluir nodo BCEWithLogitsLoss");
  check(dot.find("Tanh") != std::string::npos, "DOT debe incluir nodo Tanh");
  check(dot.find("AddRowBias") != std::string::npos,
        "DOT debe incluir nodo AddRowBias");
  check(dot.find("MatMul") != std::string::npos,
        "DOT debe incluir nodo MatMul");
  check(dot.find("->") != std::string::npos, "DOT debe incluir aristas");

  // Nombres de grafo con caracteres especiales o vacíos producen DOT válido
  const std::string dot_quoted = export_dot(loss, "mlp-step 1");
  check(dot_quoted.find("digraph \"mlp-step 1\" {") != std::string::npos,
        "DOT debe entrecomillar nombres con guiones o espacios");
  const std::string dot_empty_name = export_dot(loss, "");
  check(dot_empty_name.find("digraph autograd_graph {") != std::string::npos,
        "DOT debe usar nombre por defecto si graph_name está vacío");

  // Deduplicación de nodos compartidos en grafo en diamante (x * x + x)
  Tensord d = sum(x * x + x);
  const std::string dot_diamond = export_dot(d);
  check(count_occurrences(dot_diamond, "label=\"Leaf\\n[2x3]") == 1,
        "Un tensor compartido en diamante debe aparecer una sola vez en DOT");

  // Escritura a archivo temporal con limpieza RAII
  const std::string tmp_path = "test_autograd_graph_tmp.dot";
  {
    ScopedFileRemover cleanup{tmp_path};
    write_dot_file(loss, tmp_path, "mlp_file");
    std::ifstream ifs(tmp_path);
    check(ifs.good(), "write_dot_file debe crear un archivo legible");
    std::ostringstream buf;
    buf << ifs.rdbuf();
    check(buf.str().find("digraph mlp_file {") != std::string::npos,
          "Contenido escrito por write_dot_file incorrecto");
  }

  check_throws<std::runtime_error>(
      [&]() {
        write_dot_file(loss, "/nonexistent_mini_ml_dir/out.dot", "err");
      },
      "write_dot_file debe lanzar runtime_error si no puede abrir la ruta");
}

} // namespace

int main() {
  test_no_grad_guard();
  test_fused_activations_gradcheck();
  test_fused_losses_gradcheck();
  test_mlp_autograd_end_to_end();
  test_dot_export();

  if (g_failures > 0) {
    std::cerr << "test_autograd_graph: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_autograd_graph: OK\n";
  return 0;
}
