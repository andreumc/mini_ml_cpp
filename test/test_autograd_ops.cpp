#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include <mini_ml/autograd/autograd.hpp>
#include <mini_ml/core/gradcheck.hpp>

using mini_ml::add_row_bias;
using mini_ml::check_gradient;
using mini_ml::matmul;
using mini_ml::Matrixd;
using mini_ml::Matrixf;
using mini_ml::mean;
using mini_ml::sum;
using mini_ml::Tensord;
using mini_ml::Tensorf;
using mini_ml::transpose;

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

void test_basic_ops_gradcheck() {
  Matrixd ma(2, 3);
  ma << 1.2, -0.7, 0.5, -1.1, 0.9, 2.0;

  Matrixd mb(2, 3);
  mb << -0.4, 1.5, -0.8, 0.6, -1.3, 0.3;

  Matrixd mc(3, 2);
  mc << 0.7, -0.5, 1.1, 0.4, -0.6, 0.8;

  Matrixd mbias(1, 2);
  mbias << 0.25, -0.45;

  // 1) Elementwise: add, sub, neg, mul, scalar mul, mean
  {
    Tensord a = Tensord::from_matrix(ma, true);
    Tensord b = Tensord::from_matrix(mb, true);

    auto forward = [&]() {
      Tensord expr = (-a + 2.5 * b) * (a - b * 0.5);
      return mean(expr);
    };

    Tensord loss = forward();
    check(!loss.is_leaf() && loss.op_name() == "Mean" &&
              loss.num_parents() == 1,
          "Metadatos de autograd incorrectos en Mean");
    loss.backward();

    check(check_gradient(a.matrix(), a.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "gradcheck falló en a (elementwise)");
    check(check_gradient(b.matrix(), b.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "gradcheck falló en b (elementwise)");
  }

  // 2) Álgebra lineal: matmul + transpose + add_row_bias + sum
  {
    Tensord a = Tensord::from_matrix(ma, true);
    Tensord c = Tensord::from_matrix(mc, true);
    Tensord bias = Tensord::from_matrix(mbias, true);

    auto forward = [&]() {
      Tensord mm = matmul(a, c);
      Tensord shifted = add_row_bias(mm, bias);
      Tensord t = transpose(shifted);
      return sum(t * t);
    };

    Tensord loss = forward();
    loss.backward();

    check(check_gradient(a.matrix(), a.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "gradcheck falló en a (matmul/bias/transpose)");
    check(check_gradient(c.matrix(), c.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "gradcheck falló en c (matmul/bias/transpose)");
    check(check_gradient(bias.matrix(), bias.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "gradcheck falló en bias (add_row_bias)");
  }
}

void test_diamond_graph_and_accumulation() {
  // El mismo nodo 'x' se reutiliza por varias ramas y en la misma operación
  Matrixd mx(2, 2);
  mx << 0.8, -0.6, 1.1, 0.4;

  Tensord x = Tensord::from_matrix(mx, true);

  auto forward = [&]() {
    Tensord p = x * x;                       // misma hoja en ambos operandos
    Tensord q = matmul(x, transpose(x));     // misma hoja directa y transpuesta
    Tensord r = p + q;                       // convergencia (diamante)
    Tensord s = r * 0.5 + p * 1.5 - q * 0.2; // múltiples rutas a 'p' y 'q'
    return sum(s);
  };

  Tensord out = forward();
  out.backward();

  const auto res = check_gradient(x.matrix(), x.const_grad(),
                                  [&]() { return forward().item(); });
  check(res.passed, "Grafo en diamante con nodo reutilizado falló gradcheck");

  // Segunda llamada a backward sin zero_grad debe acumular (+=)
  const Matrixd first_grad = x.const_grad();
  Tensord out2 = forward();
  out2.backward();
  check((x.const_grad() - 2.0 * first_grad).cwiseAbs().maxCoeff() < 1e-12,
        "Llamadas sucesivas a backward deben acumular gradientes");

  x.zero_grad();
  check(x.const_grad().isZero(), "zero_grad debe limpiar el gradiente");

  // Subgrafo compartido: dos salidas sobre un mismo nodo intermedio
  // dz1/dx = 2, dz2/dx = 6 => acumulado = 8 (no debe duplicar grad de 'y')
  Tensord y = 2.0 * x;
  Tensord z1 = sum(y);
  Tensord z2 = sum(3.0 * y);
  z1.backward();
  z2.backward();
  check((x.const_grad() - Matrixd::Constant(2, 2, 8.0)).cwiseAbs().maxCoeff() <
            1e-12,
        "backward() sobre subgrafo compartido no debe duplicar gradientes "
        "intermedios");
}

void test_two_layer_affine_chain() {
  Matrixd mX(2, 3);
  mX << 0.5, -1.0, 0.8, -0.3, 0.7, 1.2;

  Matrixd mW1(3, 4);
  mW1 << 0.4, -0.3, 0.6, -0.2, -0.5, 0.8, -0.1, 0.3, 0.2, 0.5, -0.7, 0.4;

  Matrixd mb1(1, 4);
  mb1 << 0.1, -0.2, 0.3, -0.05;

  Matrixd mW2(4, 2);
  mW2 << 0.6, -0.4, -0.2, 0.7, 0.3, 0.5, -0.8, 0.1;

  Matrixd mb2(1, 2);
  mb2 << -0.15, 0.25;

  Matrixd mY(2, 2);
  mY << 1.0, -0.5, -0.2, 0.9;

  Tensord X = Tensord::from_matrix(mX, true);
  Tensord W1 = Tensord::from_matrix(mW1, true);
  Tensord b1 = Tensord::from_matrix(mb1, true);
  Tensord W2 = Tensord::from_matrix(mW2, true);
  Tensord b2 = Tensord::from_matrix(mb2, true);
  Tensord Y = Tensord::from_matrix(mY, false);

  auto forward = [&]() {
    Tensord z1 = add_row_bias(matmul(X, W1), b1);
    Tensord h1 = z1 * z1; // no linealidad cuadrática diferenciable
    Tensord z2 = add_row_bias(matmul(h1, W2), b2);
    Tensord diff = z2 - Y;
    return mean(diff * diff);
  };

  Tensord loss = forward();
  loss.backward();

  check(!Y.has_grad(), "Target con requires_grad=false no debe recibir grad");
  check(check_gradient(X.matrix(), X.const_grad(),
                       [&]() { return forward().item(); })
            .passed,
        "Cadena 2 capas: gradcheck X");
  check(check_gradient(W1.matrix(), W1.const_grad(),
                       [&]() { return forward().item(); })
            .passed,
        "Cadena 2 capas: gradcheck W1");
  check(check_gradient(b1.matrix(), b1.const_grad(),
                       [&]() { return forward().item(); })
            .passed,
        "Cadena 2 capas: gradcheck b1");
  check(check_gradient(W2.matrix(), W2.const_grad(),
                       [&]() { return forward().item(); })
            .passed,
        "Cadena 2 capas: gradcheck W2");
  check(check_gradient(b2.matrix(), b2.const_grad(),
                       [&]() { return forward().item(); })
            .passed,
        "Cadena 2 capas: gradcheck b2");
}

void test_float_vjp_detach_and_errors() {
  // Verificación rápida en float32 + backward no escalar (VJP)
  Matrixf ma(2, 2);
  ma << 1.0f, 2.0f, 3.0f, 4.0f;
  Matrixf mg(2, 2);
  mg << 0.5f, -1.0f, 2.0f, 0.25f;

  Tensorf a = Tensorf::from_matrix(ma, true);
  Tensorf y = 3.0f * a;
  y.backward(mg);
  check((a.const_grad() - 3.0f * mg).cwiseAbs().maxCoeff() < 1e-6f,
        "backward(grad_output) en float32 incorrecto");

  // detach() corta el flujo de gradiente
  Tensord x = Tensord::full(2, 2, 2.0, true);
  Tensord detached = x.detach();
  check(!detached.requires_grad() && detached.is_leaf(),
        "detach() debe devolver hoja sin requires_grad");
  Tensord z = sum(x * detached); // d/dx (x * const(2)) = 2, no 4
  z.backward();
  check((x.const_grad() - Matrixd::Constant(2, 2, 2.0)).cwiseAbs().maxCoeff() <
            1e-12,
        "detach() debe impedir que el gradiente fluya por la rama desconectada");

  // Operaciones sin requires_grad no construyen grafo
  Tensord c1 = Tensord::ones(2, 2, false);
  Tensord c2 = Tensord::ones(2, 2, false);
  Tensord c3 = c1 + c2;
  check(!c3.requires_grad() && c3.is_leaf(),
        "Operación con entradas sin gradiente no debe construir grafo");
  check_throws<std::logic_error>(
      [&]() { sum(c3).backward(); },
      "backward() sobre tensor sin requires_grad debe lanzar logic_error");

  // Tensores vacíos (0 filas o 0 cols) seguros en forward y backward
  Tensord empty_a = Tensord::zeros(0, 3, true);
  Tensord empty_b = Tensord::zeros(3, 2, true);
  Tensord empty_mm = matmul(empty_a, empty_b);
  check(empty_mm.rows() == 0 && empty_mm.cols() == 2,
        "matmul con tensor vacío debe preservar forma (0, 2)");
  Tensord empty_s = sum(empty_mm);
  check(empty_s.item() == 0.0, "sum sobre tensor vacío debe devolver 0");
  empty_s.backward();
  check(empty_b.has_grad() && empty_b.const_grad().isZero(),
        "backward de matmul vacío debe producir gradiente cero en operando no "
        "vacío");

  // Validaciones de errores
  check_throws<std::logic_error>(
      [&]() { (x + x).backward(); },
      "backward() sin grad_output sobre tensor 2x2 debe lanzar logic_error");

  check_throws<std::invalid_argument>(
      [&]() { (void)(Tensord::ones(2, 3) + Tensord::ones(3, 2)); },
      "add con formas distintas debe lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      [&]() { (void)matmul(Tensord::ones(2, 3), Tensord::ones(2, 4)); },
      "matmul con dimensiones internas distintas debe lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      [&]() { (void)add_row_bias(Tensord::ones(2, 3), Tensord::ones(2, 3)); },
      "add_row_bias con bias de 2 filas debe lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      [&]() { (void)mean(Tensord::zeros(0, 3)); },
      "mean sobre tensor vacío debe lanzar invalid_argument");
}

} // namespace

int main() {
  test_basic_ops_gradcheck();
  test_diamond_graph_and_accumulation();
  test_two_layer_affine_chain();
  test_float_vjp_detach_and_errors();

  if (g_failures > 0) {
    std::cerr << "test_autograd_ops: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_autograd_ops: OK\n";
  return 0;
}
