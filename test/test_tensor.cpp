#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <mini_ml/autograd/tensor.hpp>
#include <mini_ml/core/gradcheck.hpp>

using mini_ml::check_gradient;
using mini_ml::Device;
using mini_ml::device_name;
using mini_ml::Matrixd;
using mini_ml::MatrixT;
using mini_ml::Tensord;
using mini_ml::TensorT;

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

template <typename Scalar> void test_factories_and_handle_semantics() {
  using Mat = MatrixT<Scalar>;
  using Ten = TensorT<Scalar>;

  const Ten z = Ten::zeros(2, 3);
  check(z.rows() == 2 && z.cols() == 3 && z.size() == 6 && !z.empty(),
        "zeros: forma incorrecta");
  check(z.is_cpu() && !z.is_cuda() && !z.is_view(),
        "zeros: metadatos de dispositivo/vista incorrectos");
  check(!z.requires_grad() && !z.has_grad(),
        "zeros: requires_grad y has_grad deben ser false por defecto");
  check(z.const_view().isZero(), "zeros: los elementos deben ser 0");

  const Ten f = Ten::full(2, 2, static_cast<Scalar>(3.5), true);
  check(f.requires_grad(), "full: requires_grad debe ser true");
  check(f(1, 0) == static_cast<Scalar>(3.5), "full: valor incorrecto");

  // from_ref desde una submatriz (Eigen::Block)
  Mat big(4, 3);
  big << static_cast<Scalar>(1), static_cast<Scalar>(2), static_cast<Scalar>(3),
      static_cast<Scalar>(4), static_cast<Scalar>(5), static_cast<Scalar>(6),
      static_cast<Scalar>(7), static_cast<Scalar>(8), static_cast<Scalar>(9),
      static_cast<Scalar>(10), static_cast<Scalar>(11), static_cast<Scalar>(12);
  Ten sub = Ten::from_ref(big.topRows(2), true);
  check(sub.rows() == 2 && sub.cols() == 3, "from_ref: forma incorrecta");
  check(sub(1, 2) == static_cast<Scalar>(6), "from_ref: contenido incorrecto");

  // Copia ligera comparte almacenamiento (semántica de handle)
  Ten alias = sub;
  check(alias.same_storage(sub), "Copia de Tensor debe compartir impl_");
  alias(0, 0) = static_cast<Scalar>(99);
  check(sub(0, 0) == static_cast<Scalar>(99),
        "Mutación en alias debe reflejarse en el original");

  // clone() crea copia independiente
  Ten cloned = sub.clone(true);
  check(!cloned.same_storage(sub), "clone() no debe compartir impl_");
  check(cloned.requires_grad(), "clone(true) debe conservar requires_grad");
  cloned(0, 0) = static_cast<Scalar>(-7);
  check(sub(0, 0) == static_cast<Scalar>(99),
        "Mutación en clone() no debe alterar el original");

  // item() en tensor 1x1
  Ten scalar = Ten::full(1, 1, static_cast<Scalar>(42));
  check(scalar.item() == static_cast<Scalar>(42),
        "item() debe devolver el escalar único");
}

template <typename Scalar> void test_external_zero_copy_view() {
  using Ten = TensorT<Scalar>;

  std::vector<Scalar> buffer = {static_cast<Scalar>(1), static_cast<Scalar>(2),
                                static_cast<Scalar>(3), static_cast<Scalar>(4),
                                static_cast<Scalar>(5), static_cast<Scalar>(6)};

  Ten v = Ten::from_external(buffer.data(), 2, 3);
  check(v.is_view(), "from_external debe marcar is_view() == true");
  check(v.data_ptr() == buffer.data(),
        "from_external debe apuntar al buffer original sin copiar");
  check(v(1, 0) == static_cast<Scalar>(4), "Lectura RowMajor incorrecta");

  // Modificar la vista Eigen escribe directamente sobre buffer
  v.view()(0, 2) = static_cast<Scalar>(30);
  check(buffer[2] == static_cast<Scalar>(30),
        "Escritura en view() debe reflejarse en el buffer externo");

  // matrix() no está permitido en vistas externas
  check_throws<std::logic_error>(
      [&]() { (void)v.matrix(); },
      "matrix() sobre vista externa debe lanzar logic_error");

  // clone() materializa una copia propietaria independiente
  Ten owned = v.clone();
  check(!owned.is_view(), "clone() de una vista debe ser propietario");
  owned.matrix()(0, 2) = static_cast<Scalar>(-5);
  check(buffer[2] == static_cast<Scalar>(30),
        "clone() de vista no debe alterar el buffer externo");
}

void test_gradients_and_gradcheck_interop() {
  Matrixd m(2, 2);
  m << 1.5, -2.0, 0.5, 3.0;

  Tensord t = Tensord::from_matrix(m, true);
  check(!t.has_grad(), "Gradiente no debe reservarse hasta que se necesite");

  // Acumulación (+=) en dos pasos
  Matrixd g1 = Matrixd::Ones(2, 2);
  Matrixd g2 = 2.0 * Matrixd::Ones(2, 2);
  t.accumulate_grad(g1);
  check(t.has_grad(), "accumulate_grad debe marcar has_grad() == true");
  t.accumulate_grad(g2);
  check((t.const_grad() - 3.0 * Matrixd::Ones(2, 2)).cwiseAbs().maxCoeff() <
            1e-12,
        "accumulate_grad debe sumar gradientes (+=)");

  t.zero_grad();
  check(t.has_grad() && t.const_grad().isZero(),
        "zero_grad debe poner a cero conservando el buffer");

  // Interoperabilidad directa con check_gradient(t.matrix(), t.const_grad(), f)
  t.accumulate_grad(2.0 * t.const_matrix());
  const auto res = check_gradient(t.matrix(), t.const_grad(), [&]() {
    return t.const_view().squaredNorm();
  });
  check(res.passed, "Tensor debe interoperar directamente con check_gradient");
}

void test_device_and_validations() {
  Tensord t = Tensord::ones(2, 2);
  check(std::string(device_name(t.device())) == "CPU",
        "device_name(CPU) incorrecto");

  Tensord same = t.to(Device::CPU);
  check(same.same_storage(t), "to(CPU) sobre tensor CPU debe ser no-op");

  check_throws<std::runtime_error>(
      [&]() { (void)t.to(Device::CUDA); },
      "to(CUDA) sin soporte CUDA debe lanzar runtime_error");

  check_throws<std::invalid_argument>(
      []() { (void)Tensord::zeros(-1, 2); },
      "Dimensiones negativas deben lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      []() { (void)Tensord::from_external(nullptr, 2, 2); },
      "from_external con nullptr y tamaño > 0 debe lanzar invalid_argument");

  check_throws<std::out_of_range>(
      [&]() { (void)t(2, 0); },
      "Acceso fuera de rango debe lanzar out_of_range");

  check_throws<std::logic_error>(
      [&]() { (void)t.item(); },
      "item() en tensor 2x2 debe lanzar logic_error");

  check_throws<std::logic_error>(
      [&]() { (void)t.const_grad(); },
      "const_grad() sin gradiente debe lanzar logic_error");

  Matrixd bad_g = Matrixd::Ones(3, 2);
  check_throws<std::invalid_argument>(
      [&]() { t.accumulate_grad(bad_g); },
      "accumulate_grad con forma incorrecta debe lanzar invalid_argument");

  // Tensor vacío válido
  Tensord empty_t;
  check(empty_t.empty() && empty_t.size() == 0,
        "Constructor por defecto debe crear tensor vacío");
}

} // namespace

int main() {
  test_factories_and_handle_semantics<float>();
  test_factories_and_handle_semantics<double>();
  test_external_zero_copy_view<float>();
  test_external_zero_copy_view<double>();
  test_gradients_and_gradcheck_interop();
  test_device_and_validations();

  if (g_failures > 0) {
    std::cerr << "test_tensor: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_tensor: OK\n";
  return 0;
}
