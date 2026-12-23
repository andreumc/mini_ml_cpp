#pragma once

#include <stdexcept>

#include <mini_ml/core/types.hpp>

namespace mini_ml {

enum class Activation { ReLU, LeakyReLU, Sigmoid, Tanh, Softmax, Linear };

template <typename Scalar>
constexpr Scalar kDefaultLeakyAlpha = static_cast<Scalar>(0.01);

template <typename Scalar>
void activation_forward(const Eigen::Ref<const MatrixT<Scalar>> &Z,
                        Activation act, Eigen::Ref<MatrixT<Scalar>> out,
                        Scalar leaky_alpha = kDefaultLeakyAlpha<Scalar>) {
  static_assert(is_supported_scalar_v<Scalar>,
                "mini_ml solo soporta float y double.");

  if (Z.rows() != out.rows() || Z.cols() != out.cols()) {
    throw std::invalid_argument(
        "activation_forward: dimensiones de Z y out incompatibles.");
  }
  if (Z.rows() == 0 || Z.cols() == 0) {
    return;
  }

  using Array2D =
      Eigen::Array<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using ColArray = Eigen::Array<Scalar, Eigen::Dynamic, 1>;

  switch (act) {
  case Activation::ReLU:
    out = Z.cwiseMax(Scalar{0});
    return;
  case Activation::LeakyReLU:
    out = (Z.array() > Scalar{0})
              .select(Z.array(), leaky_alpha * Z.array())
              .matrix();
    return;
  case Activation::Sigmoid: {
    // e^(-|z|) nunca desborda aunque |z| sea muy grande
    const Array2D exp_neg_abs = (-Z.array().abs()).exp();
    out = (Z.array() >= Scalar{0})
              .select(Scalar{1} / (Scalar{1} + exp_neg_abs),
                      exp_neg_abs / (Scalar{1} + exp_neg_abs))
              .matrix();
    return;
  }
  case Activation::Tanh:
    out = Z.array().tanh().matrix();
    return;
  case Activation::Softmax: {
    const ColArray row_max = Z.rowwise().maxCoeff().array();
    const Array2D shifted = (Z.array().colwise() - row_max).exp();
    const ColArray row_sum = shifted.rowwise().sum();
    out = (shifted.colwise() / row_sum).matrix();
    return;
  }
  case Activation::Linear:
    out = Z;
    return;
  }
  throw std::invalid_argument("activation_forward: activación no soportada.");
}

template <typename Scalar>
MatrixT<Scalar>
activation_forward(const Eigen::Ref<const MatrixT<Scalar>> &Z, Activation act,
                   Scalar leaky_alpha = kDefaultLeakyAlpha<Scalar>) {
  MatrixT<Scalar> out(Z.rows(), Z.cols());
  activation_forward<Scalar>(Z, act, out, leaky_alpha);
  return out;
}

template <typename Scalar>
void activation_backward(const Eigen::Ref<const MatrixT<Scalar>> &Z,
                         const Eigen::Ref<const MatrixT<Scalar>> &A,
                         const Eigen::Ref<const MatrixT<Scalar>> &dA,
                         Activation act, Eigen::Ref<MatrixT<Scalar>> dZ,
                         Scalar leaky_alpha = kDefaultLeakyAlpha<Scalar>) {
  static_assert(is_supported_scalar_v<Scalar>,
                "mini_ml solo soporta float y double.");

  if (Z.rows() != A.rows() || Z.cols() != A.cols() ||
      Z.rows() != dA.rows() || Z.cols() != dA.cols() ||
      Z.rows() != dZ.rows() || Z.cols() != dZ.cols()) {
    throw std::invalid_argument(
        "activation_backward: dimensiones incompatibles.");
  }
  if (Z.rows() == 0 || Z.cols() == 0) {
    return;
  }

  using ColArray = Eigen::Array<Scalar, Eigen::Dynamic, 1>;

  switch (act) {
  case Activation::ReLU:
    dZ = (Z.array() > Scalar{0}).select(dA.array(), Scalar{0}).matrix();
    return;
  case Activation::LeakyReLU:
    dZ = (Z.array() > Scalar{0})
             .select(dA.array(), leaky_alpha * dA.array())
             .matrix();
    return;
  case Activation::Sigmoid:
    dZ = (dA.array() * A.array() * (Scalar{1} - A.array())).matrix();
    return;
  case Activation::Tanh:
    dZ = (dA.array() * (Scalar{1} - A.array().square())).matrix();
    return;
  case Activation::Softmax: {
    const ColArray dot = (dA.array() * A.array()).rowwise().sum();
    dZ = (A.array() * (dA.array().colwise() - dot)).matrix();
    return;
  }
  case Activation::Linear:
    dZ = dA;
    return;
  }
  throw std::invalid_argument("activation_backward: activación no soportada.");
}

template <typename Scalar>
MatrixT<Scalar>
activation_backward(const Eigen::Ref<const MatrixT<Scalar>> &Z,
                    const Eigen::Ref<const MatrixT<Scalar>> &A,
                    const Eigen::Ref<const MatrixT<Scalar>> &dA, Activation act,
                    Scalar leaky_alpha = kDefaultLeakyAlpha<Scalar>) {
  MatrixT<Scalar> dZ(Z.rows(), Z.cols());
  activation_backward<Scalar>(Z, A, dA, act, dZ, leaky_alpha);
  return dZ;
}

} // namespace mini_ml
