#pragma once

#include <Eigen/Dense>
#include <type_traits>

namespace mini_ml {

template <typename Scalar>
inline constexpr bool is_supported_scalar_v =
    std::is_same_v<Scalar, float> || std::is_same_v<Scalar, double>;

template <typename Scalar> struct ScalarTraits;

template <> struct ScalarTraits<float> {
  static constexpr float bce_eps = 1e-6f;
  static constexpr float adam_eps = 1e-8f;
  static constexpr float gradcheck_eps = 1e-3f;
};

template <> struct ScalarTraits<double> {
  static constexpr double bce_eps = 1e-12;
  static constexpr double adam_eps = 1e-8;
  static constexpr double gradcheck_eps = 1e-6;
};

// RowMajor para compatibilidad directa con buffers tipo C / NumPy
template <typename Scalar>
using MatrixT =
    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template <typename Scalar>
using RowVectorT = Eigen::Matrix<Scalar, 1, Eigen::Dynamic, Eigen::RowMajor>;

template <typename Scalar>
using VectorT = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

using Matrixf = MatrixT<float>;
using Matrixd = MatrixT<double>;
using Matrix = Matrixf;

using RowVectorf = RowVectorT<float>;
using RowVectord = RowVectorT<double>;
using RowVector = RowVectorf;

using Vectorf = VectorT<float>;
using Vectord = VectorT<double>;
using Vector = Vectorf;

} // namespace mini_ml
