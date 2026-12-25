#pragma once

#include <cmath>
#include <stdexcept>

#include <mini_ml/core/types.hpp>

namespace mini_ml {

enum class Loss {
  MSE,
  MAE,
  Huber,
  BinaryCrossEntropy,
  BCEWithLogits,
  SoftmaxCrossEntropy
};

template <typename Scalar>
constexpr Scalar kDefaultHuberDelta = static_cast<Scalar>(1.0);

namespace detail {

template <typename Scalar>
void validate_loss_inputs(const Eigen::Ref<const MatrixT<Scalar>> &y_true,
                          const Eigen::Ref<const MatrixT<Scalar>> &y_pred,
                          Loss loss_type, Scalar huber_delta) {
  if (y_true.rows() != y_pred.rows() || y_true.cols() != y_pred.cols()) {
    throw std::invalid_argument(
        "loss: dimensiones de y_true y y_pred incompatibles.");
  }
  if (y_true.rows() == 0 || y_true.cols() == 0) {
    throw std::invalid_argument(
        "loss: y_true y y_pred deben contener al menos un elemento.");
  }
  if (loss_type == Loss::Huber &&
      (!std::isfinite(huber_delta) || huber_delta <= Scalar{0})) {
    throw std::invalid_argument("loss: huber_delta debe ser finito y > 0.");
  }
}

} // namespace detail

template <typename Scalar>
Scalar loss_value(const Eigen::Ref<const MatrixT<Scalar>> &y_true,
                  const Eigen::Ref<const MatrixT<Scalar>> &y_pred,
                  Loss loss_type,
                  Scalar huber_delta = kDefaultHuberDelta<Scalar>) {
  static_assert(is_supported_scalar_v<Scalar>,
                "mini_ml solo soporta float y double.");

  detail::validate_loss_inputs<Scalar>(y_true, y_pred, loss_type, huber_delta);

  using Array2D =
      Eigen::Array<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using ColArray = Eigen::Array<Scalar, Eigen::Dynamic, 1>;

  const Scalar total = static_cast<Scalar>(y_true.size());

  switch (loss_type) {
  case Loss::MSE:
    return (y_pred - y_true).squaredNorm() / total;

  case Loss::MAE:
    return (y_pred - y_true).array().abs().sum() / total;

  case Loss::Huber: {
    const Array2D diff = (y_pred - y_true).array();
    const Array2D abs_diff = diff.abs();
    const Array2D quad = static_cast<Scalar>(0.5) * diff.square();
    const Array2D lin =
        huber_delta * (abs_diff - static_cast<Scalar>(0.5) * huber_delta);
    return (abs_diff <= huber_delta).select(quad, lin).sum() / total;
  }

  case Loss::BinaryCrossEntropy: {
    const Scalar eps = ScalarTraits<Scalar>::bce_eps;
    const Scalar one = Scalar{1};
    const Array2D yp = y_pred.array().max(eps).min(one - eps);
    const auto yt = y_true.array();
    return -(yt * yp.log() + (one - yt) * (one - yp).log()).sum() / total;
  }

  case Loss::BCEWithLogits: {
    const Array2D z = y_pred.array();
    const auto y = y_true.array();
    const Array2D exp_neg_abs = (-z.abs()).exp();
    const Array2D log1p_exp =
        exp_neg_abs.unaryExpr([](Scalar v) { return std::log1p(v); });
    return (z.max(Scalar{0}) - z * y + log1p_exp).sum() / total;
  }

  case Loss::SoftmaxCrossEntropy: {
    const ColArray row_max = y_pred.rowwise().maxCoeff().array();
    const Array2D shifted = y_pred.array().colwise() - row_max;
    const ColArray log_sum_exp = shifted.exp().rowwise().sum().log();
    const Array2D log_probs = shifted.colwise() - log_sum_exp;
    const Scalar inv_n = Scalar{1} / static_cast<Scalar>(y_true.rows());
    return -(y_true.array() * log_probs).sum() * inv_n;
  }
  }

  throw std::invalid_argument("loss_value: función de pérdida no soportada.");
}

template <typename Scalar>
Scalar loss_and_grad(const Eigen::Ref<const MatrixT<Scalar>> &y_true,
                     const Eigen::Ref<const MatrixT<Scalar>> &y_pred,
                     Loss loss_type, Eigen::Ref<MatrixT<Scalar>> d_loss,
                     Scalar huber_delta = kDefaultHuberDelta<Scalar>) {
  static_assert(is_supported_scalar_v<Scalar>,
                "mini_ml solo soporta float y double.");

  detail::validate_loss_inputs<Scalar>(y_true, y_pred, loss_type, huber_delta);
  if (d_loss.rows() != y_true.rows() || d_loss.cols() != y_true.cols()) {
    throw std::invalid_argument(
        "loss_and_grad: dimensiones de d_loss incompatibles.");
  }

  using Array2D =
      Eigen::Array<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using ColArray = Eigen::Array<Scalar, Eigen::Dynamic, 1>;

  const Scalar total = static_cast<Scalar>(y_true.size());

  switch (loss_type) {
  case Loss::MSE: {
    const MatrixT<Scalar> diff = y_pred - y_true;
    d_loss = (Scalar{2} / total) * diff;
    return diff.squaredNorm() / total;
  }

  case Loss::MAE: {
    const Array2D diff = (y_pred - y_true).array();
    const Scalar loss = diff.abs().sum() / total;
    const Array2D sign = diff.unaryExpr([](Scalar x) -> Scalar {
      if (x > Scalar{0}) {
        return Scalar{1};
      }
      if (x < Scalar{0}) {
        return Scalar{-1};
      }
      return Scalar{0};
    });
    d_loss = (sign / total).matrix();
    return loss;
  }

  case Loss::Huber: {
    const Array2D diff = (y_pred - y_true).array();
    const Array2D abs_diff = diff.abs();
    const Array2D quad = static_cast<Scalar>(0.5) * diff.square();
    const Array2D lin =
        huber_delta * (abs_diff - static_cast<Scalar>(0.5) * huber_delta);
    const Scalar loss =
        (abs_diff <= huber_delta).select(quad, lin).sum() / total;
    d_loss = (diff.max(-huber_delta).min(huber_delta) / total).matrix();
    return loss;
  }

  case Loss::BinaryCrossEntropy: {
    const Scalar eps = ScalarTraits<Scalar>::bce_eps;
    const Scalar one = Scalar{1};
    const Array2D yp = y_pred.array().max(eps).min(one - eps);
    const auto yt = y_true.array();
    const Scalar loss =
        -(yt * yp.log() + (one - yt) * (one - yp).log()).sum() / total;
    const Array2D denom = (yp * (one - yp)).max(eps);
    d_loss = ((yp - yt) / denom / total).matrix();
    return loss;
  }

  case Loss::BCEWithLogits: {
    const Array2D z = y_pred.array();
    const auto y = y_true.array();
    const Array2D exp_neg_abs = (-z.abs()).exp();
    const Array2D log1p_exp =
        exp_neg_abs.unaryExpr([](Scalar v) { return std::log1p(v); });
    const Scalar loss = (z.max(Scalar{0}) - z * y + log1p_exp).sum() / total;
    const Array2D sig = (z >= Scalar{0})
                            .select(Scalar{1} / (Scalar{1} + exp_neg_abs),
                                    exp_neg_abs / (Scalar{1} + exp_neg_abs));
    d_loss = ((sig - y) / total).matrix();
    return loss;
  }

  case Loss::SoftmaxCrossEntropy: {
    const ColArray row_max = y_pred.rowwise().maxCoeff().array();
    const Array2D shifted = y_pred.array().colwise() - row_max;
    const Array2D exp_shifted = shifted.exp();
    const ColArray row_sum = exp_shifted.rowwise().sum();
    const ColArray log_sum_exp = row_sum.log();
    const Array2D log_probs = shifted.colwise() - log_sum_exp;

    const Scalar inv_n = Scalar{1} / static_cast<Scalar>(y_true.rows());
    const Scalar loss = -(y_true.array() * log_probs).sum() * inv_n;

    const Array2D probs = exp_shifted.colwise() / row_sum;
    const ColArray y_row_sum = y_true.rowwise().sum().array();
    d_loss = ((probs.colwise() * y_row_sum - y_true.array()) * inv_n).matrix();
    return loss;
  }
  }

  throw std::invalid_argument(
      "loss_and_grad: función de pérdida no soportada.");
}

template <typename Scalar>
MatrixT<Scalar> loss_grad(const Eigen::Ref<const MatrixT<Scalar>> &y_true,
                          const Eigen::Ref<const MatrixT<Scalar>> &y_pred,
                          Loss loss_type,
                          Scalar huber_delta = kDefaultHuberDelta<Scalar>) {
  MatrixT<Scalar> d_loss(y_true.rows(), y_true.cols());
  (void)loss_and_grad<Scalar>(y_true, y_pred, loss_type, d_loss, huber_delta);
  return d_loss;
}

} // namespace mini_ml
