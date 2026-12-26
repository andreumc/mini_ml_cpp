#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <mini_ml/autograd/tensor.hpp>

namespace mini_ml::optim {

namespace detail {

template <typename Scalar>
void validate_non_negative(Scalar value, const char *name) {
  if (!std::isfinite(value) || value < Scalar{0}) {
    throw std::invalid_argument(std::string(name) +
                                " debe ser finito y >= 0.");
  }
}

template <typename Scalar>
void validate_positive(Scalar value, const char *name) {
  if (!std::isfinite(value) || value <= Scalar{0}) {
    throw std::invalid_argument(std::string(name) +
                                " debe ser finito y > 0.");
  }
}

template <typename Scalar>
void validate_unit_open_right(Scalar value, const char *name) {
  if (!std::isfinite(value) || value < Scalar{0} || value >= Scalar{1}) {
    throw std::invalid_argument(std::string(name) +
                                " debe ser finito y estar en [0, 1).");
  }
}

template <typename Scalar>
void validate_unit_closed(Scalar value, const char *name) {
  if (!std::isfinite(value) || value < Scalar{0} || value > Scalar{1}) {
    throw std::invalid_argument(std::string(name) +
                                " debe ser finito y estar en [0, 1].");
  }
}

} // namespace detail

template <typename Scalar> class OptimizerT {
  static_assert(is_supported_scalar_v<Scalar>,
                "mini_ml::optim solo soporta float y double.");

public:
  using TensorType = TensorT<Scalar>;
  using MatrixType = MatrixT<Scalar>;

  OptimizerT(std::vector<TensorType> params, Scalar lr)
      : params_(std::move(params)), lr_(lr) {
    detail::validate_non_negative(lr_, "Optimizer: learning_rate");

    std::unordered_set<const void *> seen;
    seen.reserve(params_.size());
    for (const auto &p : params_) {
      if (!p.impl()) {
        throw std::invalid_argument("Optimizer: parámetro con impl nula.");
      }
      if (!p.is_cpu()) {
        throw std::runtime_error(
            "Optimizer: los parámetros deben estar en CPU.");
      }
      if (!seen.insert(p.impl().get()).second) {
        throw std::invalid_argument(
            "Optimizer: parámetro duplicado en la lista.");
      }
    }
  }

  virtual ~OptimizerT() = default;

  virtual void step() = 0;

  void zero_grad() {
    for (auto &p : params_) {
      p.zero_grad();
    }
  }

  Scalar learning_rate() const noexcept { return lr_; }

  void set_learning_rate(Scalar lr) {
    detail::validate_non_negative(lr, "Optimizer::set_learning_rate");
    lr_ = lr;
  }

  std::size_t step_count() const noexcept { return step_count_; }

  const std::vector<TensorType> &parameters() const noexcept { return params_; }
  std::vector<TensorType> &parameters() noexcept { return params_; }

protected:
  static bool is_updatable(const TensorType &p) {
    if (!p.is_cpu()) {
      throw std::runtime_error(
          "Optimizer::step: todos los parámetros deben estar en CPU.");
    }
    return p.requires_grad() && p.has_grad() && !p.empty();
  }

  std::vector<TensorType> params_;
  Scalar lr_;
  std::size_t step_count_ = 0;
};

// Recorte global de gradientes por norma L2 (devuelve la norma total previa)
template <typename Scalar>
Scalar clip_grad_norm(std::vector<TensorT<Scalar>> &params, Scalar max_norm,
                      Scalar eps = static_cast<Scalar>(1e-6)) {
  static_assert(is_supported_scalar_v<Scalar>,
                "mini_ml::optim solo soporta float y double.");

  detail::validate_non_negative(max_norm, "clip_grad_norm: max_norm");
  detail::validate_positive(eps, "clip_grad_norm: eps");

  double total_norm_sq = 0.0;
  for (const auto &p : params) {
    if (!p.is_cpu()) {
      throw std::runtime_error(
          "clip_grad_norm: los parámetros deben estar en CPU.");
    }
    if (p.has_grad() && !p.empty()) {
      total_norm_sq += p.const_grad().template cast<double>().squaredNorm();
    }
  }

  const double total_norm = std::sqrt(total_norm_sq);
  const double clip_coef =
      static_cast<double>(max_norm) / (total_norm + static_cast<double>(eps));

  if (clip_coef < 1.0) {
    const Scalar scale = static_cast<Scalar>(clip_coef);
    for (auto &p : params) {
      if (p.has_grad() && !p.empty()) {
        p.grad() *= scale;
      }
    }
  }

  return static_cast<Scalar>(total_norm);
}

template <typename Scalar>
Scalar clip_grad_norm(OptimizerT<Scalar> &optimizer, Scalar max_norm,
                      Scalar eps = static_cast<Scalar>(1e-6)) {
  return clip_grad_norm(optimizer.parameters(), max_norm, eps);
}

// Recorte elemento a elemento de gradientes en [-clip_value, clip_value]
template <typename Scalar>
void clip_grad_value(std::vector<TensorT<Scalar>> &params, Scalar clip_value) {
  static_assert(is_supported_scalar_v<Scalar>,
                "mini_ml::optim solo soporta float y double.");

  detail::validate_non_negative(clip_value, "clip_grad_value: clip_value");

  for (auto &p : params) {
    if (!p.is_cpu()) {
      throw std::runtime_error(
          "clip_grad_value: los parámetros deben estar en CPU.");
    }
    if (p.has_grad() && !p.empty()) {
      p.grad() = p.grad().cwiseMax(-clip_value).cwiseMin(clip_value);
    }
  }
}

template <typename Scalar>
void clip_grad_value(OptimizerT<Scalar> &optimizer, Scalar clip_value) {
  clip_grad_value(optimizer.parameters(), clip_value);
}

using Optimizerf = OptimizerT<float>;
using Optimizerd = OptimizerT<double>;
using Optimizer = Optimizerf;

} // namespace mini_ml::optim
