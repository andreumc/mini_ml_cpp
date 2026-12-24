#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <mini_ml/core/types.hpp>

namespace mini_ml {

struct GradCheckConfig {
  double eps = ScalarTraits<double>::gradcheck_eps; // 1e-6
  double atol = 1e-6;
  double rtol = 1e-5;
};

struct GradCheckResult {
  bool passed = false;
  double max_abs_error = 0.0;
  double max_rel_error = 0.0;
  Eigen::Index worst_row = -1;
  Eigen::Index worst_col = -1;
  double worst_analytic = 0.0;
  double worst_numeric = 0.0;
};

namespace detail {

struct ScalarRestoreGuard {
  double &target;
  double original;

  ~ScalarRestoreGuard() { target = original; }
};

} // namespace detail

template <typename Derived, typename ScalarFn>
typename Derived::PlainObject
numerical_gradient(Eigen::MatrixBase<Derived> &param, ScalarFn &&f,
                   double eps = ScalarTraits<double>::gradcheck_eps) {
  static_assert(std::is_same_v<typename Derived::Scalar, double>,
                "gradcheck requiere precisión double.");

  if (!std::isfinite(eps) || eps <= 0.0) {
    throw std::invalid_argument("gradcheck: eps debe ser finito y > 0.");
  }

  Derived &p = param.derived();
  typename Derived::PlainObject num_grad(p.rows(), p.cols());

  for (Eigen::Index r = 0; r < p.rows(); ++r) {
    for (Eigen::Index c = 0; c < p.cols(); ++c) {
      const double orig = p(r, c);
      const detail::ScalarRestoreGuard restore{p(r, c), orig};

      p(r, c) = orig + eps;
      const double f_pos = static_cast<double>(f());

      p(r, c) = orig - eps;
      const double f_neg = static_cast<double>(f());

      num_grad(r, c) = (f_pos - f_neg) / (2.0 * eps);
    }
  }

  return num_grad;
}

template <typename ParamDerived, typename GradDerived, typename ScalarFn>
GradCheckResult
check_gradient(Eigen::MatrixBase<ParamDerived> &param,
               const Eigen::MatrixBase<GradDerived> &analytic_grad,
               ScalarFn &&f, const GradCheckConfig &cfg = {}) {
  static_assert(std::is_same_v<typename ParamDerived::Scalar, double> &&
                    std::is_same_v<typename GradDerived::Scalar, double>,
                "check_gradient requiere precisión double.");

  if (!std::isfinite(cfg.eps) || cfg.eps <= 0.0) {
    throw std::invalid_argument("check_gradient: eps debe ser finito y > 0.");
  }
  if (!std::isfinite(cfg.atol) || cfg.atol < 0.0 || !std::isfinite(cfg.rtol) ||
      cfg.rtol < 0.0) {
    throw std::invalid_argument(
        "check_gradient: atol y rtol deben ser finitos y >= 0.");
  }
  if (param.rows() != analytic_grad.rows() ||
      param.cols() != analytic_grad.cols()) {
    throw std::invalid_argument(
        "check_gradient: dimensiones de param y analytic_grad incompatibles.");
  }

  GradCheckResult res;
  res.passed = true;

  if (param.size() == 0) {
    return res;
  }

  const auto num_grad =
      numerical_gradient(param, std::forward<ScalarFn>(f), cfg.eps);
  const GradDerived &ag = analytic_grad.derived();

  bool worst_is_failure = false;
  double worst_failure_ratio = -1.0;
  double worst_entry_abs_err = -1.0;

  for (Eigen::Index r = 0; r < param.rows(); ++r) {
    for (Eigen::Index c = 0; c < param.cols(); ++c) {
      const double a = ag(r, c);
      const double n = num_grad(r, c);

      if (!std::isfinite(a) || !std::isfinite(n)) {
        res.passed = false;
        res.max_abs_error = std::numeric_limits<double>::infinity();
        res.max_rel_error = std::numeric_limits<double>::infinity();
        res.worst_row = r;
        res.worst_col = c;
        res.worst_analytic = a;
        res.worst_numeric = n;
        return res;
      }

      const double abs_err = std::abs(a - n);
      const double scale = std::max(std::abs(a), std::abs(n));
      const double rel_err = (scale > 0.0) ? (abs_err / scale) : 0.0;
      const double tol = cfg.atol + cfg.rtol * scale;
      const bool entry_failed = (abs_err > tol);

      if (abs_err > res.max_abs_error) {
        res.max_abs_error = abs_err;
      }
      if (rel_err > res.max_rel_error) {
        res.max_rel_error = rel_err;
      }

      if (entry_failed) {
        res.passed = false;
        const double ratio = (tol > 0.0)
                                 ? (abs_err / tol)
                                 : std::numeric_limits<double>::infinity();
        if (!worst_is_failure || ratio > worst_failure_ratio ||
            (ratio == worst_failure_ratio && abs_err > worst_entry_abs_err)) {
          worst_is_failure = true;
          worst_failure_ratio = ratio;
          worst_entry_abs_err = abs_err;
          res.worst_row = r;
          res.worst_col = c;
          res.worst_analytic = a;
          res.worst_numeric = n;
        }
      } else if (!worst_is_failure &&
                 (res.worst_row < 0 || abs_err > worst_entry_abs_err)) {
        worst_entry_abs_err = abs_err;
        res.worst_row = r;
        res.worst_col = c;
        res.worst_analytic = a;
        res.worst_numeric = n;
      }
    }
  }

  return res;
}

} // namespace mini_ml
