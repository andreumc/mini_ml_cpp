#pragma once

#include <utility>
#include <vector>

#include <mini_ml/optim/optimizer.hpp>

namespace mini_ml::optim {

template <typename Scalar> struct RMSpropConfigT {
  Scalar learning_rate = static_cast<Scalar>(0.01);
  Scalar alpha = static_cast<Scalar>(0.99);
  Scalar eps = ScalarTraits<Scalar>::adam_eps;
  Scalar weight_decay = Scalar{0};
  Scalar momentum = Scalar{0};
  bool centered = false;
};

template <typename Scalar> class RMSpropT : public OptimizerT<Scalar> {
public:
  using Base = OptimizerT<Scalar>;
  using TensorType = typename Base::TensorType;
  using MatrixType = typename Base::MatrixType;
  using ConfigType = RMSpropConfigT<Scalar>;

  RMSpropT(std::vector<TensorType> params, const ConfigType &cfg = {})
      : Base(std::move(params), cfg.learning_rate), alpha_(cfg.alpha),
        eps_(cfg.eps), weight_decay_(cfg.weight_decay),
        momentum_(cfg.momentum), centered_(cfg.centered),
        states_(this->params_.size()) {
    detail::validate_unit_closed(alpha_, "RMSprop: alpha");
    detail::validate_positive(eps_, "RMSprop: eps");
    detail::validate_non_negative(weight_decay_, "RMSprop: weight_decay");
    detail::validate_non_negative(momentum_, "RMSprop: momentum");
  }

  RMSpropT(std::vector<TensorType> params, Scalar lr,
           Scalar alpha = static_cast<Scalar>(0.99),
           Scalar eps = ScalarTraits<Scalar>::adam_eps,
           Scalar weight_decay = Scalar{0}, Scalar momentum = Scalar{0},
           bool centered = false)
      : RMSpropT(std::move(params),
                 ConfigType{lr, alpha, eps, weight_decay, momentum, centered}) {
  }

  void step() override {
    const Scalar lr = this->lr_;
    const Scalar one_minus_alpha = Scalar{1} - alpha_;

    for (std::size_t i = 0; i < this->params_.size(); ++i) {
      auto &p = this->params_[i];
      if (!Base::is_updatable(p)) {
        continue;
      }

      auto data = p.view();
      MatrixType grad = p.const_grad();
      if (weight_decay_ != Scalar{0}) {
        grad += weight_decay_ * data;
      }

      auto &st = states_[i];
      if (!st.initialized) {
        st.square_avg = MatrixType::Zero(p.rows(), p.cols());
        if (centered_) {
          st.grad_avg = MatrixType::Zero(p.rows(), p.cols());
        }
        if (momentum_ > Scalar{0}) {
          st.momentum_buf = MatrixType::Zero(p.rows(), p.cols());
        }
        st.initialized = true;
      }

      st.square_avg.array() = alpha_ * st.square_avg.array() +
                              one_minus_alpha * grad.array().square();

      MatrixType denom(p.rows(), p.cols());
      if (centered_) {
        st.grad_avg.array() =
            alpha_ * st.grad_avg.array() + one_minus_alpha * grad.array();
        denom.array() = (st.square_avg.array() - st.grad_avg.array().square())
                            .max(Scalar{0})
                            .sqrt() +
                        eps_;
      } else {
        denom.array() = st.square_avg.array().sqrt() + eps_;
      }

      if (momentum_ > Scalar{0}) {
        st.momentum_buf.array() =
            momentum_ * st.momentum_buf.array() + grad.array() / denom.array();
        data -= lr * st.momentum_buf;
      } else {
        data.array() -= lr * (grad.array() / denom.array());
      }
    }

    ++this->step_count_;
  }

  Scalar alpha() const noexcept { return alpha_; }
  Scalar eps() const noexcept { return eps_; }
  Scalar weight_decay() const noexcept { return weight_decay_; }
  Scalar momentum() const noexcept { return momentum_; }
  bool centered() const noexcept { return centered_; }

private:
  struct ParamState {
    MatrixType square_avg;
    MatrixType grad_avg;
    MatrixType momentum_buf;
    bool initialized = false;
  };

  Scalar alpha_;
  Scalar eps_;
  Scalar weight_decay_;
  Scalar momentum_;
  bool centered_;
  std::vector<ParamState> states_;
};

using RMSpropConfigf = RMSpropConfigT<float>;
using RMSpropConfigd = RMSpropConfigT<double>;
using RMSpropConfig = RMSpropConfigf;

using RMSpropf = RMSpropT<float>;
using RMSpropd = RMSpropT<double>;
using RMSprop = RMSpropf;

} // namespace mini_ml::optim
