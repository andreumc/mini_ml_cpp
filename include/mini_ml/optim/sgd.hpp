#pragma once

#include <stdexcept>
#include <utility>
#include <vector>

#include <mini_ml/optim/optimizer.hpp>

namespace mini_ml::optim {

template <typename Scalar> struct SGDConfigT {
  Scalar learning_rate = static_cast<Scalar>(0.01);
  Scalar momentum = Scalar{0};
  Scalar dampening = Scalar{0};
  Scalar weight_decay = Scalar{0};
  bool nesterov = false;
};

template <typename Scalar> class SGDT : public OptimizerT<Scalar> {
public:
  using Base = OptimizerT<Scalar>;
  using TensorType = typename Base::TensorType;
  using MatrixType = typename Base::MatrixType;
  using ConfigType = SGDConfigT<Scalar>;

  SGDT(std::vector<TensorType> params, const ConfigType &cfg = {})
      : Base(std::move(params), cfg.learning_rate), momentum_(cfg.momentum),
        dampening_(cfg.dampening), weight_decay_(cfg.weight_decay),
        nesterov_(cfg.nesterov), states_(this->params_.size()) {
    detail::validate_non_negative(momentum_, "SGD: momentum");
    detail::validate_non_negative(dampening_, "SGD: dampening");
    detail::validate_non_negative(weight_decay_, "SGD: weight_decay");
    if (nesterov_ && (momentum_ <= Scalar{0} || dampening_ != Scalar{0})) {
      throw std::invalid_argument(
          "SGD: Nesterov requiere momentum > 0 y dampening == 0.");
    }
  }

  SGDT(std::vector<TensorType> params, Scalar lr, Scalar momentum = Scalar{0},
       Scalar weight_decay = Scalar{0}, bool nesterov = false,
       Scalar dampening = Scalar{0})
      : SGDT(std::move(params),
             ConfigType{lr, momentum, dampening, weight_decay, nesterov}) {}

  void step() override {
    const Scalar lr = this->lr_;

    for (std::size_t i = 0; i < this->params_.size(); ++i) {
      auto &p = this->params_[i];
      if (!Base::is_updatable(p)) {
        continue;
      }

      auto data = p.view();
      MatrixType d_p = p.const_grad();
      if (weight_decay_ != Scalar{0}) {
        d_p += weight_decay_ * data;
      }

      if (momentum_ != Scalar{0}) {
        auto &st = states_[i];
        if (!st.initialized) {
          st.velocity = d_p;
          st.initialized = true;
        } else {
          st.velocity =
              momentum_ * st.velocity + (Scalar{1} - dampening_) * d_p;
        }

        if (nesterov_) {
          d_p += momentum_ * st.velocity;
        } else {
          d_p = st.velocity;
        }
      }

      data -= lr * d_p;
    }

    ++this->step_count_;
  }

  Scalar momentum() const noexcept { return momentum_; }
  Scalar dampening() const noexcept { return dampening_; }
  Scalar weight_decay() const noexcept { return weight_decay_; }
  bool nesterov() const noexcept { return nesterov_; }

private:
  struct ParamState {
    MatrixType velocity;
    bool initialized = false;
  };

  Scalar momentum_;
  Scalar dampening_;
  Scalar weight_decay_;
  bool nesterov_;
  std::vector<ParamState> states_;
};

using SGDConfigf = SGDConfigT<float>;
using SGDConfigd = SGDConfigT<double>;
using SGDConfig = SGDConfigf;

using SGDf = SGDT<float>;
using SGDd = SGDT<double>;
using SGD = SGDf;

} // namespace mini_ml::optim
