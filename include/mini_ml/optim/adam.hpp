#pragma once

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include <mini_ml/optim/optimizer.hpp>

namespace mini_ml::optim {

template <typename Scalar> struct AdamConfigT {
  Scalar learning_rate = static_cast<Scalar>(0.001);
  Scalar beta1 = static_cast<Scalar>(0.9);
  Scalar beta2 = static_cast<Scalar>(0.999);
  Scalar eps = ScalarTraits<Scalar>::adam_eps;
  Scalar weight_decay = Scalar{0};
  bool decoupled_weight_decay = false;
};

template <typename Scalar> class AdamT : public OptimizerT<Scalar> {
public:
  using Base = OptimizerT<Scalar>;
  using TensorType = typename Base::TensorType;
  using MatrixType = typename Base::MatrixType;
  using ConfigType = AdamConfigT<Scalar>;

  AdamT(std::vector<TensorType> params, const ConfigType &cfg = {})
      : Base(std::move(params), cfg.learning_rate), beta1_(cfg.beta1),
        beta2_(cfg.beta2), eps_(cfg.eps), weight_decay_(cfg.weight_decay),
        decoupled_weight_decay_(cfg.decoupled_weight_decay),
        states_(this->params_.size()) {
    detail::validate_unit_open_right(beta1_, "Adam: beta1");
    detail::validate_unit_open_right(beta2_, "Adam: beta2");
    detail::validate_positive(eps_, "Adam: eps");
    detail::validate_non_negative(weight_decay_, "Adam: weight_decay");
  }

  AdamT(std::vector<TensorType> params, Scalar lr,
        Scalar beta1 = static_cast<Scalar>(0.9),
        Scalar beta2 = static_cast<Scalar>(0.999),
        Scalar eps = ScalarTraits<Scalar>::adam_eps,
        Scalar weight_decay = Scalar{0}, bool decoupled_weight_decay = false)
      : AdamT(std::move(params), ConfigType{lr, beta1, beta2, eps, weight_decay,
                                            decoupled_weight_decay}) {}

  void step() override {
    const Scalar lr = this->lr_;
    const Scalar one = Scalar{1};
    const Scalar one_minus_b1 = one - beta1_;
    const Scalar one_minus_b2 = one - beta2_;

    for (std::size_t i = 0; i < this->params_.size(); ++i) {
      auto &p = this->params_[i];
      if (!Base::is_updatable(p)) {
        continue;
      }

      auto data = p.view();
      MatrixType grad = p.const_grad();

      if (weight_decay_ != Scalar{0}) {
        if (decoupled_weight_decay_) {
          // AdamW: decaimiento directo sobre los pesos antes del paso adaptativo
          data *= (one - lr * weight_decay_);
        } else {
          // Adam clásico: regularización L2 acoplada al gradiente
          grad += weight_decay_ * data;
        }
      }

      auto &st = states_[i];
      if (!st.initialized) {
        st.m = MatrixType::Zero(p.rows(), p.cols());
        st.v = MatrixType::Zero(p.rows(), p.cols());
        st.initialized = true;
      }

      ++st.t;
      const Scalar bc1 = one - std::pow(beta1_, static_cast<Scalar>(st.t));
      const Scalar bc2 = one - std::pow(beta2_, static_cast<Scalar>(st.t));

      st.m = beta1_ * st.m + one_minus_b1 * grad;
      st.v.array() =
          beta2_ * st.v.array() + one_minus_b2 * grad.array().square();

      data.array() -=
          lr * ((st.m.array() / bc1) / ((st.v.array() / bc2).sqrt() + eps_));
    }

    ++this->step_count_;
  }

  Scalar beta1() const noexcept { return beta1_; }
  Scalar beta2() const noexcept { return beta2_; }
  Scalar eps() const noexcept { return eps_; }
  Scalar weight_decay() const noexcept { return weight_decay_; }
  bool decoupled_weight_decay() const noexcept {
    return decoupled_weight_decay_;
  }

private:
  struct ParamState {
    MatrixType m;
    MatrixType v;
    std::size_t t = 0;
    bool initialized = false;
  };

  Scalar beta1_;
  Scalar beta2_;
  Scalar eps_;
  Scalar weight_decay_;
  bool decoupled_weight_decay_;
  std::vector<ParamState> states_;
};

// AdamW: variante con weight decay desacoplado activado por defecto (0.01)
template <typename Scalar> class AdamWT : public AdamT<Scalar> {
public:
  using Base = AdamT<Scalar>;
  using TensorType = typename Base::TensorType;
  using ConfigType = AdamConfigT<Scalar>;

  AdamWT(std::vector<TensorType> params,
         Scalar lr = static_cast<Scalar>(0.001),
         Scalar beta1 = static_cast<Scalar>(0.9),
         Scalar beta2 = static_cast<Scalar>(0.999),
         Scalar eps = ScalarTraits<Scalar>::adam_eps,
         Scalar weight_decay = static_cast<Scalar>(0.01))
      : Base(std::move(params),
             ConfigType{lr, beta1, beta2, eps, weight_decay, true}) {}

  AdamWT(std::vector<TensorType> params, ConfigType cfg)
      : Base(std::move(params), make_decoupled(cfg)) {}

private:
  static ConfigType make_decoupled(ConfigType cfg) {
    cfg.decoupled_weight_decay = true;
    return cfg;
  }
};

using AdamConfigf = AdamConfigT<float>;
using AdamConfigd = AdamConfigT<double>;
using AdamConfig = AdamConfigf;

using Adamf = AdamT<float>;
using Adamd = AdamT<double>;
using Adam = Adamf;

using AdamWf = AdamWT<float>;
using AdamWd = AdamWT<double>;
using AdamW = AdamWf;

} // namespace mini_ml::optim
