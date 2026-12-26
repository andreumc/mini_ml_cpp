#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <myelin/optim/optimizer.hpp>

namespace myelin::optim {

namespace scheduler_detail {

constexpr double kPi = 3.141592653589793238462643383279502884;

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
void validate_unit_closed(Scalar value, const char *name) {
  if (!std::isfinite(value) || value < Scalar{0} || value > Scalar{1}) {
    throw std::invalid_argument(std::string(name) +
                                " debe ser finito y estar en [0, 1].");
  }
}

} // namespace scheduler_detail

// Clase base para planificadores de tasa de aprendizaje (LR schedulers)
template <typename Scalar> class LRSchedulerT {
  static_assert(is_supported_scalar_v<Scalar>,
                "myelin::optim solo soporta float y double.");

public:
  using OptimizerType = OptimizerT<Scalar>;

  explicit LRSchedulerT(OptimizerType &optimizer)
      : optimizer_(optimizer), base_lr_(optimizer.learning_rate()),
        last_lr_(base_lr_) {
    scheduler_detail::validate_non_negative(base_lr_, "LRScheduler: base_lr");
  }

  virtual ~LRSchedulerT() = default;

  LRSchedulerT(const LRSchedulerT &) = delete;
  LRSchedulerT &operator=(const LRSchedulerT &) = delete;
  LRSchedulerT(LRSchedulerT &&) = delete;
  LRSchedulerT &operator=(LRSchedulerT &&) = delete;

  // Avanza un paso y actualiza el learning rate del optimizador
  Scalar step() { return apply_step(last_step_ + 1); }

  // Fija el scheduler en un paso concreto (útil para reanudar checkpoints)
  Scalar step(std::size_t target_step) { return apply_step(target_step); }

  // Reinicia al paso 0 y reaplica el LR inicial
  Scalar reset() { return apply_step(0); }

  // Consulta pura del LR en cualquier paso sin mutar el estado
  Scalar lr_at(std::size_t step_idx) const { return compute_lr(step_idx); }

  Scalar base_lr() const noexcept { return base_lr_; }
  Scalar last_lr() const noexcept { return last_lr_; }
  std::size_t last_step() const noexcept { return last_step_; }

protected:
  virtual Scalar compute_lr(std::size_t step_idx) const = 0;

  Scalar apply_step(std::size_t step_idx) {
    last_step_ = step_idx;
    last_lr_ = compute_lr(step_idx);
    optimizer_.set_learning_rate(last_lr_);
    return last_lr_;
  }

  OptimizerType &optimizer_;
  Scalar base_lr_;
  Scalar last_lr_;
  std::size_t last_step_ = 0;
};

// Mantiene base_lr * factor durante total_iters pasos (o siempre si total_iters == 0)
template <typename Scalar> class ConstantLRT : public LRSchedulerT<Scalar> {
public:
  using Base = LRSchedulerT<Scalar>;
  using OptimizerType = typename Base::OptimizerType;

  explicit ConstantLRT(OptimizerType &optimizer, Scalar factor = Scalar{1},
                       std::size_t total_iters = 0)
      : Base(optimizer), factor_(factor), total_iters_(total_iters) {
    scheduler_detail::validate_non_negative(factor_, "ConstantLR: factor");
    this->apply_step(0);
  }

  Scalar factor() const noexcept { return factor_; }
  std::size_t total_iters() const noexcept { return total_iters_; }

protected:
  Scalar compute_lr(std::size_t step_idx) const override {
    if (total_iters_ == 0 || step_idx < total_iters_) {
      return static_cast<Scalar>(static_cast<double>(this->base_lr_) *
                                 static_cast<double>(factor_));
    }
    return this->base_lr_;
  }

private:
  Scalar factor_;
  std::size_t total_iters_;
};

// Decae el LR multiplicándolo por gamma cada step_size pasos
template <typename Scalar> class StepLRT : public LRSchedulerT<Scalar> {
public:
  using Base = LRSchedulerT<Scalar>;
  using OptimizerType = typename Base::OptimizerType;

  StepLRT(OptimizerType &optimizer, std::size_t step_size,
          Scalar gamma = static_cast<Scalar>(0.1))
      : Base(optimizer), step_size_(step_size), gamma_(gamma) {
    if (step_size_ == 0) {
      throw std::invalid_argument("StepLR: step_size debe ser > 0.");
    }
    scheduler_detail::validate_non_negative(gamma_, "StepLR: gamma");
    this->apply_step(0);
  }

  std::size_t step_size() const noexcept { return step_size_; }
  Scalar gamma() const noexcept { return gamma_; }

protected:
  Scalar compute_lr(std::size_t step_idx) const override {
    const std::size_t decays = step_idx / step_size_;
    if (decays == 0) {
      return this->base_lr_;
    }
    const double factor =
        std::pow(static_cast<double>(gamma_), static_cast<double>(decays));
    return static_cast<Scalar>(static_cast<double>(this->base_lr_) * factor);
  }

private:
  std::size_t step_size_;
  Scalar gamma_;
};

// Decaimiento exponencial: lr(t) = base_lr * gamma^t
template <typename Scalar> class ExponentialLRT : public LRSchedulerT<Scalar> {
public:
  using Base = LRSchedulerT<Scalar>;
  using OptimizerType = typename Base::OptimizerType;

  ExponentialLRT(OptimizerType &optimizer, Scalar gamma)
      : Base(optimizer), gamma_(gamma) {
    scheduler_detail::validate_positive(gamma_, "ExponentialLR: gamma");
    this->apply_step(0);
  }

  Scalar gamma() const noexcept { return gamma_; }

protected:
  Scalar compute_lr(std::size_t step_idx) const override {
    if (step_idx == 0) {
      return this->base_lr_;
    }
    const double factor =
        std::pow(static_cast<double>(gamma_), static_cast<double>(step_idx));
    return static_cast<Scalar>(static_cast<double>(this->base_lr_) * factor);
  }

private:
  Scalar gamma_;
};

// Calentamiento lineal desde start_factor * base_lr hasta base_lr en warmup_steps pasos
template <typename Scalar>
class LinearWarmupLRT : public LRSchedulerT<Scalar> {
public:
  using Base = LRSchedulerT<Scalar>;
  using OptimizerType = typename Base::OptimizerType;

  LinearWarmupLRT(OptimizerType &optimizer, std::size_t warmup_steps,
                  Scalar start_factor = Scalar{0})
      : Base(optimizer), warmup_steps_(warmup_steps),
        start_factor_(start_factor) {
    if (warmup_steps_ == 0) {
      throw std::invalid_argument(
          "LinearWarmupLR: warmup_steps debe ser > 0.");
    }
    scheduler_detail::validate_unit_closed(start_factor_,
                                           "LinearWarmupLR: start_factor");
    this->apply_step(0);
  }

  std::size_t warmup_steps() const noexcept { return warmup_steps_; }
  Scalar start_factor() const noexcept { return start_factor_; }

protected:
  Scalar compute_lr(std::size_t step_idx) const override {
    if (step_idx >= warmup_steps_) {
      return this->base_lr_;
    }
    const double alpha =
        static_cast<double>(step_idx) / static_cast<double>(warmup_steps_);
    const double s = static_cast<double>(start_factor_);
    const double scale = s + (1.0 - s) * alpha;
    return static_cast<Scalar>(static_cast<double>(this->base_lr_) * scale);
  }

private:
  std::size_t warmup_steps_;
  Scalar start_factor_;
};

// Decaimiento por coseno con warmup lineal opcional
template <typename Scalar>
class CosineAnnealingLRT : public LRSchedulerT<Scalar> {
public:
  using Base = LRSchedulerT<Scalar>;
  using OptimizerType = typename Base::OptimizerType;

  CosineAnnealingLRT(OptimizerType &optimizer, std::size_t t_max,
                     Scalar eta_min = Scalar{0}, std::size_t warmup_steps = 0,
                     Scalar warmup_start_factor = Scalar{0},
                     bool clamp_after_t_max = true)
      : Base(optimizer), t_max_(t_max), eta_min_(eta_min),
        warmup_steps_(warmup_steps), warmup_start_factor_(warmup_start_factor),
        clamp_after_t_max_(clamp_after_t_max) {
    if (t_max_ == 0) {
      throw std::invalid_argument("CosineAnnealingLR: t_max debe ser > 0.");
    }
    if (warmup_steps_ >= t_max_) {
      throw std::invalid_argument(
          "CosineAnnealingLR: warmup_steps debe ser < t_max.");
    }
    scheduler_detail::validate_non_negative(eta_min_,
                                            "CosineAnnealingLR: eta_min");
    if (eta_min_ > this->base_lr_) {
      throw std::invalid_argument(
          "CosineAnnealingLR: eta_min no puede ser mayor que base_lr.");
    }
    scheduler_detail::validate_unit_closed(
        warmup_start_factor_, "CosineAnnealingLR: warmup_start_factor");
    this->apply_step(0);
  }

  std::size_t t_max() const noexcept { return t_max_; }
  Scalar eta_min() const noexcept { return eta_min_; }
  std::size_t warmup_steps() const noexcept { return warmup_steps_; }
  Scalar warmup_start_factor() const noexcept { return warmup_start_factor_; }
  bool clamp_after_t_max() const noexcept { return clamp_after_t_max_; }

protected:
  Scalar compute_lr(std::size_t step_idx) const override {
    if (warmup_steps_ > 0 && step_idx < warmup_steps_) {
      const double alpha =
          static_cast<double>(step_idx) / static_cast<double>(warmup_steps_);
      const double s = static_cast<double>(warmup_start_factor_);
      const double scale = s + (1.0 - s) * alpha;
      return static_cast<Scalar>(static_cast<double>(this->base_lr_) * scale);
    }

    if (step_idx == warmup_steps_) {
      return this->base_lr_;
    }

    if (clamp_after_t_max_ && step_idx >= t_max_) {
      return eta_min_;
    }

    const std::size_t decay_steps = t_max_ - warmup_steps_;
    const std::size_t decay_idx = step_idx - warmup_steps_;
    if (decay_idx == decay_steps) {
      return eta_min_;
    }

    const double progress =
        static_cast<double>(decay_idx) / static_cast<double>(decay_steps);
    const double cosine = 0.5 * (1.0 + std::cos(scheduler_detail::kPi * progress));
    const double base = static_cast<double>(this->base_lr_);
    const double min_lr = static_cast<double>(eta_min_);
    return static_cast<Scalar>(min_lr + (base - min_lr) * cosine);
  }

private:
  std::size_t t_max_;
  Scalar eta_min_;
  std::size_t warmup_steps_;
  Scalar warmup_start_factor_;
  bool clamp_after_t_max_;
};

using LRSchedulerf = LRSchedulerT<float>;
using LRSchedulerd = LRSchedulerT<double>;
using LRScheduler = LRSchedulerf;

using ConstantLRf = ConstantLRT<float>;
using ConstantLRd = ConstantLRT<double>;
using ConstantLR = ConstantLRf;

using StepLRf = StepLRT<float>;
using StepLRd = StepLRT<double>;
using StepLR = StepLRf;

using ExponentialLRf = ExponentialLRT<float>;
using ExponentialLRd = ExponentialLRT<double>;
using ExponentialLR = ExponentialLRf;

using LinearWarmupLRf = LinearWarmupLRT<float>;
using LinearWarmupLRd = LinearWarmupLRT<double>;
using LinearWarmupLR = LinearWarmupLRf;

using CosineAnnealingLRf = CosineAnnealingLRT<float>;
using CosineAnnealingLRd = CosineAnnealingLRT<double>;
using CosineAnnealingLR = CosineAnnealingLRf;

} // namespace myelin::optim
