#pragma once

namespace mini_ml {

namespace detail {

inline bool &grad_enabled_flag() noexcept {
  thread_local bool enabled = true;
  return enabled;
}

} // namespace detail

inline bool is_grad_enabled() noexcept { return detail::grad_enabled_flag(); }

inline void set_grad_enabled(bool enabled) noexcept {
  detail::grad_enabled_flag() = enabled;
}

// Guard RAII para fijar el modo de registro de gradientes en el ámbito actual
class GradModeGuard {
public:
  explicit GradModeGuard(bool enabled) noexcept : prev_(is_grad_enabled()) {
    set_grad_enabled(enabled);
  }

  ~GradModeGuard() noexcept { set_grad_enabled(prev_); }

  GradModeGuard(const GradModeGuard &) = delete;
  GradModeGuard &operator=(const GradModeGuard &) = delete;
  GradModeGuard(GradModeGuard &&) = delete;
  GradModeGuard &operator=(GradModeGuard &&) = delete;

private:
  bool prev_;
};

// Desactiva el registro del grafo computacional durante inferencia/validación
class NoGradGuard {
public:
  NoGradGuard() noexcept : guard_(false) {}

  NoGradGuard(const NoGradGuard &) = delete;
  NoGradGuard &operator=(const NoGradGuard &) = delete;
  NoGradGuard(NoGradGuard &&) = delete;
  NoGradGuard &operator=(NoGradGuard &&) = delete;

private:
  GradModeGuard guard_;
};

} // namespace mini_ml
