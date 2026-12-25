#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include <mini_ml/autograd/no_grad.hpp>
#include <mini_ml/autograd/tensor.hpp>
#include <mini_ml/core/activations.hpp>
#include <mini_ml/core/losses.hpp>

namespace mini_ml {

namespace detail {

template <typename Scalar>
void ensure_cpu_op(const TensorT<Scalar> &t, const char *op_name) {
  if (!t.is_cpu()) {
    throw std::runtime_error(std::string(op_name) +
                             ": backend no soportado para el dispositivo " +
                             device_name(t.device()) + ".");
  }
}

template <typename Scalar>
void ensure_same_device_cpu(const TensorT<Scalar> &a, const TensorT<Scalar> &b,
                            const char *op_name) {
  if (a.device() != b.device()) {
    throw std::invalid_argument(
        std::string(op_name) +
        ": los tensores están en dispositivos distintos (" +
        device_name(a.device()) + " vs " + device_name(b.device()) + ").");
  }
  ensure_cpu_op(a, op_name);
}

template <typename Scalar>
void ensure_same_shape(const TensorT<Scalar> &a, const TensorT<Scalar> &b,
                       const char *op_name) {
  if (!a.same_shape(b)) {
    throw std::invalid_argument(std::string(op_name) +
                                ": dimensiones incompatibles.");
  }
}

template <typename T> struct type_identity {
  using type = T;
};

template <typename T>
using type_identity_t = typename type_identity<T>::type;

template <typename Scalar>
bool should_record_grad(const TensorT<Scalar> &a) noexcept {
  return is_grad_enabled() && a.requires_grad();
}

template <typename Scalar>
bool should_record_grad(const TensorT<Scalar> &a,
                        const TensorT<Scalar> &b) noexcept {
  return is_grad_enabled() && (a.requires_grad() || b.requires_grad());
}

inline const char *activation_op_name(Activation act) {
  switch (act) {
  case Activation::ReLU:
    return "ReLU";
  case Activation::LeakyReLU:
    return "LeakyReLU";
  case Activation::Sigmoid:
    return "Sigmoid";
  case Activation::Tanh:
    return "Tanh";
  case Activation::Softmax:
    return "Softmax";
  case Activation::Linear:
    return "Linear";
  }
  return "Activation";
}

inline const char *loss_op_name(Loss loss_type) {
  switch (loss_type) {
  case Loss::MSE:
    return "MSELoss";
  case Loss::MAE:
    return "MAELoss";
  case Loss::Huber:
    return "HuberLoss";
  case Loss::BinaryCrossEntropy:
    return "BCELoss";
  case Loss::BCEWithLogits:
    return "BCEWithLogitsLoss";
  case Loss::SoftmaxCrossEntropy:
    return "SoftmaxCrossEntropyLoss";
  }
  return "Loss";
}

} // namespace detail

template <typename Scalar>
TensorT<Scalar> add(const TensorT<Scalar> &a, const TensorT<Scalar> &b) {
  detail::ensure_same_device_cpu(a, b, "autograd::add");
  detail::ensure_same_shape(a, b, "autograd::add");

  using Mat = MatrixT<Scalar>;
  Mat res(a.rows(), a.cols());
  if (!a.empty()) {
    res = a.const_view() + b.const_view();
  }

  TensorT<Scalar> out = TensorT<Scalar>::from_matrix(std::move(res), false);
  if (detail::should_record_grad(a, b)) {
    out.set_autograd("Add", {a.impl(), b.impl()},
                     [lhs = a, rhs = b](const Mat &grad_out) mutable {
                       if (lhs.requires_grad()) {
                         lhs.accumulate_grad(grad_out);
                       }
                       if (rhs.requires_grad()) {
                         rhs.accumulate_grad(grad_out);
                       }
                     });
  }
  return out;
}

template <typename Scalar>
TensorT<Scalar> sub(const TensorT<Scalar> &a, const TensorT<Scalar> &b) {
  detail::ensure_same_device_cpu(a, b, "autograd::sub");
  detail::ensure_same_shape(a, b, "autograd::sub");

  using Mat = MatrixT<Scalar>;
  Mat res(a.rows(), a.cols());
  if (!a.empty()) {
    res = a.const_view() - b.const_view();
  }

  TensorT<Scalar> out = TensorT<Scalar>::from_matrix(std::move(res), false);
  if (detail::should_record_grad(a, b)) {
    out.set_autograd("Sub", {a.impl(), b.impl()},
                     [lhs = a, rhs = b](const Mat &grad_out) mutable {
                       if (lhs.requires_grad()) {
                         lhs.accumulate_grad(grad_out);
                       }
                       if (rhs.requires_grad()) {
                         Mat neg_grad(rhs.rows(), rhs.cols());
                         if (!rhs.empty()) {
                           neg_grad = -grad_out;
                         }
                         rhs.accumulate_grad(neg_grad);
                       }
                     });
  }
  return out;
}

template <typename Scalar> TensorT<Scalar> neg(const TensorT<Scalar> &a) {
  detail::ensure_cpu_op(a, "autograd::neg");

  using Mat = MatrixT<Scalar>;
  Mat res(a.rows(), a.cols());
  if (!a.empty()) {
    res = -a.const_view();
  }

  TensorT<Scalar> out = TensorT<Scalar>::from_matrix(std::move(res), false);
  if (detail::should_record_grad(a)) {
    out.set_autograd("Neg", {a.impl()}, [in = a](const Mat &grad_out) mutable {
      if (!in.requires_grad()) {
        return;
      }
      Mat neg_grad(in.rows(), in.cols());
      if (!in.empty()) {
        neg_grad = -grad_out;
      }
      in.accumulate_grad(neg_grad);
    });
  }
  return out;
}

template <typename Scalar>
TensorT<Scalar> mul(const TensorT<Scalar> &a, const TensorT<Scalar> &b) {
  detail::ensure_same_device_cpu(a, b, "autograd::mul");
  detail::ensure_same_shape(a, b, "autograd::mul");

  using Mat = MatrixT<Scalar>;
  Mat res(a.rows(), a.cols());
  if (!a.empty()) {
    res = (a.const_view().array() * b.const_view().array()).matrix();
  }

  TensorT<Scalar> out = TensorT<Scalar>::from_matrix(std::move(res), false);
  if (detail::should_record_grad(a, b)) {
    out.set_autograd(
        "Mul", {a.impl(), b.impl()},
        [lhs = a, rhs = b](const Mat &grad_out) mutable {
          if (lhs.requires_grad()) {
            Mat ga(lhs.rows(), lhs.cols());
            if (!lhs.empty()) {
              ga = (grad_out.array() * rhs.const_view().array()).matrix();
            }
            lhs.accumulate_grad(ga);
          }
          if (rhs.requires_grad()) {
            Mat gb(rhs.rows(), rhs.cols());
            if (!rhs.empty()) {
              gb = (grad_out.array() * lhs.const_view().array()).matrix();
            }
            rhs.accumulate_grad(gb);
          }
        });
  }
  return out;
}

template <typename Scalar>
TensorT<Scalar> mul_scalar(const TensorT<Scalar> &a, Scalar s) {
  detail::ensure_cpu_op(a, "autograd::mul_scalar");

  using Mat = MatrixT<Scalar>;
  Mat res(a.rows(), a.cols());
  if (!a.empty()) {
    res = a.const_view() * s;
  }

  TensorT<Scalar> out = TensorT<Scalar>::from_matrix(std::move(res), false);
  if (detail::should_record_grad(a)) {
    out.set_autograd("MulScalar", {a.impl()},
                     [in = a, s](const Mat &grad_out) mutable {
                       if (!in.requires_grad()) {
                         return;
                       }
                       Mat ga(in.rows(), in.cols());
                       if (!in.empty()) {
                         ga = grad_out * s;
                       }
                       in.accumulate_grad(ga);
                     });
  }
  return out;
}

template <typename Scalar>
TensorT<Scalar> matmul(const TensorT<Scalar> &a, const TensorT<Scalar> &b) {
  detail::ensure_same_device_cpu(a, b, "autograd::matmul");
  if (a.cols() != b.rows()) {
    throw std::invalid_argument(
        "autograd::matmul: dimensiones incompatibles (a.cols() != b.rows()).");
  }

  using Mat = MatrixT<Scalar>;
  Mat res(a.rows(), b.cols());
  if (res.size() > 0) {
    if (a.cols() == 0) {
      res.setZero();
    } else {
      res.noalias() = a.const_view() * b.const_view();
    }
  }

  TensorT<Scalar> out = TensorT<Scalar>::from_matrix(std::move(res), false);
  if (detail::should_record_grad(a, b)) {
    out.set_autograd("MatMul", {a.impl(), b.impl()},
                     [lhs = a, rhs = b](const Mat &grad_out) mutable {
                       if (lhs.requires_grad()) {
                         Mat ga(lhs.rows(), lhs.cols());
                         if (ga.size() > 0) {
                           if (grad_out.cols() == 0) {
                             ga.setZero();
                           } else {
                             ga.noalias() =
                                 grad_out * rhs.const_view().transpose();
                           }
                         }
                         lhs.accumulate_grad(ga);
                       }
                       if (rhs.requires_grad()) {
                         Mat gb(rhs.rows(), rhs.cols());
                         if (gb.size() > 0) {
                           if (grad_out.rows() == 0) {
                             gb.setZero();
                           } else {
                             gb.noalias() =
                                 lhs.const_view().transpose() * grad_out;
                           }
                         }
                         rhs.accumulate_grad(gb);
                       }
                     });
  }
  return out;
}

template <typename Scalar> TensorT<Scalar> transpose(const TensorT<Scalar> &a) {
  detail::ensure_cpu_op(a, "autograd::transpose");

  using Mat = MatrixT<Scalar>;
  Mat res(a.cols(), a.rows());
  if (!a.empty()) {
    res = a.const_view().transpose();
  }

  TensorT<Scalar> out = TensorT<Scalar>::from_matrix(std::move(res), false);
  if (detail::should_record_grad(a)) {
    out.set_autograd("Transpose", {a.impl()},
                     [in = a](const Mat &grad_out) mutable {
                       if (!in.requires_grad()) {
                         return;
                       }
                       Mat ga(in.rows(), in.cols());
                       if (!in.empty()) {
                         ga = grad_out.transpose();
                       }
                       in.accumulate_grad(ga);
                     });
  }
  return out;
}

// Suma de sesgo por filas: a (N, C) + bias (1, C) -> (N, C)
template <typename Scalar>
TensorT<Scalar> add_row_bias(const TensorT<Scalar> &a,
                             const TensorT<Scalar> &bias) {
  detail::ensure_same_device_cpu(a, bias, "autograd::add_row_bias");
  if (bias.rows() != 1 || bias.cols() != a.cols()) {
    throw std::invalid_argument(
        "autograd::add_row_bias: bias debe tener forma (1, a.cols()).");
  }

  using Mat = MatrixT<Scalar>;
  Mat res(a.rows(), a.cols());
  if (!a.empty()) {
    res = a.const_view().rowwise() + bias.const_view().row(0);
  }

  TensorT<Scalar> out = TensorT<Scalar>::from_matrix(std::move(res), false);
  if (detail::should_record_grad(a, bias)) {
    out.set_autograd("AddRowBias", {a.impl(), bias.impl()},
                     [in = a, b_t = bias](const Mat &grad_out) mutable {
                       if (in.requires_grad()) {
                         in.accumulate_grad(grad_out);
                       }
                       if (b_t.requires_grad()) {
                         Mat gb(1, b_t.cols());
                         if (gb.size() > 0) {
                           if (grad_out.rows() == 0) {
                             gb.setZero();
                           } else {
                             gb = grad_out.colwise().sum();
                           }
                         }
                         b_t.accumulate_grad(gb);
                       }
                     });
  }
  return out;
}

template <typename Scalar> TensorT<Scalar> sum(const TensorT<Scalar> &a) {
  detail::ensure_cpu_op(a, "autograd::sum");

  using Mat = MatrixT<Scalar>;
  Mat res(1, 1);
  res(0, 0) = a.empty() ? Scalar{0} : a.const_view().sum();

  TensorT<Scalar> out = TensorT<Scalar>::from_matrix(std::move(res), false);
  if (detail::should_record_grad(a)) {
    out.set_autograd("Sum", {a.impl()}, [in = a](const Mat &grad_out) mutable {
      if (!in.requires_grad()) {
        return;
      }
      const Mat ga = Mat::Constant(in.rows(), in.cols(), grad_out(0, 0));
      in.accumulate_grad(ga);
    });
  }
  return out;
}

template <typename Scalar> TensorT<Scalar> mean(const TensorT<Scalar> &a) {
  detail::ensure_cpu_op(a, "autograd::mean");
  if (a.empty()) {
    throw std::invalid_argument(
        "autograd::mean: el tensor debe contener al menos un elemento.");
  }

  using Mat = MatrixT<Scalar>;
  const Scalar inv_n = Scalar{1} / static_cast<Scalar>(a.size());
  Mat res(1, 1);
  res(0, 0) = a.const_view().sum() * inv_n;

  TensorT<Scalar> out = TensorT<Scalar>::from_matrix(std::move(res), false);
  if (detail::should_record_grad(a)) {
    out.set_autograd(
        "Mean", {a.impl()}, [in = a, inv_n](const Mat &grad_out) mutable {
          if (!in.requires_grad()) {
            return;
          }
          const Mat ga =
              Mat::Constant(in.rows(), in.cols(), grad_out(0, 0) * inv_n);
          in.accumulate_grad(ga);
        });
  }
  return out;
}

// Sobrecargas de operadores
template <typename Scalar>
TensorT<Scalar> operator+(const TensorT<Scalar> &a, const TensorT<Scalar> &b) {
  return add(a, b);
}

template <typename Scalar>
TensorT<Scalar> operator-(const TensorT<Scalar> &a, const TensorT<Scalar> &b) {
  return sub(a, b);
}

template <typename Scalar> TensorT<Scalar> operator-(const TensorT<Scalar> &a) {
  return neg(a);
}

template <typename Scalar>
TensorT<Scalar> operator*(const TensorT<Scalar> &a, const TensorT<Scalar> &b) {
  return mul(a, b);
}

template <typename Scalar>
TensorT<Scalar> operator*(const TensorT<Scalar> &a, Scalar s) {
  return mul_scalar(a, s);
}

template <typename Scalar>
TensorT<Scalar> operator*(Scalar s, const TensorT<Scalar> &a) {
  return mul_scalar(a, s);
}

// --- Nodos fusionados de activaciones ---

template <typename Scalar>
TensorT<Scalar>
activate(const TensorT<Scalar> &z, Activation act,
         detail::type_identity_t<Scalar> leaky_alpha =
             kDefaultLeakyAlpha<Scalar>) {
  detail::ensure_cpu_op(z, "autograd::activate");

  using Mat = MatrixT<Scalar>;
  Mat res(z.rows(), z.cols());
  if (!z.empty()) {
    activation_forward<Scalar>(z.const_view(), act, res, leaky_alpha);
  }

  TensorT<Scalar> out = TensorT<Scalar>::from_matrix(std::move(res), false);
  if (detail::should_record_grad(z)) {
    std::weak_ptr<typename TensorT<Scalar>::Impl> weak_out = out.impl();
    out.set_autograd(
        detail::activation_op_name(act), {z.impl()},
        [in = z, weak_out, act, leaky_alpha](const Mat &grad_out) mutable {
          if (!in.requires_grad()) {
            return;
          }
          Mat dz(in.rows(), in.cols());
          if (!in.empty()) {
            auto out_impl = weak_out.lock();
            if (!out_impl) {
              throw std::logic_error(
                  "autograd::activate: el nodo de salida ya no existe.");
            }
            activation_backward<Scalar>(in.const_view(), out_impl->data,
                                        grad_out, act, dz, leaky_alpha);
          }
          in.accumulate_grad(dz);
        });
  }
  return out;
}

template <typename Scalar> TensorT<Scalar> relu(const TensorT<Scalar> &z) {
  return activate<Scalar>(z, Activation::ReLU);
}

template <typename Scalar>
TensorT<Scalar>
leaky_relu(const TensorT<Scalar> &z,
           detail::type_identity_t<Scalar> leaky_alpha =
               kDefaultLeakyAlpha<Scalar>) {
  return activate<Scalar>(z, Activation::LeakyReLU, leaky_alpha);
}

template <typename Scalar> TensorT<Scalar> sigmoid(const TensorT<Scalar> &z) {
  return activate<Scalar>(z, Activation::Sigmoid);
}

template <typename Scalar> TensorT<Scalar> tanh(const TensorT<Scalar> &z) {
  return activate<Scalar>(z, Activation::Tanh);
}

template <typename Scalar> TensorT<Scalar> softmax(const TensorT<Scalar> &z) {
  return activate<Scalar>(z, Activation::Softmax);
}

// --- Nodos fusionados de pérdidas ---

template <typename Scalar>
TensorT<Scalar>
compute_loss(const TensorT<Scalar> &y_true, const TensorT<Scalar> &y_pred,
             Loss loss_type,
             detail::type_identity_t<Scalar> huber_delta =
                 kDefaultHuberDelta<Scalar>) {
  detail::ensure_same_device_cpu(y_true, y_pred, "autograd::compute_loss");
  if (y_true.requires_grad()) {
    throw std::invalid_argument(
        "autograd::compute_loss: y_true es un objetivo fijo y no admite "
        "requires_grad=true.");
  }

  using Mat = MatrixT<Scalar>;
  Mat res(1, 1);

  if (detail::should_record_grad(y_pred)) {
    Mat d_pred(y_pred.rows(), y_pred.cols());
    res(0, 0) = loss_and_grad<Scalar>(y_true.const_view(), y_pred.const_view(),
                                      loss_type, d_pred, huber_delta);

    TensorT<Scalar> out = TensorT<Scalar>::from_matrix(std::move(res), false);
    out.set_autograd(
        detail::loss_op_name(loss_type), {y_pred.impl(), y_true.impl()},
        [pred = y_pred,
         grad_pred = std::move(d_pred)](const Mat &grad_out) mutable {
          if (!pred.requires_grad()) {
            return;
          }
          const Scalar scale = grad_out(0, 0);
          if (scale == Scalar{1}) {
            pred.accumulate_grad(grad_pred);
          } else {
            const Mat scaled = grad_pred * scale;
            pred.accumulate_grad(scaled);
          }
        });
    return out;
  }

  res(0, 0) = loss_value<Scalar>(y_true.const_view(), y_pred.const_view(),
                                 loss_type, huber_delta);
  return TensorT<Scalar>::from_matrix(std::move(res), false);
}

template <typename Scalar>
TensorT<Scalar> mse_loss(const TensorT<Scalar> &y_true,
                         const TensorT<Scalar> &y_pred) {
  return compute_loss<Scalar>(y_true, y_pred, Loss::MSE);
}

template <typename Scalar>
TensorT<Scalar> mae_loss(const TensorT<Scalar> &y_true,
                         const TensorT<Scalar> &y_pred) {
  return compute_loss<Scalar>(y_true, y_pred, Loss::MAE);
}

template <typename Scalar>
TensorT<Scalar>
huber_loss(const TensorT<Scalar> &y_true, const TensorT<Scalar> &y_pred,
           detail::type_identity_t<Scalar> delta = kDefaultHuberDelta<Scalar>) {
  return compute_loss<Scalar>(y_true, y_pred, Loss::Huber, delta);
}

template <typename Scalar>
TensorT<Scalar> bce_loss(const TensorT<Scalar> &y_true,
                         const TensorT<Scalar> &y_pred) {
  return compute_loss<Scalar>(y_true, y_pred, Loss::BinaryCrossEntropy);
}

template <typename Scalar>
TensorT<Scalar> bce_with_logits_loss(const TensorT<Scalar> &y_true,
                                     const TensorT<Scalar> &y_pred) {
  return compute_loss<Scalar>(y_true, y_pred, Loss::BCEWithLogits);
}

template <typename Scalar>
TensorT<Scalar> softmax_cross_entropy_loss(const TensorT<Scalar> &y_true,
                                           const TensorT<Scalar> &y_pred) {
  return compute_loss<Scalar>(y_true, y_pred, Loss::SoftmaxCrossEntropy);
}

} // namespace mini_ml
