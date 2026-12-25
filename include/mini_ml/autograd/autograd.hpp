#pragma once

#include <stdexcept>
#include <string>
#include <utility>

#include <mini_ml/autograd/tensor.hpp>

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
        std::string(op_name) + ": los tensores están en dispositivos distintos (" +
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
  if (a.requires_grad() || b.requires_grad()) {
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
  if (a.requires_grad() || b.requires_grad()) {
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
  if (a.requires_grad()) {
    out.set_autograd("Neg", {a.impl()}, [in = a](const Mat &grad_out) mutable {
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
  if (a.requires_grad() || b.requires_grad()) {
    out.set_autograd("Mul", {a.impl(), b.impl()},
                     [lhs = a, rhs = b](const Mat &grad_out) mutable {
                       if (lhs.requires_grad()) {
                         Mat ga(lhs.rows(), lhs.cols());
                         if (!lhs.empty()) {
                           ga = (grad_out.array() * rhs.const_view().array())
                                    .matrix();
                         }
                         lhs.accumulate_grad(ga);
                       }
                       if (rhs.requires_grad()) {
                         Mat gb(rhs.rows(), rhs.cols());
                         if (!rhs.empty()) {
                           gb = (grad_out.array() * lhs.const_view().array())
                                    .matrix();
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
  if (a.requires_grad()) {
    out.set_autograd("MulScalar", {a.impl()},
                     [in = a, s](const Mat &grad_out) mutable {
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
  if (a.requires_grad() || b.requires_grad()) {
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

template <typename Scalar>
TensorT<Scalar> transpose(const TensorT<Scalar> &a) {
  detail::ensure_cpu_op(a, "autograd::transpose");

  using Mat = MatrixT<Scalar>;
  Mat res(a.cols(), a.rows());
  if (!a.empty()) {
    res = a.const_view().transpose();
  }

  TensorT<Scalar> out = TensorT<Scalar>::from_matrix(std::move(res), false);
  if (a.requires_grad()) {
    out.set_autograd("Transpose", {a.impl()},
                     [in = a](const Mat &grad_out) mutable {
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
  if (a.requires_grad() || bias.requires_grad()) {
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
  if (a.requires_grad()) {
    out.set_autograd("Sum", {a.impl()}, [in = a](const Mat &grad_out) mutable {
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
  if (a.requires_grad()) {
    out.set_autograd(
        "Mean", {a.impl()}, [in = a, inv_n](const Mat &grad_out) mutable {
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

} // namespace mini_ml
