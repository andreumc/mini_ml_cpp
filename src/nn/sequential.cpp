#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include <mini_ml/nn/sequential.hpp>

namespace mini_ml {

template <typename Scalar>
void SequentialModelT<Scalar>::add_layer(uint32_t in_dim, uint32_t out_dim,
                                         Activation act) {
  if (in_dim == 0 || out_dim == 0) {
    throw std::invalid_argument("Las dimensiones de la capa deben ser > 0.");
  }
  if (!specs_.empty() && specs_.back().out_dim != in_dim) {
    throw std::invalid_argument(
        "in_dim no coincide con out_dim de la capa anterior.");
  }
  specs_.push_back({in_dim, out_dim, act});
}

template <typename Scalar>
void SequentialModelT<Scalar>::init_parameters(uint32_t seed) {
  if (!weights_.empty()) {
    return;
  }

  std::mt19937 gen(seed);
  weights_.resize(specs_.size());
  biases_.resize(specs_.size());

  for (size_t l = 0; l < specs_.size(); ++l) {
    const uint32_t in_d = specs_[l].in_dim;
    const uint32_t out_d = specs_[l].out_dim;

    // He uniforme para ReLU, Xavier/Glorot uniforme para Sigmoid / Linear
    const Scalar scale =
        (specs_[l].activation == Activation::ReLU)
            ? std::sqrt(static_cast<Scalar>(6) / static_cast<Scalar>(in_d))
            : std::sqrt(static_cast<Scalar>(6) /
                        static_cast<Scalar>(in_d + out_d));

    std::uniform_real_distribution<Scalar> dist(-scale, scale);
    weights_[l] = MatrixType::NullaryExpr(static_cast<Eigen::Index>(in_d),
                                          static_cast<Eigen::Index>(out_d),
                                          [&]() { return dist(gen); });
    biases_[l] = RowVectorType::Zero(static_cast<Eigen::Index>(out_d));
  }
}

template <typename Scalar>
void SequentialModelT<Scalar>::allocate_buffers(Eigen::Index max_batch_size) {
  buffers_.resize(specs_.size());
  for (size_t l = 0; l < specs_.size(); ++l) {
    const Eigen::Index in_d = static_cast<Eigen::Index>(specs_[l].in_dim);
    const Eigen::Index out_d = static_cast<Eigen::Index>(specs_[l].out_dim);

    buffers_[l].Z.resize(max_batch_size, out_d);
    buffers_[l].A.resize(max_batch_size, out_d);
    buffers_[l].dZ.resize(max_batch_size, out_d);
    buffers_[l].dW.resize(in_d, out_d);
    buffers_[l].db.resize(out_d);

    buffers_[l].m_W = MatrixType::Zero(in_d, out_d);
    buffers_[l].v_W = MatrixType::Zero(in_d, out_d);
    buffers_[l].m_b = RowVectorType::Zero(out_d);
    buffers_[l].v_b = RowVectorType::Zero(out_d);
  }
  adam_t_ = 0;
}

template <typename Scalar>
Eigen::Ref<const MatrixT<Scalar>> SequentialModelT<Scalar>::forward_train(
    const Eigen::Ref<const MatrixType> &X_batch) {
  const Eigen::Index bs = X_batch.rows();

  for (size_t l = 0; l < specs_.size(); ++l) {
    auto Z = buffers_[l].Z.topRows(bs);
    auto A = buffers_[l].A.topRows(bs);

    if (l == 0) {
      Z.noalias() = X_batch * weights_[l];
    } else {
      Z.noalias() = buffers_[l - 1].A.topRows(bs) * weights_[l];
    }
    Z.rowwise() += biases_[l];

    switch (specs_[l].activation) {
    case Activation::ReLU:
      A = Z.cwiseMax(Scalar{0});
      break;
    case Activation::Sigmoid:
      A = (Scalar{1} / (Scalar{1} + (-Z.array()).exp())).matrix();
      break;
    case Activation::Linear:
      A = Z;
      break;
    }
  }
  return buffers_.back().A.topRows(bs);
}

template <typename Scalar>
Scalar SequentialModelT<Scalar>::compute_loss_and_grad(
    const Eigen::Ref<const MatrixType> &y_true,
    const Eigen::Ref<const MatrixType> &y_pred, Loss loss_type,
    Eigen::Ref<MatrixType> d_loss) const {
  const Scalar total = static_cast<Scalar>(y_true.size());

  switch (loss_type) {
  case Loss::MSE: {
    const MatrixType diff = y_pred - y_true;
    d_loss = (Scalar{2} / total) * diff;
    return diff.squaredNorm() / total;
  }
  case Loss::BinaryCrossEntropy: {
    // Provisional hasta introducir BCEWithLogits en el módulo de losses
    const Scalar eps = ScalarTraits<Scalar>::bce_eps;
    const Scalar one = Scalar{1};
    const auto yp = y_pred.array().max(eps).min(one - eps).eval();
    const auto yt = y_true.array();

    const Scalar loss =
        -(yt * yp.log() + (one - yt) * (one - yp).log()).sum() / total;
    const auto denom = (yp * (one - yp)).max(eps).eval();
    d_loss = ((yp - yt) / denom / total).matrix();
    return loss;
  }
  }
  throw std::invalid_argument("Función de pérdida no soportada.");
}

template <typename Scalar>
void SequentialModelT<Scalar>::backward(
    const Eigen::Ref<const MatrixType> &X_batch,
    const Eigen::Ref<const MatrixType> &d_loss) {
  const Eigen::Index bs = X_batch.rows();
  MatrixType delta = d_loss;

  for (size_t l = specs_.size(); l-- > 0;) {
    auto Z = buffers_[l].Z.topRows(bs);
    auto dZ = buffers_[l].dZ.topRows(bs);

    switch (specs_[l].activation) {
    case Activation::ReLU:
      dZ = (Z.array() > Scalar{0}).select(delta.array(), Scalar{0}).matrix();
      break;
    case Activation::Sigmoid: {
      auto sig = buffers_[l].A.topRows(bs).array();
      dZ = (delta.array() * sig * (Scalar{1} - sig)).matrix();
      break;
    }
    case Activation::Linear:
      dZ = delta;
      break;
    }

    if (l == 0) {
      buffers_[l].dW.noalias() = X_batch.transpose() * dZ;
    } else {
      buffers_[l].dW.noalias() = buffers_[l - 1].A.topRows(bs).transpose() * dZ;
    }
    buffers_[l].db = dZ.colwise().sum();

    if (l > 0) {
      delta.resize(dZ.rows(), static_cast<Eigen::Index>(specs_[l].in_dim));
      delta.noalias() = dZ * weights_[l].transpose();
    }
  }
}

template <typename Scalar>
void SequentialModelT<Scalar>::optimize(const ConfigType &config) {
  const Scalar lr = config.learning_rate;

  if (config.optimizer == Optimizer::SGD) {
    for (size_t l = 0; l < specs_.size(); ++l) {
      weights_[l] -= lr * buffers_[l].dW;
      biases_[l] -= lr * buffers_[l].db;
    }
  } else if (config.optimizer == Optimizer::Adam) {
    adam_t_++;
    const Scalar beta1 = static_cast<Scalar>(0.9);
    const Scalar beta2 = static_cast<Scalar>(0.999);
    const Scalar eps = ScalarTraits<Scalar>::adam_eps;
    const Scalar one = Scalar{1};

    const Scalar bc1 = one - std::pow(beta1, static_cast<Scalar>(adam_t_));
    const Scalar bc2 = one - std::pow(beta2, static_cast<Scalar>(adam_t_));

    for (size_t l = 0; l < specs_.size(); ++l) {
      auto &b = buffers_[l];

      b.m_W = beta1 * b.m_W + (one - beta1) * b.dW;
      b.v_W.array() =
          beta2 * b.v_W.array() + (one - beta2) * b.dW.array().square();
      weights_[l].array() -=
          lr * ((b.m_W.array() / bc1) / ((b.v_W.array() / bc2).sqrt() + eps));

      b.m_b = beta1 * b.m_b + (one - beta1) * b.db;
      b.v_b.array() =
          beta2 * b.v_b.array() + (one - beta2) * b.db.array().square();
      biases_[l].array() -=
          lr * ((b.m_b.array() / bc1) / ((b.v_b.array() / bc2).sqrt() + eps));
    }
  }
}

template <typename Scalar>
void SequentialModelT<Scalar>::fit(const MatrixType &X, const MatrixType &y,
                                   const ConfigType &config) {
  if (specs_.empty()) {
    throw std::runtime_error("El modelo no tiene capas.");
  }
  if (X.rows() == 0 || y.rows() == 0) {
    throw std::invalid_argument("X e y deben contener al menos una muestra.");
  }
  if (X.rows() != y.rows() ||
      X.cols() != static_cast<Eigen::Index>(specs_.front().in_dim) ||
      y.cols() != static_cast<Eigen::Index>(specs_.back().out_dim)) {
    throw std::invalid_argument(
        "Dimensiones de X o y incompatibles con el modelo.");
  }
  if (config.epochs == 0) {
    throw std::invalid_argument("epochs debe ser > 0.");
  }
  if (!std::isfinite(config.learning_rate) ||
      config.learning_rate <= Scalar{0}) {
    throw std::invalid_argument("learning_rate debe ser finito y > 0.");
  }

  init_parameters(config.seed);

  const Eigen::Index num_samples = X.rows();
  const Eigen::Index batch_size =
      (config.batch_size == 0 ||
       static_cast<Eigen::Index>(config.batch_size) > num_samples)
          ? num_samples
          : static_cast<Eigen::Index>(config.batch_size);

  allocate_buffers(batch_size);

  MatrixType d_loss(batch_size,
                    static_cast<Eigen::Index>(specs_.back().out_dim));
  MatrixType X_batch(batch_size, X.cols());
  MatrixType y_batch(batch_size, y.cols());

  std::vector<Eigen::Index> indices(static_cast<size_t>(num_samples));
  std::iota(indices.begin(), indices.end(), Eigen::Index{0});
  std::mt19937 rng(config.seed);

  const uint32_t print_interval =
      (config.epochs >= 10) ? (config.epochs / 10) : 1;

  for (uint32_t epoch = 0; epoch < config.epochs; ++epoch) {
    Scalar epoch_loss_sum = Scalar{0};

    if (batch_size < num_samples) {
      std::shuffle(indices.begin(), indices.end(), rng);
    }

    for (Eigen::Index start = 0; start < num_samples; start += batch_size) {
      const Eigen::Index current_bs = std::min(batch_size, num_samples - start);
      Scalar batch_loss = Scalar{0};

      if (batch_size == num_samples) {
        Eigen::Ref<const MatrixType> preds = forward_train(X);
        batch_loss = compute_loss_and_grad(y, preds, config.loss, d_loss);
        backward(X, d_loss);
      } else {
        for (Eigen::Index i = 0; i < current_bs; ++i) {
          const Eigen::Index idx = indices[static_cast<size_t>(start + i)];
          X_batch.row(i) = X.row(idx);
          y_batch.row(i) = y.row(idx);
        }

        auto X_view = X_batch.topRows(current_bs);
        auto y_view = y_batch.topRows(current_bs);
        auto d_loss_view = d_loss.topRows(current_bs);

        Eigen::Ref<const MatrixType> preds = forward_train(X_view);
        batch_loss =
            compute_loss_and_grad(y_view, preds, config.loss, d_loss_view);
        backward(X_view, d_loss_view);
      }

      epoch_loss_sum += batch_loss * static_cast<Scalar>(current_bs);
      optimize(config);
    }

    if (config.verbose &&
        (epoch % print_interval == 0 || epoch == config.epochs - 1)) {
      std::cout << "Epoch " << (epoch + 1) << "/" << config.epochs
                << " - Loss: "
                << (epoch_loss_sum / static_cast<Scalar>(num_samples)) << '\n';
    }
  }
}

template <typename Scalar>
MatrixT<Scalar> SequentialModelT<Scalar>::predict(const MatrixType &X) const {
  if (specs_.empty() || weights_.empty()) {
    throw std::runtime_error("Modelo no inicializado o sin capas.");
  }
  if (X.cols() != static_cast<Eigen::Index>(specs_.front().in_dim)) {
    throw std::invalid_argument(
        "Número de columnas de X incompatible con la capa de entrada.");
  }
  if (X.rows() == 0) {
    return MatrixType(0, static_cast<Eigen::Index>(specs_.back().out_dim));
  }

  MatrixType current = X;
  for (size_t l = 0; l < specs_.size(); ++l) {
    MatrixType Z = (current * weights_[l]).rowwise() + biases_[l];
    switch (specs_[l].activation) {
    case Activation::ReLU:
      current = Z.cwiseMax(Scalar{0});
      break;
    case Activation::Sigmoid:
      current = (Scalar{1} / (Scalar{1} + (-Z.array()).exp())).matrix();
      break;
    case Activation::Linear:
      current = std::move(Z);
      break;
    }
  }
  return current;
}

template class SequentialModelT<float>;
template class SequentialModelT<double>;

} // namespace mini_ml
