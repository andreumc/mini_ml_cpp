#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "mini_ml.hpp"

namespace mini_ml {

void SequentialModel::add_layer(uint32_t in_dim, uint32_t out_dim,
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

void SequentialModel::init_parameters(uint32_t seed) {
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
    const float scale =
        (specs_[l].activation == Activation::ReLU)
            ? std::sqrt(6.0f / static_cast<float>(in_d))
            : std::sqrt(6.0f / static_cast<float>(in_d + out_d));

    std::uniform_real_distribution<float> dist(-scale, scale);
    weights_[l] = Matrix::NullaryExpr(static_cast<Eigen::Index>(in_d),
                                      static_cast<Eigen::Index>(out_d),
                                      [&]() { return dist(gen); });
    biases_[l] = RowVector::Zero(static_cast<Eigen::Index>(out_d));
  }
}

void SequentialModel::allocate_buffers(Eigen::Index max_batch_size) {
  buffers_.resize(specs_.size());
  for (size_t l = 0; l < specs_.size(); ++l) {
    const Eigen::Index in_d = static_cast<Eigen::Index>(specs_[l].in_dim);
    const Eigen::Index out_d = static_cast<Eigen::Index>(specs_[l].out_dim);

    buffers_[l].Z.resize(max_batch_size, out_d);
    buffers_[l].A.resize(max_batch_size, out_d);
    buffers_[l].dZ.resize(max_batch_size, out_d);
    buffers_[l].dW.resize(in_d, out_d);
    buffers_[l].db.resize(out_d);

    buffers_[l].m_W = Matrix::Zero(in_d, out_d);
    buffers_[l].v_W = Matrix::Zero(in_d, out_d);
    buffers_[l].m_b = RowVector::Zero(out_d);
    buffers_[l].v_b = RowVector::Zero(out_d);
  }
  adam_t_ = 0;
}

Eigen::Ref<const Matrix>
SequentialModel::forward_train(const Eigen::Ref<const Matrix> &X_batch) {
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
      A = Z.cwiseMax(0.0f);
      break;
    case Activation::Sigmoid:
      A = (1.0f / (1.0f + (-Z.array()).exp())).matrix();
      break;
    case Activation::Linear:
      A = Z;
      break;
    }
  }
  return buffers_.back().A.topRows(bs);
}

float SequentialModel::compute_loss_and_grad(
    const Eigen::Ref<const Matrix> &y_true,
    const Eigen::Ref<const Matrix> &y_pred, Loss loss_type,
    Eigen::Ref<Matrix> d_loss) const {
  const float total = static_cast<float>(y_true.size());

  switch (loss_type) {
  case Loss::MSE: {
    const Matrix diff = y_pred - y_true;
    d_loss = (2.0f / total) * diff;
    return diff.squaredNorm() / total;
  }
  case Loss::BinaryCrossEntropy: {
    // Solución provisional en v1.0.0; BCEWithLogits llega en v1.1.0
    constexpr float eps = 1e-6f;
    const auto yp = y_pred.array().max(eps).min(1.0f - eps).eval();
    const auto yt = y_true.array();

    const float loss =
        -(yt * yp.log() + (1.0f - yt) * (1.0f - yp).log()).sum() / total;
    const auto denom = (yp * (1.0f - yp)).max(eps).eval();
    d_loss = ((yp - yt) / denom / total).matrix();
    return loss;
  }
  }
  throw std::invalid_argument("Función de pérdida no soportada.");
}

void SequentialModel::backward(const Eigen::Ref<const Matrix> &X_batch,
                               const Eigen::Ref<const Matrix> &d_loss) {
  const Eigen::Index bs = X_batch.rows();
  Matrix delta = d_loss;

  for (size_t l = specs_.size(); l-- > 0;) {
    auto Z = buffers_[l].Z.topRows(bs);
    auto dZ = buffers_[l].dZ.topRows(bs);

    switch (specs_[l].activation) {
    case Activation::ReLU:
      dZ = (Z.array() > 0.0f).select(delta.array(), 0.0f).matrix();
      break;
    case Activation::Sigmoid: {
      auto sig = buffers_[l].A.topRows(bs).array();
      dZ = (delta.array() * sig * (1.0f - sig)).matrix();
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

void SequentialModel::optimize(const TrainingConfig &config) {
  const float lr = config.learning_rate;

  if (config.optimizer == Optimizer::SGD) {
    for (size_t l = 0; l < specs_.size(); ++l) {
      weights_[l] -= lr * buffers_[l].dW;
      biases_[l] -= lr * buffers_[l].db;
    }
  } else if (config.optimizer == Optimizer::Adam) {
    adam_t_++;
    constexpr float beta1 = 0.9f;
    constexpr float beta2 = 0.999f;
    constexpr float eps = 1e-8f;

    const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(adam_t_));
    const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(adam_t_));

    for (size_t l = 0; l < specs_.size(); ++l) {
      auto &b = buffers_[l];

      b.m_W = beta1 * b.m_W + (1.0f - beta1) * b.dW;
      b.v_W.array() =
          beta2 * b.v_W.array() + (1.0f - beta2) * b.dW.array().square();
      weights_[l].array() -=
          lr * ((b.m_W.array() / bc1) / ((b.v_W.array() / bc2).sqrt() + eps));

      b.m_b = beta1 * b.m_b + (1.0f - beta1) * b.db;
      b.v_b.array() =
          beta2 * b.v_b.array() + (1.0f - beta2) * b.db.array().square();
      biases_[l].array() -=
          lr * ((b.m_b.array() / bc1) / ((b.v_b.array() / bc2).sqrt() + eps));
    }
  }
}

void SequentialModel::fit(const Matrix &X, const Matrix &y,
                          const TrainingConfig &config) {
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
  if (config.learning_rate <= 0.0f) {
    throw std::invalid_argument("learning_rate debe ser > 0.");
  }

  init_parameters(config.seed);

  const Eigen::Index num_samples = X.rows();
  const Eigen::Index batch_size =
      (config.batch_size == 0 ||
       static_cast<Eigen::Index>(config.batch_size) > num_samples)
          ? num_samples
          : static_cast<Eigen::Index>(config.batch_size);

  allocate_buffers(batch_size);

  Matrix d_loss(batch_size, static_cast<Eigen::Index>(specs_.back().out_dim));
  Matrix X_batch(batch_size, X.cols());
  Matrix y_batch(batch_size, y.cols());

  std::vector<Eigen::Index> indices(static_cast<size_t>(num_samples));
  std::iota(indices.begin(), indices.end(), Eigen::Index{0});
  std::mt19937 rng(config.seed);

  const uint32_t print_interval =
      (config.epochs >= 10) ? (config.epochs / 10) : 1;

  for (uint32_t epoch = 0; epoch < config.epochs; ++epoch) {
    float epoch_loss_sum = 0.0f;

    if (batch_size < num_samples) {
      std::shuffle(indices.begin(), indices.end(), rng);
    }

    for (Eigen::Index start = 0; start < num_samples; start += batch_size) {
      const Eigen::Index current_bs = std::min(batch_size, num_samples - start);
      float batch_loss = 0.0f;

      if (batch_size == num_samples) {
        Eigen::Ref<const Matrix> preds = forward_train(X);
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

        Eigen::Ref<const Matrix> preds = forward_train(X_view);
        batch_loss =
            compute_loss_and_grad(y_view, preds, config.loss, d_loss_view);
        backward(X_view, d_loss_view);
      }

      epoch_loss_sum += batch_loss * static_cast<float>(current_bs);
      optimize(config);
    }

    if (config.verbose &&
        (epoch % print_interval == 0 || epoch == config.epochs - 1)) {
      std::cout << "Epoch " << (epoch + 1) << "/" << config.epochs
                << " - Loss: "
                << (epoch_loss_sum / static_cast<float>(num_samples)) << '\n';
    }
  }
}

Matrix SequentialModel::predict(const Matrix &X) const {
  if (specs_.empty() || weights_.empty()) {
    throw std::runtime_error("Modelo no inicializado o sin capas.");
  }
  if (X.cols() != static_cast<Eigen::Index>(specs_.front().in_dim)) {
    throw std::invalid_argument(
        "Número de columnas de X incompatible con la capa de entrada.");
  }
  if (X.rows() == 0) {
    return Matrix(0, static_cast<Eigen::Index>(specs_.back().out_dim));
  }

  Matrix current = X;
  for (size_t l = 0; l < specs_.size(); ++l) {
    Matrix Z = (current * weights_[l]).rowwise() + biases_[l];
    switch (specs_[l].activation) {
    case Activation::ReLU:
      current = Z.cwiseMax(0.0f);
      break;
    case Activation::Sigmoid:
      current = (1.0f / (1.0f + (-Z.array()).exp())).matrix();
      break;
    case Activation::Linear:
      current = std::move(Z);
      break;
    }
  }
  return current;
}

} // namespace mini_ml
