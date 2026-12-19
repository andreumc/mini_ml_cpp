#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

#include "mini_ml.hpp"

namespace mini_ml {

void SequentialModel::add_layer(uint32_t in_dim, uint32_t out_dim,
                                Activation act) {
  if (in_dim == 0 || out_dim == 0) {
    throw std::invalid_argument("Las dimensiones de la capa deben ser > 0");
  }
  if (!specs_.empty() && specs_.back().out_dim != in_dim) {
    throw std::invalid_argument(
        "in_dim no coincide con out_dim de la capa anterior");
  }
  specs_.push_back({in_dim, out_dim, act});
}

void SequentialModel::init_parameters(uint32_t seed) {
  if (!weights_.empty())
    return;

  std::mt19937 gen(seed);
  weights_.resize(specs_.size());
  biases_.resize(specs_.size());

  for (size_t l = 0; l < specs_.size(); ++l) {
    uint32_t in_d = specs_[l].in_dim;
    uint32_t out_d = specs_[l].out_dim;

    // Inicialización He / Xavier uniforme según activación
    float scale = (specs_[l].activation == Activation::ReLU)
                      ? std::sqrt(6.0f / static_cast<float>(in_d))
                      : std::sqrt(6.0f / static_cast<float>(in_d + out_d));

    std::uniform_real_distribution<float> dist(-scale, scale);
    weights_[l] = Matrix::NullaryExpr(in_d, out_d, [&]() { return dist(gen); });
    biases_[l] = RowVector::Zero(out_d);
  }
}

void SequentialModel::allocate_buffers(uint32_t batch_size) {
  buffers_.resize(specs_.size());
  for (size_t l = 0; l < specs_.size(); ++l) {
    uint32_t in_d = specs_[l].in_dim;
    uint32_t out_d = specs_[l].out_dim;

    buffers_[l].Z.resize(batch_size, out_d);
    buffers_[l].A.resize(batch_size, out_d);
    buffers_[l].dZ.resize(batch_size, out_d);
    buffers_[l].dW.resize(in_d, out_d);
    buffers_[l].db.resize(out_d);

    buffers_[l].m_W = Matrix::Zero(in_d, out_d);
    buffers_[l].v_W = Matrix::Zero(in_d, out_d);
    buffers_[l].m_b = RowVector::Zero(out_d);
    buffers_[l].v_b = RowVector::Zero(out_d);
  }
  adam_t_ = 0;
}

const Matrix &
SequentialModel::forward_train(const Eigen::Ref<const Matrix> &X_batch) {
  const Matrix *current_in = nullptr;

  for (size_t l = 0; l < specs_.size(); ++l) {
    if (l == 0) {
      buffers_[l].Z.noalias() = X_batch * weights_[l];
    } else {
      buffers_[l].Z.noalias() = (*current_in) * weights_[l];
    }
    buffers_[l].Z.rowwise() += biases_[l];

    switch (specs_[l].activation) {
    case Activation::ReLU:
      buffers_[l].A = buffers_[l].Z.cwiseMax(0.0f);
      break;
    case Activation::Sigmoid:
      buffers_[l].A = (1.0f / (1.0f + (-buffers_[l].Z.array()).exp())).matrix();
      break;
    case Activation::Linear:
      buffers_[l].A = buffers_[l].Z;
      break;
    }
    current_in = &buffers_[l].A;
  }
  return *current_in;
}

float SequentialModel::compute_loss_and_grad(
    const Eigen::Ref<const Matrix> &y_true, const Matrix &y_pred,
    Loss loss_type, Matrix &d_loss) const {
  const float total = static_cast<float>(y_true.size());

  if (loss_type == Loss::MSE) {
    Matrix diff = y_pred - y_true;
    d_loss = (2.0f / total) * diff;
    return diff.squaredNorm() / total;
  } else {
    constexpr float eps = 1e-7f;
    auto yp = y_pred.array().max(eps).min(1.0f - eps);
    auto yt = y_true.array();

    float loss =
        -(yt * yp.log() + (1.0f - yt) * (1.0f - yp).log()).sum() / total;
    auto denom = (yp * (1.0f - yp)).max(eps);
    d_loss = ((yp - yt) / denom / total).matrix();
    return loss;
  }
}

void SequentialModel::backward(const Eigen::Ref<const Matrix> &X_batch,
                               const Matrix &d_loss) {
  Matrix delta = d_loss;

  for (size_t l = specs_.size(); l-- > 0;) {
    const auto &Z = buffers_[l].Z;
    auto &dZ = buffers_[l].dZ;

    switch (specs_[l].activation) {
    case Activation::ReLU:
      dZ = (Z.array() > 0.0f).select(delta, 0.0f);
      break;
    case Activation::Sigmoid: {
      auto sig = buffers_[l].A.array();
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
      buffers_[l].dW.noalias() = buffers_[l - 1].A.transpose() * dZ;
    }
    buffers_[l].db = dZ.colwise().sum();

    if (l > 0) {
      delta.resize(dZ.rows(), specs_[l].in_dim);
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

      // Actualización de pesos
      b.m_W = beta1 * b.m_W + (1.0f - beta1) * b.dW;
      b.v_W = beta2 * b.v_W.array() + (1.0f - beta2) * b.dW.array().square();
      auto m_hat_W = b.m_W.array() / bc1;
      auto v_hat_W = b.v_W.array() / bc2;
      weights_[l].array() -= lr * (m_hat_W / (v_hat_W.sqrt() + eps));

      // Actualización de sesgos
      b.m_b = beta1 * b.m_b + (1.0f - beta1) * b.db;
      b.v_b = beta2 * b.v_b.array() + (1.0f - beta2) * b.db.array().square();
      auto m_hat_b = b.m_b.array() / bc1;
      auto v_hat_b = b.v_b.array() / bc2;
      biases_[l].array() -= lr * (m_hat_b / (v_hat_b.sqrt() + eps));
    }
  }
}

void SequentialModel::fit(const Matrix &X, const Matrix &y,
                          const TrainingConfig &config) {
  if (specs_.empty()) {
    throw std::runtime_error("El modelo no tiene capas.");
  }
  if (X.rows() != y.rows() || X.cols() != specs_.front().in_dim ||
      y.cols() != specs_.back().out_dim) {
    throw std::invalid_argument(
        "Dimensiones de X o y incompatibles con el modelo.");
  }

  init_parameters(config.seed);

  const uint32_t num_samples = static_cast<uint32_t>(X.rows());
  const uint32_t batch_size =
      (config.batch_size == 0 || config.batch_size > num_samples)
          ? num_samples
          : config.batch_size;

  allocate_buffers(batch_size);

  Matrix d_loss(batch_size, specs_.back().out_dim);
  Matrix X_batch(batch_size, X.cols());
  Matrix y_batch(batch_size, y.cols());

  std::vector<uint32_t> indices(num_samples);
  std::iota(indices.begin(), indices.end(), 0);
  std::mt19937 rng(config.seed);

  const uint32_t print_interval =
      (config.epochs >= 10) ? (config.epochs / 10) : 1;

  for (uint32_t epoch = 0; epoch < config.epochs; ++epoch) {
    float epoch_loss = 0.0f;
    uint32_t num_batches = 0;

    if (batch_size < num_samples) {
      std::shuffle(indices.begin(), indices.end(), rng);
    }

    for (uint32_t start = 0; start < num_samples; start += batch_size) {
      uint32_t current_bs = std::min(batch_size, num_samples - start);

      if (batch_size == num_samples) {
        // Full-batch
        const Matrix &preds = forward_train(X);
        epoch_loss += compute_loss_and_grad(y, preds, config.loss, d_loss);
        backward(X, d_loss);
      } else {
        // Mini-batch
        X_batch.resize(current_bs, X.cols());
        y_batch.resize(current_bs, y.cols());
        d_loss.resize(current_bs, y.cols());
        if (buffers_[0].Z.rows() != current_bs) {
          allocate_buffers(current_bs);
        }

        for (uint32_t i = 0; i < current_bs; ++i) {
          X_batch.row(i) = X.row(indices[start + i]);
          y_batch.row(i) = y.row(indices[start + i]);
        }

        const Matrix &preds = forward_train(X_batch);
        epoch_loss +=
            compute_loss_and_grad(y_batch, preds, config.loss, d_loss);
        backward(X_batch, d_loss);
      }

      optimize(config);
      num_batches++;
    }

    if (config.verbose &&
        (epoch % print_interval == 0 || epoch == config.epochs - 1)) {
      std::cout << "Epoch " << (epoch + 1) << "/" << config.epochs
                << " - Loss: " << (epoch_loss / static_cast<float>(num_batches))
                << '\n';
    }
  }
}

Matrix SequentialModel::predict(const Matrix &X) const {
  if (specs_.empty() || weights_.empty()) {
    throw std::runtime_error("Modelo no inicializado o sin capas.");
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
