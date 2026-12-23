#pragma once

#include <cstdint>
#include <vector>

#include <mini_ml/core/activations.hpp>
#include <mini_ml/core/losses.hpp>
#include <mini_ml/core/types.hpp>

namespace mini_ml {

enum class Optimizer { SGD, Adam };

struct LayerSpec {
  uint32_t in_dim;
  uint32_t out_dim;
  Activation activation;
};

template <typename Scalar> struct TrainingConfigT {
  static_assert(is_supported_scalar_v<Scalar>,
                "mini_ml solo soporta float y double.");

  Loss loss = Loss::MSE;
  Scalar huber_delta = kDefaultHuberDelta<Scalar>;
  Optimizer optimizer = Optimizer::Adam;
  Scalar learning_rate = static_cast<Scalar>(0.001);
  uint32_t epochs = 100;
  uint32_t batch_size = 0; // 0 = Full batch
  uint32_t seed = 42;
  bool verbose = true;
};

template <typename Scalar> class SequentialModelT {
  static_assert(is_supported_scalar_v<Scalar>,
                "mini_ml solo soporta float y double.");

public:
  using MatrixType = MatrixT<Scalar>;
  using RowVectorType = RowVectorT<Scalar>;
  using ConfigType = TrainingConfigT<Scalar>;

  SequentialModelT() = default;

  void add_layer(uint32_t in_dim, uint32_t out_dim, Activation act);
  void fit(const MatrixType &X, const MatrixType &y, const ConfigType &config);
  MatrixType predict(const MatrixType &X) const;

  const std::vector<MatrixType> &weights() const { return weights_; }
  const std::vector<RowVectorType> &biases() const { return biases_; }

private:
  struct LayerBuffers {
    MatrixType Z;
    MatrixType A;
    MatrixType dZ;
    MatrixType dW;
    RowVectorType db;

    MatrixType m_W;
    MatrixType v_W;
    RowVectorType m_b;
    RowVectorType v_b;
  };

  std::vector<LayerSpec> specs_;
  std::vector<MatrixType> weights_;
  std::vector<RowVectorType> biases_;
  std::vector<LayerBuffers> buffers_;
  uint32_t adam_t_ = 0;

  void init_parameters(uint32_t seed);
  void allocate_buffers(Eigen::Index max_batch_size);

  Eigen::Ref<const MatrixType>
  forward_train(const Eigen::Ref<const MatrixType> &X_batch);
  Scalar compute_loss_and_grad(const Eigen::Ref<const MatrixType> &y_true,
                               const Eigen::Ref<const MatrixType> &y_pred,
                               Loss loss_type, Eigen::Ref<MatrixType> d_loss,
                               Scalar huber_delta) const;
  void backward(const Eigen::Ref<const MatrixType> &X_batch,
                const Eigen::Ref<const MatrixType> &d_loss);
  void optimize(const ConfigType &config);
};

extern template class SequentialModelT<float>;
extern template class SequentialModelT<double>;

using TrainingConfigf = TrainingConfigT<float>;
using TrainingConfigd = TrainingConfigT<double>;
using TrainingConfig = TrainingConfigf;

using SequentialModelf = SequentialModelT<float>;
using SequentialModeld = SequentialModelT<double>;
using SequentialModel = SequentialModelf;

} // namespace mini_ml
