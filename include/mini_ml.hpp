#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <vector>

namespace mini_ml {

// Mantenemos RowMajor para compatibilidad directa con buffers tipo C / NumPy
using Matrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowVector = Eigen::RowVectorXf;

enum class Activation {
  ReLU,
  Sigmoid,
  Linear // Útil para la capa de salida en regresión con MSE
};

enum class Loss { MSE, BinaryCrossEntropy };

enum class Optimizer { SGD, Adam };

struct LayerSpec {
  uint32_t in_dim;
  uint32_t out_dim;
  Activation activation;
};

struct TrainingConfig {
  Loss loss = Loss::MSE;
  Optimizer optimizer = Optimizer::Adam;
  float learning_rate = 0.001f;
  uint32_t epochs = 100;
  uint32_t batch_size = 0; // 0 = Full batch (comportamiento original)
  uint32_t seed = 42;
  bool verbose = true;
};

class SequentialModel {
public:
  SequentialModel() = default;

  // Añade una capa densa al modelo
  void add_layer(uint32_t in_dim, uint32_t out_dim, Activation act);

  // Entrena el modelo (soporta full-batch y mini-batch)
  void fit(const Matrix &X, const Matrix &y, const TrainingConfig &config);

  // Inferencia
  Matrix predict(const Matrix &X) const;

  // Acceso a parámetros para guardar/cargar pesos si lo necesitas
  const std::vector<Matrix> &weights() const { return weights_; }
  const std::vector<RowVector> &biases() const { return biases_; }

private:
  struct LayerBuffers {
    Matrix Z;     // Pre-activación
    Matrix A;     // Salida activada
    Matrix dZ;    // Gradiente respecto a Z
    Matrix dW;    // Gradiente respecto a W
    RowVector db; // Gradiente respecto a b

    // Estados de Adam
    Matrix m_W;
    Matrix v_W;
    RowVector m_b;
    RowVector v_b;
  };

  std::vector<LayerSpec> specs_;
  std::vector<Matrix> weights_;
  std::vector<RowVector> biases_;
  std::vector<LayerBuffers> buffers_;
  uint32_t adam_t_ = 0;

  void init_parameters(uint32_t seed);
  void allocate_buffers(uint32_t batch_size);

  const Matrix &forward_train(const Eigen::Ref<const Matrix> &X_batch);
  float compute_loss_and_grad(const Eigen::Ref<const Matrix> &y_true,
                              const Matrix &y_pred, Loss loss_type,
                              Matrix &d_loss) const;
  void backward(const Eigen::Ref<const Matrix> &X_batch, const Matrix &d_loss);
  void optimize(const TrainingConfig &config);
};

} // namespace mini_ml
