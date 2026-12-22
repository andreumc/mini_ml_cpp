#include <iomanip>
#include <iostream>

#include <mini_ml/mini_ml.hpp>

int main() {
  using mini_ml::Activation;
  using mini_ml::Loss;
  using mini_ml::Matrix;
  using mini_ml::Optimizer;
  using mini_ml::SequentialModel;
  using mini_ml::TrainingConfig;

  Matrix X(4, 2);
  X << 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f;

  Matrix y(4, 1);
  y << 0.0f, 1.0f, 1.0f, 0.0f;

  SequentialModel model;
  model.add_layer(2, 8, Activation::ReLU);
  model.add_layer(8, 1, Activation::Sigmoid);

  TrainingConfig cfg;
  cfg.loss = Loss::BinaryCrossEntropy;
  cfg.optimizer = Optimizer::Adam;
  cfg.learning_rate = 0.03f;
  cfg.epochs = 600;
  cfg.batch_size = 0;
  cfg.seed = 42;
  cfg.verbose = true;

  model.fit(X, y, cfg);

  const Matrix preds = model.predict(X);
  std::cout << "\nPredicciones XOR:\n" << std::fixed << std::setprecision(4);
  for (Eigen::Index i = 0; i < X.rows(); ++i) {
    const float prob = preds(i, 0);
    const int cls = (prob > 0.5f) ? 1 : 0;
    std::cout << "  [" << X(i, 0) << ", " << X(i, 1) << "] -> prob=" << prob
              << " pred=" << cls << " real=" << static_cast<int>(y(i, 0))
              << '\n';
  }

  return 0;
}
