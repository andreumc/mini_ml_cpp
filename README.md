# mini_ml_cpp

Librería modular de aprendizaje automático y redes neuronales en C++17 apoyada
en Eigen3. Evolución orientada a arquitectura moderna del proyecto de bajo nivel
[`mini_ml_c`](https://github.com/zAndreu/mini_ml_c), con foco en claridad
matemática, estabilidad numérica, tests automáticos con sanitizers e inferencia
eficiente en CPU.

## Características (v1.0.0)

- Modelo secuencial `SequentialModel` encapsulado (sin estado global estático)
  construido sobre matrices `RowMajor` de Eigen (`float32`).
- Capas densas configurables con activaciones `ReLU`, `Sigmoid` y `Linear`.
- Inicialización diferenciada de parámetros: He (Kaiming) uniforme para `ReLU` y
  Xavier/Glorot uniforme para `Sigmoid` y `Linear`, con semilla determinista.
- Funciones de pérdida `MSE` y `BinaryCrossEntropy` con cálculo conjunto de
  pérdida y gradiente.
- Optimizadores `SGD` y `Adam` (con corrección de sesgo).
- Entrenamiento _full-batch_ y _mini-batch_ con barajado determinista y vistas
  `.topRows()` para reutilizar buffers sin reiniciar el estado de Adam en lotes
  incompletos.
- Compilación con CMake Presets (`debug`, `sanitize`, `release`, `bench`),
  Ninja, soporte OpenMP opcional, CTest e integración continua con GitHub
  Actions.

## Estructura del proyecto

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml           # CI con presets release y sanitize
├── bench/
│   └── bench_basic.cpp      # Benchmark de GEMM (8192x8192) y MLP denso
├── include/
│   └── mini_ml.hpp          # API pública de v1.0.0
├── src/
│   ├── main.cpp             # Ejemplo mínimo ejecutable (XOR)
│   └── mini_ml.cpp          # Implementación del modelo secuencial
├── test/
│   └── test_smoke.cpp       # Tests automáticos (mini-batch, XOR, validaciones)
├── CMakeLists.txt
├── CMakePresets.json
├── LICENSE
└── README.md
```

## Requisitos

- Compilador compatible con C++17 (`GCC` o `Clang`).
- CMake >= 3.20 y Ninja (para los presets de `CMakePresets.json`).
- Eigen >= 3.3 (`libeigen3-dev` en Ubuntu/Debian).
- OpenMP (opcional; se desactiva automáticamente en el perfil `sanitize`).

## Compilación y pruebas

```sh
# Release (OpenMP + -O3 -march=native)
cmake --preset release
cmake --build --preset release
ctest --preset release
./build/release/mini_ml

# Depuración con AddressSanitizer y UndefinedBehaviorSanitizer
cmake --preset sanitize
cmake --build --preset sanitize
ctest --preset sanitize

# Benchmark GEMM + MLP
cmake --preset bench
cmake --build --preset bench --target bench_basic
./build/bench/bench_basic
```

Para exponer `compile_commands.json` a `clangd` en la raíz del repositorio:

```sh
ln -sf build/release/compile_commands.json compile_commands.json
```

## Uso rápido

```cpp
#include "mini_ml.hpp"

mini_ml::SequentialModel model;
model.add_layer(2, 8, mini_ml::Activation::ReLU);
model.add_layer(8, 1, mini_ml::Activation::Sigmoid);

mini_ml::TrainingConfig cfg;
cfg.loss = mini_ml::Loss::BinaryCrossEntropy;
cfg.optimizer = mini_ml::Optimizer::Adam;
cfg.learning_rate = 0.03f;
cfg.epochs = 600;
cfg.batch_size = 0; // 0 = full-batch
cfg.seed = 42;

model.fit(X, y, cfg);
mini_ml::Matrix preds = model.predict(X);
```

## Hoja de ruta

- **v1.1.0:** precisión parametrizada (`float`/`double`), `LeakyReLU`/`Tanh`/
  `Softmax`, pérdidas fusionadas (`BCEWithLogits`, `Softmax + Cross-Entropy`) y
  verificación numérica de gradientes (_gradcheck_ en `double`).
- **v2.0.0:** motor de _autograd_ con `NoGradGuard`, optimizadores desacoplados
  (`SGD` momentum/Nesterov, `RMSprop`, `AdamW`, _clipping_, _LR schedulers_),
  capas modulares (`Module`, `Dense`, `Dropout`), `DataLoader`/CSV/preprocesado,
  validación con _early stopping_ y referencia cruzada frente a NumPy/PyTorch.
- **v2.1.0 – v2.3.0:** modelos clásicos sobre Eigen (`QR`/`LDLT`, logística,
  KNN, K-Means), métricas, serialización binaria con checkpoints, cuantización
  PTQ `int8` con inferencia _zero-allocation_ e interoperabilidad con
  `mini_ml_c`.

## Licencia

Distribuido bajo licencia MIT. Consulta [LICENSE](LICENSE) para más detalles.
