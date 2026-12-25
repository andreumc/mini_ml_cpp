# mini_ml_cpp

Motor modular de redes neuronales en C++17 apoyado en Eigen3, orientado a
claridad matemática, estabilidad numérica, verificación automática con
sanitizers e inferencia eficiente en CPU (con soporte preparado para backend
CUDA opcional). Evolución en C++ del proyecto de bajo nivel
[`mini_ml_c`](https://github.com/zAndreu/mini_ml_c), reservando los modelos
clásicos de aprendizaje automático para la rama en C (proximamente).

## Características

- Arquitectura modular bajo `include/mini_ml/` con targets CMake por capas
  (`mini_ml::core`, `mini_ml::autograd`, `mini_ml::nn`, `mini_ml::mini_ml`).
- Motor de _autograd_ dinámico (`TensorT<Scalar>` con abstracción `Device`,
  operadores diferenciables, activaciones y pérdidas fusionadas, `NoGradGuard`
  RAII y exportación de grafos a Graphviz `.dot`).
- Precisión parametrizada con plantillas `float` (`Matrixf`, `SequentialModelf`)
  y `double` (`Matrixd`, `SequentialModeld`) en el mismo binario sobre matrices
  `RowMajor` de Eigen con instanciación explícita.
- Modelo secuencial `SequentialModelT<Scalar>` encapsulado (sin estado global
  estático) con capas densas configurables e inicialización diferenciada: He
  (Kaiming) uniforme para `ReLU` y `LeakyReLU`, y Xavier/Glorot uniforme para el
  resto, con semilla determinista.
- Activaciones vectorizadas y estables: `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`,
  `Softmax` y `Linear`.
- Pérdidas de regresión (`MSE`, `MAE`, `Huber`) y clasificación fusionada
  (`BCEWithLogits`, `SoftmaxCrossEntropy` con `log-sum-exp`), manteniendo
  `BinaryCrossEntropy`.
- Optimizadores `SGD` y `Adam` (con corrección de sesgo).
- Entrenamiento _full-batch_ y _mini-batch_ con barajado determinista y vistas
  `.topRows()` para reutilizar buffers sin reiniciar el estado de Adam en lotes
  incompletos.
- Verificación numérica de gradientes en `double` por diferencias finitas
  centradas (`gradcheck.hpp`).
- Compilación con CMake Presets (`debug`, `sanitize`, `release`, `bench`),
  Ninja, soporte OpenMP opcional, suite de 8 tests en CTest e integración
  continua con GitHub Actions (`release` y `sanitize`).

## Estructura del proyecto

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml                  # CI con presets release y sanitize
├── bench/
│   └── bench_basic.cpp             # Benchmark de GEMM (8192x8192) y MLP denso
├── examples/
│   └── autograd_dot.cpp            # Ejemplo de exportación del grafo a Graphviz (.dot)
├── include/
│   └── mini_ml/
│       ├── autograd/
│       │   ├── autograd.hpp        # Operadores diferenciables, activaciones y pérdidas fusionadas
│       │   ├── dot_export.hpp      # Exportación del grafo computacional a Graphviz (.dot)
│       │   ├── no_grad.hpp         # NoGradGuard / GradModeGuard RAII (thread_local)
│       │   └── tensor.hpp          # TensorT<Scalar> con vistas Eigen, Device y backward()
│       ├── core/
│       │   ├── activations.hpp     # Activaciones vectorizadas y derivadas
│       │   ├── gradcheck.hpp       # Verificación numérica de gradientes (double)
│       │   ├── losses.hpp          # Pérdidas de regresión y clasificación fusionada
│       │   └── types.hpp           # Tipos RowMajor y traits float/double
│       ├── nn/
│       │   └── sequential.hpp      # Modelo secuencial parametrizado por precisión
│       └── mini_ml.hpp             # Cabecera paraguas de la API pública
├── src/
│   ├── nn/
│   │   └── sequential.cpp          # Implementación e instanciación explícita float/double
│   └── main.cpp                    # Ejemplo mínimo ejecutable (XOR)
├── test/
│   ├── test_activations.cpp        # Tests de activaciones y estabilidad numérica
│   ├── test_autograd_graph.cpp     # Tests de nodos fusionados, NoGradGuard y export .dot
│   ├── test_autograd_ops.cpp       # Tests de operadores básicos y grafo dinámico
│   ├── test_gradcheck.cpp          # Tests de gradcheck y cadena MLP de 2 capas
│   ├── test_losses.cpp             # Tests de pérdidas y variantes fusionadas
│   ├── test_precision.cpp          # Tests de precisión float/double y reproducibilidad
│   ├── test_smoke.cpp              # Tests automáticos (mini-batch, XOR, validaciones)
│   └── test_tensor.cpp             # Tests de Tensor, vistas externas y gradientes
├── .gitignore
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
- Graphviz (`dot`, opcional; para renderizar los grafos de _autograd_ exportados en formato `.dot`).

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
#include <mini_ml/mini_ml.hpp>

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

## Visualización del grafo de autograd (Graphviz)

Cualquier tensor resultante de operaciones diferenciables puede exportarse a
formato `.dot` con `mini_ml::export_dot(root, nombre)` o guardarse en disco con
`mini_ml::write_dot_file(root, ruta, nombre)`. Los parámetros entrenables
(`requires_grad=true`) se muestran en azul, las constantes con borde discontinuo
y las operaciones como elipses.

El repositorio incluye el ejemplo `example_autograd_dot` (compilado con
`-DML_BUILD_EXAMPLES=ON`, activado por defecto):

```sh
# Generar y renderizar directamente en SVG (sin archivos temporales en el repo)
./build/release/example_autograd_dot | dot -Tsvg -o /tmp/mlp_autograd.svg

# O guardar el archivo .dot en disco y renderizarlo después
./build/release/example_autograd_dot /tmp/mlp_autograd.dot
dot -Tpng /tmp/mlp_autograd.dot -o /tmp/mlp_autograd.png

# También incluye un grafo en diamante con nodos compartidos
./build/release/example_autograd_dot --diamond | dot -Tsvg -o /tmp/diamond.svg
```

Si no tienes Graphviz instalado (`sudo apt install graphviz` en Ubuntu/Debian),
puedes ejecutar `./build/release/example_autograd_dot` sin argumentos y pegar la
salida DOT en cualquier visor online de Graphviz.

## Hoja de ruta

- **v1.1.0 (completada):** modularización en `include/mini_ml/`, precisión
  parametrizada (`float`/`double`), `LeakyReLU`/`Tanh`/`Softmax`, pérdidas
  fusionadas (`BCEWithLogits`, `SoftmaxCrossEntropy`) y verificación numérica de
  gradientes (_gradcheck_ en `double`).
- **v2.0.0:** motor de _autograd_ dinámico (`Tensor` con abstracción `Device`
  preparada para GPU), `NoGradGuard` y exportación `.dot`; optimizadores
  desacoplados (`SGD` momentum/Nesterov, `RMSprop`, `AdamW`, _clipping_,
  _LR schedulers_); capas modulares (`Module`, `Dense`, `Dropout`) con camino
  de inferencia desacoplado; `DataLoader`/CSV/preprocesado; validación con
  _early stopping_ y `partial_fit`; referencia cruzada frente a NumPy/PyTorch;
  empaquetado CMake (`install()`, `mini_mlConfig.cmake` y `FetchContent`).
- **v2.1.0:** métricas de evaluación (`accuracy`, matriz de confusión, `F1`,
  $R^2$, logger CSV) y serialización binaria versionada con checkpoints del
  optimizador.
- **v2.2.0:** cuantización PTQ `int8` con inferencia entera (`int8 -> int32`),
  `InferenceEngine` _zero-allocation_ con benchmark de latencia p99,
  interoperabilidad con PyTorch y `mini_ml_c`, y ejemplo _end-to-end_ orientado
  a robótica/sensores.
- **v3.0.0 – v3.2.0 (etapa opcional):** series temporales (`LayerNorm`, `GELU`,
  `Conv1D`), visión ligera (`Tensor4D`, `Conv2D`, _pooling_, `BatchNorm2D`) y
  backend opcional CUDA (`cuBLAS` y _kernels_ propios tras
  `-DML_ENABLE_CUDA=ON`, manteniendo CPU/Eigen por defecto).

## Licencia

Distribuido bajo licencia MIT. Consulta [LICENSE](LICENSE) para más detalles.
