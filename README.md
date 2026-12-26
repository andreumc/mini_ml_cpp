# myElin

**myElin** (inspirada en la mielina —*my-Elin*— por su foco en redes neuronales
compactas, rápidas y limpias en C++17) es un motor modular de aprendizaje
profundo apoyado en Eigen3, orientado a claridad matemática, estabilidad
numérica, verificación automática con sanitizers e inferencia eficiente en CPU
(con soporte preparado para backend CUDA opcional). Evolución en C++ del
proyecto de bajo nivel [`mini_ml_c`](https://github.com/andreumc/mini_ml_c),
reservando los modelos clásicos de aprendizaje automático para la rama en C
(próximamente).

## Características

- Arquitectura modular bajo `include/myelin/` con targets CMake por capas
  (`myelin::core`, `myelin::autograd`, `myelin::optim`, `myelin::nn`,
  `myelin::myelin`).
- Motor de _autograd_ dinámico (`TensorT<Scalar>` con abstracción `Device`,
  operadores diferenciables, activaciones y pérdidas fusionadas, `NoGradGuard`
  RAII y exportación de grafos a Graphviz `.dot`).
- Optimizadores desacoplados en `myelin::optim`: `SGD` (momentum, dampening,
  Nesterov y weight decay), `RMSprop` (estándar, `centered`, momentum), `Adam`
  (L2 acoplado), `AdamW` (weight decay desacoplado) y recorte de gradientes
  (`clip_grad_norm` y `clip_grad_value`).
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
- Entrenamiento _full-batch_ y _mini-batch_ con barajado determinista y vistas
  `.topRows()` para reutilizar buffers sin reiniciar el estado de Adam en lotes
  incompletos.
- Verificación numérica de gradientes en `double` por diferencias finitas
  centradas (`gradcheck.hpp`).
- Compilación con CMake Presets (`debug`, `sanitize`, `release`, `bench`),
  Ninja, soporte OpenMP opcional, suite de 9 tests en CTest e integración
  continua con GitHub Actions (`release` y `sanitize`).

## Estructura del proyecto

```text
myElin/
├── .github/
│   └── workflows/
│       └── ci.yml                  # CI con presets release y sanitize
├── bench/
│   └── bench_basic.cpp             # Benchmark de GEMM (8192x8192) y MLP denso
├── examples/
│   └── autograd_dot.cpp            # Ejemplo de exportación del grafo a Graphviz (.dot)
├── include/
│   └── myelin/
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
│       ├── optim/
│       │   ├── adam.hpp            # Adam (L2 acoplado) y AdamW (weight decay desacoplado)
│       │   ├── optimizer.hpp       # Clase base OptimizerT y clipping de gradientes
│       │   ├── rmsprop.hpp         # RMSprop (alpha, centered, momentum, weight decay)
│       │   └── sgd.hpp             # SGD (momentum, dampening, Nesterov, weight decay)
│       └── myelin.hpp              # Cabecera paraguas de la API pública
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
│   ├── test_optim.cpp              # Tests de SGD, RMSprop, Adam/AdamW, clipping y XOR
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
git clone https://github.com/andreumc/myElin.git
cd myElin

# Release (OpenMP + -O3 -march=native)
cmake --preset release
cmake --build --preset release
ctest --preset release
./build/release/myelin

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
#include <myelin/myelin.hpp>

myelin::SequentialModel model;
model.add_layer(2, 8, myelin::Activation::ReLU);
model.add_layer(8, 1, myelin::Activation::Sigmoid);

myelin::TrainingConfig cfg;
cfg.loss = myelin::Loss::BinaryCrossEntropy;
cfg.optimizer = myelin::Optimizer::Adam;
cfg.learning_rate = 0.03f;
cfg.epochs = 600;
cfg.batch_size = 0; // 0 = full-batch
cfg.seed = 42;

model.fit(X, y, cfg);
myelin::Matrix preds = model.predict(X);
```

## Visualización del grafo de autograd (Graphviz)

Cualquier tensor resultante de operaciones diferenciables puede exportarse a
formato `.dot` con `myelin::export_dot(root, nombre)` o guardarse en disco con
`myelin::write_dot_file(root, ruta, nombre)`. Los parámetros entrenables
(`requires_grad=true`) se muestran en azul, las constantes con borde discontinuo
y las operaciones como elipses.

El repositorio incluye el ejemplo `example_autograd_dot` (compilado con
`-DMYELIN_BUILD_EXAMPLES=ON`, activado por defecto):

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

- **v1.1.0 (completada):** modularización en `include/myelin/`, precisión
  parametrizada (`float`/`double`), `LeakyReLU`/`Tanh`/`Softmax`, pérdidas
  fusionadas (`BCEWithLogits`, `SoftmaxCrossEntropy`) y verificación numérica de
  gradientes (_gradcheck_ en `double`).
- **v2.0.0:** motor de _autograd_ dinámico (`Tensor` con abstracción `Device`
  preparada para GPU), `NoGradGuard` y exportación `.dot`; optimizadores
  desacoplados (`SGD` momentum/Nesterov, `RMSprop`, `AdamW`, _clipping_,
  _LR schedulers_); capas modulares (`Module`, `Dense`, `Dropout`) con camino
  de inferencia desacoplado; `DataLoader`/CSV/preprocesado; validación con
  _early stopping_ y `partial_fit`; referencia cruzada frente a NumPy/PyTorch;
  empaquetado CMake (`install()`, `myelinConfig.cmake` y `FetchContent`).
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
  `-DMYELIN_ENABLE_CUDA=ON`, manteniendo CPU/Eigen por defecto).

## Licencia

Distribuido bajo licencia MIT. Consulta [LICENSE](LICENSE) para más detalles.
