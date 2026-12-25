#include <exception>
#include <iostream>
#include <string>

#include <mini_ml/mini_ml.hpp>

namespace {

void print_usage(const char *prog) {
  std::cerr << "Uso: " << prog << " [--mlp | --diamond] [archivo_salida.dot]\n"
            << "  Sin archivo de salida escribe el grafo DOT en stdout.\n"
            << "  Ejemplo con Graphviz:\n"
            << "    " << prog << " | dot -Tsvg -o /tmp/grafo.svg\n";
}

mini_ml::Tensord build_mlp_graph() {
  using mini_ml::add_row_bias;
  using mini_ml::bce_with_logits_loss;
  using mini_ml::matmul;
  using mini_ml::Tensord;

  Tensord x = Tensord::ones(4, 2, false);
  Tensord w1 = Tensord::full(2, 8, 0.25, true);
  Tensord b1 = Tensord::zeros(1, 8, true);
  Tensord w2 = Tensord::full(8, 1, -0.25, true);
  Tensord b2 = Tensord::zeros(1, 1, true);
  Tensord y = Tensord::ones(4, 1, false);

  Tensord h = mini_ml::tanh(add_row_bias(matmul(x, w1), b1));
  Tensord logits = add_row_bias(matmul(h, w2), b2);
  return bce_with_logits_loss(y, logits);
}

mini_ml::Tensord build_diamond_graph() {
  using mini_ml::matmul;
  using mini_ml::sum;
  using mini_ml::Tensord;
  using mini_ml::transpose;

  Tensord x = Tensord::full(2, 2, 0.5, true);
  Tensord p = x * x;
  Tensord q = matmul(x, transpose(x));
  return sum(p + q + x);
}

} // namespace

int main(int argc, char **argv) {
  bool diamond = false;
  std::string output_path;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    }
    if (arg == "--diamond") {
      diamond = true;
    } else if (arg == "--mlp") {
      diamond = false;
    } else if (arg.empty() || arg[0] == '-') {
      std::cerr << "Opción desconocida: " << arg << '\n';
      print_usage(argv[0]);
      return 1;
    } else if (output_path.empty()) {
      output_path = arg;
    } else {
      std::cerr << "Demasiados argumentos.\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  try {
    const std::string graph_name = diamond ? "diamond_graph" : "mlp_autograd";
    mini_ml::Tensord root =
        diamond ? build_diamond_graph() : build_mlp_graph();

    if (output_path.empty()) {
      std::cout << mini_ml::export_dot(root, graph_name);
    } else {
      mini_ml::write_dot_file(root, output_path, graph_name);
      std::cout << "Grafo exportado en: " << output_path << '\n'
                << "Renderizar con Graphviz:\n"
                << "  dot -Tsvg " << output_path << " -o " << output_path
                << ".svg\n";
    }
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }

  return 0;
}
