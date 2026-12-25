#pragma once

#include <cctype>
#include <cstddef>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mini_ml/autograd/tensor.hpp>

namespace mini_ml {

namespace detail {

inline std::string escape_dot_label(const std::string &text) {
  std::string out;
  out.reserve(text.size());
  for (char ch : text) {
    if (ch == '"' || ch == '\\') {
      out.push_back('\\');
      out.push_back(ch);
    } else if (ch == '\n') {
      out += "\\n";
    } else if (ch == '\r') {
      out += "\\r";
    } else {
      out.push_back(ch);
    }
  }
  return out;
}

inline std::string format_dot_id(const std::string &name) {
  if (name.empty()) {
    return "autograd_graph";
  }

  const auto is_ascii_alpha = [](unsigned char c) {
    return std::isalpha(c) != 0 || c == '_';
  };
  const auto is_ascii_alnum = [](unsigned char c) {
    return std::isalnum(c) != 0 || c == '_';
  };

  bool simple_id = is_ascii_alpha(static_cast<unsigned char>(name[0]));
  for (std::size_t i = 1; simple_id && i < name.size(); ++i) {
    simple_id = is_ascii_alnum(static_cast<unsigned char>(name[i]));
  }

  if (simple_id) {
    return name;
  }
  return "\"" + escape_dot_label(name) + "\"";
}

} // namespace detail

template <typename Scalar>
std::string export_dot(const TensorT<Scalar> &root,
                       const std::string &graph_name = "autograd_graph") {
  using Impl = typename TensorT<Scalar>::Impl;

  std::unordered_map<const Impl *, std::size_t> ids;
  std::vector<const Impl *> ordered_nodes;
  std::vector<std::pair<std::size_t, std::size_t>> edges;

  auto visit = [&](auto &self, const Impl *node) -> std::size_t {
    auto it = ids.find(node);
    if (it != ids.end()) {
      return it->second;
    }

    const std::size_t id = ordered_nodes.size();
    ids.emplace(node, id);
    ordered_nodes.push_back(node);

    for (const auto &parent : node->parents) {
      if (parent) {
        const std::size_t parent_id = self(self, parent.get());
        edges.emplace_back(parent_id, id);
      }
    }
    return id;
  };

  if (root.impl()) {
    visit(visit, root.impl().get());
  }

  std::ostringstream oss;
  oss << "digraph " << detail::format_dot_id(graph_name) << " {\n";
  oss << "  rankdir=TB;\n";
  oss << "  node [fontname=\"Helvetica\", fontsize=10];\n";

  for (std::size_t i = 0; i < ordered_nodes.size(); ++i) {
    const Impl *node = ordered_nodes[i];
    const bool leaf = node->parents.empty();
    const std::string title =
        leaf ? "Leaf"
             : (node->op_name.empty() ? "Op"
                                      : detail::escape_dot_label(node->op_name));

    oss << "  n" << i << " [label=\"" << title << "\\n[" << node->rows << "x"
        << node->cols << "]";
    if (leaf) {
      oss << "\\nreq_grad=" << (node->requires_grad ? "true" : "false");
    }
    oss << "\"";

    if (leaf && node->requires_grad) {
      oss << ", shape=box, style=filled, fillcolor=\"#e3f2fd\"";
    } else if (leaf) {
      oss << ", shape=box, style=dashed";
    } else {
      oss << ", shape=ellipse, style=filled, fillcolor=\"#f5f5f5\"";
    }
    oss << "];\n";
  }

  for (const auto &edge : edges) {
    oss << "  n" << edge.first << " -> n" << edge.second << ";\n";
  }

  oss << "}\n";
  return oss.str();
}

template <typename Scalar>
void write_dot_file(const TensorT<Scalar> &root, const std::string &filepath,
                    const std::string &graph_name = "autograd_graph") {
  std::ofstream ofs(filepath);
  if (!ofs) {
    throw std::runtime_error("write_dot_file: no se pudo abrir " + filepath);
  }
  ofs << export_dot(root, graph_name);
  ofs.flush();
  if (!ofs.good()) {
    throw std::runtime_error("write_dot_file: error al escribir " + filepath);
  }
}

} // namespace mini_ml
