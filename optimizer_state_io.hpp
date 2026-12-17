#pragma once
#include "optimizer.hpp"
#include <iterator>

namespace optimizer {
// Snapshots preserve ordered DAG sharing. Legacy Stringify text remains
// accepted.
inline constexpr const char *snapshot_magic = "ERQS_DAG_V1";
using StoredNode =
    std::variant<std::shared_ptr<PureState>, std::shared_ptr<ProductState>,
                 std::shared_ptr<SumState>>;

inline void WriteState(std::ostream &out,
                       const std::shared_ptr<SumState> &root) {
  CsvPrecision(out);
  std::vector<StoredNode> nodes;
  std::unordered_map<const void *, size_t> ids;
  const auto add = [&](const auto &node) {
    ids.emplace(node.get(), nodes.size());
    nodes.emplace_back(node);
  };
  Visitor visitor{add, add, add};
  InvokeBottomUp(visitor, root);
  out << snapshot_magic << '\n'
      << nodes.size() << ' ' << ids.at(root.get()) << '\n';
  for (const auto &node : nodes) {
    std::visit(
        [&](const auto &p) {
          using T = typename std::decay_t<decltype(p)>::element_type;
          if constexpr (std::is_same_v<T, PureState>) {
            out << "P " << p->space.to_ulong() << ' ' << p->bits.to_ulong();
          } else if constexpr (std::is_same_v<T, ProductState>) {
            out << "R " << p->space.to_ulong() << ' ' << p->states.size();
            for (const auto &child : p->states)
              out << ' ' << ids.at(child.get());
          } else {
            out << "S " << p->space.to_ulong() << ' ' << p->states.size();
            for (size_t i = 0; i < p->states.size(); ++i) {
              out << ' ' << p->coeffs[i].real() << ' ' << p->coeffs[i].imag()
                  << ' ';
              std::visit([&](const auto &child) { out << ids.at(child.get()); },
                         p->states[i]);
            }
          }
        },
        node);
    out << '\n';
  }
}

inline std::string ReadText(const std::string &path) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("unable to read state: " + path);
  std::string text{std::istreambuf_iterator<char>(in), {}};
  if (in.bad())
    throw std::runtime_error("failed reading state: " + path);
  return text;
}

inline std::shared_ptr<SumState> ReadState(const std::string &text) {
  std::istringstream in(text);
  in.imbue(std::locale::classic());
  std::string token;
  if (!(in >> token))
    throw std::invalid_argument("empty state input");
  std::shared_ptr<SumState> root;
  if (token != snapshot_magic) {
    root = FromString(text);
  } else {
    const auto integer = [&]() {
      std::string value;
      if (!(in >> value))
        throw std::invalid_argument("truncated state snapshot");
      return ParseUnsigned<size_t>(value, "snapshot integer");
    };
    const size_t count = integer(), root_id = integer();
    if (count == 0 || count > text.size() || root_id >= count)
      throw std::invalid_argument("invalid snapshot node count/root");
    std::vector<StoredNode> nodes;
    for (size_t id = 0; id < count; ++id) {
      std::string kind;
      if (!(in >> kind))
        throw std::invalid_argument("truncated state snapshot");
      const size_t scope = integer();
      if (scope > ONES.to_ulong())
        throw std::invalid_argument("snapshot scope exceeds NQUBITS");
      const auto reference = [&]() -> const StoredNode & {
        const size_t ref = integer();
        if (ref >= nodes.size())
          throw std::invalid_argument(
              "snapshot reference must precede its parent");
        return nodes[ref];
      };
      if (kind == "P") {
        const size_t bits = integer();
        if (bits > ONES.to_ulong())
          throw std::invalid_argument("snapshot bits exceed NQUBITS");
        nodes.emplace_back(MakePure(scope, bits));
      } else if (kind == "R") {
        const size_t children = integer();
        if (children > text.size())
          throw std::invalid_argument("invalid snapshot child count");
        std::vector<std::shared_ptr<SumState>> factors;
        for (size_t i = 0; i < children; ++i) {
          const auto *sum =
              std::get_if<std::shared_ptr<SumState>>(&reference());
          if (!sum)
            throw std::invalid_argument("product reference must be a sum");
          factors.push_back(*sum);
        }
        auto product = MakeProduct(factors);
        if (product->space != QSpace(scope))
          throw std::invalid_argument("product scope mismatch");
        nodes.emplace_back(product);
      } else if (kind == "S") {
        const size_t children = integer();
        if (children > text.size())
          throw std::invalid_argument("invalid snapshot child count");
        std::vector<complex> coeffs;
        std::vector<ptr_variant> terms;
        for (size_t i = 0; i < children; ++i) {
          double re, im;
          if (!(in >> re >> im) || !std::isfinite(re) || !std::isfinite(im))
            throw std::invalid_argument("invalid snapshot coefficient");
          coeffs.emplace_back(re, im);
          std::visit(
              [&](const auto &child) {
                using T = typename std::decay_t<decltype(child)>::element_type;
                if constexpr (std::is_same_v<T, SumState>)
                  throw std::invalid_argument(
                      "sum child must be pure or product");
                else
                  terms.emplace_back(child);
              },
              reference());
        }
        auto sum = MakeSum(coeffs, terms);
        if (sum->space != QSpace(scope))
          throw std::invalid_argument("sum scope mismatch");
        nodes.emplace_back(sum);
      } else
        throw std::invalid_argument("unknown snapshot node type");
    }
    const auto *sum = std::get_if<std::shared_ptr<SumState>>(&nodes[root_id]);
    if (!sum)
      throw std::invalid_argument("snapshot root must be a sum");
    root = *sum;
    in >> std::ws;
    if (!in.eof())
      throw std::invalid_argument("trailing snapshot input");
    if (CountNodes(root) != count)
      throw std::invalid_argument("snapshot contains unreachable nodes");
  }
  auto checks = CHECK_CORRECTNESS_ONLY;
  checks.log_to_stdout = checks.log_state_on_error = false;
  if (!Validate(root, checks))
    throw std::invalid_argument("invalid state structure/support");
  for (const auto &sum : CollectSums(root))
    for (auto c : sum->coeffs)
      if (!std::isfinite(c.real()) || !std::isfinite(c.imag()))
        throw std::invalid_argument("state coefficients must be finite");
  if (!HasFinitePositiveNorm(root))
    throw std::invalid_argument("state requires finite positive norm");
  return root;
}

inline ChainState MeasureState(const PauliHamiltonian &h,
                               std::shared_ptr<SumState> root, double lambda,
                               bool prepare = false) {
  if (prepare) {
    Simplify(root);
    if (!HasFinitePositiveNorm(root))
      throw std::invalid_argument("preparation annihilated state");
    OptimizeCoefficients(h, root);
  }
  const double energy = ExpectedValue(h, root);
  const size_t nodes = CountNodes(root);
  const double cost = energy + lambda * static_cast<double>(nodes);
  if (!std::isfinite(cost))
    throw std::invalid_argument("state objective must be finite");
  return {root, energy, nodes, cost};
}

inline void SaveState(const std::string &path,
                      const std::shared_ptr<SumState> &root) {
  Save(path, [&](auto &out) { WriteState(out, root); });
}

// Called outside the numerical-error handler: inability to save a reproducer
// is an I/O error and must not silently become another rejected proposal.
inline void SaveNumericalReproducer(const std::string &prefix, size_t attempt,
                                   const Config &config, double temperature,
                                   UpdateResult &result) {
  if (!result.failed_candidate)
    return;
  result.reproducer_prefix = prefix + ".failure_" + std::to_string(attempt);
  const auto &base = result.reproducer_prefix;
  SaveState(base + ".input.state", result.proposal_input);
  SaveState(base + ".candidate.state", result.failed_candidate);
  Save(base + ".json", [&](auto &out) {
    CsvPrecision(out);
    out << "{\n  \"seed\": " << config.seed << ",\n  \"attempt\": " << attempt
        << ",\n  \"lambda\": " << config.lambda
        << ",\n  \"temperature\": " << temperature << ",\n  \"hamiltonian\": ";
    JsonString(out, config.hamiltonian);
    out << ",\n  \"pruning_mode\": ";
    JsonString(out, Name(config.pruning.mode));
    out << ",\n  \"prune_threshold\": " << config.pruning.threshold;
    out << ",\n  \"move\": ";
    JsonString(out, Name(result.move));
    out << ",\n  \"replay_entry\": ";
    JsonString(out, result.replay_entry);
    out << ",\n  \"move_was_specified\": "
        << (result.move_was_specified ? "true" : "false");
    out << ",\n  \"stage\": ";
    JsonString(out, result.failure_stage);
    out << ",\n  \"message\": ";
    JsonString(out, result.failure_message);
    out << ",\n  \"sweep\": ";
    if (result.failure_sweep) out << *result.failure_sweep; else out << "null";
    out << ",\n  \"node\": ";
    if (result.failure_node) out << *result.failure_node; else out << "null";
    out << ",\n  \"rng_before_attempt\": ";
    JsonString(out, result.rng_before);
    out << ",\n  \"rng_at_failure\": ";
    JsonString(out, result.rng_at_failure);
    out << "\n}\n";
  });
  result.proposal_input.reset();
  result.failed_candidate.reset();
  result.rng_before.clear();
  result.rng_at_failure.clear();
}
} // namespace optimizer
