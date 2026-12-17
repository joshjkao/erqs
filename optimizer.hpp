#pragma once
// Shared support for optimizer executables; this is not part of liberqs API.
#include "common.hpp"
#include "hamiltonian.hpp"
#include "operations.hpp"
#include "optimization.hpp"
#include "quantumstate.hpp"
#include "validation.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace optimizer {
using Clock = std::chrono::steady_clock;
constexpr size_t initial_depth = 3, initial_terms = 2, initial_factors = 2;
constexpr size_t addition_depth = 3;
constexpr double prune_threshold = 1e-10;

struct ChainState {
  std::shared_ptr<SumState> root;
  double energy;
  size_t nodes;
  double cost;
};

enum class Move { Add, Unify, Remove };
inline const char *Name(Move move) {
  switch (move) {
  case Move::Add:
    return "add";
  case Move::Unify:
    return "unify";
  case Move::Remove:
    return "remove";
  }
  throw std::logic_error("unknown move");
}

inline Move SelectMove(std::mt19937 &gen) {
  return static_cast<Move>(std::uniform_int_distribution<int>(0, 2)(gen));
}

enum class PruningMode { Relative, Absolute };
inline const char *Name(PruningMode mode) {
  switch (mode) {
  case PruningMode::Relative: return "relative";
  case PruningMode::Absolute: return "absolute";
  }
  throw std::invalid_argument("invalid pruning mode");
}
inline PruningMode ParsePruningMode(const std::string &text) {
  if (text == "relative") return PruningMode::Relative;
  if (text == "absolute") return PruningMode::Absolute;
  throw std::invalid_argument("pruning mode must be relative or absolute");
}
struct PruningSettings {
  PruningMode mode = PruningMode::Relative;
  double threshold = prune_threshold;
};
struct MutationDiagnostics {
  const char *stage = "mutation";
  double pruning_time_ms = 0.;
};

// False means pruning produced an unusable state. Do not consume a random
// removal draw in that case. The absolute branch preserves its legacy order.
inline bool ApplyMove(std::shared_ptr<SumState> &root, Move move,
                      std::mt19937 &gen, const PruningSettings &pruning = {},
                      MutationDiagnostics *diagnostics = nullptr) {
  if (!std::isfinite(pruning.threshold) || pruning.threshold < 0.)
    throw std::invalid_argument("pruning threshold must be finite and nonnegative");
  Name(pruning.mode); // Validate even for add/unify.
  switch (move) {
  case Move::Add:
    AddRandomTerm(root, addition_depth, gen);
    break;
  case Move::Unify:
    UnifyRandom(root, gen);
    break;
  case Move::Remove:
    {
    if (diagnostics)
      diagnostics->stage = pruning.mode == PruningMode::Relative ?
          "relative_pruning" : "absolute_pruning";
    const auto start = Clock::now();
    const auto record_time = [&]() {
      if (diagnostics)
        diagnostics->pruning_time_ms =
            std::chrono::duration<double, std::milli>(Clock::now()-start).count();
    };
    try {
      if (pruning.mode == PruningMode::Relative) {
        PruneRelative(root, pruning.threshold);
      } else {
        Normalize(root);
        Prune(root, pruning.threshold);
      }
    } catch (const NumericalFailure &) {
      record_time();
      throw;
    }
    record_time();
    if (pruning.mode == PruningMode::Relative && !HasFinitePositiveNorm(root))
      return false;
    if (diagnostics)
      diagnostics->stage = "remove_random_term";
    RemoveRandomTerm(root, gen);
    break;
    }
  default:
    throw std::invalid_argument("invalid move");
  }
  return true;
}

// Exact ordered DAG representation: references use traversal IDs, never
// addresses. Unlike Equals_literal, this detects tiny coefficient changes and
// changed sharing.
class DagSnapshot {
  std::unordered_map<const void *, size_t> ids;
  std::ostringstream out;
  bool coefficients;

  template <class T> void Visit(const std::shared_ptr<T> &node) {
    auto [it, inserted] = ids.emplace(node.get(), ids.size());
    out << '@' << it->second << ' ';
    if (!inserted)
      return;
    out << node->space << ' ';
    if constexpr (std::is_same_v<T, PureState>) {
      out << "pure " << node->bits << ' ';
    } else if constexpr (std::is_same_v<T, SumState>) {
      out << "sum " << node->coeffs.size() << ' ' << node->states.size() << ' ';
      if (coefficients)
        for (auto c : node->coeffs)
          out << c.real() << ' ' << c.imag() << ' ';
      for (const auto &child : node->states)
        std::visit([&](const auto &p) { Visit(p); }, child);
    } else {
      out << "product " << node->states.size() << ' ';
      for (const auto &child : node->states)
        Visit(child);
    }
  }

public:
  explicit DagSnapshot(bool include_coefficients = true)
      : coefficients(include_coefficients) {}
  std::string operator()(const std::shared_ptr<SumState> &root) {
    out.imbue(std::locale::classic());
    out << std::hexfloat;
    Visit(root);
    return out.str();
  }
};

struct StructureMetrics {
  size_t nodes = 0, coefficients = 0, sums = 0, products = 0, pures = 0;
  size_t depth = 0, edges = 0, shared_references = 0;
  std::map<size_t, size_t> terms, factors, sum_scopes;
  std::map<std::string, size_t> partitions;
};

inline StructureMetrics
MeasureStructure(const std::shared_ptr<SumState> &root) {
  StructureMetrics m;
  Visitor visitor{[&](const std::shared_ptr<SumState> &sum) {
                    ++m.sums;
                    m.coefficients += sum->coeffs.size();
                    m.edges += sum->states.size();
                    ++m.terms[sum->states.size()];
                    ++m.sum_scopes[sum->space.count()];
                  },
                  [&](const std::shared_ptr<ProductState> &product) {
                    ++m.products;
                    m.edges += product->states.size();
                    ++m.factors[product->states.size()];
                    std::vector<std::string> masks;
                    for (const auto &factor : product->states)
                      masks.push_back(factor->space.to_string());
                    std::sort(masks.begin(), masks.end());
                    std::string partition;
                    for (const auto &mask : masks) {
                      if (!partition.empty())
                        partition += '+';
                      partition += mask;
                    }
                    ++m.partitions[partition];
                  },
                  [&](const std::shared_ptr<PureState> &) { ++m.pures; }};
  InvokeBottomUp(visitor, root);
  m.nodes = m.sums + m.products + m.pures;
  m.shared_references = m.edges - (m.nodes - 1);
  m.depth = MaxDepth(root);
  return m;
}

struct ProposalDiagnostics {
  StructureMetrics before, mutation;
  std::optional<StructureMetrics> simplified, proposed;
  bool structure_unchanged = false;
};

struct Decision {
  bool accepted;
  double probability;
  std::optional<double> draw;
};

template <class Draw>
Decision Accept(double delta, double temperature, Draw &&draw) {
  if (delta <= 0.)
    return {true, 1., std::nullopt};
  if (temperature <= 0.)
    return {false, 0., std::nullopt};
  const double probability = std::exp(-delta / temperature);
  const double u = draw(); // Preserve the original uphill-only RNG consumption.
  return {u < probability, probability, u};
}

struct UpdateResult {
  Move move = Move::Add;
  const char *status = "invalid_norm";
  bool proposal_unchanged = false;
  std::optional<double> proposed_energy, proposed_cost, delta_energy,
      delta_cost;
  std::optional<size_t> proposed_memory;
  std::optional<double> delta_memory, acceptance_probability, acceptance_draw;
  double coefficient_time_ms = 0., attempt_time_ms = 0.;
  double pruning_time_ms = 0.;
  CoefficientOptimizationStats coefficient_stats;
  std::string failure_stage, failure_message, reproducer_prefix;
  std::optional<size_t> failure_sweep, failure_node;
  std::string rng_before, rng_at_failure;
  std::string replay_entry = "evaluate_proposal";
  bool move_was_specified = true;
  // Retained only until the executable writes a failure reproducer.
  std::shared_ptr<SumState> proposal_input, failed_candidate;
};

inline double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

// Owns the candidate exclusively. Rejection never mutates the current DAG.
inline void EvaluateProposalImpl(const PauliHamiltonian &h, ChainState &current,
                             std::shared_ptr<SumState> &candidate, double lambda,
                             double temperature, std::mt19937 &gen,
                             UpdateResult &result, std::string &stage,
                             ProposalDiagnostics *diagnostics) {
  stage = "proposal_norm";
  if (!HasFinitePositiveNorm(candidate))
    return;
  stage = "simplify";
  Simplify(candidate);
  if (diagnostics)
    diagnostics->simplified = MeasureStructure(candidate);
  if (!HasFinitePositiveNorm(candidate))
    return;
  const auto start = Clock::now();
  stage = "coefficient_optimization";
  double energy;
  try {
    energy = OptimizeCoefficients(h, candidate, &result.coefficient_stats);
  } catch (const NumericalFailure &) {
    result.coefficient_time_ms = Milliseconds(start);
    throw;
  }
  result.coefficient_time_ms = Milliseconds(start);
  stage = "final_root_normalization";
  Normalize(candidate);
  if (diagnostics)
    diagnostics->proposed = MeasureStructure(candidate);
  const size_t nodes = CountNodes(candidate);
  const double cost = energy + lambda * static_cast<double>(nodes);
  if (!std::isfinite(energy) || !std::isfinite(cost) ||
      !std::isfinite(cost - current.cost)) {
    result.status = "invalid_cost";
    return;
  }
  result.proposed_energy = energy;
  result.proposed_memory = nodes;
  result.proposed_cost = cost;
  result.delta_energy = energy - current.energy;
  result.delta_memory =
      static_cast<double>(nodes) - static_cast<double>(current.nodes);
  result.delta_cost = cost - current.cost;
  const auto decision = Accept(*result.delta_cost, temperature, [&]() {
    return std::uniform_real_distribution<double>(0., 1.)(gen);
  });
  result.acceptance_probability = decision.probability;
  result.acceptance_draw = decision.draw;
  result.status = decision.accepted ? "accepted" : "metropolis_rejected";
  if (decision.accepted)
    current = {std::move(candidate), energy, nodes, cost};
}

inline void RejectNumerically(UpdateResult &result, const NumericalFailure &error,
                              const std::string &stage,
                              const std::shared_ptr<SumState> &input,
                              const std::shared_ptr<SumState> &candidate,
                              const std::mt19937 &before,
                              const std::mt19937 &after) {
  result.status = "numerical_rejected";
  result.failure_stage = stage;
  if (!error.stage.empty())
    result.failure_stage += "/" + error.stage;
  result.failure_message = error.what();
  result.failure_sweep = error.sweep;
  result.failure_node = error.node;
  result.proposal_input = input;
  result.failed_candidate = candidate;
  std::ostringstream first, last;
  first << before;
  last << after;
  result.rng_before = first.str();
  result.rng_at_failure = last.str();
}

// Catch only explicitly classified numerical errors. Invalid arguments and
// other programming/configuration/I/O failures remain fatal.
inline void EvaluateProposal(const PauliHamiltonian &h, ChainState &current,
                             std::shared_ptr<SumState> candidate, double lambda,
                             double temperature, std::mt19937 &gen,
                             UpdateResult &result,
                             ProposalDiagnostics *diagnostics = nullptr) {
  const auto before = gen;
  std::string stage;
  try {
    EvaluateProposalImpl(h, current, candidate, lambda, temperature, gen,
                         result, stage, diagnostics);
  } catch (const NumericalFailure &error) {
    RejectNumerically(result, error, stage, current.root, candidate, before, gen);
  }
}

inline UpdateResult
AttemptUpdate(const PauliHamiltonian &h, ChainState &current, double lambda,
              double temperature, std::mt19937 &gen,
              std::optional<Move> specified_move = std::nullopt,
              ProposalDiagnostics *diagnostics = nullptr,
              const PruningSettings &pruning = {}) {
  const auto start = Clock::now();
  const auto attempt_rng = gen;
  auto candidate = Clone(current.root);
  UpdateResult result;
  result.replay_entry = "attempt_update";
  result.move_was_specified = specified_move.has_value();
  result.move = specified_move ? *specified_move : SelectMove(gen);
  if (diagnostics)
    diagnostics->before = MeasureStructure(current.root);
  MutationDiagnostics mutation;
  bool usable;
  try {
    usable = ApplyMove(candidate, result.move, gen, pruning, &mutation);
  } catch (const NumericalFailure &error) {
    RejectNumerically(result, error, mutation.stage, current.root, candidate,
                      attempt_rng, gen);
    result.pruning_time_ms = mutation.pruning_time_ms;
    if (diagnostics)
      diagnostics->mutation = MeasureStructure(candidate);
    result.attempt_time_ms = Milliseconds(start);
    return result;
  }
  result.pruning_time_ms = mutation.pruning_time_ms;
  result.proposal_unchanged =
      DagSnapshot{}(current.root) == DagSnapshot{}(candidate);
  if (diagnostics) {
    diagnostics->before = MeasureStructure(current.root);
    diagnostics->mutation = MeasureStructure(candidate);
    diagnostics->structure_unchanged =
        DagSnapshot{false}(current.root) == DagSnapshot{false}(candidate);
  }
  if (usable)
    EvaluateProposal(h, current, std::move(candidate), lambda, temperature, gen,
                     result, diagnostics);
  if (result.failed_candidate) {
    std::ostringstream before;
    before << attempt_rng;
    result.rng_before = before.str();
  }
  result.attempt_time_ms = Milliseconds(start);
  return result;
}

inline ChainState Initialize(const PauliHamiltonian &h, double lambda,
                             std::mt19937 &gen) {
  auto root = RandomSumState(initial_depth, initial_terms, initial_factors,
                             h.active_qubits, gen);
  Simplify(root);
  Validate(root, CHECK_ALL);
  const double energy = OptimizeCoefficients(h, root);
  const size_t nodes = CountNodes(root);
  const double cost = energy + lambda * static_cast<double>(nodes);
  if (!std::isfinite(energy) || !std::isfinite(cost))
    throw std::domain_error("initial objective must be finite");
  return {std::move(root), energy, nodes, cost};
}

template <class T> T ParseUnsigned(const std::string &value, const char *name) {
  T number{};
  const auto [end, error] =
      std::from_chars(value.data(), value.data() + value.size(), number);
  if (error != std::errc{} || end != value.data() + value.size() ||
      value.empty())
    throw std::invalid_argument(std::string(name) +
                                " must be an unsigned integer in range");
  return number;
}

struct Config {
  std::string hamiltonian, output;
  size_t updates, save_every;
  double lambda, start_temperature, end_temperature;
  uint32_t seed;
  std::string initial_state_file{}, input_state_text{};
  bool prepare_state = false;
  PruningSettings pruning{};
};

inline void CheckConfig(const Config &config) {
  Name(config.pruning.mode);
  if (!std::isfinite(config.pruning.threshold) || config.pruning.threshold < 0.)
    throw std::invalid_argument("pruning threshold must be finite and nonnegative");
  if (!std::isfinite(config.lambda))
    throw std::invalid_argument("lambda must be finite");
  if (!std::isfinite(config.start_temperature) ||
      config.start_temperature <= 0. ||
      !std::isfinite(config.end_temperature) || config.end_temperature <= 0.)
    throw std::invalid_argument(
        "temperature endpoints must be finite and positive");
  if (config.save_every == 0)
    throw std::invalid_argument("save-every must be positive");
}

inline double Temperature(const Config &config, size_t update) {
  if (update == 0)
    return config.start_temperature;
  const double progress =
      static_cast<double>(update) /
      static_cast<double>(config.updates > 1 ? config.updates - 1 : 1);
  const double ratio = config.end_temperature / config.start_temperature;
  // Keep the original arithmetic for normal inputs; avoid ratio
  // overflow/underflow.
  if (std::isfinite(ratio) && ratio > 0.)
    return config.start_temperature * std::pow(ratio, progress);
  if (update == config.updates - 1)
    return config.end_temperature;
  return std::exp((1. - progress) * std::log(config.start_temperature) +
                  progress * std::log(config.end_temperature));
}

struct Record {
  size_t update;
  double energy;
  size_t memory;
  double cost;
  size_t depth;
  double temperature, best_cost, elapsed_time_ms;
  UpdateResult result;
};

inline void CsvPrecision(std::ostream &out) {
  out.imbue(std::locale::classic());
  out << std::setprecision(std::numeric_limits<double>::max_digits10);
}

inline void CsvString(std::ostream &out, const std::string &value) {
  out << '"';
  for (char c : value) {
    if (c == '"') out << '"';
    out << c;
  }
  out << '"';
}

inline void WriteCsvHeader(std::ostream &out) {
  out << "update,energy,memory,free_energy,max_depth,update_time_ms,"
         "temperature,move,status,"
         "proposal_unchanged,proposed_energy,proposed_memory,proposed_cost,"
         "delta_energy,"
         "delta_memory,delta_cost,acceptance_probability,acceptance_draw,best_"
         "cost,"
         "attempt_time_ms,elapsed_time_ms,coefficient_local_updates,"
         "internal_normalizations,zero_environment_updates,failure_stage,"
         "failure_message,failure_sweep,failure_node,reproducer_prefix,pruning_time_ms";
}

inline void WriteCsvRow(std::ostream &out, const Record &r) {
  CsvPrecision(out);
  const auto &u = r.result;
  // Keep the historical integer-millisecond coefficient timing column.
  out << r.update << ',' << r.energy << ',' << r.memory << ',' << r.cost << ','
      << r.depth << ',' << static_cast<long>(u.coefficient_time_ms) << ','
      << r.temperature << ',' << Name(u.move) << ',' << u.status << ','
      << u.proposal_unchanged;
  const auto field = [&](const auto &value) {
    out << ',';
    if (value)
      out << *value;
  };
  field(u.proposed_energy);
  field(u.proposed_memory);
  field(u.proposed_cost);
  field(u.delta_energy);
  field(u.delta_memory);
  field(u.delta_cost);
  field(u.acceptance_probability);
  field(u.acceptance_draw);
  out << ',' << r.best_cost << ',' << u.attempt_time_ms << ','
      << r.elapsed_time_ms << ',' << u.coefficient_stats.local_updates << ','
      << u.coefficient_stats.internal_normalizations << ','
      << u.coefficient_stats.zero_environment_updates << ',';
  CsvString(out, u.failure_stage);
  out << ',';
  CsvString(out, u.failure_message);
  field(u.failure_sweep);
  field(u.failure_node);
  out << ',';
  CsvString(out, u.reproducer_prefix);
  out << ',' << u.pruning_time_ms;
}

inline void WriteCsv(std::ostream &out, const std::vector<Record> &records) {
  CsvPrecision(out);
  WriteCsvHeader(out);
  out << '\n';
  for (const auto &record : records) {
    WriteCsvRow(out, record);
    out << '\n';
  }
}

inline void JsonString(std::ostream &out, const std::string &value) {
  constexpr char hex[] = "0123456789abcdef";
  out << '"';
  for (char ch : value) {
    const auto c = static_cast<unsigned char>(ch);
    if (c == '"' || c == '\\')
      out << '\\' << ch;
    else if (c < 0x20)
      out << "\\u00" << hex[c >> 4] << hex[c & 15];
    else
      out << ch;
  }
  out << '"';
}

inline void WriteMetadata(std::ostream &out, const Config &c,
                          const PauliHamiltonian &h,
                          const ChainState &initial) {
  out.imbue(std::locale::classic());
  out << std::setprecision(std::numeric_limits<double>::max_digits10);
  out << "{\n  \"schema_version\": 3,\n  \"seed\": " << c.seed
      << ",\n  \"hamiltonian\": ";
  JsonString(out, c.hamiltonian);
  out << ",\n  \"output\": ";
  JsonString(out, c.output);
  out << ",\n  \"initial_state\": ";
  JsonString(out, c.initial_state_file);
  out << ",\n  \"input_state_text\": ";
  JsonString(out, c.input_state_text);
  out << ",\n  \"prepare_state\": " << (c.prepare_state ? "true" : "false");
  out << ",\n  \"updates\": " << c.updates
      << ",\n  \"save_every\": " << c.save_every
      << ",\n  \"lambda\": " << c.lambda
      << ",\n  \"start_temperature\": " << c.start_temperature
      << ",\n  \"end_temperature\": " << c.end_temperature
      << ",\n  \"coefficient_normalization\": \"entry_and_after_each_local_update\""
      << ",\n  \"pruning_mode\": \"" << Name(c.pruning.mode) << "\""
      << ",\n  \"initial_depth\": " << initial_depth
      << ",\n  \"initial_terms\": " << initial_terms
      << ",\n  \"initial_factors\": " << initial_factors
      << ",\n  \"addition_depth\": " << addition_depth
      << ",\n  \"prune_threshold\": " << c.pruning.threshold
      << ",\n  \"nqubits_capacity\": " << NQUBITS
      << ",\n  \"initial_energy\": " << initial.energy
      << ",\n  \"initial_memory\": " << initial.nodes
      << ",\n  \"initial_cost\": " << initial.cost
      << ",\n  \"active_qubits\": \"" << h.active_qubits
      << "\",\n  \"terms\": [";
  for (size_t i = 0; i < h.coeffs.size(); ++i) {
    if (i)
      out << ',';
    const auto &op = h.operators[i];
    out << "\n    {\"coefficient\": " << h.coeffs[i] << ", \"x\": \"" << op.x
        << "\", \"y\": \"" << op.y << "\", \"z\": \"" << op.z << "\"}";
  }
  out << "\n  ]\n}\n";
}

template <class Write> void Save(const std::string &path, Write &&write) {
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  try {
    out.open(path);
    write(out);
    out.close();
  } catch (const std::ios_base::failure &error) {
    throw std::runtime_error("unable to write " + path + ": " + error.what());
  }
}

} // namespace optimizer
