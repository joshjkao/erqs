#include "cxxopts.hpp"
#include "optimizer_state_io.hpp"

namespace optimizer {
inline std::optional<Move> ParseMove(const std::string &move) {
  if (move == "random")
    return std::nullopt;
  if (move == "add")
    return Move::Add;
  if (move == "unify")
    return Move::Unify;
  if (move == "remove")
    return Move::Remove;
  throw std::invalid_argument("move must be random, add, unify, or remove");
}

template <class K> std::string Histogram(const std::map<K, size_t> &values) {
  std::ostringstream out;
  out << '{';
  bool first = true;
  for (const auto &[key, count] : values) {
    if (!first)
      out << ',';
    first = false;
    if constexpr (std::is_same_v<K, std::string>)
      JsonString(out, key);
    else
      JsonString(out, std::to_string(key));
    out << ':' << count;
  }
  out << '}';
  return out.str();
}

inline void MetricsHeader(std::ostream &out, const char *prefix) {
  for (const char *name :
       {"nodes", "coefficients", "sums", "products", "pures", "depth", "edges",
        "shared_references", "terms_hist", "factors_hist", "sum_scopes_hist",
        "partitions_hist"})
    out << ',' << prefix << '_' << name;
}

inline void MetricsCsv(std::ostream &out,
                       const std::optional<StructureMetrics> &metrics) {
  if (!metrics) {
    for (int i = 0; i < 12; ++i)
      out << ',';
    return;
  }
  const auto &m = *metrics;
  out << ',' << m.nodes << ',' << m.coefficients << ',' << m.sums << ','
      << m.products << ',' << m.pures << ',' << m.depth << ',' << m.edges << ','
      << m.shared_references << ',';
  CsvString(out, Histogram(m.terms));
  out << ',';
  CsvString(out, Histogram(m.factors));
  out << ',';
  CsvString(out, Histogram(m.sum_scopes));
  out << ',';
  CsvString(out, Histogram(m.partitions));
}

struct DiagnosticRecord {
  Record update;
  ProposalDiagnostics stages;
  StructureMetrics current;
};

inline void WriteDiagnosticCsv(std::ostream &out,
                               const std::vector<DiagnosticRecord> &records,
                               const std::string &mode) {
  CsvPrecision(out);
  WriteCsvHeader(out);
  out << ",mode,structure_unchanged";
  for (const char *stage :
       {"before", "mutation", "simplified", "candidate", "current"})
    MetricsHeader(out, stage);
  out << '\n';
  for (const auto &r : records) {
    WriteCsvRow(out, r.update);
    out << ',' << mode << ',' << r.stages.structure_unchanged;
    MetricsCsv(out, r.stages.before);
    MetricsCsv(out, r.stages.mutation);
    MetricsCsv(out, r.stages.simplified);
    MetricsCsv(out, r.stages.proposed);
    MetricsCsv(out, r.current);
    out << '\n';
  }
}

// Probe resets the chain, not the RNG. Each candidate starts at the same DAG;
// successive proposals still have different reproducible draws.
inline DiagnosticRecord
DiagnosticUpdate(const PauliHamiltonian &h, ChainState &current,
                 const ChainState &baseline, const Config &config, size_t i,
                 bool probe, std::optional<Move> move, std::mt19937 &gen,
                 double &best_cost, Clock::time_point start) {
  if (probe)
    current = baseline;
  ProposalDiagnostics stages;
  auto result = AttemptUpdate(h, current, config.lambda,
                              config.start_temperature, gen, move, &stages,
                              config.pruning);
  best_cost = std::min(best_cost, current.cost);
  Record record{i,
                current.energy,
                current.nodes,
                current.cost,
                MaxDepth(current.root),
                config.start_temperature,
                best_cost,
                Milliseconds(start),
                std::move(result)};
  return {record, stages, MeasureStructure(current.root)};
}

int RunDiagnostics(int argc, char **argv) {
  cxxopts::Options options(
      "opt_diagnostics",
      "ERQS structural recovery and fixed-snapshot proposal experiments");
  options.add_options()("H,hamiltonian", "Hamiltonian input file",
                        cxxopts::value<std::string>())(
      "initial-state", "State file: Stringify text or ERQS_DAG_V1 snapshot",
      cxxopts::value<std::string>())(
      "state-string", "Inline Stringify state (alternative to initial-state)",
      cxxopts::value<std::string>())(
      "mode", "trajectory or probe",
      cxxopts::value<std::string>()->default_value("trajectory"))(
      "move", "random, add, unify, or remove",
      cxxopts::value<std::string>()->default_value("random"))(
      "U,updates", "Number of attempts (probe resets the state each attempt)",
      cxxopts::value<std::string>())("L,lambda", "Node penalty coefficient",
                                     cxxopts::value<double>())(
      "T,temperature", "Fixed Monte Carlo temperature",
      cxxopts::value<double>())(
      "seed", "32-bit seed", cxxopts::value<std::string>()->default_value("1"))(
      "O,output", "Diagnostic CSV",
      cxxopts::value<std::string>()->default_value("diagnostics.csv"))(
      "pruning-mode", "Removal cleanup: relative or absolute",
      cxxopts::value<std::string>()->default_value("relative"))(
      "prune-threshold", "Pruning magnitude threshold (relative by default)",
      cxxopts::value<double>()->default_value("1e-10"))(
      "save-every", "Flush after N attempts",
      cxxopts::value<std::string>()->default_value("100"))(
      "prepare-state",
      "Simplify and optimize the input before measuring proposals")(
      "state-output", "Snapshot prefix (default: output filename)",
      cxxopts::value<std::string>())(
      "snapshot-every", "Save numbered trajectory states every N attempts",
      cxxopts::value<std::string>()->default_value("0"))("h,help",
                                                         "Print help");
  const auto args = options.parse(argc, argv);
  if (args.count("help")) {
    std::cout << options.help() << '\n';
    return 0;
  }
  for (const char *required :
       {"hamiltonian", "updates", "lambda", "temperature"})
    if (!args.count(required))
      throw std::invalid_argument(std::string("missing --") + required);
  if ((args.count("initial-state") != 0) == (args.count("state-string") != 0))
    throw std::invalid_argument(
        "provide exactly one of --initial-state and --state-string");
  const std::string mode = args["mode"].as<std::string>();
  if (mode != "trajectory" && mode != "probe")
    throw std::invalid_argument("mode must be trajectory or probe");
  const bool probe = mode == "probe";
  const auto move_text = args["move"].as<std::string>();
  const auto move = ParseMove(move_text);
  const double temperature = args["temperature"].as<double>();
  Config config{
      args["hamiltonian"].as<std::string>(),
      args["output"].as<std::string>(),
      ParseUnsigned<size_t>(args["updates"].as<std::string>(), "updates"),
      ParseUnsigned<size_t>(args["save-every"].as<std::string>(), "save-every"),
      args["lambda"].as<double>(),
      temperature,
      temperature,
      ParseUnsigned<uint32_t>(args["seed"].as<std::string>(), "seed")};
  config.pruning = {ParsePruningMode(args["pruning-mode"].as<std::string>()),
                    args["prune-threshold"].as<double>()};
  CheckConfig(config);
  const auto every = ParseUnsigned<size_t>(
      args["snapshot-every"].as<std::string>(), "snapshot-every");
  if (probe && every)
    throw std::invalid_argument(
        "snapshot-every is only supported in trajectory mode");
  const std::string source = args.count("initial-state")
                                 ? args["initial-state"].as<std::string>()
                                 : "<inline>";
  const auto state_text = args.count("initial-state")
                              ? ReadText(source)
                              : args["state-string"].as<std::string>();
  config.initial_state_file = source;
  config.input_state_text = state_text;
  config.prepare_state = args.count("prepare-state") != 0;
  const auto start = Clock::now();
  const auto h = ReadFromFile(config.hamiltonian);
  if (!Validate(h, CHECK_ALL_QUIET))
    throw std::invalid_argument("invalid Hamiltonian");
  for (double c : h.coeffs)
    if (!std::isfinite(c))
      throw std::invalid_argument("nonfinite Hamiltonian");
  const auto input = MeasureState(h, ReadState(state_text), config.lambda);
  auto baseline = args.count("prepare-state")
                      ? MeasureState(h, Clone(input.root), config.lambda, true)
                      : input;
  auto current = baseline;
  auto best_root = Clone(baseline.root);
  double best_cost = baseline.cost;
  const auto prefix = args.count("state-output")
                          ? args["state-output"].as<std::string>()
                          : config.output;
  Save(config.output + ".meta.json", [&](auto &out) {
    CsvPrecision(out);
    std::ostringstream common;
    WriteMetadata(common, config, h, baseline);
    auto text = common.str();
    text.erase(text.find_last_of('}'));
    out << text << ",\n  \"mode\": ";
    JsonString(out, mode);
    out << ",\n  \"move\": ";
    JsonString(out, move_text);
    out << ",\n  \"input_energy\": " << input.energy
        << ",\n  \"input_memory\": " << input.nodes
        << ",\n  \"snapshot_format\": \"" << snapshot_magic << "\"\n}\n";
  });
  SaveState(prefix + ".input.state", input.root);
  SaveState(prefix + ".initial.state", baseline.root);
  std::vector<DiagnosticRecord> records;
  const auto save = [&]() {
    Save(config.output,
         [&](auto &out) { WriteDiagnosticCsv(out, records, mode); });
  };
  save();
  std::mt19937 gen{config.seed};
  for (size_t i = 0; i < config.updates; ++i) {
    const double previous_best = best_cost;
    records.push_back(DiagnosticUpdate(h, current, baseline, config, i, probe,
                                       move, gen, best_cost, start));
    SaveNumericalReproducer(config.output, i, config, config.start_temperature,
                            records.back().update.result);
    if (best_cost < previous_best)
      best_root = Clone(current.root);
    if (every && (i + 1) % every == 0)
      SaveState(prefix + ".step_" + std::to_string(i + 1) + ".state",
                current.root);
    if ((i + 1) % config.save_every == 0)
      save();
  }
  save();
  SaveState(prefix + ".final.state", current.root);
  SaveState(prefix + ".best.state", best_root);
  std::cout << mode << ": " << records.size() << " attempts; seed "
            << config.seed << "; best cost " << std::setprecision(17)
            << best_cost << '\n';
  return 0;
}
} // namespace optimizer

#ifndef ERQS_DIAGNOSTICS_TESTING
int main(int argc, char **argv) {
  try {
    return optimizer::RunDiagnostics(argc, argv);
  } catch (const std::exception &error) {
    std::cerr << "opt_diagnostics: " << error.what() << '\n';
    return 1;
  }
}
#else
#include <gtest/gtest.h>
using namespace optimizer;

TEST(StructureDiagnostics, EquivalentRepresentationsSurviveSimplification) {
  std::vector<ptr_variant> left_terms, right_terms;
  for (size_t i = 0; i < 4; ++i) {
    left_terms.push_back(MakePure(3UL, i));
    right_terms.push_back(MakePure(12UL, i * 4));
  }
  auto left = MakeSum({1., 1., 1., 1.}, left_terms);
  auto right = MakeSum({1., 1., 1., 1.}, right_terms);
  auto compact = MakeSum({.25}, {MakeProduct({left, right})});
  auto expanded = Tensor(left, right);
  for (auto &c : expanded->coeffs)
    c *= .25;
  Simplify(compact);
  Simplify(expanded);
  EXPECT_EQ(CountNodes(compact), 12uz);
  EXPECT_EQ(CountNodes(expanded), 17uz);
  // The SumState root required by the optimizer wraps a single product. The
  // validator calls this redundant even though Simplify retains that wrapper.
  auto checks = CHECK_ALL_QUIET;
  checks.check_no_single_prod_states = false;
  EXPECT_TRUE(Validate(compact, checks));
  EXPECT_TRUE(Validate(expanded, CHECK_ALL_QUIET));
  EXPECT_NEAR(Norm(compact), 1., 1e-12);
  EXPECT_NEAR(Norm(expanded), 1., 1e-12);
  for (size_t bits = 0; bits < 16; ++bits) {
    EXPECT_NEAR(std::abs(Amplitude(compact, BitString{bits}) - complex{.25}),
                0., 1e-12);
    EXPECT_NEAR(std::abs(Amplitude(expanded, BitString{bits}) - complex{.25}),
                0., 1e-12);
  }
}

TEST(StructureDiagnostics, SnapshotPreservesDagAndEnergy) {
  auto a = MakeSum({complex{.12345678912345678, .2}, 1.},
                   {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  auto b = MakeSum({1., 2.}, {MakePure(2UL, 0UL), MakePure(2UL, 2UL)});
  auto product = MakeProduct({a, b});
  auto root = MakeSum({1., .3}, {product, product});
  std::ostringstream out;
  WriteState(out, root);
  auto restored = ReadState(out.str());
  EXPECT_EQ(DagSnapshot{}(root), DagSnapshot{}(restored));
  EXPECT_TRUE(Validate(restored, CHECK_ALL_QUIET));
  EXPECT_NEAR(Overlap(root, restored).real(), Norm(root), 1e-12);
  PauliHamiltonian h{{1.}, {{{}, {}, QSpace{3}}}, QSpace{3}};
  EXPECT_NEAR(ExpectedValue_dense(h, root), ExpectedValue(h, restored), 1e-12);
  EXPECT_EQ(MeasureStructure(restored).shared_references, 1uz);
  EXPECT_EQ(MeasureStructure(restored).coefficients, 6uz);
}

TEST(StructureDiagnostics, LegacyInputAndMalformedStates) {
  auto root = MakeSum({.12345678912345678, complex{.7, .2}},
                      {MakePure(3UL, 0UL), MakePure(3UL, 3UL)});
  EXPECT_EQ(DagSnapshot{}(root), DagSnapshot{}(ReadState(Stringify(root))));
  for (const auto &text :
       {"", "[(nope) 1 0]", "[(1) 1 0] trailing", "[(0) 1 0]", "[(1) 1 10]",
        "ERQS_DAG_V1\n1 0\nS 1 1 1 0 0", "ERQS_DAG_V1\n1 0\nP 1 0"})
    EXPECT_THROW(ReadState(text), std::exception) << text;
}

TEST(StructureDiagnostics, ProbeResetsAndStagesMeasureCleanup) {
  PauliHamiltonian h{{1.}, {{{}, {}, QSpace{1}}}, QSpace{1}};
  auto baseline = MeasureState(
      h, MakeSum({1., .000001}, {MakePure(1UL, 0UL), MakePure(1UL, 1UL)}), .1);
  auto current = baseline;
  const auto original = DagSnapshot{}(baseline.root);
  Config config{"", "", 2, 1, .1, 1., 1., 3};
  double best = baseline.cost;
  std::mt19937 gen{3};
  for (size_t i = 0; i < 2; ++i) {
    const auto record = DiagnosticUpdate(h, current, baseline, config, i, true,
                                         Move::Remove, gen, best, Clock::now());
    EXPECT_EQ(record.stages.before.nodes, baseline.nodes);
    EXPECT_EQ(record.stages.mutation.nodes, 2uz);
    ASSERT_TRUE(record.stages.simplified);
    EXPECT_EQ(record.stages.simplified->nodes, 2uz);
    EXPECT_EQ(DagSnapshot{}(baseline.root), original);
    EXPECT_TRUE(Validate(current.root, CHECK_ALL_QUIET));
    EXPECT_NEAR(current.energy, ExpectedValue_dense(h, current.root), 1e-12);
  }
  ProposalDiagnostics stages;
  AttemptUpdate(h, current, .1, 1., gen, Move::Unify, &stages);
  EXPECT_TRUE(stages.structure_unchanged);
}
#endif
