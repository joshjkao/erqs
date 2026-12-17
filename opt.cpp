#include "cxxopts.hpp"
#include "optimizer_state_io.hpp"

namespace optimizer {
int Run(int argc, char **argv) {
  cxxopts::Options options("optimizer", "ERQS state optimizer");
  options.add_options()("H,hamiltonian", "Hamiltonian input file",
                        cxxopts::value<std::string>())(
      "U,updates", "Number of optimization updates",
      cxxopts::value<std::string>())("L,lambda", "Memory penalty coefficient",
                                     cxxopts::value<double>())(
      "S,start-temperature", "Starting Monte Carlo temperature",
      cxxopts::value<double>())("E,end-temperature",
                                "Ending Monte Carlo temperature",
                                cxxopts::value<double>())(
      "O,output", "Output CSV file",
      cxxopts::value<std::string>()->default_value("out.csv"))(
      "pruning-mode", "Removal cleanup: relative or absolute",
      cxxopts::value<std::string>()->default_value("relative"))(
      "prune-threshold", "Pruning magnitude threshold (relative by default)",
      cxxopts::value<double>()->default_value("1e-10"))(
      "save-every", "Write output after this many updates",
      cxxopts::value<std::string>()->default_value("100"))(
      "seed", "32-bit unsigned RNG seed (generated and recorded if omitted)",
      cxxopts::value<std::string>())(
      "initial-state", "Initial state file (legacy string or DAG snapshot)",
      cxxopts::value<std::string>())(
      "prepare-state", "Simplify and optimize a supplied state before updates")(
      "state-output", "Snapshot prefix: .initial/.final/.best.state",
      cxxopts::value<std::string>())(
      "snapshot-every",
      "Save a numbered state every N updates (requires state-output)",
      cxxopts::value<std::string>()->default_value("0"))(
      "h,help", "Print this help message");
  const auto args = options.parse(argc, argv);
  if (args.count("help")) {
    std::cout << options.help() << '\n';
    return 0;
  }
  for (const char *required : {"hamiltonian", "updates", "lambda",
                               "start-temperature", "end-temperature"})
    if (!args.count(required))
      throw std::invalid_argument(std::string("missing --") + required);
  Config config{
      args["hamiltonian"].as<std::string>(),
      args["output"].as<std::string>(),
      ParseUnsigned<size_t>(args["updates"].as<std::string>(), "updates"),
      ParseUnsigned<size_t>(args["save-every"].as<std::string>(), "save-every"),
      args["lambda"].as<double>(),
      args["start-temperature"].as<double>(),
      args["end-temperature"].as<double>(),
      0};
  config.pruning = {ParsePruningMode(args["pruning-mode"].as<std::string>()),
                    args["prune-threshold"].as<double>()};
  CheckConfig(config);
  const auto snapshot_every = ParseUnsigned<size_t>(
      args["snapshot-every"].as<std::string>(), "snapshot-every");
  if (snapshot_every && !args.count("state-output"))
    throw std::invalid_argument("snapshot-every requires --state-output");
  if (args.count("prepare-state") && !args.count("initial-state"))
    throw std::invalid_argument("prepare-state requires --initial-state");
  config.seed =
      args.count("seed")
          ? ParseUnsigned<uint32_t>(args["seed"].as<std::string>(), "seed")
          : static_cast<uint32_t>(std::random_device{}());
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
            << "using hamiltonian " << config.hamiltonian << '\n'
            << "performing " << config.updates << " updates\n"
            << "starting temperature " << config.start_temperature << '\n'
            << "ending temperature " << config.end_temperature << '\n'
            << "lambda is " << config.lambda << "\nsave every "
            << config.save_every << " updates\nseed " << config.seed
            << std::endl;
  const auto run_start = Clock::now();
  std::mt19937 gen{config.seed};
  const auto h = ReadFromFile(config.hamiltonian);
  if (!Validate(h, CHECK_ALL_QUIET))
    throw std::invalid_argument("invalid Hamiltonian");
  for (double coefficient : h.coeffs)
    if (!std::isfinite(coefficient))
      throw std::invalid_argument("Hamiltonian coefficients must be finite");
  Print(h);
  if (args.count("initial-state")) {
    config.initial_state_file = args["initial-state"].as<std::string>();
    config.input_state_text = ReadText(config.initial_state_file);
    config.prepare_state = args.count("prepare-state") != 0;
  }
  auto current = args.count("initial-state")
                     ? MeasureState(h, ReadState(config.input_state_text),
                                    config.lambda, config.prepare_state)
                     : Initialize(h, config.lambda, gen);
  const std::string state_prefix =
      args.count("state-output") ? args["state-output"].as<std::string>() : "";
  if (!state_prefix.empty())
    SaveState(state_prefix + ".initial.state", current.root);
  Print(current.root);
  Save(config.output + ".meta.json",
       [&](auto &out) { WriteMetadata(out, config, h, current); });
  std::vector<Record> records;
  const auto save = [&]() {
    Save(config.output, [&](auto &out) { WriteCsv(out, records); });
  };
  save(); // Detect output failures before starting updates; zero updates stays
          // header-only.
  auto best_root = Clone(current.root);
  double best_cost = current.cost;
  for (size_t i = 0; i < config.updates; ++i) {
    const double temperature = Temperature(config, i);
    auto result = AttemptUpdate(h, current, config.lambda, temperature, gen,
                                std::nullopt, nullptr, config.pruning);
    SaveNumericalReproducer(config.output, i, config, temperature, result);
    if (current.cost < best_cost) {
      best_root = Clone(current.root);
      best_cost = current.cost;
    }
    if (!state_prefix.empty() && snapshot_every &&
        (i + 1) % snapshot_every == 0)
      SaveState(state_prefix + ".step_" + std::to_string(i + 1) + ".state",
                current.root);
    records.push_back({i, current.energy, current.nodes, current.cost,
                       MaxDepth(current.root), temperature, best_cost,
                       Milliseconds(run_start), std::move(result)});
    if (i > 0 && i % config.save_every == 0) {
      save();
      std::cout << "finished update " << i << '\n';
    }
  }
  save();
  if (!state_prefix.empty()) {
    SaveState(state_prefix + ".final.state", current.root);
    SaveState(state_prefix + ".best.state", best_root);
  }
  std::cout << "final current energy: " << current.energy << "\nfinal state:\n";
  Print(current.root);
  std::cout << "best objective: " << best_cost << "\nbest state:\n";
  Print(best_root);
  return 0;
}
} // namespace optimizer

#ifndef ERQS_OPT_TESTING
int main(int argc, char **argv) {
  try {
    return optimizer::Run(argc, argv);
  } catch (const std::exception &error) {
    std::cerr << "optimizer: " << error.what() << '\n';
    return 1;
  }
}
#else
#include <gtest/gtest.h>
#include <filesystem>

using namespace optimizer;

PauliHamiltonian TestHamiltonian() {
  return {{1., .3}, {{{}, {}, QSpace{1}}, {QSpace{2}, {}, {}}}, QSpace{3}};
}

ChainState TestChain(double lambda = .1) {
  auto root = MakeSum({1., 1.}, {MakePure(3UL, 0UL), MakePure(3UL, 3UL)});
  Normalize(root);
  const double energy = ExpectedValue(TestHamiltonian(), root);
  const size_t nodes = CountNodes(root);
  return {root, energy, nodes, energy + lambda * static_cast<double>(nodes)};
}

TEST(Optimizer, AcceptanceAndDrawConsumption) {
  size_t draws = 0;
  auto draw = [&]() {
    ++draws;
    return .4;
  };
  EXPECT_TRUE(Accept(-1., 1., draw).accepted);
  EXPECT_TRUE(Accept(0., 1., draw).accepted);
  EXPECT_FALSE(Accept(1., 0., draw).accepted);
  EXPECT_EQ(draws, 0uz);
  const auto rejected = Accept(1., 1., draw);
  EXPECT_FALSE(rejected.accepted);
  EXPECT_DOUBLE_EQ(rejected.probability, std::exp(-1.));
  EXPECT_EQ(rejected.draw, .4);
  EXPECT_TRUE(Accept(.1, 1., draw).accepted);
  EXPECT_EQ(draws, 2uz);
}

TEST(Optimizer, SnapshotDetectsCoefficientsAndSharing) {
  auto pure = MakePure(3UL, 0UL);
  auto root = MakeSum({1., 1.}, {pure, pure});
  auto copy = Clone(root);
  EXPECT_EQ(DagSnapshot{}(root), DagSnapshot{}(copy));
  copy->coeffs[0] += 1e-12;
  EXPECT_NE(DagSnapshot{}(root), DagSnapshot{}(copy));
  copy = Clone(root);
  copy->states[1] = MakePure(3UL, 0UL);
  EXPECT_NE(DagSnapshot{}(root), DagSnapshot{}(copy));
  EXPECT_EQ(std::get<std::shared_ptr<PureState>>(root->states[0]),
            std::get<std::shared_ptr<PureState>>(root->states[1]));
}

TEST(Optimizer, ExplicitMovesAndNoOp) {
  const auto h = TestHamiltonian();
  for (auto move : {Move::Add, Move::Unify, Move::Remove}) {
    auto chain = TestChain();
    std::mt19937 gen{17};
    const auto result = AttemptUpdate(h, chain, .1, 1., gen, move);
    EXPECT_EQ(result.move, move);
    if (move == Move::Unify)
      EXPECT_TRUE(result.proposal_unchanged);
    else
      EXPECT_FALSE(result.proposal_unchanged);
    EXPECT_TRUE(Validate(chain.root, CHECK_ALL_QUIET));
    EXPECT_NEAR(chain.energy, ExpectedValue_dense(h, chain.root), 1e-12);
    EXPECT_EQ(chain.nodes, CountNodes(chain.root));
    EXPECT_DOUBLE_EQ(chain.cost,
                     chain.energy + .1 * static_cast<double>(chain.nodes));
  }
  auto left = MakeSum({1., 1.}, {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  auto right = MakeSum({1., -1.}, {MakePure(2UL, 0UL), MakePure(2UL, 2UL)});
  auto product = MakeProduct({left, right});
  auto root = MakeSum({1., .2}, {product, MakePure(3UL, 0UL)});
  const double before = ExpectedValue_dense(h, root);
  std::mt19937 gen{2};
  ApplyMove(root, Move::Unify, gen);
  Simplify(root);
  EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));
  EXPECT_NEAR(ExpectedValue_dense(h, root), before, 1e-12);
}

TEST(Optimizer, AcceptedCandidateCommitsConsistentMetrics) {
  auto chain = TestChain();
  const auto old = chain.root;
  const auto before = DagSnapshot{}(old);
  auto candidate = Clone(chain.root);
  UpdateResult result;
  std::mt19937 gen{9};
  EvaluateProposal(TestHamiltonian(), chain, candidate, .1, 1., gen, result);
  ASSERT_STREQ(result.status, "accepted");
  EXPECT_NE(chain.root, old);
  EXPECT_EQ(DagSnapshot{}(old), before);
  EXPECT_EQ(chain.energy, result.proposed_energy);
  EXPECT_EQ(chain.nodes, result.proposed_memory);
  EXPECT_EQ(chain.cost, result.proposed_cost);
  EXPECT_TRUE(Validate(chain.root, CHECK_ALL_QUIET));
  EXPECT_NEAR(chain.energy, ExpectedValue_dense(TestHamiltonian(), chain.root),
              1e-12);
}

TEST(Optimizer, RejectionPreservesSharedDagAndMetrics) {
  auto left = MakeSum({1., 1.}, {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  auto right = MakeSum({1., 1.}, {MakePure(2UL, 0UL), MakePure(2UL, 2UL)});
  auto product = MakeProduct({left, right});
  auto root = MakeSum({1., .5}, {product, product});
  Normalize(root);
  const double energy = ExpectedValue(TestHamiltonian(), root);
  ChainState chain{root, energy, CountNodes(root), energy};
  const auto snapshot = DagSnapshot{}(chain.root);
  const auto before = chain;
  std::mt19937 gen{9};
  UpdateResult result;
  auto candidate = MakeSum({1.}, {MakePure(3UL, 0UL)});
  EvaluateProposal(TestHamiltonian(), chain, candidate, 0., 0., gen, result);
  EXPECT_STREQ(result.status, "metropolis_rejected");
  EXPECT_EQ(chain.root, before.root);
  EXPECT_EQ(DagSnapshot{}(chain.root), snapshot);
  EXPECT_DOUBLE_EQ(chain.energy, before.energy);
  EXPECT_EQ(chain.nodes, before.nodes);
  EXPECT_DOUBLE_EQ(chain.cost, before.cost);
  EXPECT_EQ(std::get<std::shared_ptr<ProductState>>(root->states[0]),
            std::get<std::shared_ptr<ProductState>>(root->states[1]));
  EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));
  EXPECT_NEAR(chain.energy, ExpectedValue_dense(TestHamiltonian(), root),
              1e-12);
}

TEST(Optimizer, InvalidNormDoesNotDrawOrCommit) {
  auto chain = TestChain();
  const auto snapshot = DagSnapshot{}(chain.root);
  const auto before = chain;
  auto zero = MakeSum({0.}, {MakePure(3UL, 0UL)});
  std::mt19937 gen{9};
  const auto before_gen = gen;
  UpdateResult result;
  EvaluateProposal(TestHamiltonian(), chain, zero, .1, 1., gen, result);
  EXPECT_STREQ(result.status, "invalid_norm");
  EXPECT_FALSE(result.proposed_energy);
  EXPECT_FALSE(result.acceptance_draw);
  EXPECT_EQ(gen, before_gen);
  EXPECT_EQ(DagSnapshot{}(chain.root), snapshot);
  EXPECT_EQ(chain.root, before.root);
  EXPECT_EQ(chain.energy, before.energy);
  EXPECT_EQ(chain.nodes, before.nodes);
  EXPECT_EQ(chain.cost, before.cost);
}

TEST(Optimizer, NumericalRejectionPreservesStateRngAndWritesReproducer) {
  auto root = MakeSum({complex{1., std::numeric_limits<double>::denorm_min()}, .5},
                      {MakePure(3UL, 0UL), MakePure(3UL, 3UL)});
  const auto h = TestHamiltonian();
  const double energy = ExpectedValue(h, root);
  ChainState chain{root, energy, CountNodes(root),
                   energy + .1 * static_cast<double>(CountNodes(root))};
  const auto before = chain;
  const auto snapshot = DagSnapshot{}(root);
  auto best = Clone(root);
  double best_cost = chain.cost;
  const auto best_snapshot = DagSnapshot{}(best);
  std::mt19937 gen{13};
  const auto before_rng = gen;
  auto result = AttemptUpdate(h, chain, .1, .5, gen, Move::Unify);
  ASSERT_STREQ(result.status, "numerical_rejected");
  EXPECT_EQ(result.failure_stage, "coefficient_optimization/entry_normalization");
  EXPECT_FALSE(result.failure_message.empty());
  EXPECT_FALSE(result.failure_sweep);
  EXPECT_FALSE(result.failure_node);
  EXPECT_FALSE(result.acceptance_draw);
  EXPECT_FALSE(result.acceptance_probability);
  EXPECT_FALSE(result.proposed_energy);
  EXPECT_EQ(gen, before_rng); // Unify has no product, hence no mutation draw.
  EXPECT_EQ(chain.root, before.root);
  EXPECT_EQ(DagSnapshot{}(root), snapshot);
  EXPECT_EQ(chain.energy, before.energy);
  EXPECT_EQ(chain.nodes, before.nodes);
  EXPECT_EQ(chain.cost, before.cost);
  if (chain.cost < best_cost) {
    best = Clone(chain.root);
    best_cost = chain.cost;
  }
  EXPECT_EQ(DagSnapshot{}(best), best_snapshot);
  EXPECT_EQ(best_cost, before.cost);
  std::mt19937 restored;
  std::istringstream(result.rng_before) >> restored;
  EXPECT_EQ(restored, before_rng);

  const auto directory = std::filesystem::temp_directory_path() /
      ("erqs-numerical-" + std::to_string(Clock::now().time_since_epoch().count()));
  std::filesystem::create_directory(directory);
  Config config{"h.txt", "out.csv", 1, 1, .1, .5, .5, 13};
  { std::ofstream blocker(directory / "blocker"); blocker << "file"; }
  EXPECT_THROW(SaveNumericalReproducer((directory / "blocker/out").string(), 0,
                                       config, .5, result), std::runtime_error);
  ASSERT_TRUE(result.failed_candidate); // I/O failure is not swallowed.
  SaveNumericalReproducer((directory / "out").string(), 0, config, .5, result);
  EXPECT_FALSE(result.failed_candidate);
  EXPECT_FALSE(result.proposal_input);
  EXPECT_EQ(DagSnapshot{}(ReadState(ReadText(result.reproducer_prefix + ".input.state"))), snapshot);
  const auto metadata = ReadText(result.reproducer_prefix + ".json");
  EXPECT_NE(metadata.find("entry_normalization"), std::string::npos);
  EXPECT_NE(metadata.find("rng_before_attempt"), std::string::npos);
  std::ostringstream csv;
  WriteCsv(csv, {{0, chain.energy, chain.nodes, chain.cost, MaxDepth(root), .5,
                 best_cost, 0., result}});
  EXPECT_NE(csv.str().find("numerical_rejected"), std::string::npos);
  EXPECT_NE(csv.str().find(result.reproducer_prefix), std::string::npos);
  std::filesystem::remove_all(directory);

  // A subsequent valid proposal can still be evaluated by the same chain.
  UpdateResult next;
  EvaluateProposal(h, chain, Clone(TestChain().root), .1, .5, gen, next);
  EXPECT_STRNE(next.status, "numerical_rejected");
}

TEST(Optimizer, ConfigurationErrorsAreNotNumericalRejections) {
  auto chain = TestChain();
  auto candidate = MakeSum({1.}, {MakePure(1UL, 0UL)});
  std::mt19937 gen{1};
  UpdateResult result;
  EXPECT_THROW(EvaluateProposal(TestHamiltonian(), chain, candidate, .1, 1.,
                                gen, result), std::invalid_argument);
  EXPECT_FALSE(result.failed_candidate);
}

TEST(Optimizer, RemovalUsesRelativeContributionsAndAbsoluteModeIsAvailable) {
  auto a = MakeSum({1e-12, 1e-12}, {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  auto b = MakeSum({1.}, {MakePure(2UL, 0UL)});
  auto root = MakeSum({1e12, .1}, {MakeProduct({a, b}), MakePure(3UL, 3UL)});
  auto absolute = Clone(root);
  std::mt19937 relative_rng{7}, absolute_rng{7};
  ASSERT_TRUE(ApplyMove(root, Move::Remove, relative_rng));
  ASSERT_TRUE(ApplyMove(absolute, Move::Remove, absolute_rng,
                        {PruningMode::Absolute, prune_threshold}));
  // Seed 7 chooses the first factor. Relative pruning keeps its physically
  // important tiny coefficients; random removal then removes one of its terms.
  ASSERT_EQ(a->coeffs.size(), 1);
  EXPECT_EQ(a->coeffs[0], complex{1e-12});
  EXPECT_GT(std::abs(Amplitude(root, BitString{})) +
                std::abs(Amplitude(root, BitString{1})), .9);
  EXPECT_EQ(Amplitude(absolute, BitString{}), complex{});
  EXPECT_EQ(Amplitude(absolute, BitString{1}), complex{});
  EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));
  EXPECT_TRUE(Validate(absolute, CHECK_ALL_QUIET));
}

TEST(Optimizer, ZeroPruningRejectsWithoutRemovalOrAcceptanceDraw) {
  auto chain = TestChain();
  const auto before = chain;
  const auto snapshot = DagSnapshot{}(chain.root);
  std::mt19937 rng{7};
  const auto before_rng = rng;
  ProposalDiagnostics stages;
  auto result = AttemptUpdate(TestHamiltonian(), chain, .1, .5, rng,
                              Move::Remove, &stages,
                              {PruningMode::Relative, .8});
  EXPECT_STREQ(result.status, "invalid_norm");
  EXPECT_EQ(rng, before_rng);
  EXPECT_FALSE(result.acceptance_draw);
  EXPECT_EQ(result.coefficient_stats.local_updates, 0uz);
  EXPECT_GE(result.pruning_time_ms, 0.);
  EXPECT_EQ(chain.root, before.root);
  EXPECT_EQ(DagSnapshot{}(chain.root), snapshot);
  EXPECT_EQ(chain.cost, before.cost);
  EXPECT_EQ(stages.before.nodes, before.nodes);
  EXPECT_EQ(stages.mutation.nodes, 2uz);
  EXPECT_FALSE(stages.simplified);
}

TEST(Optimizer, NumericalPruningFailureRejectsBeforeRandomRemoval) {
  auto root = MakeSum({complex{1., std::numeric_limits<double>::denorm_min()}, .5},
                      {MakePure(3UL, 0UL), MakePure(3UL, 3UL)});
  const double energy = ExpectedValue(TestHamiltonian(), root);
  ChainState chain{root, energy, CountNodes(root), energy};
  const auto snapshot = DagSnapshot{}(root);
  std::mt19937 rng{7};
  const auto before_rng = rng;
  ProposalDiagnostics stages;
  auto result = AttemptUpdate(TestHamiltonian(), chain, 0., .5, rng,
                              Move::Remove, &stages);
  EXPECT_STREQ(result.status, "numerical_rejected");
  EXPECT_EQ(result.failure_stage, "relative_pruning");
  EXPECT_EQ(rng, before_rng);
  EXPECT_FALSE(result.acceptance_draw);
  EXPECT_EQ(DagSnapshot{}(chain.root), snapshot);
  EXPECT_EQ(stages.before.nodes, CountNodes(root));
  EXPECT_EQ(stages.mutation.nodes, CountNodes(root));
  ASSERT_TRUE(result.failed_candidate);
  EXPECT_EQ(DagSnapshot{}(result.failed_candidate), snapshot);
}

TEST(Optimizer, SeededReplay) {
  const auto h = TestHamiltonian();
  std::mt19937 first{123}, second{123};
  auto a = Initialize(h, .1, first);
  auto b = Initialize(h, .1, second);
  for (size_t i = 0; i < 6; ++i) {
    auto x = AttemptUpdate(h, a, .1, .5, first);
    auto y = AttemptUpdate(h, b, .1, .5, second);
    x.coefficient_time_ms = y.coefficient_time_ms = 0.;
    x.attempt_time_ms = y.attempt_time_ms = 0.;
    x.pruning_time_ms = y.pruning_time_ms = 0.;
    std::ostringstream ax, by;
    WriteCsv(ax, {{i, a.energy, a.nodes, a.cost, MaxDepth(a.root), .5, a.cost,
                   0., x}});
    WriteCsv(by, {{i, b.energy, b.nodes, b.cost, MaxDepth(b.root), .5, b.cost,
                   0., y}});
    EXPECT_EQ(ax.str(), by.str());
    EXPECT_EQ(DagSnapshot{}(a.root), DagSnapshot{}(b.root));
    EXPECT_EQ(first, second);
    EXPECT_TRUE(Validate(a.root, CHECK_ALL_QUIET));
    EXPECT_NEAR(a.energy, ExpectedValue_dense(h, a.root), 1e-12);
  }
}

// Independent move/acceptance loop using the current coefficient solver. This
// protects mutation ordering and RNG consumption, not legacy floating-point paths.
TEST(Optimizer, MatchesMoveSequenceWithSweepNormalization) {
  const auto h = TestHamiltonian();
  for (uint32_t seed : {3u, 17u, 123u}) {
    std::mt19937 gen{seed}, reference_gen{seed};
    auto actual = Initialize(h, .1, gen);
    auto reference = Initialize(h, .1, reference_gen);
    for (size_t i = 0; i < 12; ++i) {
      const double temperature =
          2. * std::pow(.01 / 2., static_cast<double>(i) / 11.);
      auto candidate = Clone(reference.root);
      const int move = std::uniform_int_distribution<int>(0, 2)(reference_gen);
      if (move == 0) {
        AddRandomTerm(candidate, 3, reference_gen);
      } else if (move == 1) {
        UnifyRandom(candidate, reference_gen);
      } else {
        Normalize(candidate);
        Prune(candidate, 1e-10);
        RemoveRandomTerm(candidate, reference_gen);
      }
      if (HasFinitePositiveNorm(candidate)) {
        Simplify(candidate);
        const double energy = OptimizeCoefficients(h, candidate);
        Normalize(candidate);
        const size_t nodes = CountNodes(candidate);
        const double cost = .1 * static_cast<double>(nodes) + energy;
        const double delta = cost - reference.cost;
        bool accept = delta <= 0.;
        if (!accept && temperature > 0.)
          accept = std::uniform_real_distribution<double>(0., 1.)(
                       reference_gen) < std::exp(-delta / temperature);
        if (accept)
          reference = {candidate, energy, nodes, cost};
      }
      const auto result = AttemptUpdate(h, actual, .1, temperature, gen,
                                       std::nullopt, nullptr,
                                       {PruningMode::Absolute, prune_threshold});
      EXPECT_EQ(static_cast<int>(result.move), move);
      EXPECT_EQ(gen, reference_gen);
      EXPECT_EQ(DagSnapshot{}(actual.root), DagSnapshot{}(reference.root));
      EXPECT_DOUBLE_EQ(actual.energy, reference.energy);
      EXPECT_EQ(actual.nodes, reference.nodes);
      EXPECT_DOUBLE_EQ(actual.cost, reference.cost);
    }
  }
}

TEST(Optimizer, ConfigurationAndOutputBoundaries) {
  Config config{"h\"\\\n", "out.csv", 0, 1, .1, 2., .5, 0};
  EXPECT_NO_THROW(CheckConfig(config));
  EXPECT_EQ(config.pruning.mode, PruningMode::Relative);
  config.pruning.threshold = -1.;
  EXPECT_THROW(CheckConfig(config), std::invalid_argument);
  config.pruning.threshold = prune_threshold;
  EXPECT_THROW(ParsePruningMode("invalid"), std::invalid_argument);
  EXPECT_DOUBLE_EQ(Temperature(config, 0), 2.);
  config.updates = 1;
  EXPECT_DOUBLE_EQ(Temperature(config, 0), 2.);
  config.updates = 3;
  EXPECT_DOUBLE_EQ(Temperature(config, 2), .5);
  config.start_temperature = 1e-308;
  config.end_temperature = 1e308;
  EXPECT_DOUBLE_EQ(Temperature(config, 0), 1e-308);
  EXPECT_NEAR(Temperature(config, 1), 1., 1e-12);
  EXPECT_DOUBLE_EQ(Temperature(config, 2), 1e308);
  config.start_temperature = 2.;
  config.end_temperature = .5;
  config.save_every = 0;
  EXPECT_THROW(CheckConfig(config), std::invalid_argument);
  config.save_every = 1;
  config.start_temperature = 0.;
  EXPECT_THROW(CheckConfig(config), std::invalid_argument);
  EXPECT_THROW(ParseUnsigned<uint32_t>("4294967296", "seed"),
               std::invalid_argument);
  EXPECT_THROW(ParseUnsigned<size_t>("-1", "updates"), std::invalid_argument);
  EXPECT_EQ(ParseUnsigned<uint32_t>("4294967295", "seed"), UINT32_MAX);
  std::ostringstream csv;
  WriteCsv(csv, {});
  const auto text = csv.str();
  EXPECT_EQ(std::count(text.begin(), text.end(), '\n'), 1);
  config.start_temperature = 2.;
  std::ostringstream meta;
  WriteMetadata(meta, config, TestHamiltonian(), TestChain());
  EXPECT_NE(meta.str().find("h\\\"\\\\\\u000a"), std::string::npos);
}
#endif
