#include "common.hpp"
#include "cxxopts.hpp"
#include "hamiltonian.hpp"
#include "operations.hpp"
#include "optimization.hpp"
#include "quantumstate.hpp"
#include "utility.hpp"
#include "validation.hpp"
#include <fstream>
#include <iostream>
#include <memory>
#include <random>

void random_update(std::shared_ptr<SumState> root, std::mt19937 &gen) {
  std::uniform_int_distribution<int> dist(0, 2);
  int rand = dist(gen);
  if (rand == 0) {
    // std::println("attempting a random term addition");
    AddRandomTerm(root, 3, gen);
  } else if (rand == 1) {
    // std::println("attempting a random unification");
    UnifyRandom(root, gen);
  } else {
    // std::println("attempting to remove a random term");
    Normalize(root);
    Prune(root, 1e-10);
    RemoveRandomTerm(root, gen);
  }
}

int main(int argc, char **argv) {
  cxxopts::Options options("optimizer", "ERQS state optimizer");
  options.add_options()("H,hamiltonian", "Hamiltonian input file",
                        cxxopts::value<std::string>())(
      "U,updates", "Number of optimization updates", cxxopts::value<size_t>())(
      "L,lambda", "Memory penalty coefficient", cxxopts::value<double>())(
      "S,start-temperature", "Starting Monte Carlo temperature",
      cxxopts::value<double>())("E,end-temperature",
                                "Ending Monte Carlo temperature",
                                cxxopts::value<double>())(
      "O,output", "Output CSV file",
      cxxopts::value<std::string>()->default_value("out.csv"))(
      "save-every", "Write output after this many updates",
      cxxopts::value<size_t>()->default_value("100"))(
      "h,help", "Print this help message");

  const auto result = options.parse(argc, argv);
  if (result.count("help")) {
    std::cout << options.help() << '\n';
    return 0;
  }

  std::string h_file = result["hamiltonian"].as<std::string>();
  size_t num_updates = result["updates"].as<size_t>();
  double lambda = result["lambda"].as<double>();
  std::string out_file = result["output"].as<std::string>();
  const double T_start = result["start-temperature"].as<double>();
  const double T_end = result["end-temperature"].as<double>();
  size_t save_every = result["save-every"].as<size_t>();

  std::cout << "program parameters: " << "\n";
  std::cout << "using hamiltonian " << h_file << "\n";
  std::cout << "performing " << num_updates << " updates\n";
  std::cout << "starting temperature " << T_start << "\n";
  std::cout << "ending temperature " << T_end << "\n";
  std::cout << "lambda is " << lambda << "\n";
  std::cout << "save every " << save_every << " updates\n";

  std::random_device rd;
  auto seed = rd();
  std::mt19937 gen{seed};

  PauliHamiltonian H = ReadFromFile(h_file);
  std::cout << "using hamiltonian:\n";
  Print(H);

  auto root = RandomSumState(3, 2, 2, H.active_qubits, gen);

  Simplify(root);
  Validate(root, CHECK_ALL);

  Print(root);

  auto cost_function = [](std::shared_ptr<SumState> state, double energy,
                          double lambda_) -> double {
    return lambda_ * static_cast<double>(CountNodes(state)) + energy;
  };

  double minf_local = OptimizeCoefficients(H, root);

  double current_cost = cost_function(root, minf_local, lambda);
  // std::cout << "localized min " << minf_local << "\n";

  std::vector<double> energies(num_updates, 0);
  std::vector<size_t> n_nodes(num_updates, 0);
  std::vector<double> free_energy(num_updates, 0);
  std::vector<long> update_time_ms(num_updates, 0);
  std::vector<size_t> max_depths(num_updates, 0);

  auto save_to_file = [&](size_t last_index) -> void {
    std::ofstream ofile(out_file);
    ofile << "update,energy,memory,free_energy,max_depth,update_time_ms\n";
    for (size_t i = 0; i <= last_index; ++i) {
      ofile << i << "," << energies[i] << "," << n_nodes[i] << ","
            << free_energy[i] << "," << max_depths[i] << ","
            << update_time_ms[i] << "\n";
    }
    ofile.close();
  };

  std::uniform_real_distribution<double> uniform_dist(0.0, 1.0);

  // Track the best state seen so far, since uphill MC moves can temporarily
  // worsen current_cost
  auto best_root = Clone(root);
  double best_cost = current_cost;

  const double max_step =
      static_cast<double>(num_updates > 1uz ? num_updates - 1uz : 1uz);

  for (size_t i = 0; i < num_updates; ++i) {
    // Exponential cooling schedule (set T_start == T_end for fixed-temperature
    // MC)
    double progress = static_cast<double>(i) / max_step;
    double T_mc = T_start * std::pow(T_end / T_start, progress);

    auto root_cpy = Clone(root);
    random_update(root_cpy, gen);
    if (!HasFinitePositiveNorm(root_cpy)) {
      // Reject mutations that annihilate the state before simplification or
      // coefficient optimization attempts to normalize it.
      energies[i] = minf_local;
      n_nodes[i] = CountNodes(root);
      free_energy[i] = current_cost;
      max_depths[i] = MaxDepth(root);
      update_time_ms[i] = 0;

      if (i > 0 && (i % save_every == 0)) {
        save_to_file(i);
        std::cout << "finished update " << i << "\n";
      }
      continue;
    }
    Simplify(root_cpy);
    // Validate(root_cpy, CHECK_ALL);
    // Print(root_cpy);

    auto [time, new_minf_local] =
        time_in_ms([&]() { return OptimizeCoefficients(H, root_cpy); });
    // double new_minf_local = OptimizeCoefficients(H, root_cpy);
    // std::cout << "localized min " << new_minf_local << "\n";

    Normalize(root_cpy);

    // cost_function evaluates F = E + lambda * Memory(root_cpy)
    double new_cost = cost_function(root_cpy, new_minf_local, lambda);
    double delta_cost = new_cost - current_cost;

    bool accept = false;
    if (delta_cost <= 0.0) {
      accept = true;
    } else if (T_mc > 0.0) {
      double acceptance_prob = std::exp(-delta_cost / T_mc);
      accept = (uniform_dist(gen) < acceptance_prob);
    }

    if (accept) {
      root = std::move(root_cpy);
      minf_local = new_minf_local;
      current_cost = new_cost;
      // std::cout << "change accepted (dF = " << delta_cost << ", T = " << T_mc
      // << ")\n";

      if (current_cost < best_cost) {
        best_root = Clone(root);
        best_cost = current_cost;
      }
    } else {
      // std::cout << "change rejected (dF = " << delta_cost << ", T = " << T_mc
      // << ")\n";
    }

    energies[i] = minf_local;
    n_nodes[i] = CountNodes(root);
    free_energy[i] = current_cost;
    max_depths[i] = MaxDepth(root);
    update_time_ms[i] = time;

    if (i > 0 && (i % save_every == 0)) {
      save_to_file(i);
      std::cout << "finished update " << i << "\n";
    }
  }

  save_to_file(num_updates - 1);

  std::cout << "final minimum energy: " << minf_local << "\n";

  std::cout << "final state:\n";
  Print(root);
}
