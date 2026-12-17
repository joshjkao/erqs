#include "contraction.hpp"
#include "operations.hpp"
#include "optimization.hpp"
#include <algorithm>
#include <cmath>
#include <climits>
#include <limits>
#include <stdexcept>

extern "C" void zheev_(const char *, const char *, const int *, complex *,
                       const int *, double *, complex *, const int *, double *, int *);

namespace {

using State = std::shared_ptr<SumState>;
using erqs::Node;

struct Split {
  State bypass;
  State environment;
};

// For each ancestor w of v, represent w as bypass(w) + v tensor env(w).
// Products have at most one affected child because v has nonempty scope.
class Environment {
public:
  explicit Environment(const SumState *target) : target_(target) {}

  Split At(const State &sum) {
    if ((target_->space & ~sum->space).any())
      return {sum, {}};
    if (sum.get() == target_)
      return {{}, MakeSum({1.}, {MakePure(0UL, 0UL)})};
    if (auto it = memo_.find(sum.get()); it != memo_.end())
      return it->second;

    std::vector<complex> bc, ec;
    std::vector<ptr_variant> bs, es;
    for (size_t i = 0; i < sum->states.size(); ++i) {
      const auto &node = sum->states[i];
      const auto *product = std::get_if<std::shared_ptr<ProductState>>(&node);
      if (product) {
        if (auto split = AtProduct(*product); split.environment) {
          ec.push_back(sum->coeffs[i]);
          es.push_back(MakeProduct({split.environment}));
          if (split.bypass) {
            bc.push_back(sum->coeffs[i]);
            bs.push_back(std::move(split.bypass));
          }
          continue;
        }
      }
      bc.push_back(sum->coeffs[i]);
      bs.push_back(node);
    }
    Split result{sum, {}};
    if (!ec.empty()) {
      result.bypass = bc.empty() ? nullptr : MakeSum(bc, bs);
      result.environment = MakeSum(ec, es);
    }
    memo_.emplace(sum.get(), result);
    return result;
  }

private:
  struct ProductSplit {
    std::shared_ptr<ProductState> bypass;
    State environment;
  };

  ProductSplit AtProduct(const std::shared_ptr<ProductState> &prod) {
    if (auto it = products_.find(prod.get()); it != products_.end())
      return it->second;
    for (size_t i = 0; i < prod->states.size(); ++i) {
      auto split = At(prod->states[i]);
      if (!split.environment)
        continue;
      auto factors = prod->states;
      std::shared_ptr<ProductState> bypass;
      if (split.bypass) {
        factors[i] = split.bypass;
        bypass = MakeProduct(factors);
      }
      factors[i] = split.environment;
      State env = MakeSum({1.}, {MakeProduct(factors)});
      return products_.emplace(prod.get(), ProductSplit{bypass, env}).first->second;
    }
    return {prod, {}};
  }

  const SumState *target_;
  std::unordered_map<const SumState *, Split> memo_;
  std::unordered_map<const ProductState *, ProductSplit> products_;
};

struct Matrix {
  size_t rows, cols;
  std::vector<complex> data;
  Matrix(size_t r, size_t c) : rows(r), cols(c), data(r * c) {}
  complex &operator()(size_t i, size_t j) { return data[i + j * rows]; }
  const complex &operator()(size_t i, size_t j) const { return data[i + j * rows]; }

  void SetHermitian(size_t i, size_t j, complex value) {
    (*this)(i, j) = i == j ? complex{value.real()} : value;
    (*this)(j, i) = std::conj((*this)(i, j));
  }
};

std::vector<double> Eigenvectors(Matrix &matrix) {
  if (matrix.rows == 0 || matrix.rows > static_cast<size_t>(INT_MAX / 3))
    throw std::invalid_argument("invalid eigensystem size");
  auto n = static_cast<int>(matrix.rows);
  std::vector<double> eigenvalues(matrix.rows);
  std::vector<double> real_work(3 * matrix.rows);
  int info = 0, length = -1;
  complex query;
  zheev_("V", "U", &n, matrix.data.data(), &n, eigenvalues.data(),
         &query, &length, real_work.data(), &info);
  if (info != 0 || !std::isfinite(query.real()) || query.real() < 1. ||
      query.real() > INT_MAX)
    throw std::runtime_error("LAPACK workspace query failed");
  length = static_cast<int>(query.real());
  std::vector<complex> work(static_cast<size_t>(length));
  zheev_("V", "U", &n, matrix.data.data(), &n, eigenvalues.data(),
         work.data(), &length, real_work.data(), &info);
  if (info < 0)
    throw std::invalid_argument("Hermitian eigensolve received an invalid argument");
  if (info > 0)
    throw NumericalFailure("Hermitian eigensolve did not converge");
  return eigenvalues;
}

struct LocalProblem {
  std::vector<complex> coordinates;
  bool affine_limit;
};

LocalProblem Solve(Matrix metric, Matrix h, bool affine) {
  const size_t n = metric.rows;
  std::vector<double> scale(n, 1.);
  double h_scale = 0.;
  for (size_t i = 0; i < n; ++i)
    if (metric(i, i).real() > 0.)
      scale[i] = 1. / std::sqrt(metric(i, i).real());
  for (size_t j = 0; j < n; ++j)
    for (size_t i = 0; i <= j; ++i) {
      // The scale product can overflow for subnormal metric diagonals even
      // when the scaled entries are finite. Apply the factors separately,
      // then mirror one triangle to preserve exact Hermitian symmetry.
      const complex metric_value = (metric(i, j) * scale[i]) * scale[j];
      const complex h_value = (h(i, j) * scale[i]) * scale[j];
      if (!std::isfinite(std::abs(metric_value)) || !std::isfinite(std::abs(h_value)))
        throw NumericalFailure("nonfinite coefficient-update matrix");
      metric.SetHermitian(i, j, metric_value);
      h.SetHermitian(i, j, h_value);
      h_scale = std::max(h_scale, std::abs(h_value));
    }
  auto spectrum = Eigenvectors(metric);
  const double cutoff = 1e-12 * spectrum.back();
  if (!(cutoff > 0.) || spectrum.front() < -cutoff)
    throw NumericalFailure("coefficient metric is not positive semidefinite");
  const size_t zero = static_cast<size_t>(
      std::upper_bound(spectrum.begin(), spectrum.end(), cutoff) - spectrum.begin());
  const size_t rank = n - zero;

  Matrix white(n, rank), transformed(n, rank), reduced(rank, rank);
  for (size_t j = 0; j < rank; ++j)
    for (size_t i = 0; i < n; ++i)
      white(i, j) = metric(i, zero + j) / std::sqrt(spectrum[zero + j]);
  for (size_t j = 0; j < rank; ++j)
    for (size_t k = 0; k < n; ++k)
      for (size_t i = 0; i < n; ++i)
        transformed(i, j) += h(i, k) * white(k, j);
  for (size_t j = 0; j < rank; ++j)
    for (size_t i = 0; i <= j; ++i) {
      complex value = 0.;
      for (size_t k = 0; k < n; ++k)
        value += std::conj(white(k, i)) * transformed(k, j);
      reduced.SetHermitian(i, j, value);
    }

  const auto energies = Eigenvectors(reduced);
  const double energy = energies.front();
  const double degenerate = 64. * std::numeric_limits<double>::epsilon() *
                            std::max(h_scale, std::abs(energy));
  const auto lift = [&](size_t column) {
    std::vector<complex> direction(n);
    for (size_t j = 0; j < rank; ++j)
      for (size_t i = 0; i < n; ++i)
        direction[i] += white(i, j) * reduced(j, column);
    return direction;
  };
  auto direction = lift(0);
  bool limiting = false;
  if (affine) {
    std::vector<complex> null_direction(n);
    for (size_t j = 0; j < zero; ++j)
      for (size_t i = 0; i < n; ++i)
        null_direction[i] += metric(i, j) * std::conj(metric(0, j));

    constexpr double min_coordinate = 1e-9;
    if (null_direction[0].real() > 1e-14) {
      // The bypass is in the tangent span. Set beta_0=1 in the null space.
      auto offset = (1. / scale[0] - direction[0]) / null_direction[0];
      for (size_t i = 0; i < n; ++i)
        direction[i] += offset * null_direction[i];
    } else {
      auto best = direction;
      for (size_t j = 1; j < rank && energies[j] - energy <= degenerate; ++j) {
        auto next = lift(j);
        if (std::abs(next[0]) > std::abs(best[0]))
          best = std::move(next);
      }
      if (std::abs(best[0]) > min_coordinate) {
        auto factor = 1. / (scale[0] * best[0]);
        for (size_t i = 0; i < n; ++i)
          direction[i] = factor * best[i];
      } else {
        limiting = true;
      }
    }
  }
  for (size_t i = 0; i < n; ++i)
    direction[i] *= scale[i];
  return {std::move(direction), limiting};
}

} // namespace

double OptimizeCoefficients_local(const PauliHamiltonian &h, State &root,
                                  State &state, CoefficientOptimizationStats *stats) {
  erqs::CheckHamiltonian(h, root->space);
  if (state->space.none() && state != root)
    throw std::invalid_argument("a non-root update requires nonempty scope");
  auto [bypass, env] = Environment(state.get()).At(root);
  if (!env)
    throw std::invalid_argument("the selected coefficient node is outside the root");
  if (stats)
    ++stats->local_updates;
  const auto old = state->coeffs;
  const double before = ExpectedValue(h, root);
  if (h.operators.empty())
    return before;

  erqs::Contraction contraction;
  const size_t first = bypass ? 1 : 0;
  const size_t n = old.size() + first;
  Matrix metric(n, n), heff(n, n);
  const double env_norm = contraction.Apply(env.get(), env.get()).real();
  if (!std::isfinite(env_norm) || env_norm < 0.)
    throw NumericalFailure("invalid coefficient-update environment norm");
  if (env_norm == 0.) {
    if (stats)
      ++stats->zero_environment_updates;
    return before;
  }
  if (stats && (!stats->min_positive_environment_norm ||
                env_norm < *stats->min_positive_environment_norm))
    stats->min_positive_environment_norm = env_norm;

  PauliHamiltonian local;
  for (size_t t = 0; t < h.operators.size(); ++t) {
    if (h.coeffs[t] == 0.)
      continue;
    auto op = erqs::Restrict(h.operators[t], state->space);
    auto env_op = erqs::Restrict(h.operators[t], env->space);
    auto weight = h.coeffs[t] * contraction.Apply(env.get(), env.get(), env_op).real();
    if (weight == 0.)
      continue;
    local.operators.push_back(op);
    local.coeffs.push_back(weight);
  }
  std::vector<State> tangent_states;
  tangent_states.reserve(old.size());
  for (size_t j = 0; j < old.size(); ++j) {
    Node right = erqs::View(state->states[j]);
    for (size_t i = 0; i <= j; ++i) {
      Node left = erqs::View(state->states[i]);
      metric.SetHermitian(i + first, j + first,
                          env_norm * contraction.Apply(left, right));
      heff.SetHermitian(i + first, j + first,
                        contraction.Hamiltonian(left, right, local));
    }
    if (bypass) {
      auto child = MakeSum({1.}, {state->states[j]});
      auto tangent = MakeSum({1.}, {MakeProduct({child, env})});
      tangent_states.push_back(tangent); // Keep memoized node identities alive.
      metric.SetHermitian(0, j + first, contraction.Apply(bypass.get(), tangent.get()));
      heff.SetHermitian(0, j + first,
                        contraction.Hamiltonian(bypass.get(), tangent.get(), h));
    }
  }
  if (bypass) {
    metric.SetHermitian(0, 0, contraction.Apply(bypass.get(), bypass.get()));
    heff.SetHermitian(0, 0, contraction.Hamiltonian(bypass.get(), bypass.get(), h));
  }

  auto solution = Solve(metric, heff, bool(bypass));
  std::vector<complex> candidate(solution.coordinates.begin() + static_cast<std::ptrdiff_t>(first),
                                 solution.coordinates.end());
  auto trial = [&](const std::vector<complex> &coeffs) {
    state->coeffs = coeffs;
    double energy;
    try {
      energy = ExpectedValue(h, root);
    } catch (const NumericalFailure &) {
      energy = std::numeric_limits<double>::infinity();
    } catch (...) {
      state->coeffs = old;
      throw;
    }
    state->coeffs = old;
    return energy;
  };

  if (!bypass) {
    const double original_norm = std::sqrt(Norm(root));
    for (auto &value : candidate)
      value *= original_norm;
  }

  if (solution.affine_limit) {
    // The infimum may lie at a zero bypass coordinate. Search finite
    // coefficients, with tangent amplitude bounded relative to the bypass.
    auto model = [&](const std::vector<complex> &point) {
      std::vector<complex> beta{1.};
      beta.insert(beta.end(), point.begin(), point.end());
      complex overlap = 0., energy = 0.;
      for (size_t j = 0; j < n; ++j)
        for (size_t i = 0; i < n; ++i) {
          auto weight = std::conj(beta[i]) * beta[j];
          overlap += weight * metric(i, j);
          energy += weight * heff(i, j);
        }
      return overlap.real() > 0. ? energy.real() / overlap.real()
                                : std::numeric_limits<double>::infinity();
    };
    const double bypass_norm = std::sqrt(metric(0, 0).real());
    double best_model = before;
    auto best = old;
    for (double length : {1., 4., 16., 64., 256.})
      for (complex phase : {complex{1.}, complex{-1.}, complex{0., 1.}, complex{0., -1.}}) {
        auto point = candidate;
        for (auto &value : point)
          value *= length * bypass_norm * phase;
        auto energy = model(point);
        if (energy < best_model) {
          best_model = energy;
          best = std::move(point);
        }
      }
    candidate = std::move(best);
  }

  const auto energy = trial(candidate);
  if (energy < before) {
    state->coeffs = std::move(candidate);
    return energy;
  }
  return before;
}

double OptimizeCoefficients(const PauliHamiltonian &h, State &root,
                            CoefficientOptimizationStats *stats) {
  erqs::CheckHamiltonian(h, root->space);
  if (stats)
    *stats = {};
  std::string stage = "entry_normalization";
  std::optional<size_t> sweep_index, node_index;
  try {
    NormalizeInternal(root);
    if (stats)
      ++stats->internal_normalizations;
    auto nodes = CollectSums(root);
    std::erase_if(nodes, [&](const State &node) {
      return node != root && node->space.none();
    });
    stage = "entry_energy";
    double energy = ExpectedValue(h, root);
    constexpr size_t max_sweeps = 32;
    for (size_t sweep = 0; sweep < max_sweeps; ++sweep) {
      sweep_index = sweep;
      if (stats)
        ++stats->sweeps;
      const auto previous = energy;
      for (size_t index = 0; index < nodes.size(); ++index) {
        node_index = index;
        stage = "local_update";
        OptimizeCoefficients_local(h, root, nodes[index], stats);
        stage = "post_update_normalization";
        NormalizeInternal(root);
        if (stats)
          ++stats->internal_normalizations;
        stage = "post_update_energy";
        energy = ExpectedValue(h, root);
      }
      if (previous - energy <= 1e-10 * std::max(1., std::abs(previous)))
        break;
    }
    sweep_index.reset();
    node_index.reset();
    stage = "final_root_normalization";
    Normalize(root);
    stage = "final_energy";
    return ExpectedValue(h, root);
  } catch (NumericalFailure &error) {
    error.stage = stage;
    error.sweep = sweep_index;
    error.node = node_index;
    throw;
  }
}
