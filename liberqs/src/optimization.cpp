#include "optimization.hpp"
#include "operations.hpp"
#include "quantumstate.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <variant>

namespace {
std::vector<complex>
InterleavedCoefficients(const std::vector<double> &coeffs) {
  if (coeffs.size() % 2 != 0)
    throw std::invalid_argument(
        "complex coefficients require real/imaginary pairs");
  std::vector<complex> result;
  result.reserve(coeffs.size() / 2);
  for (size_t i = 0; i < coeffs.size(); i += 2)
    result.emplace_back(coeffs[i], coeffs[i + 1]);
  return result;
}

// Preserve the original root-first, reverse-input coefficient ordering.
void CoefficientNodes(const std::shared_ptr<SumState> &state,
                      std::vector<std::shared_ptr<SumState>> &nodes,
                      std::unordered_set<const SumState *> &seen) {
  if (!seen.insert(state.get()).second)
    return;
  nodes.push_back(state);
  for (const auto &node : state->states)
    if (auto *prod = std::get_if<std::shared_ptr<ProductState>>(&node))
      for (const auto &factor : (*prod)->states)
        CoefficientNodes(factor, nodes, seen);
}
} // namespace

void SetCoefficients(const std::vector<complex> &coeffs,
                     std::shared_ptr<SumState> &state) {
  std::vector<std::shared_ptr<SumState>> nodes;
  std::unordered_set<const SumState *> seen;
  CoefficientNodes(state, nodes, seen);
  size_t total = 0;
  for (const auto &node : nodes)
    total += node->coeffs.size();
  if (total != coeffs.size())
    throw std::invalid_argument("coefficient count does not match circuit");
  for (const auto &node : nodes)
    for (auto &c : node->coeffs)
      c = coeffs[--total];
}

void SetCoefficients(const std::vector<double> &coeffs,
                     std::shared_ptr<SumState> &state) {
  SetCoefficients(InterleavedCoefficients(coeffs), state);
}

void SetCoefficients_shallow(const std::vector<complex> &coeffs,
                             std::shared_ptr<SumState> &state) {
  if (state->coeffs.size() != coeffs.size())
    throw std::invalid_argument("coefficient count does not match sum");
  state->coeffs = coeffs;
}

void SetCoefficients_shallow(const std::vector<double> &coeffs,
                             std::shared_ptr<SumState> &state) {
  SetCoefficients_shallow(InterleavedCoefficients(coeffs), state);
}

size_t CountCoefficients(const std::shared_ptr<SumState> &state) {
  size_t total = 0;
  for (const auto &sum : CollectSums(state))
    total += sum->coeffs.size();
  return total;
}

size_t CountCoefficients_shallow(const std::shared_ptr<SumState> &state) {
  return state->coeffs.size();
}

size_t CountNodes(const std::shared_ptr<SumState> &state) {
  size_t total = 0;
  Visitor visitor{[&](auto) { ++total; }, [&](auto) { ++total; },
                  [&](auto) { ++total; }};
  InvokeBottomUp(visitor, state);
  return total;
}

size_t MaxDepth(const std::shared_ptr<SumState> &state) {
  if (!state) {
    return 0;
  }

  size_t max_child_depth = 0;

  for (const auto &child_variant : state->states) {
    size_t child_depth = std::visit(
        [](const auto &ptr) -> size_t {
          using T = std::decay_t<decltype(ptr)>;

          if constexpr (std::is_same_v<T, std::shared_ptr<PureState>>) {
            return 0; // Leaf node
          } else if constexpr (std::is_same_v<T,
                                              std::shared_ptr<ProductState>>) {
            if (!ptr) {
              return 0;
            }
            size_t prod_max = 0;
            for (const auto &sub_sum : ptr->states) {
              prod_max = std::max(prod_max, MaxDepth(sub_sum));
            }
            return 1 + prod_max;
          }
        },
        child_variant);

    max_child_depth = std::max(max_child_depth, child_depth);
  }

  return 1 + max_child_depth;
}

namespace {
bool PruneNode(const std::shared_ptr<SumState> &root, double threshold,
               std::unordered_map<const SumState *, bool> &memo) {
  if (auto it = memo.find(root.get()); it != memo.end())
    return it->second;
  std::vector<complex> coeffs;
  std::vector<ptr_variant> states;
  for (size_t i = 0; i < root->coeffs.size(); ++i) {
    if (root->coeffs[i] == 0. || std::abs(root->coeffs[i]) < threshold)
      continue;
    const auto &node = root->states[i];
    if (auto *prod = std::get_if<std::shared_ptr<ProductState>>(&node);
        prod && std::ranges::any_of((*prod)->states, [&](const auto &factor) {
          return !PruneNode(factor, threshold, memo);
        }))
      continue;
    coeffs.push_back(root->coeffs[i]);
    states.push_back(node);
  }
  const bool nonzero = !coeffs.empty();
  if (!nonzero) {
    coeffs.push_back(0.);
    states.push_back(MakePure(root->space, QSpace{}));
  }
  root->coeffs = std::move(coeffs);
  root->states = std::move(states);
  memo.emplace(root.get(), nonzero);
  return nonzero;
}
} // namespace

void Prune(std::shared_ptr<SumState> &root, double threshold) {
  if (!std::isfinite(threshold) || threshold < 0.)
    throw std::invalid_argument(
        "pruning threshold must be finite and nonnegative");
  std::unordered_map<const SumState *, bool> memo;
  PruneNode(root, threshold, memo);
}

void AddRandomTerm(std::shared_ptr<SumState> &root, std::mt19937 &gen) {
  std::shared_ptr<SumState> state = PickRandomSum(root, gen);
  ptr_variant rand_state = RandomProductState(2, 3, 3, state->space, gen);
  state->coeffs.push_back({1.0, 0.0});
  state->states.push_back(rand_state);
}

void AddRandomTerm(std::shared_ptr<SumState> &root, size_t max_depth,
                   std::mt19937 &gen) {
  std::shared_ptr<SumState> state = PickRandomSum(root, gen);
  std::uniform_int_distribution<size_t> dist(1uz, max_depth);
  // size_t depth = dist(gen);
  size_t n_terms = dist(gen);
  size_t n_factors = dist(gen);
  ptr_variant rand_state =
      RandomProductState(3, n_terms, n_factors, state->space, gen);
  state->coeffs.push_back({1.0, 0.0});
  state->states.push_back(rand_state);
}

void RemoveRandomTerm(std::shared_ptr<SumState> &root, std::mt19937 &gen) {
  std::shared_ptr<SumState> state = PickRandomSum(root, gen);
  if (state->coeffs.size() == 1)
    return;
  std::vector<complex> new_coeffs;
  std::vector<ptr_variant> new_states;
  std::uniform_int_distribution<size_t> dist(0, state->coeffs.size() - 1uz);
  size_t ind_remove = dist(gen);
  for (size_t i = 0; i < state->coeffs.size(); ++i) {
    if (i == ind_remove)
      continue;
    new_coeffs.push_back(state->coeffs[i]);
    new_states.push_back(state->states[i]);
  }
  state->coeffs = new_coeffs;
  state->states = new_states;
}

void UnifyRandom(std::shared_ptr<SumState> &root, std::mt19937 &gen) {
  std::shared_ptr<ProductState> state = PickRandomProduct(root, gen);
  if (state == nullptr)
    return;
  if (state->states.size() < 2)
    return;
  std::uniform_int_distribution<size_t> dist1(0uz, state->states.size() - 1uz);
  size_t i1 = dist1(gen);
  std::shared_ptr<SumState> s1 = state->states[i1];
  state->states.erase(state->states.begin() + static_cast<std::ptrdiff_t>(i1));
  std::uniform_int_distribution<size_t> dist2(0uz, state->states.size() - 1uz);
  size_t i2 = dist2(gen);
  std::shared_ptr<SumState> s2 = state->states[i2];
  state->states.erase(state->states.begin() + static_cast<std::ptrdiff_t>(i2));
  std::shared_ptr<SumState> new_state = Tensor(s1, s2);
  state->states.push_back(new_state);
}

// Really don't like this solution
std::vector<std::shared_ptr<SumState>>
get_states_if_product(const std::shared_ptr<PureState> &) {
  return {};
}
std::vector<std::shared_ptr<SumState>>
get_states_if_product(const std::shared_ptr<ProductState> &p) {
  return p->states;
}
std::vector<std::shared_ptr<SumState>>
get_states_if_product(const ptr_variant &var) {
  return std::visit([](const auto &v) { return get_states_if_product(v); },
                    var);
}
static void remove_singles_rec(std::shared_ptr<PureState> &);
static void remove_singles_rec(std::shared_ptr<ProductState> &state);
static void remove_singles_rec(std::shared_ptr<SumState> &state);
static void remove_singles_rec(ptr_variant &var) {
  std::visit([](auto &p) { remove_singles_rec(p); }, var);
}
static void remove_singles_rec(std::shared_ptr<PureState> &) { return; }
static void remove_singles_rec(std::shared_ptr<SumState> &state) {
  for (auto var : state->states) {
    remove_singles_rec(var);
  }
  std::vector<ptr_variant> states_new;
  std::vector<complex> coeffs_new;
  for (auto &&[coeff, var] : std::views::zip(state->coeffs, state->states)) {
    auto var_states = get_states_if_product(var);
    // the variant is a pure state
    if (var_states.empty()) {
      coeffs_new.push_back(coeff);
      states_new.push_back(var);
    }
    // the variant has more than one factor state
    else if (var_states.size() > 1) {
      coeffs_new.push_back(coeff);
      states_new.push_back(var);
    }
    // the variant is a product state with a single term
    else {
      for (auto &&[child_coeff, child_var] :
           std::views::zip(var_states[0]->coeffs, var_states[0]->states)) {
        coeffs_new.push_back(coeff * child_coeff);
        states_new.push_back(child_var);
      }
    }
  }
  state->coeffs = coeffs_new;
  state->states = states_new;
}
static void remove_singles_rec(std::shared_ptr<ProductState> &state) {
  // handle recursive call first
  for (auto &sum : state->states) {
    remove_singles_rec(sum);
  }
  // we're going to replace this state's vector
  std::vector<std::shared_ptr<SumState>> states_new;
  for (auto &sum : state->states) {
    if (sum->states.size() == 1) {
      auto sum_states = get_states_if_product(sum->states[0]);
      if (sum_states.size() == 0) {
        // sum state containing a single pure state
        // we can't remove this because pure states must
        // be contained in
        // a sum state
        states_new.push_back(sum);
      } else {
        // sum state containing a single product state
        complex coeff = sum->coeffs[0];
        // the coeff should get multiplied only onto one
        // of the sum
        // states (the first one)
        for (const auto &sum1 : sum_states | std::views::take(1)) {
          auto scaled = std::make_shared<SumState>(*sum1);
          for (auto &c : scaled->coeffs) {
            c *= coeff;
          }
          states_new.push_back(std::move(scaled));
        }
        for (auto &sum1 : sum_states | std::views::drop(1)) {
          states_new.push_back(sum1);
        }
      }
    } else {
      // this state should be copied over without removing
      states_new.push_back(sum);
    }
  }
  // the old vector's destructor will handle deallocating states that
  // should be removed
  state->states = states_new;
}

void RemoveSingles(std::shared_ptr<SumState> &root) {
  for (auto &var : root->states) {
    remove_singles_rec(var);
  }
}

void Normalize_slow(std::shared_ptr<SumState> &root) {
  auto self_inner = Inner_slow(root, root);
  if (!(self_inner.real() > 0.) || !std::isfinite(self_inner.real()))
    throw NumericalFailure(
        "normalization requires a finite, nonzero state norm");
  auto norm = std::sqrt(self_inner.real());
  for (auto &coeff : root->coeffs) {
    coeff /= norm;
  }
}

void Normalize(std::shared_ptr<SumState> &root) {
  auto squared_norm = Norm(root);
  if (!(squared_norm > 0.) || !std::isfinite(squared_norm))
    throw NumericalFailure(
        "normalization requires a finite, nonzero state norm");
  auto norm = std::sqrt(squared_norm);
  for (auto &coeff : root->coeffs) {
    coeff /= norm;
  }
}

namespace {
// A signed real component, kept outside double's exponent range until storage.
// Using separate real/imaginary components avoids losing a small component
// while extracting a common scale from a complex coefficient.
struct BinaryScale {
  double fraction = 0.;
  int exponent = 0;

  explicit BinaryScale(double value = 0.) {
    if (!std::isfinite(value))
      throw NumericalFailure("internal normalization: nonfinite coefficient");
    fraction = std::frexp(value, &exponent);
  }

  static int Exponent(std::int64_t value) {
    if (value < std::numeric_limits<int>::min() ||
        value > std::numeric_limits<int>::max())
      throw NumericalFailure("internal normalization: exponent range exceeded");
    return static_cast<int>(value);
  }

  BinaryScale operator*(const BinaryScale &other) const {
    if (fraction == 0. || other.fraction == 0.)
      return BinaryScale{};
    BinaryScale result(fraction * other.fraction);
    result.exponent = Exponent(static_cast<std::int64_t>(exponent) +
                               other.exponent + result.exponent);
    return result;
  }

  double Stored(int common_exponent = 0) const {
    if (fraction == 0.)
      return fraction;
    const auto shift = static_cast<std::int64_t>(exponent) - common_exponent;
    if (shift < std::numeric_limits<int>::min() ||
        shift > std::numeric_limits<int>::max())
      throw NumericalFailure("internal normalization: unrepresentable scale");
    const double result = std::scalbn(fraction, static_cast<int>(shift));
    if (!std::isfinite(result) || result == 0.)
      throw NumericalFailure(
          "internal normalization: coefficient component overflow/underflow");
    return result;
  }
};

struct ScaledCoefficient {
  BinaryScale real, imag;
  complex Stored(int exponent = 0) const {
    return {real.Stored(exponent), imag.Stored(exponent)};
  }
};

class InternalNormalization {
public:
  explicit InternalNormalization(const std::shared_ptr<SumState> &root,
                                 std::optional<double> pruning_threshold = {})
      : root_(root.get()), pruning_threshold_(pruning_threshold) {}

  void Sum(const std::shared_ptr<SumState> &sum) {
    std::vector<ptr_variant> children;
    std::vector<ScaledCoefficient> effective;
    int common = std::numeric_limits<int>::min();
    for (size_t i = 0; i < sum->states.size(); ++i) {
      BinaryScale scale(1.);
      children.push_back(std::visit(
          [&](const auto &child) -> ptr_variant {
            using T = typename std::decay_t<decltype(child)>::element_type;
            if constexpr (std::is_same_v<T, PureState>) {
              return child; // Pure nodes are never modified, including scratch.
            } else {
              scale = product_scales_.at(child.get());
              return products_.at(child.get());
            }
          }, sum->states[i]));
      const auto c = sum->coeffs[i];
      ScaledCoefficient value{BinaryScale(c.real()) * scale,
                              BinaryScale(c.imag()) * scale};
      for (const auto &part : {value.real, value.imag})
        if (part.fraction != 0.)
          common = std::max(common, part.exponent);
      effective.push_back(value);
    }

    std::vector<complex> coeffs;
    for (const auto &value : effective)
      coeffs.push_back(value.Stored(common));
    auto scratch = MakeSum(coeffs, children);
    std::vector<bool> keep;
    if (pruning_threshold_)
      keep.resize(coeffs.size(), false);
    BinaryScale removed;
    if (common != std::numeric_limits<int>::min()) {
      const double squared_norm = Norm(scratch);
      double bound = 0.;
      for (const auto c : coeffs)
        bound += std::abs(c);
      // With unit-norm children, bound^2 bounds the sum of absolute Gram
      // contributions. Reject cancellation below a conservative roundoff
      // screen; a computed zero is not evidence of an exactly zero vector.
      const double uncertainty = 64. * std::numeric_limits<double>::epsilon() *
                                 bound * bound;
      if (!std::isfinite(squared_norm) || squared_norm <= uncertainty)
        throw NumericalFailure(
            "internal normalization: unresolved or nonpositive norm");
      const double norm = std::sqrt(squared_norm);
      // A normalized child has unit norm (or a zero removed scale), so these
      // are exactly the local relative term magnitudes in the original graph.
      // Freeze every mask before any pruning or descendant mutation occurs.
      if (pruning_threshold_)
        for (size_t i = 0; i < coeffs.size(); ++i)
          keep[i] = coeffs[i] != complex{} &&
                    std::abs(coeffs[i]) / norm >= *pruning_threshold_;
      if (sum.get() == root_ && !pruning_threshold_) {
        for (size_t i = 0; i < effective.size(); ++i)
          scratch->coeffs[i] = effective[i].Stored();
      } else {
        for (auto &c : scratch->coeffs) {
          const auto old = c;
          c /= norm;
          if (!std::isfinite(c.real()) || !std::isfinite(c.imag()) ||
              (old.real() != 0. && c.real() == 0.) ||
              (old.imag() != 0. && c.imag() == 0.))
            throw NumericalFailure(
                "internal normalization: unrepresentable normalized coefficient");
        }
      }
      removed = BinaryScale(norm);
      removed.exponent = BinaryScale::Exponent(
          static_cast<std::int64_t>(removed.exponent) + common);
    }
    sums_.emplace(sum.get(), scratch);
    sum_scales_.emplace(sum.get(), removed);
    if (pruning_threshold_)
      keep_.emplace(sum.get(), std::move(keep));
    pending_.emplace_back(sum, std::move(scratch));
  }

  const std::vector<bool> &Keep(const SumState *sum) const {
    return keep_.at(sum);
  }

  void Product(const std::shared_ptr<ProductState> &product) {
    std::vector<std::shared_ptr<SumState>> factors;
    BinaryScale scale(1.);
    for (const auto &factor : product->states) {
      factors.push_back(sums_.at(factor.get()));
      scale = scale * sum_scales_.at(factor.get());
    }
    products_.emplace(product.get(), MakeProduct(factors));
    product_scales_.emplace(product.get(), scale);
  }

  void Commit() noexcept {
    for (auto &[original, scratch] : pending_)
      original->coeffs.swap(scratch->coeffs);
  }

private:
  const SumState *root_;
  std::optional<double> pruning_threshold_;
  std::unordered_map<const SumState *, std::vector<bool>> keep_;
  std::unordered_map<const SumState *, std::shared_ptr<SumState>> sums_;
  std::unordered_map<const ProductState *, std::shared_ptr<ProductState>> products_;
  std::unordered_map<const SumState *, BinaryScale> sum_scales_;
  std::unordered_map<const ProductState *, BinaryScale> product_scales_;
  std::vector<std::pair<std::shared_ptr<SumState>, std::shared_ptr<SumState>>> pending_;
};
} // namespace

void NormalizeInternal(const std::shared_ptr<SumState> &root) {
  if (!root)
    throw std::invalid_argument("internal normalization requires a root");
  InternalNormalization plan(root);
  Visitor visitor{[&](auto sum) { plan.Sum(sum); },
                  [&](auto product) { plan.Product(product); }, [](auto) {}};
  InvokeBottomUp(visitor, root);
  plan.Commit();
}

void PruneRelative(const std::shared_ptr<SumState> &root, double threshold) {
  if (!root || !std::isfinite(threshold) || threshold < 0.)
    throw std::invalid_argument(
        "relative pruning requires a root and a finite nonnegative threshold");

  // Build a normalized scratch view solely for scoring; never commit its
  // coefficients. In particular, the root need not fit in a unit-child gauge.
  InternalNormalization scores(root, threshold);
  Visitor score_visitor{[&](auto sum) { scores.Sum(sum); },
                        [&](auto product) { scores.Product(product); },
                        [](auto) {}};
  InvokeBottomUp(score_visitor, root);

  struct Replacement {
    std::shared_ptr<SumState> original;
    std::vector<complex> coeffs;
    std::vector<ptr_variant> states;
  };
  std::vector<Replacement> replacements;
  std::unordered_map<const SumState *, bool> sums_nonzero;
  std::unordered_map<const ProductState *, bool> products_nonzero;
  Visitor prune_visitor{
      [&](const std::shared_ptr<SumState> &sum) {
        Replacement next{sum, {}, {}};
        const auto &keep = scores.Keep(sum.get());
        for (size_t i = 0; i < keep.size(); ++i) {
          if (!keep[i])
            continue;
          if (const auto *product =
                  std::get_if<std::shared_ptr<ProductState>>(&sum->states[i]);
              product && !products_nonzero.at(product->get()))
            continue;
          next.coeffs.push_back(sum->coeffs[i]);
          next.states.push_back(sum->states[i]);
        }
        const bool nonzero = !next.coeffs.empty();
        if (!nonzero) {
          next.coeffs.push_back(0.);
          next.states.push_back(MakePure(sum->space, QSpace{}));
        }
        sums_nonzero.emplace(sum.get(), nonzero);
        replacements.push_back(std::move(next));
      },
      [&](const std::shared_ptr<ProductState> &product) {
        products_nonzero.emplace(
            product.get(), std::ranges::all_of(product->states, [&](const auto &factor) {
              return sums_nonzero.at(factor.get());
            }));
      },
      [](auto) {}};
  InvokeBottomUp(prune_visitor, root);
  // All allocations and numerical checks have succeeded. Shared sums are
  // updated once, and all retained references still point to those same nodes.
  for (auto &next : replacements) {
    next.original->coeffs.swap(next.coeffs);
    next.original->states.swap(next.states);
  }
}

using CoeffPureTuple = std::tuple<complex, QSpace, QSpace>;
template <class... Ts> struct overloaded : Ts... {
  using Ts::operator()...;
};
template <class... Ts> overloaded(Ts...) -> overloaded<Ts...>;

// Forward declare to allow mutual recursion
std::optional<CoeffPureTuple> ExtractPure(const ptr_variant &var);
std::optional<CoeffPureTuple> ExtractPure(const std::shared_ptr<SumState> &s);

std::optional<CoeffPureTuple> ExtractPure(const std::shared_ptr<SumState> &s) {
  if (s->states.size() == 1) {
    if (auto *p = std::get_if<std::shared_ptr<PureState>>(&s->states[0])) {
      return CoeffPureTuple{s->coeffs[0], (*p)->space, (*p)->bits};
    }
  }
  return std::nullopt;
}

std::optional<CoeffPureTuple> ExtractPure(const ptr_variant &var) {
  return std::visit(overloaded{[](const std::shared_ptr<PureState> &p)
                                   -> std::optional<CoeffPureTuple> {
                                 return CoeffPureTuple{complex{1.0}, p->space,
                                                       p->bits};
                               },
                               [](const std::shared_ptr<ProductState> &prod)
                                   -> std::optional<CoeffPureTuple> {
                                 if (prod->states.size() == 1) {
                                   return ExtractPure(prod->states[0]);
                                 }
                                 return std::nullopt;
                               }},
                    var);
}

static std::shared_ptr<SumState> simplify(std::shared_ptr<SumState> &ptr);
static ptr_variant simplify(std::shared_ptr<PureState> &ptr) { return ptr; }

static ptr_variant simplify(std::shared_ptr<ProductState> &ptr) {
  complex coeff{1.0};
  QSpace space{0}, bits{0};
  std::vector<std::shared_ptr<SumState>> sums;

  for (auto sum : ptr->states) {
    sum = simplify(sum);

    // Calls ExtractPure(const std::shared_ptr<SumState>&)
    if (auto pure_opt = ExtractPure(sum)) {
      auto &[tup_coeff, tup_space, tup_bits] = *pure_opt;
      coeff *= tup_coeff;
      space |= tup_space;
      bits |= tup_bits;
    } else {
      sums.push_back(sum);
    }
  }

  auto temp_pure = MakePure(space, bits);
  if (sums.empty()) {
    if (coeff == complex{1.0})
      return temp_pure;
    return MakeProduct({MakeSum({coeff}, {temp_pure})});
  } else {
    if (space.any() || coeff != complex{1.0}) {
      sums.push_back(MakeSum({coeff}, {temp_pure}));
    }
    return MakeProduct(sums);
  }
}

static ptr_variant simplify(ptr_variant &ptr) {
  return std::visit([](auto &v) { return simplify(v); }, ptr);
}

static std::shared_ptr<SumState> simplify(std::shared_ptr<SumState> &ptr) {
  std::unordered_map<PureState, complex, PureStateHash> pures;
  std::vector<complex> coeffs;
  std::vector<ptr_variant> vars;

  auto add_term = [&](complex c, const ptr_variant &v) {
    // Calls ExtractPure(const ptr_variant&)
    if (auto pure_opt = ExtractPure(v)) {
      auto &[tup_coeff, tup_space, tup_bits] = *pure_opt;
      pures[PureState{tup_space, tup_bits}] += c * tup_coeff;
    } else {
      coeffs.push_back(c);
      vars.push_back(v);
    }
  };

  for (size_t i = 0; i < ptr->coeffs.size(); ++i) {
    auto coeff = ptr->coeffs[i];
    auto var = ptr->states[i];
    var = simplify(var);

    // Strictly match what is actually inside ptr_variant
    std::visit(overloaded{[&](const std::shared_ptr<ProductState> &prod) {
                            if (prod->states.size() == 1) {
                              // prod->states[0] is a SumState, so zip its
                              // coeffs and variants
                              for (auto &&[child_coeff, child_var] :
                                   std::views::zip(prod->states[0]->coeffs,
                                                   prod->states[0]->states)) {
                                add_term(coeff * child_coeff, child_var);
                              }
                            } else {
                              add_term(coeff, var);
                            }
                          },
                          [&](const std::shared_ptr<PureState> &) {
                            add_term(coeff, var);
                          }},
               var);
  }

  for (const auto &[tuple, c] : pures) {
    coeffs.push_back(c);
    vars.push_back(MakePure(tuple.space, tuple.bits));
  }

  return MakeSum(coeffs, vars);
}

void Simplify(ptr_variant &var) { var = simplify(var); }

void Simplify(std::shared_ptr<SumState> &ptr) { ptr = simplify(ptr); }

void SquashPures(std::shared_ptr<SumState> &root) {
  for (auto &sum : CollectSums(root)) {
    std::unordered_map<PureState, complex, PureStateHash> pures;
    std::vector<ptr_variant> states;
    std::vector<complex> coeffs;
    for (const auto &[c, var] : std::views::zip(sum->coeffs, sum->states)) {
      if (auto pure = ExtractPure(var)) {
        auto [factor, scope, bits] = *pure;
        pures[PureState{scope, bits}] += c * factor;
      } else {
        states.push_back(var);
        coeffs.push_back(c);
      }
    }
    for (const auto &[pure, coeff] : pures) {
      states.push_back(MakePure(pure.space, pure.bits));
      coeffs.push_back(coeff);
    }
    sum->coeffs = std::move(coeffs);
    sum->states = std::move(states);
  }
}

using pkb_result =
    std::tuple<complex, BitString, BitString, BitString, BitString>;
static std::optional<pkb_result> get_pkb_if_pure(const KetBra &kb) {
  auto ket_ptr_ptr = std::get_if<std::shared_ptr<PureState>>(&kb.ket);
  auto bra_ptr_ptr = std::get_if<std::shared_ptr<PureState>>(&kb.bra);
  if (ket_ptr_ptr && bra_ptr_ptr) {
    pkb_result res{kb.coeff, (*ket_ptr_ptr)->space, (*ket_ptr_ptr)->bits,
                   (*bra_ptr_ptr)->space, (*bra_ptr_ptr)->bits};
    return res;
  }
  return std::nullopt;
}

SkewOperator CompressConstants(const SkewOperator &op) { return Simplify(op); }

SkewOperator Simplify(const SkewOperator &op) {
  if (!op.HasScopes())
    return {};
  SkewOperator ret(op.GetKetSpace(), op.GetBraSpace());
  std::unordered_map<PureKB, complex, KBTupleHash> pures;
  for (auto [coeff, ket, bra] : op) {
    if (coeff == 0.)
      continue;
    Simplify(ket);
    Simplify(bra);
    if (auto pure = ExtractPure(ket)) {
      auto [c, space, bits] = *pure;
      coeff *= c;
      ket = MakePure(space, bits);
    }
    if (auto pure = ExtractPure(bra)) {
      auto [c, space, bits] = *pure;
      coeff *= std::conj(c);
      bra = MakePure(space, bits);
    }
    KetBra term{coeff, ket, bra};
    if (auto pure = get_pkb_if_pure(term)) {
      auto [c, kspace, kbits, bspace, bbits] = *pure;
      pures[PureKB{kspace, kbits, bspace, bbits}] += c;
    } else if (coeff != 0.)
      ret.AddKetBra(std::move(term));
  }
  for (const auto &[key, coeff] : pures) {
    if (coeff == 0.)
      continue;
    auto &[kspace, kbits, bspace, bbits] = key;
    ret.AddKetBra({coeff, MakePure(kspace, kbits), MakePure(bspace, bbits)});
  }
  return ret;
}
