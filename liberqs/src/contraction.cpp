#include "contraction.hpp"
#include "operations.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace erqs {
namespace {

using Mask = unsigned long;

struct Assignments {
  explicit Assignments(QSpace scope) {
    Mask mask = scope.to_ulong();
    Mask submask = 0;
    do {
      values.push_back(submask);
      submask = (submask - mask) & mask;
    } while (submask);
  }
  std::vector<Mask> values;
};

complex Phase(const PauliOperator &op, BitString input) {
  static constexpr std::array<complex, 4> phases{1., complex{0., 1.}, -1.,
                                                 complex{0., -1.}};
  return phases[(op.y.count() + 2 * ((input & (op.y | op.z)).count())) % 4];
}

// For a single configuration, cache each DAG node once. A table evaluates
// different configurations independently with the same circuit semantics.
complex AmplitudeAt(Node node, BitString input,
                    std::unordered_map<Node, complex> &memo) {
  if (const auto *pure = std::get_if<const PureState *>(&node))
    return ((*pure)->bits == (input & (*pure)->space)) ? 1. : 0.;
  if (auto it = memo.find(node); it != memo.end())
    return it->second;

  complex value;
  if (const auto *prod = std::get_if<const ProductState *>(&node)) {
    value = 1.;
    for (const auto &factor : (*prod)->states) {
      value *= AmplitudeAt(factor.get(), input, memo);
      if (value == 0.)
        break;
    }
  } else {
    const auto *sum = std::get<const SumState *>(node);
    value = 0.;
    for (size_t j = 0; j < sum->coeffs.size(); ++j)
      if (sum->coeffs[j] != 0.)
        value +=
            sum->coeffs[j] * AmplitudeAt(View(sum->states[j]), input, memo);
  }
  memo.emplace(node, value);
  return value;
}

complex AmplitudeAt(Node node, BitString input) {
  std::unordered_map<Node, complex> memo;
  return AmplitudeAt(node, input, memo);
}

struct Factor {
  std::shared_ptr<SumState> state;
  bool bra;
};

struct Table {
  QSpace scope;
  std::vector<complex> values;

  complex value(Mask assignment) const {
    Mask mask = scope.to_ulong();
    size_t index = 0;
    size_t bit = 1;
    while (mask) {
      auto low = mask & (0UL - mask);
      if (low & assignment)
        index |= bit;
      bit <<= 1;
      mask ^= low;
    }
    return values[index];
  }
};

Table Tabulate(const Factor &factor, const PauliOperator &op) {
  const auto scope = factor.state->space;
  auto local = Restrict(op, scope);
  auto flip = local.x | local.y;
  Table table{scope, {}};
  table.values.reserve(size_t{1} << scope.count());
  for (auto input : Assignments(scope).values) {
    if (factor.bra)
      table.values.push_back(
          std::conj(AmplitudeAt(factor.state.get(), BitString{input} ^ flip)));
    else
      table.values.push_back(Phase(local, BitString{input}) *
                             AmplitudeAt(factor.state.get(), BitString{input}));
  }
  return table;
}

Table ContractComponent(const std::vector<Factor> &factors, QSpace summed,
                        QSpace free, const PauliOperator &op) {
  std::vector<Table> tables;
  tables.reserve(factors.size());
  for (const auto &factor : factors)
    tables.push_back(Tabulate(factor, op));

  constexpr size_t dense_cutoff = 8;
  const auto integrate = [](const std::vector<Table> &inputs, QSpace indices,
                            QSpace boundary) {
    Table result{boundary, {}};
    const Assignments internal(indices);
    for (auto outside : Assignments(boundary).values) {
      complex total = 0.;
      for (auto inside : internal.values) {
        complex term = 1.;
        for (const auto &table : inputs)
          term *= table.value(outside | inside);
        total += term;
      }
      result.values.push_back(total);
    }
    return result;
  };
  if ((summed | free).count() <= dense_cutoff)
    return integrate(tables, summed, free);

  // Eliminate the qubit whose incident tables have the smallest union.
  // Each reduction sums two assignments, then keeps only the free boundary.
  while (summed.any()) {
    QSpace eliminated, boundary;
    size_t best_width = NQUBITS + 1;
    for (size_t bit = 0; bit < NQUBITS; ++bit) {
      if (!summed[bit])
        continue;
      QSpace candidate;
      for (const auto &table : tables)
        if (table.scope[bit])
          candidate |= table.scope;
      if (candidate.count() < best_width) {
        best_width = candidate.count();
        eliminated = QSpace{}.set(bit);
        boundary = candidate & ~eliminated;
      }
    }

    auto first =
        std::partition(tables.begin(), tables.end(), [&](const Table &table) {
          return (table.scope & eliminated).none();
        });
    Table reduced{boundary, {}};
    reduced.values.reserve(size_t{1} << boundary.count());
    for (auto assignment : Assignments(boundary).values) {
      complex zero = 1., one = 1.;
      for (auto it = first; it != tables.end(); ++it) {
        zero *= it->value(assignment);
        one *= it->value(assignment | eliminated.to_ulong());
      }
      reduced.values.push_back(zero + one);
    }
    tables.erase(first, tables.end());
    tables.push_back(std::move(reduced));
    summed &= ~eliminated;
  }
  return integrate(tables, {}, free);
}

std::vector<std::vector<Factor>> Overlay(const ProductState &bra,
                                         const ProductState &ket) {
  std::vector<Factor> factors;
  std::array<size_t, NQUBITS> owner{};
  for (const auto &factor : bra.states) {
    for (size_t bit = 0; bit < NQUBITS; ++bit)
      if (factor->space[bit])
        owner[bit] = factors.size();
    factors.push_back({factor, true});
  }
  for (const auto &factor : ket.states)
    factors.push_back({factor, false});

  std::vector<size_t> parent(factors.size());
  std::iota(parent.begin(), parent.end(), size_t{0});
  const auto root = [&](size_t index) {
    while (parent[index] != index)
      index = parent[index];
    return index;
  };
  for (size_t i = bra.states.size(); i < factors.size(); ++i) {
    auto shared = factors[i].state->space & bra.space;
    for (size_t bit = 0; bit < NQUBITS; ++bit)
      if (shared[bit])
        parent[root(owner[bit])] = root(i);
  }

  std::vector<std::vector<Factor>> components(factors.size());
  for (size_t i = 0; i < factors.size(); ++i)
    components[root(i)].push_back(factors[i]);
  return components;
}

void CheckPauli(const PauliOperator &op, QSpace scope) {
  if ((op.x & op.y).any() || (op.x & op.z).any() || (op.y & op.z).any())
    throw std::invalid_argument("Pauli masks must be disjoint");
  if (((op.x | op.y | op.z) & ~scope).any())
    throw std::invalid_argument("Pauli operator acts outside the state scope");
}

double Rayleigh(complex numerator, complex norm) {
  if (!(norm.real() > 0.) || !std::isfinite(norm.real())) {
    std::cout << std::endl;
    throw std::domain_error("energy requires a finite, nonzero state norm");
  }
  auto energy = numerator.real() / norm.real();
  if (!std::isfinite(energy))
    throw std::domain_error("energy is not finite");
  return energy;
}

} // namespace

Node View(const ptr_variant &node) {
  return std::visit([](const auto &p) -> Node { return p.get(); }, node);
}

const QSpace &Scope(Node node) {
  return std::visit([](const auto *p) -> const QSpace & { return p->space; },
                    node);
}

PauliOperator Restrict(const PauliOperator &op, QSpace scope) {
  return {op.x & scope, op.y & scope, op.z & scope};
}

void CheckHamiltonian(const PauliHamiltonian &h, QSpace scope) {
  if (h.operators.size() != h.coeffs.size())
    throw std::invalid_argument(
        "Hamiltonian coefficient and operator counts differ");
  for (size_t i = 0; i < h.operators.size(); ++i) {
    CheckPauli(h.operators[i], scope);
    if (!std::isfinite(h.coeffs[i]))
      throw std::invalid_argument("Hamiltonian coefficients must be finite");
  }
}

size_t Contraction::Hash::operator()(const Key &key) const {
  size_t h = std::hash<Node>{}(key.bra);
  const auto combine = [&](size_t next) {
    h ^= next + 0x9e3779b9UL + (h << 6) + (h >> 2);
  };
  combine(std::hash<Node>{}(key.ket));
  combine(key.x.to_ulong());
  combine(key.y.to_ulong());
  combine(key.z.to_ulong());
  return h;
}

complex Contraction::Apply(Node bra, Node ket, PauliOperator op) {
  const auto scope = Scope(bra);
  if (scope != Scope(ket))
    throw std::invalid_argument("scalar contraction requires equal scopes");
  if (const auto *left = std::get_if<const PureState *>(&bra)) {
    const auto input = (*left)->bits ^ (op.x | op.y);
    return Phase(op, input) * AmplitudeAt(ket, input);
  }
  if (const auto *right = std::get_if<const PureState *>(&ket)) {
    const auto input = (*right)->bits;
    return Phase(op, input) *
           std::conj(AmplitudeAt(bra, input ^ (op.x | op.y)));
  }
  Key key{bra, ket, op.x, op.y, op.z};
  if (auto it = cache_.find(key); it != cache_.end())
    return it->second;
  auto value = Evaluate(bra, ket, op);
  cache_.emplace(key, value);
  return value;
}

complex Contraction::Evaluate(Node bra, Node ket, const PauliOperator &op) {
  complex value = 0.;
  if (const auto *sum = std::get_if<const SumState *>(&bra)) {
    const auto *left = *sum;
    for (size_t i = 0; i < left->coeffs.size(); ++i)
      if (left->coeffs[i] != 0.)
        value +=
            std::conj(left->coeffs[i]) * Apply(View(left->states[i]), ket, op);
    return value;
  }
  if (const auto *sum = std::get_if<const SumState *>(&ket)) {
    const auto *right = *sum;
    for (size_t j = 0; j < right->coeffs.size(); ++j)
      if (right->coeffs[j] != 0.)
        value += right->coeffs[j] * Apply(bra, View(right->states[j]), op);
    return value;
  }
  return Products(*std::get<const ProductState *>(bra),
                  *std::get<const ProductState *>(ket), op);
}

complex Contraction::Products(const ProductState &bra, const ProductState &ket,
                              const PauliOperator &op) {
  complex result = 1.;
  for (const auto &component : Overlay(bra, ket)) {
    if (component.empty())
      continue;
    auto scope = component.front().state->space;
    if (component.size() == 1) {
      const auto &factor = component.front();
      // An empty-scope factor carries a scalar, with no overlay edges.
      auto value = AmplitudeAt(factor.state.get(), {});
      result *= factor.bra ? std::conj(value) : value;
    } else if (component.size() == 2) {
      result *= Apply(component.front().state.get(),
                      component.back().state.get(), Restrict(op, scope));
    } else {
      for (const auto &factor : component)
        scope |= factor.state->space;
      result *= ContractComponent(component, scope, {}, op).values.front();
    }
    if (result == 0.)
      break;
  }
  return result;
}

SkewOperator PartialProducts(const ProductState &bra, const ProductState &ket) {
  SkewOperator result = ScalarMap(1.);
  Contraction contraction;
  for (const auto &component : Overlay(bra, ket)) {
    if (component.empty())
      continue;
    if (component.size() == 1) {
      auto factor = MakeProduct({component.front().state});
      auto map = component.front().bra ? FromBra(factor) : FromKet(factor);
      result = Multiply(result, map);
    } else {
      QSpace left, right;
      for (const auto &factor : component)
        (factor.bra ? left : right) |= factor.state->space;
      if (left == right && component.size() == 2) {
        Multiply(result, contraction.Apply(component.front().state.get(),
                                           component.back().state.get()));
      } else {
        auto shared = left & right;
        auto free = left ^ right;
        auto table = ContractComponent(component, shared, free, {});
        if (free.none()) {
          Multiply(result, table.values.front());
        } else {
          auto left_free = left & free;
          auto right_free = right & free;
          SkewOperator map(right_free, left_free);
          for (auto assignment : Assignments(free).values) {
            auto coefficient = table.value(assignment);
            if (coefficient != 0.) {
              BitString bits{assignment};
              map.AddKetBra({coefficient,
                             MakePure(right_free, bits & right_free),
                             MakePure(left_free, bits & left_free)});
            }
          }
          result = Multiply(result, map);
        }
      }
    }
    if (result.empty())
      return SkewOperator(ket.space & ~bra.space, bra.space & ~ket.space);
  }
  return Simplify(result);
}

complex Contraction::Hamiltonian(Node bra, Node ket,
                                 const PauliHamiltonian &h) {
  complex result = 0.;
  for (size_t i = 0; i < h.operators.size(); ++i)
    if (h.coeffs[i] != 0.)
      result += h.coeffs[i] * Apply(bra, ket, h.operators[i]);
  return result;
}

} // namespace erqs

complex Amplitude(const std::shared_ptr<SumState> &state, BitString input) {
  return erqs::AmplitudeAt(state.get(), input);
}

complex Overlap(const std::shared_ptr<SumState> &bra,
                const std::shared_ptr<SumState> &ket) {
  return erqs::Contraction{}.Apply(bra.get(), ket.get());
}

complex HamiltonianElement(const PauliHamiltonian &h,
                           const std::shared_ptr<SumState> &bra,
                           const std::shared_ptr<SumState> &ket) {
  erqs::CheckHamiltonian(h, bra->space);
  if (bra->space != ket->space)
    throw std::invalid_argument("matrix element requires equal scopes");
  return erqs::Contraction{}.Hamiltonian(bra.get(), ket.get(), h);
}

double Norm(const std::shared_ptr<SumState> &state) {
  return Overlap(state, state).real();
}

bool HasFinitePositiveNorm(const std::shared_ptr<SumState> &state) {
  const double squared_norm = Norm(state);
  return std::isfinite(squared_norm) && squared_norm > 0.;
}

double ExpectedValue(const PauliOperator &op,
                     const std::shared_ptr<SumState> &state) {
  return ExpectedValue(PauliHamiltonian{{1.}, {op}, state->space}, state);
}

double ExpectedValue(const PauliHamiltonian &h,
                     const std::shared_ptr<SumState> &state) {
  erqs::CheckHamiltonian(h, state->space);
  erqs::Contraction contraction;
  return erqs::Rayleigh(contraction.Hamiltonian(state.get(), state.get(), h),
                        contraction.Apply(state.get(), state.get()));
}

double ExpectedValue_dense(const PauliHamiltonian &h,
                           const std::shared_ptr<SumState> &state) {
  erqs::CheckHamiltonian(h, state->space);
  std::vector<complex> amplitudes(size_t{1}
                                  << std::bit_width(state->space.to_ulong()));
  const erqs::Assignments assignments(state->space);
  double norm = 0.;
  for (auto x : assignments.values) {
    amplitudes[x] = Amplitude(state, BitString{x});
    norm += std::norm(amplitudes[x]);
  }
  complex energy = 0.;
  for (size_t i = 0; i < h.operators.size(); ++i) {
    const auto &op = h.operators[i];
    auto flip = (op.x | op.y).to_ulong();
    complex element = 0.;
    for (auto x : assignments.values)
      element += std::conj(amplitudes[x ^ flip]) *
                 erqs::Phase(op, BitString{x}) * amplitudes[x];
    energy += h.coeffs[i] * element;
  }
  return erqs::Rayleigh(energy, norm);
}
