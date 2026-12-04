#include "operations.hpp"
#include "contraction.hpp"
#include <stdexcept>
#include "optimization.hpp"
#include "quantumstate.hpp"
#include "skewoperator.hpp"
#include <cassert>
#include <complex>
#include <ranges>
#include <unordered_map>
#include <variant>

SkewOperator Inner(const std::shared_ptr<PureState> &p1,
                   const std::shared_ptr<PureState> &p2) {
  QSpace shared = p1->space & p2->space;
  if ((p1->bits & shared) == (p2->bits & shared)) {
    auto bra = MakePure(p1->space ^ shared, p1->bits & ~shared);
    auto ket = MakePure(p2->space ^ shared, p2->bits & ~shared);
    return SkewOperator{{KetBra{1.0, ket, bra}}};
  } else {
    return SkewOperator(p2->space & ~shared, p1->space & ~shared);
  }
}

SkewOperator Inner(const std::shared_ptr<ProductState> &p1,
                   const std::shared_ptr<ProductState> &p2) {
  if ((GetSpace(p1) & GetSpace(p2)).none())
    return SkewOperator{{KetBra{.coeff = 1.0, .ket = p2, .bra = p1}}};
  if (p1->space == p2->space)
    return ScalarMap(erqs::Contraction{}.Apply(p1.get(), p2.get()));
  return erqs::PartialProducts(*p1, *p2);
}

SkewOperator Inner(const std::shared_ptr<ProductState> &p1,
                   const std::shared_ptr<PureState> &p2) {
  std::shared_ptr<SumState> sum = MakeSum({1.0}, {p2});
  std::shared_ptr<ProductState> prod = MakeProduct({sum});
  return Inner(p1, prod);
}
SkewOperator Inner(const std::shared_ptr<PureState> &p1,
                   const std::shared_ptr<ProductState> &p2) {
  auto sum = MakeSum({1.0}, {p1});
  auto prod = MakeProduct({sum});
  return Inner(prod, p2);
}
SkewOperator Inner(const ptr_variant &p1, const ptr_variant &p2) {
  return std::visit([](auto &s1, auto &s2) { return Inner(s1, s2); }, p1, p2);
}
SkewOperator Inner(const std::shared_ptr<SumState> &p1,
                   const std::shared_ptr<SumState> &p2) {
  if (p1->space == p2->space)
    return ScalarMap(Overlap(p1, p2));
  SkewOperator ret(p2->space & ~p1->space, p1->space & ~p2->space);
  for (auto &&[c1, s1] : std::views::zip(p1->coeffs, p1->states)) {
    for (auto &&[c2, s2] : std::views::zip(p2->coeffs, p2->states)) {
      SkewOperator term = Inner(s1, s2);
      Multiply(term, std::conj(c1));
      Multiply(term, c2);
      Add(ret, term);
    }
  }
  return ret;
}

static ptr_variant tensor(const std::shared_ptr<PureState> &p1,
                          const std::shared_ptr<PureState> &p2) {
  if ((p1->space & p2->space).any())
    throw std::invalid_argument("tensor factors must have disjoint scopes");
  return MakePure(QSpace{p1->space | p2->space}, QSpace{p1->bits | p2->bits});
}
static ptr_variant tensor(const std::shared_ptr<PureState> &p1,
                          const std::shared_ptr<ProductState> &p2) {
  std::vector<std::shared_ptr<SumState>> states = p2->states;
  states.push_back(MakeSum({1.0}, {p1}));
  return MakeProduct(states);
}
static ptr_variant tensor(const std::shared_ptr<ProductState> &p1,
                          const std::shared_ptr<PureState> &p2) {
  return tensor(p2, p1);
}
static ptr_variant tensor(const std::shared_ptr<ProductState> &p1,
                          const std::shared_ptr<ProductState> &p2) {
  std::vector<std::shared_ptr<SumState>> states;
  for (const auto &s1 : p1->states) {
    states.push_back(s1);
  }
  for (const auto &s2 : p2->states) {
    states.push_back(s2);
  }
  return MakeProduct(states);
}

ptr_variant Tensor(const ptr_variant &p1, const ptr_variant &p2) {
  return std::visit(
      [](const auto &e1, const auto &e2) { return tensor(e1, e2); }, p1, p2);
}
std::shared_ptr<SumState> Tensor(const std::shared_ptr<SumState> &p1,
                                 const std::shared_ptr<SumState> &p2) {
  std::vector<complex> coeffs;
  std::vector<ptr_variant> states;
  for (size_t i1 = 0; i1 < p1->states.size(); ++i1) {
    for (size_t i2 = 0; i2 < p2->states.size(); ++i2) {
      coeffs.push_back(p1->coeffs[i1] * p2->coeffs[i2]);
      states.push_back(Tensor(p1->states[i1], p2->states[i2]));
    }
  }
  return MakeSum(coeffs, states);
}
std::shared_ptr<SumState> Operate(const PauliOperator &pauli,
                                  const std::shared_ptr<SumState> &state) {
  erqs::CheckHamiltonian(PauliHamiltonian{{1.}, {pauli}, state->space}, state->space);
  auto ret = Clone(state);
  std::unordered_map<const PureState *, complex> phase;
  const complex phases[] = {1., complex{0., 1.}, -1., complex{0., -1.}};
  Visitor visitor{
      [&](auto sum) {
        for (size_t i = 0; i < sum->states.size(); ++i)
          if (const auto *pure = std::get_if<std::shared_ptr<PureState>>(&sum->states[i]))
            sum->coeffs[i] *= phase.at(pure->get());
      },
      [](auto) {},
      [&](auto pure) {
        auto op = erqs::Restrict(pauli, pure->space);
        auto exponent = (op.y.count() + 2 * ((op.y | op.z) & pure->bits).count()) % 4;
        phase.emplace(pure.get(), phases[exponent]);
        pure->bits ^= op.x | op.y;
      }};
  InvokeBottomUp(visitor, ret);
  return ret;
}
std::shared_ptr<SumState> Operate(const PauliHamiltonian &h,
                                  const std::shared_ptr<SumState> &state) {
  erqs::CheckHamiltonian(h, state->space);
  if (h.operators.empty())
    return MakeSum({0.}, {MakePure(state->space, QSpace{})});
  auto ret = Operate(h.operators[0], state);
  for (auto &c : ret->coeffs)
    c *= h.coeffs[0];
  for (auto &&[termc, term] :
       std::views::zip(h.coeffs, h.operators) | std::views::drop(1)) {
    auto r = Operate(term, state);
    for (auto &&[c, p] : std::views::zip(r->coeffs, r->states)) {
      ret->coeffs.push_back(c * termc);
      ret->states.push_back(p);
    }
  }
  return ret;
}
double ExpectedValue_slow(const PauliHamiltonian &h,
                          const std::shared_ptr<SumState> &state) {
  return ExpectedValue_dense(h, state);
}
