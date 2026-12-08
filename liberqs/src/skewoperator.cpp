#include "skewoperator.hpp"
#include "operations.hpp"
#include "optimization.hpp"
#include "quantumstate.hpp"
#include <cassert>
#include <iostream>
#include <ranges>
#include <stdexcept>

SkewOperator FromKet(std::shared_ptr<SumState> sum) {
  SkewOperator ret(sum->space, {});
  std::shared_ptr<PureState> zero = MakePure(QSpace{0}, QSpace{0});
  for (const auto &[coeff, prod] : std::views::zip(sum->coeffs, sum->states)) {
    ret.AddKetBra({.coeff = coeff, .ket = prod, .bra = zero});
  }
  return ret;
}

SkewOperator FromBra(std::shared_ptr<SumState> sum) {
  SkewOperator ret({}, sum->space);
  std::shared_ptr<PureState> zero = MakePure(QSpace{0}, QSpace{0});
  for (const auto &[coeff, prod] : std::views::zip(sum->coeffs, sum->states)) {
    ret.AddKetBra({.coeff = std::conj(coeff), .ket = zero, .bra = prod});
  }
  return ret;
}
SkewOperator FromKet(std::shared_ptr<ProductState> prod) {
  SkewOperator ret;
  ret.AddKetBra(
      {.coeff = 1, .ket = prod, .bra = MakePure(QSpace(0), QSpace(0))});
  return ret;
}

SkewOperator FromBra(std::shared_ptr<ProductState> prod) {
  SkewOperator ret;
  ret.AddKetBra(
      {.coeff = 1, .ket = MakePure(QSpace(0), QSpace(0)), .bra = prod});
  return ret;
}

void PrintToStream(std::ostream &os, const KetBra &kb) {
  os << kb.coeff << "|";
  std::visit([&](const auto e) { PrintToStream(os, e, 2); }, kb.ket);
  os << "><";
  std::visit([&](const auto e) { PrintToStream(os, e, 2); }, kb.bra);
  os << "|";
}

void PrintToStream(std::ostream &os, const SkewOperator &op) {
  for (const auto &kb : op) {
    PrintToStream(os, kb);
    os << "\n";
  }
}

void Print(const KetBra &kb) { PrintToStream(std::cout, kb); }

void Print(const SkewOperator &op) { PrintToStream(std::cout, op); }

std::ostream &operator<<(std::ostream &os, const KetBra &kb) {
  PrintToStream(os, kb);
  return os;
}

SkewOperator::SkewOperator(std::vector<KetBra> kbs) : ketbras(std::move(kbs)) {
  if (!ketbras.empty()) {
    typed_ = true;
    ket_scope_ = GetSpace(ketbras.front().ket);
    bra_scope_ = GetSpace(ketbras.front().bra);
  }
}

void SkewOperator::AddKetBra(const KetBra &kb) {
  AddKetBra(KetBra{kb});
}

void SkewOperator::AddKetBra(KetBra &&kb) {
  if (!typed_) {
    ket_scope_ = GetSpace(kb.ket);
    bra_scope_ = GetSpace(kb.bra);
    typed_ = true;
  }
  ketbras.push_back(std::move(kb));
}

SkewOperator ScalarMap(complex value) {
  auto scalar = MakePure(0UL, 0UL);
  return SkewOperator{{KetBra{value, scalar, scalar}}};
}

void Add(SkewOperator &left, const SkewOperator &right) {
  if (!right.HasScopes())
    return;
  if (!left.HasScopes()) {
    left = right;
    return;
  }
  if (left.GetBraSpace() != right.GetBraSpace() ||
      left.GetKetSpace() != right.GetKetSpace())
    throw std::invalid_argument("cannot add maps with different scopes");
  if (&left == &right) {
    Multiply(left, 2.);
    return;
  }
  for (const auto &term : right)
    left.AddKetBra(term);
  left = Simplify(left);
}

void Multiply(SkewOperator &o, const complex &c) {
  for (auto &kb : o) {
    kb.coeff *= c;
  }
}

SkewOperator Multiply(const SkewOperator &o1, const SkewOperator &o2) {
  auto shared = o1.GetBraSpace() & o2.GetKetSpace();
  auto ket_free = o2.GetKetSpace() & ~shared;
  auto bra_free = o1.GetBraSpace() & ~shared;
  if ((o1.GetKetSpace() & ket_free).any() ||
      (o2.GetBraSpace() & bra_free).any())
    throw std::invalid_argument("map composition would duplicate a free index");
  SkewOperator ret(o1.GetKetSpace() | ket_free, o2.GetBraSpace() | bra_free);
  for (const auto &kb1 : o1) {
    for (const auto &kb2 : o2) {
      SkewOperator o3 = Simplify(Inner(kb1.bra, kb2.ket));
      for (auto &kb3 : o3) {
        complex coeff = kb1.coeff * kb2.coeff * kb3.coeff;
        if (coeff != 0.0)
          ret.AddKetBra(
              {coeff, Tensor(kb3.ket, kb1.ket), Tensor(kb3.bra, kb2.bra)});
      }
    }
  }
  return Simplify(ret);
}
