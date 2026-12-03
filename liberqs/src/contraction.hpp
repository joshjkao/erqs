#pragma once

#include "hamiltonian.hpp"
#include "quantumstate.hpp"
#include "skewoperator.hpp"
#include <unordered_map>

namespace erqs {

using Node = std::variant<const PureState *, const ProductState *, const SumState *>;

Node View(const ptr_variant &node);
const QSpace &Scope(Node node);
PauliOperator Restrict(const PauliOperator &op, QSpace scope);
SkewOperator PartialProducts(const ProductState &bra, const ProductState &ket);
void CheckHamiltonian(const PauliHamiltonian &h, QSpace scope);

// A context holds borrowed node identities and is valid for a single immutable
// evaluation. Keep the nodes alive and their coefficients fixed while using it.
class Contraction {
public:
  complex Apply(Node bra, Node ket, PauliOperator op = {});
  complex Hamiltonian(Node bra, Node ket, const PauliHamiltonian &h);

private:
  struct Key {
    Node bra;
    Node ket;
    QSpace x, y, z;
    bool operator==(const Key &) const = default;
  };
  struct Hash {
    size_t operator()(const Key &key) const;
  };

  complex Evaluate(Node bra, Node ket, const PauliOperator &op);
  complex Products(const ProductState &bra, const ProductState &ket,
                   const PauliOperator &op);
  std::unordered_map<Key, complex, Hash> cache_;
};

}
