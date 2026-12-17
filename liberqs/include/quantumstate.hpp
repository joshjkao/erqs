#pragma once
#include "common.hpp"
#include <functional>
#include <memory>
#include <random>
#include <string_view>
#include <variant>
#include <vector>

struct PureState;
struct ProductState;
struct SumState;

struct PureState {
  QSpace space;
  BitString bits;
};

// needed to perform compression
struct PureStateHash {
  std::size_t operator()(const PureState &t) const {
    std::size_t seed = 0;
    // Boost's hash_combine algorithm
    auto hash_combine = [&seed](std::size_t hash_value) {
      seed ^= hash_value + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    };
    // 2. Hash the four std::bitset<N> elements
    std::hash<BitString> bitset_hasher;
    // hash_combine(bitset_hasher(std::get<0>(t)));
    // hash_combine(bitset_hasher(std::get<1>(t)));
    hash_combine(bitset_hasher(t.space));
    hash_combine(bitset_hasher(t.bits));
    return seed;
  }
};

struct ProductState {
  QSpace space;
  std::vector<std::shared_ptr<SumState>> states;
};

using ptr_variant =
    std::variant<std::shared_ptr<PureState>, std::shared_ptr<ProductState>>;
struct SumState {
  QSpace space;
  std::vector<complex> coeffs;
  std::vector<ptr_variant> states;
};

// ---- FACTORIES ---- //
std::shared_ptr<PureState> MakePure(auto space, auto bits) {
  return std::make_shared<PureState>(QSpace(space), BitString(bits));
}

std ::shared_ptr<SumState> MakeSum(const std::vector<complex> &coeffs,
                                   const std::vector<ptr_variant> &states);
std::shared_ptr<ProductState>
MakeProduct(const std::vector<std::shared_ptr<SumState>> &states);

// Parse a complete tree expression; malformed or trailing input is rejected.
// Tree text does not encode DAG sharing.
std::shared_ptr<SumState> FromString(std::string_view str);

std::shared_ptr<SumState> Clone(const std::shared_ptr<SumState> &root);

ptr_variant RandomProductState(size_t max_depth, size_t n_terms,
                               size_t n_factors, QSpace space,
                               std::mt19937 &gen);

std::shared_ptr<SumState> RandomSumState(size_t max_depth, size_t n_terms,
                                         size_t n_factors, QSpace space,
                                         std::mt19937 &gen);

std::shared_ptr<SumState> ZeroOneTensor(QSpace space);

// ---- GETTERS ---- //
inline const QSpace &GetSpace(const std::shared_ptr<PureState> &ptr) {
  return ptr->space;
}
inline const QSpace &GetSpace(const std::shared_ptr<ProductState> &ptr) {
  return ptr->space;
}
inline const QSpace &GetSpace(const std::shared_ptr<SumState> &ptr) {
  return ptr->space;
}
inline const QSpace &GetSpace(const ptr_variant &ptr) {
  return std::visit([](const auto &p) -> auto const & { return GetSpace(p); },
                    ptr);
}

// ---- DEBUGGING ---- //
void PrintToStream(std::ostream &os, const std::shared_ptr<PureState> &pure_ptr,
                   size_t indent = 0);
void PrintToStream(std::ostream &os,
                   const std::shared_ptr<ProductState> &product_ptr,
                   size_t indent = 0);
void PrintToStream(std::ostream &os, const std::shared_ptr<SumState> &sum_ptr,
                   size_t indent = 0);
void PrintToStream(std::ostream &os, const ptr_variant &ptr, size_t indent = 0);
void Print(const std::shared_ptr<PureState> &pure_ptr, size_t indent = 0);
void Print(const std::shared_ptr<ProductState> &product_ptr, size_t indent = 0);
void Print(const std::shared_ptr<SumState> &sum_ptr, size_t indent = 0);
void Print(const ptr_variant &ptr, size_t indent = 0);
// Round-trip coefficient precision, with shared nodes expanded as tree text.
std::string Stringify(const std::shared_ptr<SumState> &state);

void Flatten(std::shared_ptr<SumState> &root);
complex Inner_slow(const std::shared_ptr<SumState> &p1,
                   const std::shared_ptr<SumState> &p2);
complex Inner_slow(const ptr_variant &p1, const ptr_variant &p2);

bool Equals(const std::shared_ptr<PureState> &p1,
            const std::shared_ptr<PureState> &p2);
bool Equals_slow(const std::shared_ptr<SumState> &sum1,
                 const std::shared_ptr<SumState> &sum2);
bool Equals_literal(const std::shared_ptr<SumState> &sum1,
                    const std::shared_ptr<SumState> &sum2);
bool Equals_literal_flat(const std::shared_ptr<SumState> &sum1,
                         const std::shared_ptr<SumState> &sum2);
inline bool operator==(const PureState &ps1, const PureState &ps2) {
  return ps1.bits == ps2.bits && ps1.space == ps2.space;
}

// ---- HELPER ALGORITHMS ---- //
struct Visitor {
  std::function<void(std::shared_ptr<SumState>)> sum_visitor;
  std::function<void(std::shared_ptr<ProductState>)> prod_visitor;
  std::function<void(std::shared_ptr<PureState>)> pure_visitor;
};
// Visit each stored DAG node once, after visiting its children.
void InvokeBottomUp(Visitor &visitor, std::shared_ptr<SumState> root);
// invoke a function on self first, then to children
void InvokeTopDown(Visitor &visitor, std::shared_ptr<SumState> root);
void InvokeOnChildren(Visitor &visitor, std::shared_ptr<SumState> state);
void InvokeOnChildren(Visitor &visitor, std::shared_ptr<ProductState> state);
std::vector<std::shared_ptr<SumState>>
CollectSums(std::shared_ptr<SumState> root);
std::vector<std::shared_ptr<ProductState>>
CollectProducts(std::shared_ptr<SumState> root);
std::vector<std::shared_ptr<PureState>>
CollectPures(std::shared_ptr<SumState> root);
std::shared_ptr<SumState> PickRandomSum(std::shared_ptr<SumState> &root,
                                        std::mt19937 &gen);
std::shared_ptr<ProductState> PickRandomProduct(std::shared_ptr<SumState> &root,
                                                std::mt19937 &gen);
std::shared_ptr<PureState> PickRandomPure(std::shared_ptr<SumState> &root,
                                          std::mt19937 &gen);
