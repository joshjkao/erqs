#include "quantumstate.hpp"
#include <algorithm>
#include <cassert>
#include <functional>
#include <iostream>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <random>
#include <ranges>
#include <spanstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <variant>

std::shared_ptr<SumState> MakeSum(const std::vector<complex> &coeffs,
                                  const std::vector<ptr_variant> &states) {
  if (coeffs.size() != states.size()) {
    throw std::runtime_error("coeffs and states must be the same size");
  } else if (coeffs.empty()) {
    throw std::runtime_error("make sum cannot be called on an empty vector");
  }
  QSpace this_space = GetSpace(states.front());
  for (const auto &state : states)
    if (GetSpace(state) != this_space)
      throw std::runtime_error("sum states must be on same subspace");
  return std::make_shared<SumState>(this_space, coeffs, states);
}

std::shared_ptr<ProductState>
MakeProduct(const std::vector<std::shared_ptr<SumState>> &states) {
  if (states.empty()) {
    throw std::runtime_error(
        "make product cannot be called on an empty vector");
  }
  QSpace this_space{0};
  for (auto &state : states) {
    QSpace next_space = state->space;
    if ((this_space & next_space).any()) {
      throw std::runtime_error("product states must be on disjoint subspaces");
    } else {
      this_space |= next_space;
    }
  }
  return std::make_shared<ProductState>(this_space, states);
}

namespace {
class CircuitClone {
public:
  std::shared_ptr<SumState> Copy(const std::shared_ptr<SumState> &sum) {
    if (auto it = sums_.find(sum.get()); it != sums_.end())
      return it->second;
    auto copy = std::make_shared<SumState>(*sum);
    for (auto &node : copy->states)
      node = std::visit([&](const auto &p) -> ptr_variant { return Copy(p); }, node);
    sums_.emplace(sum.get(), copy);
    return copy;
  }

  std::shared_ptr<PureState> Copy(const std::shared_ptr<PureState> &pure) {
    if (auto it = pures_.find(pure.get()); it != pures_.end())
      return it->second;
    return pures_.emplace(pure.get(), std::make_shared<PureState>(*pure)).first->second;
  }

  std::shared_ptr<ProductState> Copy(const std::shared_ptr<ProductState> &prod) {
    if (auto it = products_.find(prod.get()); it != products_.end())
      return it->second;
    auto copy = std::make_shared<ProductState>(*prod);
    for (auto &factor : copy->states)
      factor = Copy(factor);
    products_.emplace(prod.get(), copy);
    return copy;
  }

private:
  std::unordered_map<const SumState *, std::shared_ptr<SumState>> sums_;
  std::unordered_map<const PureState *, std::shared_ptr<PureState>> pures_;
  std::unordered_map<const ProductState *, std::shared_ptr<ProductState>> products_;
};
}

std::shared_ptr<SumState> Clone(const std::shared_ptr<SumState> &root) {
  return CircuitClone{}.Copy(root);
}

static void skip_whitespace(std::string_view &sv) {
  auto first = sv.find_first_not_of(" \t\n\r");
  if (first != std::string_view::npos) {
    sv.remove_prefix(first);
  } else {
    sv = {};
  }
}
void sync_with_stream(std::string_view &view, std::ispanstream &iss) {
  auto pos = iss.tellg();
  if (pos == std::streampos(-1)) {
    throw std::runtime_error("Stream parsing failed: invalid position.");
  }
  view.remove_prefix(static_cast<std::size_t>(pos));
}

// 1. Pass by reference!
static std::pair<complex, ptr_variant>
parse_helper_var(std::string_view &input);

static std::shared_ptr<SumState> parse_helper_sum(std::string_view &input) {
  skip_whitespace(input);
  if (input.empty() || input.front() != '[') {
    throw std::runtime_error("parse_helper_sum: expected '['");
  }
  input.remove_prefix(1); // Consume '['

  std::vector<complex> coeffs;
  std::vector<ptr_variant> vars;

  // 4. Safely handle whitespace before the closing bracket
  while (true) {
    skip_whitespace(input);
    if (input.empty() || input.front() == ']') {
      break;
    }

    auto [coeff, var] = parse_helper_var(input);
    coeffs.push_back(coeff);
    vars.push_back(var);
  }

  if (input.empty() || input.front() != ']') {
    throw std::runtime_error("parse_helper_sum: expected ']'");
  }
  input.remove_prefix(1); // Consume ']'
  return MakeSum(coeffs, vars);
}

static std::pair<complex, ptr_variant>
parse_helper_var(std::string_view &input) {
  skip_whitespace(input);
  if (input.empty() || input.front() != '(') {
    throw std::runtime_error("parse_helper_var: expected '('");
  }

  std::ispanstream iss{input};
  iss.imbue(std::locale::classic());
  complex c;
  if (!(iss >> c))
    throw std::runtime_error("parse_helper_var: invalid coefficient");
  iss >> std::ws;

  if (iss.peek() == '{') {
    sync_with_stream(input, iss);

    // 3. Consume the '{' so the next parser doesn't choke on it
    input.remove_prefix(1);

    std::vector<std::shared_ptr<SumState>> states;
    while (true) {
      skip_whitespace(input);
      if (input.empty() || input.front() == '}') {
        break;
      }
      states.push_back(parse_helper_sum(input));
    }

    if (input.empty() || input.front() != '}') {
      throw std::runtime_error("parse_helper_var: expected '}'");
    }
    input.remove_prefix(1); // Consume '}'
    return {c, MakeProduct(states)};

  } else {
    QSpace space;
    BitString bits;
    if (!(iss >> space >> bits))
      throw std::runtime_error("parse_helper_var: invalid basis state");

    // 2. Sync the stream for leaf nodes too!
    sync_with_stream(input, iss);

    return {c, MakePure(space, bits)};
  }
}
std::shared_ptr<SumState> FromString(std::string_view input) {
  auto state = parse_helper_sum(input);
  skip_whitespace(input);
  if (!input.empty())
    throw std::runtime_error("FromString: unexpected trailing input");
  return state;
}

static std::string get_indentation(size_t indent) {
  return std::string(indent, ' ');
}
void PrintToStream(std::ostream &os, const std::shared_ptr<PureState> &pure_ptr,
                   size_t) {
  os << (*pure_ptr).space << " " << (*pure_ptr).bits;
}
void PrintToStream(std::ostream &os,
                   const std::shared_ptr<ProductState> &product_ptr,
                   size_t indent) {
  os << "\n";
  os << get_indentation(indent);
  os << "{\n";
  for (const auto &sum : (*product_ptr).states) {
    PrintToStream(os, sum, indent + 2);
    os << "\n";
  }
  os << get_indentation(indent);
  os << "}";
}
void PrintToStream(std::ostream &os, const std::shared_ptr<SumState> &sum_ptr,
                   size_t indent) {
  os << get_indentation(indent);
  os << "[\n";
  for (const auto &[c, var] :
       std::views::zip((*sum_ptr).coeffs, (*sum_ptr).states)) {
    os << get_indentation(indent + 2);
    os << c << " ";
    std::visit([&](const auto &s) { PrintToStream(os, s, indent + 2); }, var);
    os << "\n";
  }
  os << get_indentation(indent);
  os << "]";
}
void PrintToStream(std::ostream &os, const ptr_variant &ptr, size_t indent) {
  std::visit([&](const auto &p) { PrintToStream(os, p, indent); }, ptr);
}

void Print(const std::shared_ptr<PureState> &pure_ptr, size_t) {
  PrintToStream(std::cout, pure_ptr);
}
void Print(const std::shared_ptr<ProductState> &product_ptr, size_t indent) {
  PrintToStream(std::cout, product_ptr, indent);
}
void Print(const std::shared_ptr<SumState> &sum_ptr, size_t indent) {
  PrintToStream(std::cout, sum_ptr, indent);
}
void Print(const ptr_variant &ptr, size_t indent) {
  PrintToStream(std::cout, ptr, indent);
}

std::string Stringify(const std::shared_ptr<SumState> &state) {
  std::stringstream ss{};
  ss.imbue(std::locale::classic());
  ss << std::setprecision(std::numeric_limits<double>::max_digits10);
  PrintToStream(ss, state);
  return ss.str();
}

static std::vector<std::pair<complex, PureState>>
flatten_helper(std::shared_ptr<PureState> &pure_ptr) {
  return {{1.0, *pure_ptr}};
}
static std::vector<std::pair<complex, PureState>>
flatten_helper(std::shared_ptr<ProductState> &prod_ptr);
static std::vector<std::pair<complex, PureState>>
flatten_helper(std::shared_ptr<SumState> &sum_ptr) {
  std::unordered_map<PureState, complex, PureStateHash> map;
  std::vector<std::pair<complex, PureState>> ret;
  for (auto &&[c1, s1] :
       std::views::zip((*sum_ptr).coeffs, (*sum_ptr).states)) {
    auto term_flat = std::visit([](auto &e) { return flatten_helper(e); }, s1);
    for (auto &[c2, s2] : term_flat) {
      ret.push_back({c1 * c2, s2});
    }
  }
  return ret;
}
static std::vector<std::pair<complex, PureState>>
flatten_helper(std::shared_ptr<ProductState> &prod) {
  std::vector<std::pair<complex, PureState>> result{{1., PureState{}}};
  for (auto &factor : prod->states) {
    auto terms = flatten_helper(factor);
    std::vector<std::pair<complex, PureState>> next;
    for (const auto &[c1, s1] : result)
      for (const auto &[c2, s2] : terms)
        next.push_back({c1 * c2, {s1.space | s2.space, s1.bits | s2.bits}});
    result = std::move(next);
  }
  return result;
}
void Flatten(std::shared_ptr<SumState> &root) {
  auto flat = flatten_helper(root);
  std::unordered_map<PureState, complex, PureStateHash> map;
  for (auto &[coeff, state] : flat) {
    map[state] += coeff;
  }
  root->coeffs.clear();
  root->states.clear();
  for (auto &[state, coeff] : map) {
    root->coeffs.push_back(coeff);
    root->states.push_back(std::make_shared<PureState>(state));
  }
  // will error if empty
  assert(!flat.empty());
  root->space = flat[0].second.space;
}

complex Inner_slow(const ptr_variant &p1, const ptr_variant &p2) {
  auto clone1 = p1;
  auto clone2 = p2;
  auto flat1 = std::visit([](auto &p) { return flatten_helper(p); }, clone1);
  auto flat2 = std::visit([](auto &p) { return flatten_helper(p); }, clone2);
  complex ret = 0.0;
  for (const auto &[c1, s1] : flat1) {
    for (const auto &[c2, s2] : flat2) {
      if (s1.bits == s2.bits && s1.space == s2.space)
        ret += std::conj(c1) * c2;
    }
  }
  return ret;
}
complex Inner_slow(const std::shared_ptr<SumState> &p1,
                   const std::shared_ptr<SumState> &p2) {
  auto clone1 = p1;
  auto clone2 = p2;
  auto flat1 = flatten_helper(clone1);
  std::unordered_map<PureState, complex, PureStateHash> map1;
  for (const auto &[c, s] : flat1) {
    map1[s] += c;
  }
  auto flat2 = flatten_helper(clone2);
  std::unordered_map<PureState, complex, PureStateHash> map2;
  for (const auto &[c, s] : flat2) {
    map2[s] += c;
  }
  complex ret = 0.0;
  for (const auto &[s, c] : map2) {
    auto it = map1.find(s);
    if (it != map1.end()) {
      ret += std::conj(it->second) * c;
    }
  }
  return ret;
}

static std::bitset<NQUBITS> random_bitset(std::mt19937 &gen) {
  std::bernoulli_distribution dist{0.5};
  QSpace bits;
  for (size_t i = 0; i < NQUBITS; ++i) {
    bits[i] = dist(gen);
  }
  return bits;
}

static std::shared_ptr<SumState> random_sum(size_t max_depth, size_t n_terms,
                                            size_t n_factors, QSpace space,
                                            std::mt19937 &gen);
static ptr_variant random_product(size_t max_depth, size_t n_terms,
                                  size_t n_factors, QSpace space,
                                  std::mt19937 &gen) {
  if (max_depth <= 1) {
    QSpace bits = random_bitset(gen);
    bits &= space;
    return MakePure(space, bits);
  } else {
    std::vector<std::shared_ptr<SumState>> states;
    for (size_t i = 1; i < n_factors && space.any(); ++i) {
      QSpace new_space = random_bitset(gen);
      new_space &= space;
      if (new_space.none())
        continue;
      space ^= new_space;
      states.push_back(
          random_sum(max_depth - 1, n_terms, n_factors, new_space, gen));
    }
    if (space.any()) {
      states.push_back(
          random_sum(max_depth - 1, n_terms, n_factors, space, gen));
    }
    return MakeProduct(states);
  }
}
static std::shared_ptr<SumState> random_sum(size_t max_depth, size_t n_terms,
                                            size_t n_factors, QSpace space,
                                            std::mt19937 &gen) {
  std::uniform_real_distribution<double> dist{-1.0, 1.0};
  std::vector<complex> coeffs(n_terms);
  for (auto &e : coeffs) {
    e = complex{dist(gen), dist(gen)};
  }
  std::vector<ptr_variant> states{n_terms};
  for (auto &s : states) {
    s = random_product(max_depth > 0 ? max_depth - 1 : 0,
                       n_terms, n_factors, space, gen);
  }
  return MakeSum(coeffs, states);
}
std::shared_ptr<SumState> RandomSumState(size_t max_depth, size_t n_terms,
                                         size_t n_factors, QSpace space,
                                         std::mt19937 &gen) {
  return random_sum(max_depth, n_terms, n_factors, space, gen);
}
ptr_variant RandomProductState(size_t max_depth, size_t n_terms,
                               size_t n_factors, QSpace space,
                               std::mt19937 &gen) {
  return random_product(max_depth, n_terms, n_factors, space, gen);
}

std::shared_ptr<SumState> ZeroOneTensor(QSpace space) {
  std::vector<complex> coeffs;
  std::vector<std::shared_ptr<SumState>> sums;
  QSpace mask{1};
  QSpace z{0};
  for (size_t i = 0; i < NQUBITS; ++i) {
    if ((space & mask).any()) {
      auto zero = MakePure(mask, z);
      auto one = MakePure(mask, mask);
      auto sum = MakeSum({1, 1}, {zero, one});
      sums.push_back(sum);
    }
    mask = mask << 1;
  }
  std::shared_ptr<ProductState> prod = MakeProduct(sums);
  return MakeSum({1}, {prod});
}

namespace {
class BottomUp {
public:
  explicit BottomUp(Visitor &visitor) : visitor_(visitor) {}

  void Visit(const std::shared_ptr<SumState> &sum) {
    if (!seen_.insert(sum.get()).second)
      return;
    for (const auto &var : sum->states)
      std::visit([&](const auto &p) { Visit(p); }, var);
    visitor_.sum_visitor(sum);
  }

  void Visit(const std::shared_ptr<ProductState> &prod) {
    if (!seen_.insert(prod.get()).second)
      return;
    for (const auto &sum : prod->states)
      Visit(sum);
    visitor_.prod_visitor(prod);
  }

  void Visit(const std::shared_ptr<PureState> &pure) {
    if (seen_.insert(pure.get()).second)
      visitor_.pure_visitor(pure);
  }

private:
  Visitor &visitor_;
  std::unordered_set<const void *> seen_;
};
}

void InvokeBottomUp(Visitor &visitor, std::shared_ptr<SumState> root) {
  BottomUp(visitor).Visit(root);
}
static void invoke(Visitor &visitor, std::shared_ptr<SumState> state) {
  visitor.sum_visitor(state);
}
static void invoke(Visitor &visitor, std::shared_ptr<ProductState> state) {
  visitor.prod_visitor(state);
}
static void invoke(Visitor &visitor, std::shared_ptr<PureState> state) {
  visitor.pure_visitor(state);
}
void InvokeOnChildren(Visitor &visitor, std::shared_ptr<SumState> state) {
  for (auto child : state->states) {
    std::visit([&](auto v) { invoke(visitor, v); }, child);
  }
}
void InvokeOnChildren(Visitor &visitor, std::shared_ptr<ProductState> state) {
  for (auto child : state->states) {
    invoke(visitor, child);
  }
}

std::vector<std::shared_ptr<SumState>>
CollectSums(std::shared_ptr<SumState> root) {
  std::vector<std::shared_ptr<SumState>> ret;
  Visitor visitor{[&](std::shared_ptr<SumState> p) { ret.push_back(p); },
                  [](std::shared_ptr<ProductState>) {},
                  [](std::shared_ptr<PureState>) {}};
  InvokeBottomUp(visitor, root);
  return ret;
}
std::vector<std::shared_ptr<ProductState>>
CollectProducts(std::shared_ptr<SumState> root) {
  std::vector<std::shared_ptr<ProductState>> ret;
  Visitor visitor{[](std::shared_ptr<SumState>) {},
                  [&](std::shared_ptr<ProductState> p) { ret.push_back(p); },
                  [](std::shared_ptr<PureState>) {}};
  InvokeBottomUp(visitor, root);
  return ret;
}
std::vector<std::shared_ptr<PureState>>
CollectPures(std::shared_ptr<SumState> root) {
  std::vector<std::shared_ptr<PureState>> ret;
  Visitor visitor{[](std::shared_ptr<SumState>) {},
                  [](std::shared_ptr<ProductState>) {},
                  [&](std::shared_ptr<PureState> p) { ret.push_back(p); }};
  InvokeBottomUp(visitor, root);
  return ret;
}

std::shared_ptr<SumState> PickRandomSum(std::shared_ptr<SumState> &root,
                                        std::mt19937 &gen) {
  auto sums = CollectSums(root);
  std::uniform_int_distribution<size_t> dist(0, sums.size() - 1);
  size_t rand_ind = dist(gen);
  return sums[rand_ind];
}
std::shared_ptr<ProductState> PickRandomProduct(std::shared_ptr<SumState> &root,
                                                std::mt19937 &gen) {
  auto prods = CollectProducts(root);
  if (prods.empty())
    return nullptr;
  std::uniform_int_distribution<size_t> dist(0, prods.size() - 1);
  size_t rand_ind = dist(gen);
  return prods[rand_ind];
}
std::shared_ptr<PureState> PickRandomPure(std::shared_ptr<SumState> &root,
                                          std::mt19937 &gen) {

  auto pures = CollectPures(root);
  std::uniform_int_distribution<size_t> dist(0, pures.size() - 1);
  size_t rand_ind = dist(gen);
  return pures[rand_ind];
}

bool Equals(const std::shared_ptr<PureState> &p1,
            const std::shared_ptr<PureState> &p2) {
  return p1->bits == p2->bits && p1->space == p2->space;
}

bool Equals_slow(const std::shared_ptr<SumState> &sum1,
                 const std::shared_ptr<SumState> &sum2) {
  auto self_inner_1 = Inner_slow(sum1, sum1);
  auto inner_12 = Inner_slow(sum1, sum2);
  return std::abs(self_inner_1.real() - inner_12.real()) <
         1e-4 * self_inner_1.real();
}

static bool equals_literal_rec(const ptr_variant &var1,
                               const ptr_variant &var2) {
  using pureptr = std::shared_ptr<PureState>;
  using prodptr = std::shared_ptr<ProductState>;
  if (std::holds_alternative<pureptr>(var1) &&
      std::holds_alternative<pureptr>(var2)) {
    auto pure1 = std::get<pureptr>(var1);
    auto pure2 = std::get<pureptr>(var2);
    return *pure1 == *pure2;
  } else if (std::holds_alternative<prodptr>(var1) &&
             std::holds_alternative<prodptr>(var2)) {
    auto prod1 = std::get<prodptr>(var1);
    auto prod2 = std::get<prodptr>(var2);
    if (prod1->states.size() != prod2->states.size())
      return false;
    for (const auto &&[sum1, sum2] :
         std::views::zip(prod1->states, prod2->states)) {
      if (!Equals_literal(sum1, sum2))
        return false;
    }
    return true;
  } else {
    return false;
  }
}
bool Equals_literal(const std::shared_ptr<SumState> &sum1,
                    const std::shared_ptr<SumState> &sum2) {
  if (sum1->states.size() != sum2->states.size())
    return false;
  for (const auto &&[var1, var2] :
       std::views::zip(sum1->states, sum2->states)) {
    if (!equals_literal_rec(var1, var2))
      return false;
  }
  // this is needed to make it easier to compare stringified expressions to
  // string-parsed expressions
  constexpr double epsilon = 1e-5; // Adjust based on your ostream precision
  bool coeffs_match = std::ranges::equal(
      sum1->coeffs, sum2->coeffs, [](const complex &a, const complex &b) {
        return std::abs(a.real() - b.real()) < epsilon &&
               std::abs(a.imag() - b.imag()) < epsilon;
      });
  return coeffs_match;
}

bool Equals_literal_flat(const std::shared_ptr<SumState> &sum1,
                         const std::shared_ptr<SumState> &sum2) {
  std::unordered_map<PureState, complex, PureStateHash> pures1;
  for (const auto &[coeff, var1] :
       std::views::zip(sum1->coeffs, sum1->states)) {
    if (!std::holds_alternative<std::shared_ptr<PureState>>(var1))
      throw std::runtime_error(
          "Equals_literal_flat should only be used on flattened states");
    auto pure1 = std::get<std::shared_ptr<PureState>>(var1);
    pures1[*pure1] += coeff;
  }
  std::unordered_map<PureState, complex, PureStateHash> pures2;
  for (const auto &[coeff, var2] :
       std::views::zip(sum2->coeffs, sum2->states)) {
    if (!std::holds_alternative<std::shared_ptr<PureState>>(var2))
      throw std::runtime_error(
          "Equals_literal_flat should only be used on flattened states");
    auto pure2 = std::get<std::shared_ptr<PureState>>(var2);
    pures2[*pure2] += coeff;
  }
  if (pures1.size() != pures2.size())
    return false;

  constexpr double epsilon = 1e-5;
  return std::ranges::all_of(pures1, [&pures2, epsilon](const auto &pair) {
    const auto &[state, coeff1] = pair;
    auto it = pures2.find(state);
    if (it == pures2.end()) {
      return false; // Key missing in second map
    }
    const auto &coeff2 = it->second;
    return std::abs(coeff1.real() - coeff2.real()) < epsilon &&
           std::abs(coeff1.imag() - coeff2.imag()) < epsilon;
  });
}
