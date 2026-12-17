#include "operations.hpp"
#include "optimization.hpp"
#include "quantumstate.hpp"
#include "validation.hpp"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <stdexcept>

TEST(Factories, MakeSum) {
  auto pure1 = MakePure("0111", "0000");
  auto pure2 = MakePure("1110", "1110");
  auto pure3 = MakePure("1100", "1100");
  auto pure4 = MakePure("1100", "0000");
  EXPECT_THROW(MakeSum({0.2, 0.2}, {pure1, pure2}), std::runtime_error);
  EXPECT_NO_THROW(MakeSum({2, 5}, {pure3, pure4}));
  EXPECT_THROW(MakeSum({}, {}), std::runtime_error);
}

TEST(Factories, MakeProduct) {
  auto pure1 = MakePure("0011", "0000");
  auto pure2 = MakePure("0011", "0011");
  auto pure3 = MakePure("1100", "1100");
  auto pure4 = MakePure("1100", "0000");
  auto pure5 = MakePure("1010", "1010");
  auto pure6 = MakePure("1010", "0010");
  auto sum1 = MakeSum({5, 6}, {pure1, pure2});
  auto sum2 = MakeSum({7, 8}, {pure3, pure4});
  auto sum3 = MakeSum({9, 1}, {pure5, pure6});
  EXPECT_THROW(MakeProduct({sum1, sum3}), std::runtime_error);
  EXPECT_NO_THROW(MakeProduct({sum1, sum2}));
  EXPECT_THROW(MakeProduct({}), std::runtime_error);
}

TEST(Equality, Pure) {
  auto pure1 = MakePure("1111", "0000");
  auto pure2 = MakePure("1111", "0000");
  auto pure3 = MakePure("1110", "0000");
  auto pure4 = MakePure("1111", "1000");
  EXPECT_TRUE(Equals(pure1, pure1));
  EXPECT_TRUE(Equals(pure1, pure2));
  EXPECT_FALSE(Equals(pure1, pure3));
  EXPECT_FALSE(Equals(pure1, pure4));
}

TEST(Equality, Sum) {
  auto pure1 = MakePure("1111", "0000");
  auto pure2 = MakePure("1111", "1010");
  auto sum1 = MakeSum({complex{2.3, -0.75}, complex{1.2, 4.5}}, {pure1, pure2});
  auto sum2 = Clone(sum1);
  EXPECT_TRUE(Equals_slow(sum1, sum2));
  EXPECT_TRUE(Equals_slow(sum1, sum1));
  sum2 = MakeSum({complex{1.3, -1.75}, complex{1.0, 5.5}}, {pure1, pure2});
  EXPECT_FALSE(Equals_slow(sum1, sum2));
}

TEST(Equality, Literal_flat) {
  auto pure1 = MakePure("1111", "0000");
  auto pure2 = MakePure("1111", "0000");
  auto sum1 = MakeSum({complex{2.3, -0.75}, complex{1.2, 4.5}}, {pure1, pure2});
  EXPECT_TRUE(Equals_literal_flat(sum1, sum1));
}

TEST(Equality, Literal) {
  auto pure1 = MakePure("1111", "0000");
  auto pure2 = MakePure("1111", "1010");
  auto sum1 = MakeSum({1}, {pure1});
  auto sum2 = MakeSum({1}, {pure1});
  EXPECT_TRUE(Equals_literal(sum1, sum2));
  auto sum3 = MakeSum({2}, {pure1});
  EXPECT_FALSE(Equals_literal(sum1, sum3));
  auto sum4 = MakeSum({1, 2, 3}, {pure1, pure1, pure2});
  EXPECT_FALSE(Equals_literal(sum1, sum4));
  auto sum5 = MakeSum({1}, {pure2});
  EXPECT_FALSE(Equals_literal(sum1, sum5));

  std::random_device rd{};
  std::mt19937 gen{rd()};
  auto rand1 = RandomSumState(7, 7, 7, ~QSpace{0}, gen);
  auto rand2 = Clone(rand1);
  EXPECT_TRUE(Equals_literal(rand1, rand2));
}

TEST(FromString, Small) {
  auto pure1 = MakePure("1111", "0101");
  auto pure2 = MakePure("1111", "1010");
  auto sum1 = MakeSum({1.0}, {pure1});
  auto from_str = FromString("[(1.0) 1111 0101]");
  EXPECT_TRUE(Equals_literal(sum1, from_str));
  auto sum2 = MakeSum({2.4, 5.7}, {pure1, pure2});
  auto from_str2 = FromString("[(2.4) 1111 0101 (5.7) 1111 1010]");
  EXPECT_TRUE(Equals_literal(sum2, from_str2));
  auto pure3 = MakePure("110000", "010000");
  auto pure4 = MakePure("110000", "100000");
  auto sum3 = MakeSum({1.1, -1.0}, {pure3, pure4});
  auto prod1 = MakeProduct({sum2, sum3});
  auto pure5 = MakePure("111111", "010101");
  auto sum4 = MakeSum({-10, 3}, {pure5, prod1});
  auto from_str3 =
      FromString("[(-10) 111111 010101 (3) {[(2.4) 1111 0101 (5.7) 1111 1010] "
                 "[(1.1) 110000 010000 (1) 110000 100000]}]");
  auto from_str4 =
      FromString("[(-10) 111111 010101 (3) {[(2.4) 1111 0101 (5.7) 1111 1010] "
                 "[(1.1) 110000 010000 (-1) 110000 100000]}]");
  EXPECT_FALSE(Equals_literal(sum4, from_str3));
  EXPECT_TRUE(Equals_literal(sum4, from_str4));
}

TEST(Flatten, Small) {
  auto pure1 = MakePure("1111", "0101");
  auto pure2 = MakePure("1111", "1010");
  auto sum1 = MakeSum({1.0}, {pure1});
  auto flat1 = Clone(sum1);
  Flatten(flat1);
  auto flat1_from_str = FromString("[(1.0) 1111 0101]");
  EXPECT_TRUE(Equals_literal_flat(flat1, flat1_from_str));

  auto sum2 = MakeSum({2.4, 5.7}, {pure1, pure2});
  auto flat2 = Clone(sum2);
  Flatten(flat2);
  auto flat_from_str = FromString("[(2.4) 1111 0101 (5.7) 1111 1010]");
  EXPECT_TRUE(Equals_literal_flat(flat2, flat_from_str));

  auto pure3 = MakePure("110000", "010000");
  auto pure4 = MakePure("110000", "100000");
  auto sum3 = MakeSum({1.1, -1.0}, {pure3, pure4});
  auto prod1 = MakeProduct({sum2, sum3});
  auto pure5 = MakePure("111111", "010101");
  auto sum4 = MakeSum({-10, 3}, {pure5, prod1});

  auto flat4 = Clone(sum4);
  Flatten(flat4);

  auto flat4_from_str =
      FromString("[(-2.08) 111111 010101 (-7.2) 111111 100101 "
                 "(18.81) 111111 011010 (-17.1) 111111 101010]");

  EXPECT_TRUE(Equals_literal_flat(flat4, flat4_from_str));
}

TEST(Flatten, ComplexCoefficients) {
  // Subspace 1: the first two qubits
  auto pure1 = MakePure("1100", "0100");

  // Subspace 2: the last two qubits (disjoint from pure1)
  auto pure2 = MakePure("0011", "0010");

  // sum1 = (1 + 2i) * pure1
  auto sum1 = MakeSum({{1.0, 2.0}}, {pure1});
  // sum2 = (0 - 1i) * pure2
  auto sum2 = MakeSum({{0.0, -1.0}}, {pure2});

  // Now valid! The spaces "1100" and "0011" are disjoint.
  auto prod = MakeProduct({sum1, sum2});

  auto root_sum = MakeSum({1.0}, {prod});
  auto flat = Clone(root_sum);
  Flatten(flat);

  // Math: 1.0 * (1 + 2i) * (0 - 1i) = 2 - i
  // Tensor product of spaces "1100" and "0011" -> "1111"
  // Tensor product of bits "0100" and "0010" -> "0110"
  auto expected = FromString("[(2.0,-1.0) 1111 0110]");

  EXPECT_TRUE(Equals_literal_flat(flat, expected));
}

TEST(Flatten, TermCancellation) {
  // Both pure states share the exact same subspace "111"
  auto pure1 = MakePure("111", "010");
  auto pure2 = MakePure("111", "101");

  // Valid: All states in the sum belong to subspace "111"
  auto root_sum = MakeSum({5.0, 2.0, -5.0, 3.0}, {pure1, pure2, pure1, pure2});

  auto flat = Clone(root_sum);
  Flatten(flat);

  // pure1 terms perfectly cancel, pure2 terms accumulate to 5.0
  auto expected = FromString("[ (0.0) 111 010 (5.0) 111 101 ]");

  EXPECT_TRUE(Equals_literal_flat(flat, expected));
}

TEST(Flatten, DeepNesting) {
  // Three disjoint subspaces of a 6-bit system
  auto pure1 = MakePure("110000", "010000"); // Qubits 0, 1
  auto pure2 = MakePure("001100", "001000"); // Qubits 2, 3
  auto pure3 = MakePure("000011", "000001"); // Qubits 4, 5

  // Level 1
  auto inner_sum = MakeSum({4.0}, {pure1});

  // Level 2: pure2 (001100) x pure1 (110000) -> 111100
  auto middle_prod = MakeProduct({MakeSum({3.0}, {pure2}), inner_sum});
  auto middle_sum = MakeSum({1.0}, {middle_prod});

  // Level 3: pure3 (000011) x middle (111100) -> 111111
  auto outer_prod = MakeProduct({MakeSum({2.0}, {pure3}), middle_sum});
  auto root_sum = MakeSum({1.0}, {outer_prod});

  auto flat = Clone(root_sum);
  Flatten(flat);

  // Math: 1.0 * (2.0 * (3.0 * 4.0)) = 24.0
  // Bits combined: 010000 | 001000 | 000001 = 011001
  auto expected = FromString("[ (24.0) 111111 011001 ]");

  EXPECT_TRUE(Equals_literal_flat(flat, expected));
}

TEST(FromString, Random) {
  std::random_device rd{};
  std::mt19937 gen{rd()};
  auto rand1 = RandomSumState(7, 7, 7, ~QSpace{0}, gen);
  std::string str = Stringify(rand1);
  auto clone = FromString(str);
  std::string strcpy = Stringify(clone);
  EXPECT_EQ(str, strcpy);
  EXPECT_TRUE(Equals_literal(rand1, clone));
}

TEST(Validate, Pure_Support) {
  auto pure1 = MakePure("1111", "0000");
  auto pure2 = MakePure("0000", "0000");
  auto pure3 = MakePure("0011", "0110");
  EXPECT_TRUE(Validate(pure1, ValidationArgs{}));
  EXPECT_TRUE(Validate(pure2, ValidationArgs{}));
  EXPECT_FALSE(Validate(pure3, ValidationArgs{.log_to_stdout = false}));
}

TEST(Validate, Single_Sum_States) {
  auto pure1 = MakePure("001111", "000000");
  auto sum1 = MakeSum({complex{0.5}}, {pure1});
  auto prod1 = MakeProduct({sum1});
  EXPECT_FALSE(Validate(prod1, ValidationArgs{.log_to_stdout = false}));
  auto pure2 = MakePure("110000", "110000");
  auto sum2 = MakeSum({complex{1.5}}, {pure2});
  auto prod2 = MakeProduct({sum1, sum2});
  EXPECT_TRUE(Validate(prod2, ValidationArgs{}));
}

TEST(Validate, Product_Subspaces) {
  auto pure1 = MakePure("001111", "000000");
  auto pure2 = MakePure("110000", "110000");
  auto sum1 = MakeSum({complex{0.5}}, {pure1});
  auto sum2 = MakeSum({complex{1.5}}, {pure2});
  auto prod2 = MakeProduct({sum1, sum2});
  EXPECT_TRUE(Validate(prod2, ValidationArgs{}));
  prod2->states[0]->space = QSpace{"111111"};
  EXPECT_FALSE(Validate(prod2, ValidationArgs{.log_to_stdout = false}));
}

TEST(Validate, Single_Product_States) {
  // single pure state, okay
  auto pure1 = MakePure("001111", "000000");
  auto sum1 = MakeSum({complex{0.5}}, {pure1});
  EXPECT_TRUE(Validate(sum1, ValidationArgs{}));
  // single pure state, okay
  auto pure2 = MakePure("110000", "110000");
  auto sum2 = MakeSum({complex{2}}, {pure2});
  EXPECT_TRUE(Validate(sum2, ValidationArgs{}));
  // single product, bad
  auto prod1 = MakeProduct({sum1, sum2});
  auto sum3 = MakeSum({complex{1}}, {prod1});
  EXPECT_FALSE(Validate(sum3, ValidationArgs{.log_to_stdout = false}));
  // two products, okay
  auto sum4 = MakeSum({complex{1}, complex{2}}, {prod1, prod1});
  EXPECT_TRUE(Validate(sum4, ValidationArgs{}));
}

TEST(Validate, Sum_Subspaces) {
  auto pure1 = MakePure("1111", "1111");
  auto pure2 = MakePure("1111", "0000");
  auto sum1 = MakeSum({complex{1}, complex{2}}, {pure1, pure2});
  EXPECT_TRUE(Validate(sum1, ValidationArgs{}));
  pure1->space = QSpace{"11111"};
  EXPECT_FALSE(Validate(sum1, ValidationArgs{.log_to_stdout = false}));
}

TEST(Validate, Sum_List_Sizes) {
  auto pure1 = MakePure("1111", "1111");
  auto pure2 = MakePure("1111", "0000");
  auto sum1 = MakeSum({complex{1}, complex{2}}, {pure1, pure2});
  EXPECT_TRUE(Validate(sum1, ValidationArgs{}));
  sum1->coeffs.pop_back();
  EXPECT_FALSE(Validate(sum1, ValidationArgs{.log_to_stdout = false}));
  sum1->states.pop_back();
  EXPECT_TRUE(Validate(sum1, ValidationArgs{}));
}

TEST(Validate, Ketbra_Subspaces) {
  auto pure1 = MakePure("01111", "01111");
  auto pure2 = MakePure("10000", "10000");
  KetBra kb{.coeff = complex{1.0}, .ket = pure1, .bra = pure2};
  EXPECT_TRUE(Validate(kb, ValidationArgs{}));
  auto pure3 = MakePure("01100", "01100");
  kb.bra = pure3;
  EXPECT_FALSE(Validate(kb, ValidationArgs{.log_to_stdout = false}));
}

TEST(Validate, Skewop_Redundant_Constants) {
  // todo
}

TEST(Validate, Skewop_Redundant_Pures) {
  // todo
}

TEST(Validate, PauliOp) {
  PauliOperator op1{
      .x = BitString{"1000"}, .y = BitString{"0110"}, .z = BitString{"0001"}};
  EXPECT_TRUE(Validate(op1, CHECK_ALL));
  PauliOperator op2{
      .x = BitString{"1100"}, .y = BitString{"0110"}, .z = BitString{"0001"}};
  EXPECT_FALSE(Validate(op2, CHECK_ALL_QUIET));
}

TEST(Validate, Hamiltonian) {
  std::vector<double> coeffs{1, 2};
  std::vector<PauliOperator> ops{PauliOperator{
      .x = BitString{"0000"}, .y = BitString{"0000"}, .z = BitString{"0000"}}};
  PauliHamiltonian h1{coeffs, ops, ONES};
  EXPECT_FALSE(Validate(h1, CHECK_ALL_QUIET));
  ops.push_back(PauliOperator{
      .x = BitString{"1111"}, .y = BitString{"1111"}, .z = BitString{"1111"}});
  PauliHamiltonian h2{coeffs, ops, ONES};
  EXPECT_FALSE(Validate(h2, CHECK_ALL_QUIET));
  ops.pop_back();
  ops.push_back(PauliOperator{
      .x = BitString{"0000"}, .y = BitString{"0001"}, .z = BitString{"1110"}});
  PauliHamiltonian h3{coeffs, ops, ONES};
  EXPECT_TRUE(Validate(h3, CHECK_ALL));
}

// We know this is broken, but we should just use Simplify instead
// TEST(RemoveSingles, BasicSum) {
//   auto pure1 = MakePure("1111", "1111");
//   auto sum1 = MakeSum({1}, {pure1});
//   auto prod1 = MakeProduct({sum1});
//   auto sum2 = MakeSum({1}, {prod1});
//   Print(sum2);
//   EXPECT_FALSE(Validate(sum2, ValidationArgs{.log_to_stdout = false}));
//   RemoveSingles(sum2);
//   Print(sum2);
//   EXPECT_TRUE(Validate(sum2, ValidationArgs{}));
// }

TEST(Simplify, Redundant_Pures) {
  auto pure1 = MakePure("00001111", "00001111");
  auto pure2 = MakePure("00001111", "00001111");
  auto sum1 = MakeSum({2, 3}, {pure1, pure2});
  EXPECT_FALSE(Validate(sum1, ValidationArgs{.log_to_stdout = false}));
  auto sum1_simple = Clone(sum1);
  Simplify(sum1_simple);
  EXPECT_TRUE(Validate(sum1_simple, CHECK_ALL));
  EXPECT_TRUE(sum1_simple->coeffs.size() == 1);
  EXPECT_TRUE(Equals_slow(sum1_simple, sum1));
}

TEST(Simplify, SingleStates) {
  auto pure1 = MakePure("1111", "1111");
  auto sum1 = MakeSum({2}, {pure1});
  auto prod1 = MakeProduct({sum1});
  auto sum2 = MakeSum({3}, {prod1});
  auto prod2 = MakeProduct({sum2});
  auto sum3 = MakeSum({4}, {prod2});
  EXPECT_FALSE(Validate(sum3, ValidationArgs{.log_to_stdout = false}));
  Simplify(sum3);
  EXPECT_TRUE(Validate(sum3, ValidationArgs{}));
}

TEST(Simplify, Sum) {
  auto pure1 = MakePure("00001111", "00001111");
  auto pure2 = MakePure("00001111", "00001111");
  auto pure3 = MakePure("11110000", "11110000");
  auto pure4 = MakePure("11110000", "11110000");
  auto pure5 = MakePure("00000000", "00000000");
  auto sum1 = MakeSum({complex{2.1}, complex{3.2}}, {pure1, pure2});
  auto sum2 = MakeSum({complex{0.1}, complex{-3.2, .1}}, {pure3, pure4});
  auto sum3 = MakeSum({complex{2, 3}}, {pure5});
  auto prod1 = MakeProduct({sum1, sum2, sum3});
  auto root = MakeSum({complex{1.0, 0.0}}, {prod1});
  EXPECT_FALSE(Validate(root, ValidationArgs{.log_to_stdout = false}));
  auto root_simple = Clone(root);
  Simplify(root_simple);
  EXPECT_TRUE(Validate(root_simple, ValidationArgs{}));
  EXPECT_TRUE(Equals_slow(root, root_simple));
}

TEST(Simplify, BigTree) {
  std::random_device rd{};
  std::mt19937 gen(rd());
  auto rand1 = RandomSumState(7, 7, 7, ~QSpace{0}, gen);
  auto simp1 = Clone(rand1);
  Simplify(simp1);
  EXPECT_TRUE(Validate(simp1, CHECK_ALL));
}

TEST(Inner, Slow) {
  auto pure1 = MakePure("00001111", "00001111");
  auto pure2 = MakePure("00001111", "00000111");
  auto sum1 = MakeSum({0.4, 10.1}, {pure1, pure2});
  auto sum2 = MakeSum({0.4, 10.1}, {pure1, pure2});
  EXPECT_EQ(Inner_slow(sum1, sum2), 0.4 * 0.4 + 10.1 * 10.1);
  auto sum3 = MakeSum({0.4, 10.1}, {pure1, pure1});
  auto sum4 = MakeSum({0.4, 10.1}, {pure1, pure1});
  EXPECT_EQ(Inner_slow(sum3, sum4).real(), (0.4 + 10.1) * (0.4 + 10.1));
}

TEST(Norm, HasFinitePositiveNorm) {
  auto pure = MakePure("1111", "0101");

  auto positive = MakeSum({complex{2.0, 1.0}}, {pure});
  EXPECT_TRUE(HasFinitePositiveNorm(positive));

  auto zero = MakeSum({complex{0.0}}, {pure});
  EXPECT_FALSE(HasFinitePositiveNorm(zero));

  auto cancellation = MakeSum({complex{1.0}, complex{-1.0}}, {pure, pure});
  EXPECT_FALSE(HasFinitePositiveNorm(cancellation));

  auto nonfinite = MakeSum(
      {complex{std::numeric_limits<double>::infinity()}}, {pure});
  EXPECT_FALSE(HasFinitePositiveNorm(nonfinite));
}

namespace {
void CheckCoefficientScaling(double environment_coefficient, double basis_scale) {
  // A unit bypass |10> and a small variable contribution on |00>, |01>.
  // The latter can still improve the energy by using large local coefficients.
  ptr_variant second_basis = MakePure(1UL, 1UL);
  if (basis_scale != 1.) {
    auto scalar = MakeSum({basis_scale}, {MakePure(0UL, 0UL)});
    auto one = MakeSum({1.}, {MakePure(1UL, 1UL)});
    second_basis = MakeProduct({scalar, one});
  }
  auto local = MakeSum({1., 1.}, {MakePure(1UL, 0UL), second_basis});
  auto environment = MakeSum({1.}, {MakePure(2UL, 0UL)});
  auto product = MakeProduct({local, environment});
  auto root = MakeSum({1., environment_coefficient},
                      {MakePure(3UL, 2UL), product});
  const PauliHamiltonian h{{1., 6e-4, 8e-4},
                          {{{}, {}, QSpace{2}},
                           {QSpace{2}, {}, {}},
                           {{}, QSpace{2}, {}}},
                          QSpace{2}};
  ASSERT_TRUE(Validate(root, CHECK_ALL_QUIET));
  const double before = ExpectedValue_dense(h, root);
  double energy = 0.;
  ASSERT_NO_THROW(energy = OptimizeCoefficients_local(h, root, local));
  EXPECT_TRUE(std::isfinite(energy));
  EXPECT_LT(energy, before - 1e-8);
  // The accessible |00>, |10> block has eigenvalues +/-sqrt(1 + 1e-6).
  EXPECT_NEAR(energy, -std::sqrt(1. + 1e-6), 1e-11);
  EXPECT_NEAR(energy, ExpectedValue_dense(h, root), 1e-11);
  EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));
  EXPECT_TRUE(HasFinitePositiveNorm(root));
  Normalize(root);
  EXPECT_NEAR(Norm(root), 1., 1e-12);
}
} // namespace

TEST(CoefficientOptimization, OrdinaryEnvironment) {
  CheckCoefficientScaling(1., 1.);
  CheckCoefficientScaling(1e-50, 1.);
}

TEST(CoefficientOptimization, SubnormalEnvironment) {
  // env_norm = 1e-310: inverse square roots are finite, their product overflows.
  CheckCoefficientScaling(1e-155, 1.);
}

TEST(CoefficientOptimization, MixedBasisScales) {
  // The two variable basis diagonals differ by about 300 orders of magnitude.
  CheckCoefficientScaling(1e-155, 1e150);
}

TEST(CoefficientOptimization, SweepBalancesSharedDagAndExtremeEntryGauge) {
  auto a = MakeSum({1e200, complex{0., .5e200}},
                   {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  auto b = MakeSum({1e-200, .3e-200},
                   {MakePure(2UL, 0UL), MakePure(2UL, 2UL)});
  auto product = MakeProduct({a, b});
  auto root = MakeSum({1., .5}, {product, product});
  const auto original_root = root;
  const PauliHamiltonian h{{1., .3},
                          {{{}, {}, QSpace{1}}, {QSpace{2}, {}, {}}}, QSpace{3}};
  const double before = ExpectedValue_dense(h, root);
  CoefficientOptimizationStats stats;
  stats.local_updates = 999;
  const double energy = OptimizeCoefficients(h, root, &stats);
  EXPECT_EQ(root, original_root);
  EXPECT_EQ(std::get<std::shared_ptr<ProductState>>(root->states[0]), product);
  EXPECT_EQ(std::get<std::shared_ptr<ProductState>>(root->states[1]), product);
  EXPECT_EQ(product->states[0], a);
  EXPECT_EQ(product->states[1], b);
  EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));
  EXPECT_LT(energy, before);
  EXPECT_NEAR(energy, -1.3, 1e-11);
  EXPECT_NEAR(energy, ExpectedValue_dense(h, root), 1e-12);
  EXPECT_NEAR(Norm(root), 1., 1e-12);
  EXPECT_NEAR(Norm(a), 1., 1e-12);
  EXPECT_NEAR(Norm(b), 1., 1e-12);
  EXPECT_GT(stats.sweeps, 0uz);
  EXPECT_EQ(stats.local_updates, 3 * stats.sweeps);
  EXPECT_EQ(stats.internal_normalizations, 1 + stats.local_updates);
  EXPECT_EQ(stats.zero_environment_updates, 0uz);
  ASSERT_TRUE(stats.min_positive_environment_norm);
  EXPECT_GT(*stats.min_positive_environment_norm, 0.);
}

TEST(CoefficientOptimization, NumericalFailureContextAndFatalConfiguration) {
  auto root = MakeSum({complex{1., std::numeric_limits<double>::denorm_min()}, .5},
                      {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  const auto before = Stringify(root);
  const PauliHamiltonian h{{1.}, {{{}, {}, QSpace{1}}}, QSpace{1}};
  CoefficientOptimizationStats stats;
  try {
    OptimizeCoefficients(h, root, &stats);
    FAIL() << "expected a numerical failure";
  } catch (const NumericalFailure &error) {
    EXPECT_EQ(error.stage, "entry_normalization");
    EXPECT_FALSE(error.sweep);
    EXPECT_FALSE(error.node);
    EXPECT_EQ(stats.local_updates, 0uz);
    EXPECT_EQ(stats.internal_normalizations, 0uz);
  }
  EXPECT_EQ(Stringify(root), before);
  const PauliHamiltonian invalid{{1.}, {{{}, {}, QSpace{2}}}, QSpace{2}};
  EXPECT_THROW(OptimizeCoefficients(invalid, root), std::invalid_argument);
}

TEST(CoefficientOptimization, LocalNumericalFailureCarriesSweepAndNode) {
  // Each Hamiltonian coefficient is finite and the initial expectation is
  // zero, but the local matrix diagonal 1e308 + 1e308 is not representable.
  auto root = MakeSum({1., 1.}, {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  const PauliHamiltonian h{{1e308, 1e308},
                          {{{}, {}, QSpace{1}}, {{}, {}, QSpace{1}}}, QSpace{1}};
  ASSERT_DOUBLE_EQ(ExpectedValue(h, root), 0.);
  CoefficientOptimizationStats stats;
  try {
    OptimizeCoefficients(h, root, &stats);
    FAIL() << "expected an unrepresentable local Hamiltonian";
  } catch (const NumericalFailure &error) {
    EXPECT_EQ(error.stage, "local_update");
    EXPECT_EQ(error.sweep, 0uz);
    EXPECT_EQ(error.node, 0uz);
    EXPECT_EQ(stats.sweeps, 1uz);
    EXPECT_EQ(stats.local_updates, 1uz);
    EXPECT_EQ(stats.internal_normalizations, 1uz);
  }
}

namespace {
struct NormalizationSnapshot {
  std::shared_ptr<SumState> root;
  std::vector<std::shared_ptr<SumState>> sums;
  std::vector<std::shared_ptr<ProductState>> products;
  std::vector<std::shared_ptr<PureState>> pures;
  std::vector<std::vector<ptr_variant>> sum_edges;
  std::vector<std::vector<std::shared_ptr<SumState>>> product_edges;
  std::vector<std::vector<complex>> coefficients;

  explicit NormalizationSnapshot(const std::shared_ptr<SumState> &state)
      : root(state), sums(CollectSums(state)), products(CollectProducts(state)),
        pures(CollectPures(state)) {
    for (const auto &sum : sums) {
      sum_edges.push_back(sum->states);
      coefficients.push_back(sum->coeffs);
    }
    for (const auto &product : products)
      product_edges.push_back(product->states);
  }

  void CheckTopology(const std::shared_ptr<SumState> &state) const {
    EXPECT_EQ(root, state);
    EXPECT_EQ(sums, CollectSums(state));
    EXPECT_EQ(products, CollectProducts(state));
    EXPECT_EQ(pures, CollectPures(state));
    for (size_t i = 0; i < sums.size(); ++i)
      EXPECT_EQ(sum_edges[i], sums[i]->states);
    for (size_t i = 0; i < products.size(); ++i)
      EXPECT_EQ(product_edges[i], products[i]->states);
  }

  void CheckUnchanged(const std::shared_ptr<SumState> &state) const {
    CheckTopology(state);
    for (size_t i = 0; i < sums.size(); ++i)
      EXPECT_EQ(coefficients[i], sums[i]->coeffs);
  }
};

void CheckNormalizedVector(std::shared_ptr<SumState> root) {
  const NormalizationSnapshot topology(root);
  const auto reference = Clone(root);
  const double original_norm = Norm(reference);
  const PauliHamiltonian h{{.7, -.4, .2},
                          {{QSpace{1}, {}, {}},
                           {{}, QSpace{2}, {}},
                           {{}, {}, QSpace{1}}},
                          QSpace{3}};
  ASSERT_NO_THROW(NormalizeInternal(root));
  topology.CheckTopology(root);
  auto checks = CHECK_CORRECTNESS_ONLY;
  checks.log_to_stdout = checks.log_state_on_error = false;
  ASSERT_TRUE(Validate(root, checks));
  for (const auto &sum : CollectSums(root)) {
    if (sum != root && Norm(sum) != 0.) {
      EXPECT_NEAR(Norm(sum), 1., 2e-12);
    }
  }
  for (unsigned long bits = 0; bits <= root->space.to_ulong(); ++bits) {
    if ((QSpace{bits} & ~root->space).any())
      continue;
    EXPECT_NEAR(std::abs(Amplitude(root, BitString{bits}) -
                         Amplitude(reference, BitString{bits})), 0., 2e-11);
  }
  EXPECT_NEAR(Norm(root), original_norm, 2e-11);
  EXPECT_NEAR(std::abs(Overlap(reference, root) - complex{original_norm}),
              0., 2e-11);
  EXPECT_NEAR(ExpectedValue(h, root), ExpectedValue_dense(h, reference), 2e-12);

  const NormalizationSnapshot once(root);
  ASSERT_NO_THROW(NormalizeInternal(root));
  once.CheckTopology(root);
  for (size_t i = 0; i < once.sums.size(); ++i)
    for (size_t j = 0; j < once.coefficients[i].size(); ++j)
      EXPECT_NEAR(std::abs(once.coefficients[i][j] -
                           once.sums[i]->coeffs[j]), 0., 2e-12);
}
} // namespace

TEST(InternalNormalization, ComplexTreeAndScalarFactor) {
  auto a = MakeSum({complex{2., 1.}, complex{-.5, .7}},
                   {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  auto b = MakeSum({complex{-.2, 1.3}, .4},
                   {MakePure(2UL, 0UL), MakePure(2UL, 2UL)});
  auto scalar = MakeSum({complex{0., -3.}}, {MakePure(0UL, 0UL)});
  auto root = MakeSum({complex{.2, -.6}, complex{-.3, .1}},
                      {MakeProduct({a, b, scalar}), MakePure(3UL, 3UL)});
  ASSERT_TRUE(Validate(root, CHECK_ALL_QUIET));
  CheckNormalizedVector(root);
}

TEST(InternalNormalization, SharedSumsAndProductsAtDifferentDepths) {
  auto shared = MakeSum({complex{.6, .8}, -2.},
                        {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  auto b = MakeSum({3., complex{0., 2.}},
                   {MakePure(2UL, 0UL), MakePure(2UL, 2UL)});
  auto product = MakeProduct({shared, b});
  auto nested = MakeSum({complex{.2, .1}, -.3},
                        {product, MakePure(3UL, 0UL)});
  auto c = MakeSum({.5}, {MakePure(4UL, 0UL)});
  auto d = MakeSum({2.}, {MakePure(6UL, 6UL)});
  auto root = MakeSum({.4, complex{.1, .2}, -.7},
                      {MakeProduct({nested, c}), MakeProduct({shared, d}),
                       MakeProduct({MakeSum({.8, .1},
                                            {product, MakePure(3UL, 3UL)}), c})});
  ASSERT_TRUE(Validate(root, CHECK_ALL_QUIET));
  CheckNormalizedVector(root);
}

TEST(InternalNormalization, ProductScalesOutsideDoubleRange) {
  for (const double factor : {1e200, 1e-200}) {
    const double compensation = factor > 1. ? 1e-300 : 1e300;
    const double expected = factor > 1. ? 1e100 : 1e-100;
    auto a = MakeSum({complex{0., factor}}, {MakePure(1UL, 0UL)});
    auto b = MakeSum({factor}, {MakePure(2UL, 0UL)});
    auto root = MakeSum({compensation, 0.},
                        {MakeProduct({a, b}), MakePure(3UL, 3UL)});
    const NormalizationSnapshot before(root);
    ASSERT_NO_THROW(NormalizeInternal(root));
    before.CheckTopology(root);
    EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));
    EXPECT_NEAR(Norm(a), 1., 1e-14);
    EXPECT_NEAR(Norm(b), 1., 1e-14);
    const auto amplitude = Amplitude(root, BitString{});
    EXPECT_EQ(amplitude.real(), 0.);
    EXPECT_NEAR(amplitude.imag() / expected, 1., 1e-14);
  }
}

TEST(InternalNormalization, CompensatingProductFactorsAndSubnormalComponents) {
  // Neither the product's intermediate scale nor the raw complex magnitude
  // need fit in a double. Root amplitude is exactly the original 1 + i.
  auto a = MakeSum({1e300}, {MakePure(1UL, 0UL)});
  auto b = MakeSum({1e300}, {MakePure(2UL, 0UL)});
  auto c = MakeSum({1e-300}, {MakePure(4UL, 0UL)});
  auto d = MakeSum({1e-300}, {MakePure(8UL, 0UL)});
  auto root = MakeSum({complex{1., 1.}, 0.},
                      {MakeProduct({a, b, c, d}), MakePure(15UL, 15UL)});
  ASSERT_NO_THROW(NormalizeInternal(root));
  EXPECT_NEAR(std::abs(Amplitude(root, BitString{}) - complex{1., 1.}), 0., 1e-14);
  EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));

  const double tiny = std::numeric_limits<double>::denorm_min();
  auto scalar = MakeSum({complex{tiny, tiny}}, {MakePure(0UL, 0UL)});
  auto basis = MakeSum({1.}, {MakePure(1UL, 0UL)});
  auto subnormal = MakeSum({1e300, 0.},
                           {MakeProduct({scalar, basis}), MakePure(1UL, 1UL)});
  ASSERT_NO_THROW(NormalizeInternal(subnormal));
  EXPECT_NEAR(Norm(scalar), 1., 1e-14);
  EXPECT_NEAR(Amplitude(subnormal, BitString{}).real() / (tiny * 1e300), 1., 1e-14);
  EXPECT_NEAR(Amplitude(subnormal, BitString{}).imag() / (tiny * 1e300), 1., 1e-14);
  EXPECT_TRUE(Validate(subnormal, CHECK_ALL_QUIET));
}

TEST(InternalNormalization, ComplexMagnitudeAboveDoubleRange) {
  // Components are finite even though abs(huge) and its physical norm are not
  // representable doubles. The positive removed scale must stay extended.
  const complex huge{1.6e308, -1.6e308};
  auto a = MakeSum({huge}, {MakePure(1UL, 0UL)});
  auto b = MakeSum({1.}, {MakePure(2UL, 0UL)});
  auto root = MakeSum({1e-308, .5},
                      {MakeProduct({a, b}), MakePure(3UL, 3UL)});
  const NormalizationSnapshot before(root);
  ASSERT_NO_THROW(NormalizeInternal(root));
  before.CheckTopology(root);
  EXPECT_NEAR(Norm(a), 1., 1e-14);
  EXPECT_NEAR(std::abs(Amplitude(root, BitString{}) - complex{1.6, -1.6}),
              0., 1e-14);
  EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));
}

TEST(InternalNormalization, RootScaleAndPhaseAreRetained) {
  for (const double magnitude : {1e-300, 7., 1e300}) {
    auto root = MakeSum({complex{magnitude, -magnitude}, magnitude},
                        {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
    const NormalizationSnapshot before(root);
    ASSERT_NO_THROW(NormalizeInternal(root));
    before.CheckUnchanged(root);
    EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));
  }
}

TEST(InternalNormalization, StructurallyZeroBranchesAndRoot) {
  auto zero = MakeSum({0.}, {MakePure(1UL, 0UL)});
  auto other = MakeSum({2.}, {MakePure(2UL, 0UL)});
  auto root = MakeSum({3., complex{1., 2.}},
                      {MakeProduct({zero, other}), MakePure(3UL, 3UL)});
  CheckNormalizedVector(root);
  EXPECT_EQ(root->coeffs[0], complex{});
  EXPECT_EQ(zero->coeffs[0], complex{});
  auto all_zero = MakeSum({0., 0.},
                          {MakeProduct({zero, other}), MakePure(3UL, 3UL)});
  const NormalizationSnapshot before(all_zero);
  ASSERT_NO_THROW(NormalizeInternal(all_zero));
  before.CheckTopology(all_zero);
  EXPECT_EQ(Norm(all_zero), 0.);
  EXPECT_TRUE(Validate(all_zero, CHECK_ALL_QUIET));
}

TEST(InternalNormalization, ResolvedInterference) {
  auto positive = MakeSum({1.}, {MakePure(1UL, 0UL)});
  auto negative = MakeSum({-1.}, {MakePure(1UL, 0UL)});
  // Distinct, overlapping product terms: norm is not coefficient length.
  auto scalar = MakeSum({1.}, {MakePure(0UL, 0UL)});
  auto interfering = MakeSum({1., .99},
                             {MakeProduct({positive, scalar}),
                              MakeProduct({negative, scalar})});
  auto b = MakeSum({2.}, {MakePure(2UL, 0UL)});
  auto root = MakeSum({.5, 1.},
                      {MakeProduct({interfering, b}), MakePure(3UL, 3UL)});
  CheckNormalizedVector(root);
}

TEST(InternalNormalization, CancellationFailureRollsBackAllNodes) {
  auto first = MakeSum({3.}, {MakePure(1UL, 0UL)});
  auto pure = MakePure(2UL, 0UL);
  for (const double residual : {0., 1e-9}) {
    auto unresolved = MakeSum({1., -1. + residual}, {pure, pure});
    auto root = MakeSum({1., 1.},
                        {MakeProduct({first, unresolved}), MakePure(3UL, 3UL)});
    const NormalizationSnapshot before(root);
    EXPECT_THROW(NormalizeInternal(root), std::domain_error);
    before.CheckUnchanged(root);
    EXPECT_EQ(first->coeffs[0], complex{3.});
  }
}

TEST(InternalNormalization, StorageFailuresRollBackAllNodes) {
  for (const double factor : {1e300, 1e-300}) {
    auto a = MakeSum({factor}, {MakePure(1UL, 0UL)});
    auto b = MakeSum({factor}, {MakePure(2UL, 0UL)});
    // Absorbing this product at the root cannot be represented.
    auto root = MakeSum({1., 1.},
                        {MakeProduct({a, b}), MakePure(3UL, 3UL)});
    const NormalizationSnapshot before(root);
    EXPECT_THROW(NormalizeInternal(root), std::domain_error);
    before.CheckUnchanged(root);
  }
  auto a = MakeSum({2.}, {MakePure(1UL, 0UL)});
  auto b = MakeSum({1.}, {MakePure(2UL, 0UL)});
  auto root = MakeSum({complex{std::numeric_limits<double>::infinity()}, 1.},
                      {MakeProduct({a, b}), MakePure(3UL, 3UL)});
  const NormalizationSnapshot before(root);
  EXPECT_THROW(NormalizeInternal(root), std::domain_error);
  before.CheckUnchanged(root);
  EXPECT_THROW(NormalizeInternal({}), std::invalid_argument);
}

TEST(InternalNormalization, TinyComponentIsNeverSilentlyErased) {
  auto a = MakeSum({2.}, {MakePure(1UL, 0UL)});
  const complex coefficient{1., std::numeric_limits<double>::denorm_min()};
  auto b = MakeSum({coefficient, .5},
                   {MakePure(2UL, 0UL), MakePure(2UL, 2UL)});
  auto root = MakeSum({1., 1.},
                      {MakeProduct({a, b}), MakePure(3UL, 3UL)});
  const NormalizationSnapshot before(root);
  EXPECT_THROW(NormalizeInternal(root), std::domain_error);
  before.CheckUnchanged(root);
}

namespace {
void CheckPrunedVector(const std::shared_ptr<SumState> &actual,
                       const std::shared_ptr<SumState> &expected) {
  auto checks = CHECK_CORRECTNESS_ONLY;
  checks.log_to_stdout = checks.log_state_on_error = false;
  ASSERT_TRUE(Validate(actual, checks));
  ASSERT_EQ(actual->space, expected->space);
  double dense_norm = 0.;
  for (unsigned long bits = 0; bits <= actual->space.to_ulong(); ++bits) {
    if ((QSpace{bits} & ~actual->space).any())
      continue;
    const auto reference = Amplitude(expected, BitString{bits});
    EXPECT_NEAR(std::abs(Amplitude(actual, BitString{bits}) - reference),
                0., 2e-12 * std::max(1., std::abs(reference)));
    dense_norm += std::norm(reference);
  }
  if (dense_norm == 0.) {
    EXPECT_NEAR(Norm(actual), 0., 1e-12);
    return;
  }
  // Retained coefficients keep their original gauge. Balance copies before
  // testing contractions so extreme-gauge fixtures don't test raw Norm's range.
  auto balanced = Clone(actual);
  auto reference = Clone(expected);
  ASSERT_NO_THROW(NormalizeInternal(balanced));
  ASSERT_NO_THROW(NormalizeInternal(reference));
  EXPECT_NEAR(Norm(balanced), dense_norm, 2e-12 * dense_norm);
  EXPECT_NEAR(std::abs(Overlap(reference, balanced) - complex{dense_norm}),
              0., 2e-12 * dense_norm);
  const PauliHamiltonian h{{.7, -.2, .3},
                          {{QSpace{1}, {}, {}}, {{}, QSpace{1}, {}},
                           {{}, {}, QSpace{1}}}, QSpace{1}};
  EXPECT_NEAR(ExpectedValue(h, balanced), ExpectedValue_dense(h, reference), 2e-12);
}
} // namespace

TEST(RelativePruning, ComplexTermsAndUnnormalizedRoot) {
  auto main = MakePure(3UL, 0UL);
  auto weak = MakePure(3UL, 3UL);
  auto root = MakeSum({complex{3., 4.}, complex{.3, .4}, 0.},
                      {main, weak, MakePure(3UL, 1UL)});
  const auto original = Clone(root);
  ASSERT_NO_THROW(PruneRelative(root, .1));
  ASSERT_EQ(root->states.size(), 1);
  EXPECT_EQ(std::get<std::shared_ptr<PureState>>(root->states[0]), main);
  EXPECT_EQ(root->coeffs[0], (complex{3., 4.}));
  EXPECT_DOUBLE_EQ(Norm(root), 25.); // No implicit root normalization.
  EXPECT_DOUBLE_EQ(std::norm(Amplitude(original, BitString{3}) -
                              Amplitude(root, BitString{3})), .25);
  EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));
  CheckPrunedVector(root, MakeSum({complex{3., 4.}}, {main}));
}

TEST(RelativePruning, ReciprocalScalesAndLegacyDifference) {
  for (const double scale : {1., 1e200, 1e-200}) {
    auto a = MakeSum({scale, .05 * scale},
                     {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
    auto b = MakeSum({1.}, {MakePure(2UL, 0UL)});
    auto product = MakeProduct({a, b});
    auto root = MakeSum({1. / scale, .01},
                        {product, MakePure(3UL, 3UL)});
    auto legacy = Clone(root);
    ASSERT_NO_THROW(PruneRelative(root, .1));
    ASSERT_EQ(root->states.size(), 1);
    EXPECT_EQ(std::get<std::shared_ptr<ProductState>>(root->states[0]), product);
    EXPECT_EQ(root->coeffs[0], complex{1. / scale});
    ASSERT_EQ(a->coeffs.size(), 1);
    EXPECT_EQ(a->coeffs[0], complex{scale});
    CheckPrunedVector(root, MakeSum({1.}, {MakePure(3UL, 0UL)}));

    Prune(legacy, .1);
    EXPECT_EQ(Amplitude(legacy, BitString{}), complex{scale == 1. ? 1. : 0.});
  }
}

TEST(RelativePruning, GlobalScaleAndPhaseDoNotChangeMasks) {
  for (const complex factor : {complex{1.}, complex{0., -1e200}, complex{1e-200}}) {
    auto root = MakeSum({factor, .05 * factor},
                        {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
    PruneRelative(root, .1);
    ASSERT_EQ(root->coeffs.size(), 1);
    EXPECT_EQ(root->coeffs[0], factor);
    EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));
  }
}

TEST(RelativePruning, FrozenMasksAndTermOrder) {
  for (const bool reverse : {false, true}) {
    auto a = MakeSum({1., .8}, {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
    auto b = MakeSum({1.}, {MakePure(2UL, 0UL)});
    auto product = MakeProduct({a, b});
    std::vector<ptr_variant> terms{product, MakePure(3UL, 3UL)};
    if (reverse)
      std::reverse(terms.begin(), terms.end());
    auto root = MakeSum({1., 1.}, terms);
    PruneRelative(root, .75);
    // Original parent score sqrt(1.64/2.64) > .75. Recomputing after
    // pruning a's .8 term would give sqrt(1/2) < .75 and wrongly remove it.
    ASSERT_EQ(root->states.size(), 1);
    EXPECT_EQ(std::get<std::shared_ptr<ProductState>>(root->states[0]), product);
    EXPECT_EQ(a->coeffs, std::vector<complex>{1.});
    CheckPrunedVector(root, MakeSum({1.}, {MakePure(3UL, 0UL)}));
  }
}

TEST(RelativePruning, SharedSumRetainsEveryIncomingReference) {
  auto a = MakeSum({1., .1}, {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  auto b = MakeSum({1.}, {MakePure(2UL, 0UL)});
  auto c = MakeSum({1.}, {MakePure(2UL, 2UL)});
  auto left = MakeProduct({a, b});
  auto right = MakeProduct({a, c});
  auto root = MakeSum({complex{0., 2.}, 3.}, {left, right});
  const auto original_root = root;
  PruneRelative(root, .2);
  EXPECT_EQ(root, original_root);
  ASSERT_EQ(root->states.size(), 2);
  EXPECT_EQ(std::get<std::shared_ptr<ProductState>>(root->states[0]), left);
  EXPECT_EQ(std::get<std::shared_ptr<ProductState>>(root->states[1]), right);
  EXPECT_EQ(left->states[0], a);
  EXPECT_EQ(right->states[0], a);
  EXPECT_EQ(a->coeffs, std::vector<complex>{1.});
  EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));
  CheckPrunedVector(root, MakeSum({complex{0., 2.}, 3.},
                                  {MakePure(3UL, 0UL), MakePure(3UL, 2UL)}));
}

TEST(RelativePruning, SharedProductAcrossDistinctParents) {
  auto a = MakeSum({1., .1}, {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  auto b = MakeSum({1.}, {MakePure(2UL, 0UL)});
  auto shared = MakeProduct({a, b});
  auto left = MakeSum({1., .01}, {shared, MakePure(3UL, 3UL)});
  auto right = MakeSum({complex{0., 1.}, .01}, {shared, MakePure(3UL, 3UL)});
  auto c = MakeSum({1.}, {MakePure(4UL, 0UL)});
  auto d = MakeSum({1.}, {MakePure(4UL, 4UL)});
  auto root = MakeSum({1., 1.}, {MakeProduct({left, c}), MakeProduct({right, d})});
  PruneRelative(root, .2);
  ASSERT_EQ(left->states.size(), 1);
  ASSERT_EQ(right->states.size(), 1);
  EXPECT_EQ(std::get<std::shared_ptr<ProductState>>(left->states[0]), shared);
  EXPECT_EQ(std::get<std::shared_ptr<ProductState>>(right->states[0]), shared);
  EXPECT_EQ(shared->states[0], a);
  EXPECT_EQ(a->coeffs, std::vector<complex>{1.});
  CheckPrunedVector(root, MakeSum({1., complex{0., 1.}},
                                  {MakePure(7UL, 0UL), MakePure(7UL, 4UL)}));
}

TEST(RelativePruning, RepeatedSharedScalarKeepsPhaseAndMultiplicity) {
  auto scalar = MakeSum({complex{0., 1.}, complex{0., .05}},
                        {MakePure(0UL, 0UL), MakePure(0UL, 0UL)});
  auto a = MakeSum({1.}, {MakePure(1UL, 0UL)});
  auto b = MakeSum({1.}, {MakePure(2UL, 0UL)});
  auto product = MakeProduct({a, scalar, b, scalar});
  auto root = MakeSum({2., .01}, {product, MakePure(3UL, 3UL)});
  PruneRelative(root, .1);
  ASSERT_EQ(root->states.size(), 1);
  EXPECT_EQ(root->coeffs[0], complex{2.});
  EXPECT_EQ(std::get<std::shared_ptr<ProductState>>(root->states[0]), product);
  ASSERT_EQ(product->states.size(), 4);
  EXPECT_EQ(product->states[1], scalar);
  EXPECT_EQ(product->states[3], scalar);
  ASSERT_EQ(scalar->coeffs.size(), 1);
  EXPECT_EQ(scalar->coeffs[0], (complex{0., 1.}));
  CheckPrunedVector(root, MakeSum({-2.}, {MakePure(3UL, 0UL)}));
}

TEST(RelativePruning, ZeroFactorsPropagateAndRootCanBecomeZero) {
  auto a = MakeSum({1., 1.}, {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  auto b = MakeSum({1.}, {MakePure(2UL, 0UL)});
  auto root = MakeSum({1., .01}, {MakeProduct({a, b}), MakePure(3UL, 3UL)});
  // Parent product is large, but every child term is below .8 locally.
  PruneRelative(root, .8);
  ASSERT_EQ(a->coeffs.size(), 1);
  EXPECT_EQ(a->coeffs[0], complex{});
  ASSERT_EQ(root->coeffs.size(), 1);
  EXPECT_EQ(root->coeffs[0], complex{});
  EXPECT_EQ(root->space, QSpace{3});
  EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));
  CheckPrunedVector(root, MakeSum({0.}, {MakePure(3UL, 0UL)}));
  EXPECT_NO_THROW(PruneRelative(root, .8));
}

TEST(RelativePruning, ZeroThresholdRemovesOnlyZeroContributions) {
  auto zero = MakeSum({0.}, {MakePure(1UL, 0UL)});
  auto b = MakeSum({1.}, {MakePure(2UL, 0UL)});
  auto root = MakeSum({1., 1e-300, 0., 5.},
                      {MakePure(3UL, 0UL), MakePure(3UL, 3UL),
                       MakePure(3UL, 1UL), MakeProduct({zero, b})});
  PruneRelative(root, 0.);
  ASSERT_EQ(root->coeffs.size(), 2);
  EXPECT_EQ(root->coeffs[0], complex{1.});
  EXPECT_EQ(root->coeffs[1], complex{1e-300});
  EXPECT_TRUE(Validate(root, CHECK_ALL_QUIET));
  CheckPrunedVector(root, MakeSum({1., 1e-300},
                                  {MakePure(3UL, 0UL), MakePure(3UL, 3UL)}));
}

TEST(RelativePruning, StrictThresholdAndInterferenceAboveOne) {
  auto pure = MakePure(1UL, 0UL);
  auto boundary = MakeSum({.5, .5}, {pure, pure});
  const NormalizationSnapshot before(boundary);
  PruneRelative(boundary, .5);
  before.CheckUnchanged(boundary);
  PruneRelative(boundary, std::nextafter(.5, 1.));
  CheckPrunedVector(boundary, MakeSum({0.}, {pure}));

  // Ratios are 4 and 3 because interference makes the sum's norm .25.
  auto interfering = MakeSum({1., -.75}, {pure, pure});
  const NormalizationSnapshot interference_before(interfering);
  PruneRelative(interfering, 3.);
  interference_before.CheckUnchanged(interfering);
  PruneRelative(interfering, 3.5);
  EXPECT_EQ(interfering->coeffs, std::vector<complex>{1.});
  CheckPrunedVector(interfering, MakeSum({1.}, {pure}));
}

TEST(RelativePruning, PruningCanExposeExactCancellation) {
  auto pure = MakePure(1UL, 0UL);
  auto root = MakeSum({1., -1., .1}, {pure, pure, MakePure(1UL, 1UL)});
  // Ratios 10, 10, 1: the small physical remainder is removed. The operation
  // must not attempt to normalize the resulting zero vector.
  ASSERT_NO_THROW(PruneRelative(root, 2.));
  ASSERT_EQ(root->coeffs.size(), 2);
  CheckPrunedVector(root, MakeSum({0.}, {pure}));
}

TEST(RelativePruning, ExtendedProductScaleWithoutChangingGauge) {
  auto a = MakeSum({1e200}, {MakePure(1UL, 0UL)});
  auto b = MakeSum({1e200}, {MakePure(2UL, 0UL)});
  auto product = MakeProduct({a, b});
  auto root = MakeSum({1., 0.}, {product, MakePure(3UL, 3UL)});
  // The original product scale exceeds double range, but its relative score
  // is one. Pruning need not store that scale in the root coefficients.
  ASSERT_NO_THROW(PruneRelative(root, .5));
  ASSERT_EQ(root->states.size(), 1);
  EXPECT_EQ(std::get<std::shared_ptr<ProductState>>(root->states[0]), product);
  EXPECT_EQ(root->coeffs[0], complex{1.});
  EXPECT_EQ(a->coeffs[0], complex{1e200});
  EXPECT_EQ(b->coeffs[0], complex{1e200});
  auto checks = CHECK_CORRECTNESS_ONLY;
  checks.log_to_stdout = checks.log_state_on_error = false;
  EXPECT_TRUE(Validate(root, checks));
}

TEST(RelativePruning, InvalidArgumentsAndNumericalFailureAreTransactional) {
  auto first = MakeSum({1., .01}, {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  auto pure = MakePure(2UL, 0UL);
  for (const double bad : {-1., std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN()}) {
    const NormalizationSnapshot before(first);
    EXPECT_THROW(PruneRelative(first, bad), std::invalid_argument);
    before.CheckUnchanged(first);
  }
  EXPECT_THROW(PruneRelative({}, .1), std::invalid_argument);
  for (const double last : {-1., -1. + 1e-9,
                            std::numeric_limits<double>::infinity()}) {
    auto unresolved = MakeSum({1., last}, {pure, pure});
    auto root = MakeSum({1., 1.},
                        {MakeProduct({first, unresolved}), MakePure(3UL, 3UL)});
    const NormalizationSnapshot before(root);
    EXPECT_THROW(PruneRelative(root, .1), std::domain_error);
    before.CheckUnchanged(root);
  }
  auto unrepresentable = MakeSum(
      {complex{1., std::numeric_limits<double>::denorm_min()}, .5},
      {MakePure(1UL, 0UL), MakePure(1UL, 1UL)});
  const NormalizationSnapshot before(unrepresentable);
  EXPECT_THROW(PruneRelative(unrepresentable, .1), std::domain_error);
  before.CheckUnchanged(unrepresentable);
}
