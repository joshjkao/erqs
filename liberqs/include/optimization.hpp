#pragma once
#include "hamiltonian.hpp"
#include "skewoperator.hpp"
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

// Recoverable numerical failure. Configuration/programming and I/O errors do
// not use this type. Derived from domain_error for existing library callers.
class NumericalFailure : public std::domain_error {
public:
  using std::domain_error::domain_error;
  std::string stage;
  std::optional<size_t> sweep, node; // zero-based coefficient-sweep context
};

struct CoefficientOptimizationStats {
  size_t sweeps = 0, local_updates = 0, internal_normalizations = 0;
  size_t zero_environment_updates = 0;
  std::optional<double> min_positive_environment_norm;
};

void SetCoefficients(const std::vector<complex> &coeffs,
                     std::shared_ptr<SumState> &state);
void SetCoefficients(const std::vector<double> &coeffs,
                     std::shared_ptr<SumState> &state);
void SetCoefficients_shallow(const std::vector<complex> &coeffs,
                             std::shared_ptr<SumState> &state);
void SetCoefficients_shallow(const std::vector<double> &coeffs,
                             std::shared_ptr<SumState> &state);
size_t CountCoefficients(const std::shared_ptr<SumState> &state);
size_t CountCoefficients_shallow(const std::shared_ptr<SumState> &state);
size_t CountNodes(const std::shared_ptr<SumState> &root);
size_t MaxDepth(const std::shared_ptr<SumState> &root);

// ---- COEFFICIENT OPTIMIZATION ---- //
// Internally rebalance at entry and after each local update, preserving topology.
// Root-normalize at exit. Stats are reset at entry and retain partial progress on
// failure. NumericalFailure includes the stage/sweep/node; the root may already
// contain earlier successful updates, so callers needing isolation must clone.
double OptimizeCoefficients(const PauliHamiltonian &H,
                            std::shared_ptr<SumState> &state,
                            CoefficientOptimizationStats *stats = nullptr);
double OptimizeCoefficients_local(const PauliHamiltonian &H,
                                  std::shared_ptr<SumState> &root,
                                  std::shared_ptr<SumState> &state,
                                  CoefficientOptimizationStats *stats = nullptr);

// ---- STRUCTURE CHANGING ADJUSTMENTS ---- //
void Prune(std::shared_ptr<SumState> &root, double threshold);
// One simultaneous pass: remove terms with |c_i|*||child_i||/||sum|| < threshold,
// and exact/structural zero terms. Scores use the original graph, including
// interference in ||sum||. They are local magnitudes, not probabilities or a
// bound on root-vector error. Threshold must be finite and nonnegative.
// Preserves surviving coefficients, node identities and sharing; does not
// normalize or simplify. Empty sums become a zero basis term on the same scope;
// zero factors propagate to their parent terms. The result may be a zero state.
// Requires a valid acyclic DAG and exclusive access to its mutable nodes.
// Strong exception guarantee. Uses NormalizeInternal's conservative numerical
// checks on scratch data; unresolved cancellation/nonrepresentable scales throw
// std::domain_error without modifying the input. Null root/invalid threshold
// throw std::invalid_argument. Legacy Prune remains an absolute threshold.
void PruneRelative(const std::shared_ptr<SumState> &root, double threshold);
void AddRandomTerm(std::shared_ptr<SumState> &root, std::mt19937 &gen);
void AddRandomTerm(std::shared_ptr<SumState> &root, size_t max_depth, std::mt19937 &gen);
void RemoveRandomTerm(std::shared_ptr<SumState> &root, std::mt19937 &gen);
void UnifyRandom(std::shared_ptr<SumState> &root, std::mt19937 &gen);
void Normalize_slow(std::shared_ptr<SumState> &root);
void Normalize(std::shared_ptr<SumState> &root);
// Preserve the root vector while giving each nonzero non-root sum unit norm.
// Only coefficients change: node identities, edges, ordering and DAG sharing
// are preserved. Structurally zero sums remain zero. Requires a valid acyclic
// state and exclusive access to all reachable mutable nodes (clone first if
// another root shares descendants). Does not prune or simplify.
// Strong exception guarantee: no coefficients change on failure. Throws
// std::domain_error for nonfinite coefficients, unresolved cancellation, or
// scales that would overflow or erase a nonzero coefficient component.
void NormalizeInternal(const std::shared_ptr<SumState> &root);
void RemoveSingles(std::shared_ptr<SumState> &root);
void SquashPures(std::shared_ptr<SumState> &root);
// void Factorize(std::shared_ptr<SumState> &root);

void Simplify(ptr_variant &var);
void Simplify(std::shared_ptr<SumState> &ptr);

SkewOperator Simplify(const SkewOperator &op);
SkewOperator CompressConstants(const SkewOperator &op);
