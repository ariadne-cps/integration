/***************************************************************************
 *            src/coordinated_accuracy_allocation.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/coordinated_accuracy_allocation.hpp
 *  @brief Certified componentwise allocation of new scalar composition error.
 */
#ifndef ARIADNE_COORDINATED_ACCURACY_ALLOCATION_HPP
#define ARIADNE_COORDINATED_ACCURACY_ALLOCATION_HPP

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "function/taylor_remainder_policy.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Distinguish an exhausted local allowance from a failed Horner trial.
enum class CompositionAccuracyFailure { LocalError, HornerError };

//! \brief A requested scalar allowance cannot be met without changing the candidate.
class CompositionAccuracyExceeded : public std::runtime_error {
    CompositionAccuracyFailure _reason;
    std::size_t _output;

  public:
    CompositionAccuracyExceeded(CompositionAccuracyFailure reason, std::size_t output)
        : std::runtime_error(std::string(reason == CompositionAccuracyFailure::LocalError
                                            ? "Local scalar accuracy budget exceeded at output "
                                            : "Horner accuracy budget exceeded at output ") +
                             std::to_string(output)),
          _reason(reason), _output(output) {}

    CompositionAccuracyFailure reason() const { return _reason; }
    std::size_t output() const { return _output; }
};

//! \brief A per-patch allocation, independent of the transported remainder.
//! \details total_targets bound the sum of the independent outer scalar radius
//! and the Horner arithmetic/truncation radius, not the global trajectory error.
//! A reach patch and an endpoint patch each need their own allocation.
struct CompositionAccuracyAllocation {
    std::vector<FloatDP> total_targets;
    std::vector<FloatDP> local_errors;
    std::vector<FloatDP> horner_targets;
};

//! \brief Validate a complete target vector before any numerical work.
inline void validate_composition_accuracy_targets(
    std::size_t outputs, const std::vector<FloatDP>& total_targets) {
    if (total_targets.size() != outputs) {
        throw std::invalid_argument("Invalid number of scalar accuracy budgets");
    }
    const FloatDP zero(0u, dp);
    for (const auto& budget: total_targets) {
        if (!is_finite(budget) || budget < zero) {
            throw std::invalid_argument("Invalid scalar accuracy budget");
        }
    }
}

//! \brief Reserve the actual certified local radius before assigning Horner allowances.
//! \details Round the residual downward. An exact zero residual is admissible:
//! the composition must then independently certify zero new Horner error.
template<class Patch>
CompositionAccuracyAllocation allocate_composition_accuracy(
    const Patch& outer, const std::vector<FloatDP>& total_targets) {
    validate_composition_accuracy_targets(outer.result_size(), total_targets);
    const FloatDP zero(0u, dp);
    CompositionAccuracyAllocation allocation;
    allocation.total_targets = total_targets;
    allocation.local_errors.reserve(total_targets.size());
    allocation.horner_targets.reserve(total_targets.size());
    for (std::size_t i = 0u; i != total_targets.size(); ++i) {
        const FloatDP radius = outer.model(i).error().raw();
        if (!is_finite(radius) || radius < zero) {
            throw std::invalid_argument("Invalid local scalar error certificate");
        }
        if (radius > total_targets[i]) {
            throw CompositionAccuracyExceeded(CompositionAccuracyFailure::LocalError, i);
        }
        allocation.local_errors.push_back(radius);
        allocation.horner_targets.push_back(
            (FloatDPBounds(total_targets[i]) - FloatDPBounds(radius)).lower_raw());
    }
    return allocation;
}

//! \brief Retain the allocation and all scalar attempts for a single composition.
//! \details No history, prediction update, profiling scope or retry loop is owned here.
struct CompositionAccuracyRecord {
    CompositionAccuracyAllocation allocation;
    TaylorRemainderDetail::CompositionBudgetReport<FloatDP::PrecisionType> composition;
    std::vector<FloatDP> certified_scalar_errors;
};

//! \brief Compose an ordinary physical patch under independent total scalar budgets.
//! \details Local radii are not charged twice. Function performs its existing
//! Horner retries and affine transport. The final upward scalar sum is checked
//! independently. A failed candidate never returns a symbolic state.
template<class Patch, class State>
State compose_with_allocated_accuracy(
    const Patch& outer, const State& inner, const std::vector<FloatDP>& total_targets,
    CompositionAccuracyRecord& record, const std::vector<FloatDP>& suggestions = {}) {
    record = CompositionAccuracyRecord{};
    record.allocation = allocate_composition_accuracy(outer, total_targets);
    const auto result = [&] {
        try {
            return compose_with_budget(outer, inner, record.allocation.horner_targets,
                                       record.composition, suggestions);
        } catch (const std::runtime_error&) {
            if (record.composition.failed_output) {
                throw CompositionAccuracyExceeded(CompositionAccuracyFailure::HornerError,
                                                  *record.composition.failed_output);
            }
            throw;
        }
    }();
    record.certified_scalar_errors.reserve(total_targets.size());
    for (std::size_t i = 0u; i != total_targets.size(); ++i) {
        const FloatDP horner = record.composition.attempts.at(i).back().raw();
        const FloatDP certified = (FloatDPBounds(record.allocation.local_errors[i]) +
                                   FloatDPBounds(horner)).upper_raw();
        if (!is_finite(certified) || certified > total_targets[i]) {
            throw CompositionAccuracyExceeded(CompositionAccuracyFailure::HornerError, i);
        }
        record.certified_scalar_errors.push_back(certified);
    }
    return result;
}

} // namespace Ariadne::IntegrationDetail

#endif
