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
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "function/taylor_remainder_policy.hpp"
#include "integration/coordinated_accuracy.hpp"

namespace Ariadne::IntegrationDetail {

using ::Ariadne::CompositionAccuracyCoordinates;
using ::Ariadne::CompositionAccuracyExceeded;
using ::Ariadne::CompositionAccuracyFailure;

//! \brief A per-patch allocation, independent of the transported remainder.
//! \details total_targets bound the sum of the independent outer scalar radius
//! and the Horner arithmetic/truncation radius, not the global trajectory error.
//! A reach patch and an endpoint patch each need their own allocation.
template<class Raw>
struct TypedCompositionAccuracyAllocation {
    std::vector<Raw> total_targets;
    std::vector<Raw> local_errors;
    std::vector<Raw> horner_targets;
};

using CompositionAccuracyAllocation = TypedCompositionAccuracyAllocation<FloatDP>;

//! \brief Validate a complete target vector before any numerical work.
//! \details A nonempty allocation has one actual arithmetic precision.
template<class Raw>
void validate_composition_accuracy_targets(
    std::size_t outputs, const std::vector<Raw>& total_targets) {
    if (total_targets.size() != outputs) {
        throw std::invalid_argument("Invalid number of scalar accuracy budgets");
    }
    if (total_targets.empty()) return;
    const auto precision = total_targets.front().precision();
    const Raw zero(0u, precision);
    for (const auto& budget: total_targets) {
        if (budget.precision() != precision || !is_finite(budget) || budget < zero) {
            throw std::invalid_argument("Invalid scalar accuracy budget");
        }
    }
}

//! \brief Read point arithmetic and, optionally, a covering-scoped correction.
//! \details The point is valid on its numerical rectangle; the correction
//! is not a rectangular-flow certificate. This operation only accounts for
//! its radius, without modifying or advertising the point as a flow.
template<class Patch, class Raw = Float<typename Patch::PrecisionType>>
std::vector<Raw> composition_local_errors(
    const Patch& point, const std::vector<Raw>* correction = nullptr) {
    if (correction != nullptr && correction->size() != point.result_size())
        throw std::invalid_argument("Invalid scoped composition correction dimensions");
    const auto precision = point.precision();
    const Raw zero(0u, precision);
    std::vector<Raw> radii;
    radii.reserve(point.result_size());
    for (SizeType i = 0u; i != point.result_size(); ++i) {
        auto radius = point.model(i).error().raw();
        if (radius.precision() != precision || !is_finite(radius) || radius < zero)
            throw std::invalid_argument("Invalid local scalar error certificate");
        if (correction != nullptr) {
            const auto extra = (*correction)[i];
            if (extra.precision() != precision || !is_finite(extra) || extra < zero)
                throw std::invalid_argument("Invalid scoped composition correction");
            radius = (Bounds<Raw>(radius) + Bounds<Raw>(extra)).upper_raw();
            if (!is_finite(radius))
                throw std::invalid_argument("Nonfinite scoped local scalar error");
        }
        radii.push_back(radius);
    }
    return radii;
}

//! \brief Reserve certified local radii before assigning Horner allowances.
//! \details Round the residual downward. An exact zero residual is admissible:
//! the composition must then independently certify zero new Horner error.
template<class Raw>
TypedCompositionAccuracyAllocation<Raw> allocate_composition_accuracy_from_radii(
    const std::vector<Raw>& local_errors, const std::vector<Raw>& total_targets) {
    validate_composition_accuracy_targets(local_errors.size(), total_targets);
    TypedCompositionAccuracyAllocation<Raw> allocation;
    allocation.total_targets = total_targets;
    allocation.local_errors = local_errors;
    allocation.horner_targets.reserve(total_targets.size());
    if (total_targets.empty()) return allocation;
    const auto precision = total_targets.front().precision();
    const Raw zero(0u, precision);
    for (std::size_t i = 0u; i != total_targets.size(); ++i) {
        const auto radius = local_errors[i];
        if (radius.precision() != precision || !is_finite(radius) || radius < zero)
            throw std::invalid_argument("Invalid local scalar error certificate");
        if (radius > total_targets[i])
            throw CompositionAccuracyExceeded(CompositionAccuracyFailure::LocalError, i);
        allocation.horner_targets.push_back(
            (Bounds<Raw>(total_targets[i]) - Bounds<Raw>(radius)).lower_raw());
    }
    return allocation;
}

//! \brief Allocate an ordinary rectangular outer certificate.
template<class Patch, class Raw>
TypedCompositionAccuracyAllocation<Raw> allocate_composition_accuracy(
    const Patch& outer, const std::vector<Raw>& total_targets) {
    return allocate_composition_accuracy_from_radii(composition_local_errors(outer), total_targets);
}

//! \brief Retain the allocation and all scalar attempts for a single composition.
//! \details No history, prediction update, profiling scope or retry loop is owned here.
template<class Raw>
struct TypedCompositionAccuracyRecord {
    TypedCompositionAccuracyAllocation<Raw> allocation;
    TaylorRemainderDetail::CompositionBudgetReport<typename Raw::PrecisionType> composition;
    std::vector<Raw> certified_scalar_errors;
    bool accepted = false;
};

using CompositionAccuracyRecord = TypedCompositionAccuracyRecord<FloatDP>;

//! \brief Translate the active composition exception only for an indexed Horner failure.
[[noreturn]] inline void rethrow_composition_failure(const std::optional<std::size_t>& failed_output) {
    if (failed_output) {
        throw CompositionAccuracyExceeded(CompositionAccuracyFailure::HornerError, *failed_output);
    }
    throw;
}

//! \brief One ordinary composition and fresh scalar certificate transaction.
//! \details A scoped correction, if present, is reserved before Horner
//! and attached only after composition by the caller's validated
//! representation operation. The same allocator and Horner retries serve
//! interval and symbolic states and ordinary rectangular outer maps.
//! Neither inherited uncertainty nor enclosure assembly inflation is
//! counted again as a fresh scalar error.
template<class Patch, class State, class Raw, class Attach>
State certify_allocated_composition(
    const Patch& point, const State& inner, const std::vector<Raw>& total_targets,
    TypedCompositionAccuracyRecord<Raw>& record, const std::vector<Raw>& suggestions,
    const std::vector<Raw>* correction, const Attach& attach) {
    record = TypedCompositionAccuracyRecord<Raw>{};
    record.allocation = allocate_composition_accuracy_from_radii(
        composition_local_errors(point, correction), total_targets);
    auto result = [&] {
        try {
            return compose_with_budget(point, inner, record.allocation.horner_targets,
                                       record.composition, suggestions);
        } catch (const std::runtime_error&) {
            rethrow_composition_failure(record.composition.failed_output);
        }
    }();
    std::vector<Raw> totals;
    totals.reserve(total_targets.size());
    if (record.composition.attempts.size() != total_targets.size())
        throw std::logic_error("Incomplete scalar composition accuracy certificate");
    for (std::size_t i = 0u; i != total_targets.size(); ++i) {
        if (record.composition.attempts[i].empty())
            throw std::logic_error("Missing scalar Horner trial");
        const Raw horner = record.composition.attempts[i].back().raw();
        const auto precision = total_targets[i].precision();
        if (horner.precision() != precision || !is_finite(horner) || horner < Raw(0u, precision))
            throw CompositionAccuracyExceeded(CompositionAccuracyFailure::HornerError, i);
        const auto total = (Bounds<Raw>(record.allocation.local_errors[i]) + Bounds<Raw>(horner)).upper_raw();
        if (!is_finite(total) || total > total_targets[i])
            throw CompositionAccuracyExceeded(CompositionAccuracyFailure::HornerError, i);
        totals.push_back(total);
    }
    // A failure in representation assembly is not a Horner failure and
    // must not expose an accepted certificate.
    auto completed = attach(std::move(result));
    record.certified_scalar_errors = std::move(totals);
    record.accepted = true;
    return completed;
}

//! \brief Compose an ordinary rectangular outer map under scalar budgets.
template<class Patch, class State, class Raw>
State compose_with_allocated_accuracy(
    const Patch& outer, const State& inner, const std::vector<Raw>& total_targets,
    TypedCompositionAccuracyRecord<Raw>& record, const std::vector<Raw>& suggestions = {}) {
    return certify_allocated_composition(outer, inner, total_targets, record, suggestions,
        static_cast<const std::vector<Raw>*>(nullptr), [](State result) { return result; });
}

//! \brief Compose the global point, then attach a certified fibre correction.
//! \pre The correction covers every argument value of the carried chart.
//! The caller's attachment must preserve that enclosure and the chart;
//! it does not select a new candidate or perform another numerical solve.
//! \details This is deliberately not composition of a corrected native
//! patch: its correction has only been proved on the selected covering.
template<class Patch, class State, class Raw, class Attach>
State compose_with_scoped_accuracy(
    const Patch& point, const State& inner, const std::vector<Raw>& correction,
    const std::vector<Raw>& total_targets, TypedCompositionAccuracyRecord<Raw>& record,
    const Attach& attach, const std::vector<Raw>& suggestions = {}) {
    return certify_allocated_composition(point, inner, total_targets, record, suggestions,
        &correction, [&](State result) { return attach(std::move(result), correction); });
}

//! \brief Allocation and independent physical certificate for one affine branch.
//! \details Physical rows and native columns are distinct coordinate systems.
//! Function's physical_certified indicates a complete numerical certificate;
//! accepted additionally requires every requested physical target to hold.
//! A native Horner failure indexes a local output, whereas a physical budget
//! failure indexes a physical row. No prediction consumes this record yet.
template<class Raw>
struct TypedAffineCompositionAccuracyRecord {
    std::vector<Raw> physical_targets;
    std::vector<Raw> native_local_errors;
    std::vector<Raw> mapped_local_errors;
    std::vector<Raw> mapped_scoped_correction; //!< Additional physical radii from the covering, empty for rectangular proofs.
    std::vector<Raw> native_horner_targets;
    TaylorRemainderDetail::PhysicalCompositionBudgetReport<typename Raw::PrecisionType> composition;
    bool accepted = false;
};

using AffineCompositionAccuracyRecord = TypedAffineCompositionAccuracyRecord<FloatDP>;

//! \brief Reserve mapped native radii and propose conservative local Horner targets.
//! \details Each physical row reserves half of its remaining allowance for
//! output arithmetic; the other half is divided by max(1, sum_j |A_ij|).
//! Take the smallest row proposal affecting each native output. This is a
//! deliberately conservative initial allocation, not an optimal allocation
//! or a certificate for output arithmetic. All sums are rounded outward.
template<class Raw>
using TypedScopedAffineRemainder = AffineRemainder<typename Raw::PrecisionType>;
using ScopedAffineRemainder = TypedScopedAffineRemainder<FloatDP>;

//! \brief The optional returned remainder is the actual mapped covering correction.
template<class Patch, class Raw>
std::optional<TypedScopedAffineRemainder<Raw>> allocate_affine_composition_accuracy(
    const Matrix<Bounds<Raw>>& output, const Patch& outer,
    const std::vector<Raw>& targets, TypedAffineCompositionAccuracyRecord<Raw>& record,
    const std::vector<Raw>* correction = nullptr) {
    record = TypedAffineCompositionAccuracyRecord<Raw>{};
    validate_composition_accuracy_targets(output.row_size(), targets);
    if (output.column_size() != outer.result_size() || output.row_size() == 0u) {
        throw std::invalid_argument("Invalid affine accuracy output dimensions");
    }
    const auto precision = outer.precision();
    if (targets.front().precision() != precision || output.zero_element().precision() != precision)
        throw std::invalid_argument("Incompatible affine accuracy precision");
    const Raw zero(0u, precision), one(1u, precision);
    record.physical_targets = targets;
    Raw maximum_target(zero);
    for (const auto& target: targets) {
        maximum_target = max(maximum_target, target);
    }
    record.native_horner_targets.assign(outer.result_size(), maximum_target);
    const auto point_errors = composition_local_errors(outer);
    record.native_local_errors = correction != nullptr
        ? composition_local_errors(outer, correction) : point_errors;
    for (SizeType i = 0u; i != output.row_size(); ++i) {
        for (SizeType j = 0u; j != output.column_size(); ++j) {
            const Bounds<Raw> entry = output[i][j];
            if (entry.lower_raw().precision() != precision || entry.upper_raw().precision() != precision ||
                !is_finite(entry.lower_raw()) || !is_finite(entry.upper_raw()) ||
                entry.lower_raw() > entry.upper_raw()) {
                throw std::invalid_argument("Invalid affine accuracy matrix entry");
            }
        }
    }
    std::optional<TypedScopedAffineRemainder<Raw>> mapped_correction;
    if (correction != nullptr) {
        // Map the independent native correction once using Geometry.
        // Reserve the actual outward bounding radii of the resulting
        // physical remainder, including its validated mapping arithmetic.
        const SizeType n = outer.result_size();
        const TypedScopedAffineRemainder<Raw> native(Vector<Raw>(n, zero), Matrix<Raw>(n, 0u, zero),
            Vector<Raw>(n, [&](SizeType j) { return (*correction)[j]; }, precision));
        mapped_correction.emplace(native.linear_image(output));
        const auto box = mapped_correction->bounding_box();
        for (SizeType i = 0u; i != output.row_size(); ++i)
            record.mapped_scoped_correction.push_back(abs(cast_singleton(box[i])).upper_raw());
    }
    for (SizeType i = 0u; i != output.row_size(); ++i) {
        Bounds<Raw> local(zero), row_sum(zero);
        for (SizeType j = 0u; j != output.column_size(); ++j) {
            const auto weight = abs(output[i][j]);
            row_sum += weight;
            local += weight * Bounds<Raw>(point_errors[j]);
        }
        if (mapped_correction)
            local += Bounds<Raw>(record.mapped_scoped_correction[i]);
        const Raw mapped = local.upper_raw();
        record.mapped_local_errors.push_back(mapped);
        if (!is_finite(mapped) || mapped > targets[i]) {
            throw CompositionAccuracyExceeded(CompositionAccuracyFailure::LocalError, i,
                                              CompositionAccuracyCoordinates::Physical);
        }
        if (!is_finite(row_sum.upper_raw())) {
            throw std::overflow_error("Nonfinite affine accuracy row norm");
        }
        const Raw remainder = (Bounds<Raw>(targets[i]) - Bounds<Raw>(mapped)).lower_raw();
        const Raw proposal = ((Bounds<Raw>(remainder) / Bounds<Raw>(2u, precision)) /
                                  Bounds<Raw>(max(one, row_sum.upper_raw())))
                                     .lower_raw();
        for (SizeType j = 0u; j != output.column_size(); ++j) {
            const Bounds<Raw> entry = output[i][j];
            if (entry.lower_raw() != zero || entry.upper_raw() != zero) {
                record.native_horner_targets[j] = min(record.native_horner_targets[j], proposal);
            }
        }
    }
    return mapped_correction;
}

//! \brief Validate the physical evidence independently of the numerical candidate type.
template<class Raw>
void check_allocated_affine_certificate(const std::vector<Raw>& targets,
                                                const TypedAffineCompositionAccuracyRecord<Raw>& record) {
    validate_composition_accuracy_targets(targets.size(), targets);
    if (!record.composition.physical_certified ||
        record.composition.physical_total_error.size() != targets.size()) {
        throw std::logic_error("Incomplete affine physical accuracy certificate");
    }
    for (SizeType i = 0u; i != targets.size(); ++i) {
        const auto total = record.composition.physical_total_error[i];
        if (total.precision() != targets[i].precision() || !is_finite(total) ||
            total < Raw(0u, targets[i].precision()) || total > targets[i]) {
            throw CompositionAccuracyExceeded(CompositionAccuracyFailure::PhysicalError, i,
                                              CompositionAccuracyCoordinates::Physical);
        }
    }
}

//! \brief Mark a complete checked physical certificate accepted.
template<class Raw>
void accept_allocated_affine_certificate(const std::vector<Raw>& targets,
                                                TypedAffineCompositionAccuracyRecord<Raw>& record) {
    check_allocated_affine_certificate(targets, record);
    record.accepted = true;
}

//! \brief Compose an affine candidate and check the actual physical fresh total.
//! \details The actual mapped combined scalar charge and validated output
//! arithmetic are supplied by Function. The inherited transported remainder
//! is not counted again. No local or temporal retry is owned here.
template<class Patch, class Raw, class Composition, class Attach>
auto certify_affine_composition(
    const Matrix<Bounds<Raw>>& output, const Patch& outer,
    const std::vector<Raw>& targets, TypedAffineCompositionAccuracyRecord<Raw>& record,
    const Composition& compose_candidate, const std::vector<Raw>* correction,
    const Attach& attach) {
    const auto mapped = allocate_affine_composition_accuracy(output, outer, targets, record, correction);
    auto result = [&] {
        try {
            return compose_candidate(record.native_horner_targets, record.composition);
        } catch (const std::runtime_error&) {
            rethrow_composition_failure(record.composition.local.failed_output);
        }
    }();
    if (mapped) {
        // Function certified the point composition and physical output
        // arithmetic without the fibre-only correction. Augment its
        // physical fresh charges using the SAME remainder reserved above.
        auto& report = record.composition;
        const SizeType n = targets.size();
        if (!report.physical_certified || report.physical_total_error.size() != n ||
            report.physical_local_error.size() != n || report.physical_mapped_scalar_error.size() != n)
            throw std::logic_error("Incomplete affine physical accuracy certificate");
        for (SizeType i = 0u; i != n; ++i) {
            const auto precision = targets[i].precision();
            for (const auto* radii : {&report.physical_local_error, &report.physical_mapped_scalar_error,
                                      &report.physical_total_error}) {
                const auto& radius = (*radii)[i];
                if (radius.precision() != precision || !is_finite(radius) ||
                    radius < Raw(0u, precision))
                    throw std::logic_error("Invalid affine physical accuracy evidence");
            }
            const Bounds<Raw> extra(record.mapped_scoped_correction[i]);
            report.physical_local_error[i] = (Bounds<Raw>(report.physical_local_error[i]) + extra).upper_raw();
            report.physical_mapped_scalar_error[i] = (Bounds<Raw>(report.physical_mapped_scalar_error[i]) + extra).upper_raw();
            report.physical_total_error[i] = (Bounds<Raw>(report.physical_total_error[i]) + extra).upper_raw();
        }
    }
    check_allocated_affine_certificate(targets, record);
    // A representation attachment must finish before the scoped result
    // can expose a complete certificate. On failure keep diagnostic data.
    record.composition.physical_certified = false;
    auto completed = attach(std::move(result), mapped, record.mapped_scoped_correction);
    record.composition.physical_certified = true;
    record.accepted = true;
    return completed;
}

template<class Patch, class Raw, class Composition>
auto certify_allocated_affine_composition(
    const Matrix<Bounds<Raw>>& output, const Patch& outer,
    const std::vector<Raw>& targets, TypedAffineCompositionAccuracyRecord<Raw>& record,
    const Composition& compose_candidate) {
    return certify_affine_composition(output, outer, targets, record, compose_candidate,
        static_cast<const std::vector<Raw>*>(nullptr), [](auto result, const auto&, const auto&) { return result; });
}

//! \brief Opt-in, thread-local experiment for the actual affine composition calls.
//! \details One bounded certificate per remainder policy, scoped to a caller's
//! experiment. No accepted integration history or solution proof is cached.
enum class AffineEvidenceExperimentMode { Capture, Replay };

template<class Raw>
struct AffineEvidenceExperiment {
    using Symbolic = ValidatedVectorTaylorFunction<Raw, SymbolicRemainderPolicy>;
    AffineEvidenceExperimentMode mode;
    std::optional<TaylorRemainderDetail::IntervalCompositionEvidence<Raw>> interval[2];
    std::optional<typename Symbolic::CompositionEvidence> symbolic[2];
    SizeType calls = 0u;
    SizeType captures = 0u;
    SizeType hits = 0u;
    SizeType misses = 0u;
    SizeType operand_misses = 0u, budget_misses = 0u, certificate_misses = 0u;
    inline static thread_local AffineEvidenceExperiment* active = nullptr;

    explicit AffineEvidenceExperiment(AffineEvidenceExperimentMode selected) : mode(selected), previous(active) {
        active = this;
    }
    ~AffineEvidenceExperiment() { active = previous; }
    AffineEvidenceExperiment(const AffineEvidenceExperiment&) = delete;
    AffineEvidenceExperiment& operator=(const AffineEvidenceExperiment&) = delete;
  private:
    AffineEvidenceExperiment* previous;
};

template<class Patch, class Raw>
Patch experimental_affine_composition(
    const Matrix<Bounds<Raw>>& output, const Vector<Raw>& offset,
    const Patch& outer, const Patch& inner, const std::vector<Raw>& allowances,
    TaylorRemainderDetail::PhysicalCompositionBudgetReport<typename Raw::PrecisionType>& report,
    const std::vector<Raw>& suggestions, bool reach) {
    auto* experiment = AffineEvidenceExperiment<Raw>::active;
    if (experiment == nullptr)
        return compose_affine_with_budget(output, offset, outer, inner, allowances, report, suggestions);
    ++experiment->calls;
    if (experiment->mode == AffineEvidenceExperimentMode::Replay && experiment->interval[reach ? 0u : 1u]) {
        if (!experiment->interval[reach ? 0u : 1u]->matches(outer, inner)) ++experiment->operand_misses;
        else if (!experiment->interval[reach ? 0u : 1u]->accepts_local_budget(allowances)) ++experiment->budget_misses;
        else {
            auto result = experiment->interval[reach ? 0u : 1u]->replay_affine(output, offset, outer, inner, allowances, report);
            if (result) { ++experiment->hits; return std::move(*result); }
            ++experiment->certificate_misses;
        }
        ++experiment->misses;
    }
    auto captured = TaylorRemainderDetail::IntervalCompositionEvidence<Raw>::capture_affine(
        output, offset, outer, inner, allowances, report, suggestions);
    experiment->interval[reach ? 0u : 1u].emplace(std::move(captured.second));
    ++experiment->captures;
    return std::move(captured.first);
}

template<class Patch, class State, class Raw>
State experimental_affine_composition(
    const Matrix<Bounds<Raw>>& output, const Vector<Raw>& offset,
    const Patch& outer, const State& inner, const std::vector<Raw>& allowances,
    SymbolicRemainderPolicy policy,
    TaylorRemainderDetail::PhysicalCompositionBudgetReport<typename Raw::PrecisionType>& report,
    const std::vector<Raw>& suggestions, bool reach) {
    auto* experiment = AffineEvidenceExperiment<Raw>::active;
    if (experiment == nullptr)
        return compose_affine_with_budget(output, offset, outer, inner, allowances, policy, report, suggestions);
    ++experiment->calls;
    if (experiment->mode == AffineEvidenceExperimentMode::Replay && experiment->symbolic[reach ? 0u : 1u]) {
        if (!experiment->symbolic[reach ? 0u : 1u]->matches(outer, inner)) ++experiment->operand_misses;
        else if (!experiment->symbolic[reach ? 0u : 1u]->accepts_local_budget(allowances)) ++experiment->budget_misses;
        else {
            auto result = experiment->symbolic[reach ? 0u : 1u]->replay_affine_with_budget(output, offset, outer, inner, allowances, policy, report);
            if (result) { ++experiment->hits; return std::move(*result); }
            ++experiment->certificate_misses;
        }
        ++experiment->misses;
    }
    auto captured = State::capture_affine_composition_with_budget(
        output, offset, outer, inner, allowances, policy, report, suggestions);
    experiment->symbolic[reach ? 0u : 1u].emplace(std::move(captured.second));
    ++experiment->captures;
    return std::move(captured.first);
}

//! \brief Symbolic affine composition using the common physical allocator.
template<class Patch, class State, class Raw>
State compose_affine_with_allocated_accuracy(
    const Matrix<Bounds<Raw>>& output, const Vector<Raw>& offset,
    const Patch& outer, const State& inner, SymbolicRemainderPolicy physical_policy,
    const std::vector<Raw>& targets, TypedAffineCompositionAccuracyRecord<Raw>& record,
    const std::vector<Raw>& suggestions = {}, bool reach = false) {
    return certify_allocated_affine_composition(output, outer, targets, record,
                                                [&](const auto& allowances, auto& report) {
                                                    return experimental_affine_composition(output, offset, outer, inner,
                                                                                      allowances, physical_policy, report, suggestions, reach);
                                                });
}

//! \brief Native interval affine composition with identical physical acceptance.
template<class Patch, class Raw>
Patch compose_affine_with_allocated_accuracy(
    const Matrix<Bounds<Raw>>& output, const Vector<Raw>& offset,
    const Patch& outer, const Patch& inner,
    const std::vector<Raw>& targets, TypedAffineCompositionAccuracyRecord<Raw>& record,
    const std::vector<Raw>& suggestions = {}, bool reach = false) {
    return certify_allocated_affine_composition(output, outer, targets, record,
                                                [&](const auto& allowances, auto& report) {
                                                    return experimental_affine_composition(output, offset, outer, inner,
                                                                                      allowances, report, suggestions, reach);
                                                });
}

//! \brief Scoped affine composition, with a joint physical symbolic correction.
//! \details The point remains valid on its numerical rectangle. The
//! correction is mapped and reserved before Horner, then attached only
//! on the carried result. Its correlation is not replaced by a box.
template<class Patch, class State, class Raw>
State compose_affine_with_scoped_accuracy(
    const Matrix<Bounds<Raw>>& output, const Vector<Raw>& offset,
    const Patch& point, const State& inner, SymbolicRemainderPolicy physical_policy,
    const std::vector<Raw>& correction, const std::vector<Raw>& targets,
    TypedAffineCompositionAccuracyRecord<Raw>& record, const std::vector<Raw>& suggestions = {}, bool reach = false) {
    return certify_affine_composition(output, point, targets, record,
        [&](const auto& allowances, auto& report) {
            return experimental_affine_composition(output, offset, point, inner,
                allowances, physical_policy, report, suggestions, reach);
        }, &correction, [&](State result, const auto& mapped, const auto&) {
            return State(result.polynomial_part(), result.symbolic_remainder().minkowski_sum(*mapped),
                physical_policy);
        });
}

//! \brief Scoped affine interval composition with the identical physical budget.
template<class Patch, class Raw>
Patch compose_affine_with_scoped_accuracy(
    const Matrix<Bounds<Raw>>& output, const Vector<Raw>& offset,
    const Patch& point, const Patch& inner,
    const std::vector<Raw>& correction, const std::vector<Raw>& targets,
    TypedAffineCompositionAccuracyRecord<Raw>& record, const std::vector<Raw>& suggestions = {}, bool reach = false) {
    return certify_affine_composition(output, point, targets, record,
        [&](const auto& allowances, auto& report) {
            return experimental_affine_composition(output, offset, point, inner, allowances, report, suggestions, reach);
        }, &correction, [](Patch result, const auto&, const std::vector<Raw>& radii) {
            for (SizeType i = 0u; i != result.result_size(); ++i)
                result.model(i).error() += typename Patch::ErrorType(radii[i]);
            return result;
        });
}

//! \brief Read-only numerical evidence of one controlled composition branch.
//! \details Physical targets and totals are indexed by physical row; native
//! local radii, Horner allowances and Horner trials by native output column.
//! In the ordinary kernel these coordinate systems coincide. The view borrows
//! the record; do not retain it across candidate reset or record mutation.
//! Intrinsic input approximation and inherited uncertainty are not included.
template<class Raw>
struct TypedCompositionCertificateView {
    const std::vector<Raw>& physical_targets;
    const std::vector<Raw>& physical_total_errors;
    const std::vector<Raw>& native_local_errors;
    const std::vector<Raw>& native_horner_targets;
    const TaylorRemainderDetail::CompositionBudgetReport<typename Raw::PrecisionType>& native_horner;
    bool accepted;

    //! \brief Require a complete accepted physical certificate, not a partial trial.
    bool complete() const {
        return accepted && physical_total_errors.size() == physical_targets.size();
    }
};

using CompositionCertificateView = TypedCompositionCertificateView<FloatDP>;

//! \brief Ordinary evidence uses the same rows for native and physical outputs.
template<class Raw>
TypedCompositionCertificateView<Raw> composition_certificate(const TypedCompositionAccuracyRecord<Raw>& record) {
    return {record.allocation.total_targets, record.certified_scalar_errors,
            record.allocation.local_errors, record.allocation.horner_targets,
            record.composition, record.accepted};
}

//! \brief Affine evidence keeps native Horner columns distinct from physical rows.
template<class Raw>
TypedCompositionCertificateView<Raw> composition_certificate(const TypedAffineCompositionAccuracyRecord<Raw>& record) {
    return {record.physical_targets, record.composition.physical_total_error,
            record.native_local_errors, record.native_horner_targets,
            record.composition.local, record.accepted && record.composition.physical_certified};
}

} // namespace Ariadne::IntegrationDetail

#endif
