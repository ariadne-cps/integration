/***************************************************************************
 *            src/coordinated_composition.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/coordinated_composition.hpp
 *  @brief Coordinated symbolic composition and threshold prediction.
 */
#ifndef ARIADNE_COORDINATED_COMPOSITION_HPP
#define ARIADNE_COORDINATED_COMPOSITION_HPP

#include <optional>
#include "coordinated_accuracy_allocation.hpp"
#include "integration/symbolic_flow_step.hpp"

namespace Ariadne::IntegrationDetail {

using ::Ariadne::CoordinatedAccuracyTargets;

//! \brief Candidate-local evidence for controlled branches only.
//! \details Controlled reach records are ordered exactly as the local slabs;
//! a failed record may be partial. A controlled endpoint record is present
//! only once that branch is entered. Uncontrolled branches add no records.
//! No accepted history lives here.
template<class Raw>
struct TypedCoordinatedAccuracyStepRecord {
    std::vector<TypedCompositionAccuracyRecord<Raw>> reaches;
    std::optional<TypedCompositionAccuracyRecord<Raw>> endpoint;
};
using CoordinatedAccuracyStepRecord = TypedCoordinatedAccuracyStepRecord<FloatDP>;

//! \brief Separate affine branch evidence; native proposals and physical totals
//! must not be interpreted as ordinary physical scalar records.
template<class Raw>
struct TypedCoordinatedAffineAccuracyStepRecord {
    std::vector<TypedAffineCompositionAccuracyRecord<Raw>> reaches;
    std::optional<TypedAffineCompositionAccuracyRecord<Raw>> endpoint;
};
using CoordinatedAffineAccuracyStepRecord = TypedCoordinatedAffineAccuracyStepRecord<FloatDP>;

//! \brief Read-only starting threshold proposals for each controlled branch.
//! \details Empty means no history, zero requests the carried baseline.
template<class Raw>
struct TypedCoordinatedThresholdSuggestions {
    std::vector<Raw> reach;
    std::vector<Raw> endpoint;
};
using CoordinatedThresholdSuggestions = TypedCoordinatedThresholdSuggestions<FloatDP>;

//! \brief Compose an ordinary physical symbolic candidate with explicit targets.
//! \details Reuse the common symbolic argument lifting, domain checks, and
//! independent endpoint construction. The affine overload certifies native
//! endpoint composition in physical coordinates. Both overloads can
//! append supplied correlated clock/parameter maps as inherited arguments.
//! No retry, history, or global error bound is implied.
//! On failure the record retains attempted branches, but no step is returned.
struct CoordinatedSymbolicComposition {
    static SymbolicTaylorFlowStep compose(
        const ValidatedIntegrationStep& local, const SymbolicTaylorState& previous,
        const CoordinatedAccuracyTargets& targets, CoordinatedAccuracyStepRecord& record,
        const CoordinatedThresholdSuggestions& suggestions = {},
        const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr,
        bool first_order_inclusion = false);

    static SymbolicTaylorFlowStep compose_affine(
        const ValidatedIntegrationStep& local, const PreconditionedState& previous,
        const CoordinatedAccuracyTargets& targets, CoordinatedAffineAccuracyStepRecord& record,
        const CoordinatedThresholdSuggestions& suggestions = {},
        const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr,
        bool first_order_inclusion = false);
};

//! \brief Predict independently from the accepted Horner allowance and error.
//! \details Zero denotes the ordinary carried threshold, not degree-only.
//! The proposal is never a certificate and is checked afresh by Function.
template<class Raw>
std::vector<Raw> predict_horner_thresholds(
    const std::vector<Raw>& allowances,
    const TaylorRemainderDetail::CompositionBudgetReport<typename Raw::PrecisionType>& report,
    const Raw& carried_threshold) {
    const auto count = allowances.size();
    if (report.failed_output || report.attempts.size() != count || report.thresholds.size() != count) {
        throw std::logic_error("Cannot predict from incomplete composition accuracy evidence");
    }
    const auto precision = carried_threshold.precision();
    const Raw zero(0u, precision), half(0.5_x, precision), maximum_factor(2u, precision);
    if (!is_finite(carried_threshold) || carried_threshold < zero)
        throw std::logic_error("Invalid carried threshold for prediction");
    std::vector<Raw> next;
    next.reserve(count);
    for (std::size_t i = 0u; i != count; ++i) {
        const auto& allowance = allowances[i];
        const auto& thresholds = report.thresholds[i];
        const auto& attempts = report.attempts[i];
        if (allowance.precision() != precision || !is_finite(allowance) || allowance < zero)
            throw std::logic_error("Invalid native Horner allowance for prediction");
        if (thresholds.empty() || thresholds.size() != attempts.size()) {
            throw std::logic_error("Incomplete scalar threshold history");
        }
        for (const auto& threshold : thresholds) {
            if (threshold.precision() != precision || !is_finite(threshold) || threshold < zero)
                throw std::logic_error("Invalid native threshold history");
        }
        for (const auto& trial : attempts) {
            const auto& radius = trial.raw();
            if (radius.precision() != precision)
                throw std::logic_error("Incompatible native Horner trial precision");
        }
        const auto& actual = thresholds.back();
        const auto& error = attempts.back().raw();
        if (!is_finite(error) || error < zero || error > allowance) {
            throw std::logic_error("Cannot predict from an uncertified Horner output");
        }
        Raw proposal(zero);
        if (actual == zero) {
            for (auto k = thresholds.rbegin(); k != thresholds.rend(); ++k) {
                if (*k > zero) {
                    proposal = (Bounds<Raw>(*k) * Bounds<Raw>(half)).lower_raw();
                    break;
                }
            }
        } else if (actual < carried_threshold) {
            Raw factor(maximum_factor);
            if (error > zero) {
                const auto goal = Bounds<Raw>(allowance) *
                                  (Bounds<Raw>(7u, precision) / Bounds<Raw>(10u, precision));
                factor = (goal / Bounds<Raw>(error)).lower_raw();
                if (factor < half) {
                    factor = half;
                }
                if (!is_finite(factor) || factor > maximum_factor) {
                    factor = maximum_factor;
                }
            }
            proposal = (Bounds<Raw>(actual) * Bounds<Raw>(factor)).lower_raw();
        }
        next.push_back(proposal >= carried_threshold ? zero : proposal);
    }
    return next;
}

//! \brief Predict from a complete physical certificate and native Horner trials.
//! \details Physical row totals are checked, but never used as native allowances.
template<class Record, class Raw>
std::vector<Raw> predict_composition_thresholds(
    const Record& record, const Raw& carried_threshold) {
    const auto evidence = composition_certificate(record);
    if (!evidence.complete()) {
        throw std::logic_error("Cannot predict from an incomplete composition certificate");
    }
    const auto precision = carried_threshold.precision();
    const Raw zero(0u, precision);
    for (std::size_t i = 0u; i != evidence.physical_targets.size(); ++i) {
        const auto& target = evidence.physical_targets[i];
        const auto& total = evidence.physical_total_errors[i];
        if (target.precision() != precision || !is_finite(target) || target < zero ||
            total.precision() != precision || !is_finite(total) || total < zero || total > target) {
            throw std::logic_error("Cannot predict from an uncertified physical row");
        }
    }
    return predict_horner_thresholds(evidence.native_horner_targets, evidence.native_horner, carried_threshold);
}

//! \brief Use the smallest positive proposal over all accepted reach slabs.
//! \details The zero sentinel represents the carried cap. Do not match slabs
//! by index across steps: their number and time partition may change.
template<class StepRecord, class Raw>
TypedCoordinatedThresholdSuggestions<Raw> predict_coordinated_thresholds(
    const StepRecord& record, const Raw& carried_threshold) {
    TypedCoordinatedThresholdSuggestions<Raw> next;
    const auto precision = carried_threshold.precision();
    const Raw zero(0u, precision);
    if (!is_finite(carried_threshold) || carried_threshold < zero)
        throw std::logic_error("Invalid carried threshold for prediction");
    for (const auto& slab: record.reaches) {
        auto proposal = predict_composition_thresholds(slab, carried_threshold);
        if (next.reach.empty()) {
            next.reach = std::move(proposal);
        } else {
            if (next.reach.size() != proposal.size()) {
                throw std::logic_error("Inconsistent reach threshold dimensions");
            }
            for (std::size_t i = 0u; i != proposal.size(); ++i) {
                if (proposal[i] > zero && (next.reach[i] == zero || proposal[i] < next.reach[i])) {
                    next.reach[i] = proposal[i];
                }
            }
        }
    }
    if (record.endpoint) {
        next.endpoint = predict_composition_thresholds(*record.endpoint, carried_threshold);
    }
    return next;
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_COORDINATED_COMPOSITION_HPP
