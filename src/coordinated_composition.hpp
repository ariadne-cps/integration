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
struct CoordinatedAccuracyStepRecord {
    std::vector<CompositionAccuracyRecord> reaches;
    std::optional<CompositionAccuracyRecord> endpoint;
};

//! \brief Separate affine branch evidence; native proposals and physical totals
//! must not be interpreted as ordinary physical scalar records.
struct CoordinatedAffineAccuracyStepRecord {
    std::vector<AffineCompositionAccuracyRecord> reaches;
    std::optional<AffineCompositionAccuracyRecord> endpoint;
};

//! \brief Read-only starting threshold proposals for each controlled branch.
//! \details Empty means no history, zero requests the carried baseline.
struct CoordinatedThresholdSuggestions {
    std::vector<FloatDP> reach;
    std::vector<FloatDP> endpoint;
};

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
inline std::vector<FloatDP> predict_horner_thresholds(
    const std::vector<FloatDP>& allowances,
    const TaylorRemainderDetail::CompositionBudgetReport<FloatDP::PrecisionType>& report,
    const FloatDP& carried_threshold) {
    const auto count = allowances.size();
    if (report.failed_output || report.attempts.size() != count || report.thresholds.size() != count) {
        throw std::logic_error("Cannot predict from incomplete composition accuracy evidence");
    }
    const FloatDP zero(0u, dp), half(0.5_x, dp), maximum_factor(2u, dp);
    std::vector<FloatDP> next;
    next.reserve(count);
    for (std::size_t i = 0u; i != count; ++i) {
        const auto& allowance = allowances[i];
        const auto& thresholds = report.thresholds[i];
        const auto& attempts = report.attempts[i];
        if (thresholds.empty() || thresholds.size() != attempts.size()) {
            throw std::logic_error("Incomplete scalar threshold history");
        }
        const auto& actual = thresholds.back();
        const auto& error = attempts.back().raw();
        if (!is_finite(error) || error < zero || error > allowance) {
            throw std::logic_error("Cannot predict from an uncertified Horner output");
        }
        FloatDP proposal(zero);
        if (actual == zero) {
            for (auto k = thresholds.rbegin(); k != thresholds.rend(); ++k) {
                if (*k > zero) {
                    proposal = (FloatDPBounds(*k) * FloatDPBounds(half)).lower_raw();
                    break;
                }
            }
        } else if (actual < carried_threshold) {
            FloatDP factor(maximum_factor);
            if (error > zero) {
                const auto goal = FloatDPBounds(allowance) *
                                  (FloatDPBounds(7u, dp) / FloatDPBounds(10u, dp));
                factor = (goal / FloatDPBounds(error)).lower_raw();
                if (factor < half) {
                    factor = half;
                }
                if (!is_finite(factor) || factor > maximum_factor) {
                    factor = maximum_factor;
                }
            }
            proposal = (FloatDPBounds(actual) * FloatDPBounds(factor)).lower_raw();
        }
        next.push_back(proposal >= carried_threshold ? zero : proposal);
    }
    return next;
}

//! \brief Predict from a complete physical certificate and native Horner trials.
//! \details Physical row totals are checked, but never used as native allowances.
template<class Record>
std::vector<FloatDP> predict_composition_thresholds(
    const Record& record, const FloatDP& carried_threshold) {
    const auto evidence = composition_certificate(record);
    if (!evidence.complete()) {
        throw std::logic_error("Cannot predict from an incomplete composition certificate");
    }
    const FloatDP zero(0u, dp);
    for (std::size_t i = 0u; i != evidence.physical_targets.size(); ++i) {
        const auto& total = evidence.physical_total_errors[i];
        if (!is_finite(total) || total < zero || total > evidence.physical_targets[i]) {
            throw std::logic_error("Cannot predict from an uncertified physical row");
        }
    }
    return predict_horner_thresholds(evidence.native_horner_targets, evidence.native_horner, carried_threshold);
}

//! \brief Use the smallest positive proposal over all accepted reach slabs.
//! \details The zero sentinel represents the carried cap. Do not match slabs
//! by index across steps: their number and time partition may change.
template<class StepRecord>
CoordinatedThresholdSuggestions predict_coordinated_thresholds(
    const StepRecord& record, const FloatDP& carried_threshold) {
    CoordinatedThresholdSuggestions next;
    const FloatDP zero(0u, dp);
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
