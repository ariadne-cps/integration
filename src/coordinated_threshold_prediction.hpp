/***************************************************************************
 *            src/coordinated_threshold_prediction.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/coordinated_threshold_prediction.hpp
 *  @brief Heuristic threshold proposals from accepted scalar certificates.
 */
#ifndef ARIADNE_COORDINATED_THRESHOLD_PREDICTION_HPP
#define ARIADNE_COORDINATED_THRESHOLD_PREDICTION_HPP

#include "coordinated_symbolic_composition.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Predict independently from the accepted Horner allowance and error.
//! \details Zero denotes the ordinary carried threshold, not degree-only.
//! The proposal is never a certificate and is checked afresh by Function.
inline std::vector<FloatDP> predict_composition_thresholds(
    const CompositionAccuracyRecord& record, const FloatDP& carried_threshold) {
    const auto& report = record.composition;
    const auto count = record.allocation.horner_targets.size();
    if (report.failed_output || record.certified_scalar_errors.size() != count ||
        report.attempts.size() != count || report.thresholds.size() != count) {
        throw std::logic_error("Cannot predict from incomplete composition accuracy evidence");
    }
    const FloatDP zero(0u, dp), half(0.5_x, dp), maximum_factor(2u, dp);
    std::vector<FloatDP> next;
    next.reserve(count);
    for (std::size_t i = 0u; i != count; ++i) {
        const auto& allowance = record.allocation.horner_targets[i];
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

//! \brief Use the smallest positive proposal over all accepted reach slabs.
//! \details The zero sentinel represents the carried cap. Do not match slabs
//! by index across steps: their number and time partition may change.
inline CoordinatedThresholdSuggestions predict_coordinated_thresholds(
    const CoordinatedAccuracyStepRecord& record, const FloatDP& carried_threshold) {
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

#endif
