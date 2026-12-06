/***************************************************************************
 *            src/directional_posterior_correction.hpp
 *
 *  Copyright  2026  Luca Geretti
 *
 ****************************************************************************/

/*
 *  This file is part of Ariadne Integration.
 *
 *  Ariadne Integration is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  Ariadne Integration is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file src/directional_posterior_correction.hpp
 *  @brief Redundant directional comparison coordinates within one certified step.
 */
#ifndef ARIADNE_DIRECTIONAL_POSTERIOR_CORRECTION_HPP
#define ARIADNE_DIRECTIONAL_POSTERIOR_CORRECTION_HPP

#include <optional>

#include "directional_flow_certificate.hpp"
#include "vector_posterior_correction.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief A redundant comparison transfer and its physical components.
struct DirectionalComparisonSlabRadii {
    ComparisonSlabRadii directional;
    ComparisonSlabRadii physical;
};

//! \brief Certify e and q=l*e simultaneously, using one fixed row l.
//! \details For the physical correction e=x-z, e'=J*e+r, where J is
//! a mean-value state Jacobian inside the original physical trial domain.
//! For any j!=i with l_j!=0 the EXACT identity
//! e_i'=sum_{k!=j}(J_ik-J_ij*l_k/l_j)*e_k+(J_ij/l_j)*q+r_i
//! permits a different valid differential inequality for |e_i|. Keep the
//! original inequality as a candidate. Select the row with smallest
//! weighted rate at a nonnegative predictor (a heuristic only). For q,
//! use q'=l*J*e+l*r. All signed interval operations precede magnitudes;
//! the eliminated coefficient is identically zero, not an interval
//! subtraction of two dependent terms. Negative diagonal upper bounds
//! retain damping. These rows jointly give one point Metzler majorant
//! on (|e|,|q|), regardless of the heuristic's accuracy. Use the existing
//! positive comparison transfer and retain ALL endpoint radii across
//! slabs. Strict containment of the physical tube components precludes
//! a first exit from the original Jacobian domain. No chart inversion,
//! state dimension change, or correlation assumption at the next step.
//! \pre row is fixed for the step, physical and directional defects
//! bound r and l*r for the same exact reference, incoming encloses
//! (|e|,|q|), and jacobian encloses the physical state Jacobian.
//! predictor_physical is optional; it affects row choice only.
inline std::optional<DirectionalComparisonSlabRadii> certify_redundant_comparison_slab(
    const Matrix<FloatDPBounds>& row, const Matrix<FloatDPBounds>& jacobian,
    const CorrectionVector& incoming, const CorrectionVector& physical_defect,
    const FloatDP& directional_defect, const FloatDPBounds& length,
    const FloatDP& physical_trial, const CorrectionVector* predictor_physical = nullptr) {
    using X = FloatDPBounds;
    const FloatDP zero(0u, dp);
    const SizeType n = jacobian.row_size();
    if (n < 2u || jacobian.column_size() != n || row.row_size() != 1u ||
        row.column_size() != n || incoming.size() != n+1u || physical_defect.size() != n ||
        !PosteriorDetail::valid_bound(physical_trial) || !(physical_trial > zero) ||
        !PosteriorDetail::valid_bound(directional_defect) || !finite_interval(length) ||
        !(length.lower_raw() > zero) ||
        (predictor_physical != nullptr && predictor_physical->size() != n)) {
        return std::nullopt;
    }
    X support(zero);
    for (SizeType i = 0u; i != n; ++i) {
        const X weight = row[0u][i];
        if (!finite_interval(weight) || weight.lower_raw() != weight.upper_raw() ||
            !PosteriorDetail::valid_bound(incoming[i]) ||
            !PosteriorDetail::valid_bound(physical_defect[i])) {
            return std::nullopt;
        }
        support += abs(weight)*X(physical_trial);
        for (SizeType j = 0u; j != n; ++j) {
            if (!finite_interval(jacobian[i][j])) { return std::nullopt; }
        }
    }
    if (!finite_interval(support) || !(support.upper_raw() > zero) ||
        !PosteriorDetail::valid_bound(incoming[n])) {
        return std::nullopt;
    }
    const FloatDP chart_trial = support.upper_raw() > physical_trial ? support.upper_raw() : physical_trial;
    const Matrix<X> projected = row*jacobian;
    Matrix<X> comparison(n+1u, n+1u, X(zero));
    CorrectionVector predictor(n+1u, physical_trial);
    X q_rate(directional_defect);
    for (SizeType k = 0u; k != n; ++k) {
        if (predictor_physical != nullptr) {
            const auto& entry = (*predictor_physical)[k];
            if (!PosteriorDetail::valid_bound(entry)) { return std::nullopt; }
            predictor[k] = entry;
        }
        const X coefficient = abs(projected[0u][k]);
        if (!finite_interval(coefficient)) { return std::nullopt; }
        comparison[n][k] = X(coefficient.upper_raw());
        q_rate += coefficient*X(predictor[k]);
    }
    // Predict the directional scale from its incoming radius and its
    // derivative bound. This estimate is NOT used as a certified radius.
    const X q_prediction = X(incoming[n])+X(length.upper_raw())*q_rate;
    if (!finite_interval(q_prediction)) { return std::nullopt; }
    predictor[n] = q_prediction.upper_raw() < support.upper_raw()
        ? q_prediction.upper_raw() : support.upper_raw();

    const auto weighted_rate = [&](const CorrectionVector& coefficients) -> std::optional<FloatDP> {
        X rate(zero);
        for (SizeType k = 0u; k != n+1u; ++k) {
            rate += X(coefficients[k])*X(predictor[k]);
        }
        if (!finite_interval(rate)) { return std::nullopt; }
        return rate.upper_raw();
    };
    for (SizeType i = 0u; i != n; ++i) {
        CorrectionVector best(n+1u, zero);
        for (SizeType k = 0u; k != n; ++k) {
            const X entry = jacobian[i][k];
            best[k] = i == k ? entry.upper_raw() : abs(entry).upper_raw();
        }
        auto best_rate = weighted_rate(best);
        if (!best_rate.has_value()) { return std::nullopt; }
        for (SizeType j = 0u; j != n; ++j) {
            const X weight = row[0u][j];
            if (j == i || weight.lower_raw() == zero) { continue; }
            const X beta = jacobian[i][j]/weight;
            if (!finite_interval(beta)) { continue; }
            CorrectionVector alternative(n+1u, zero);
            alternative[n] = abs(beta).upper_raw();
            bool finite = true;
            for (SizeType k = 0u; k != n; ++k) {
                if (k == j) { continue; }
                const X entry = jacobian[i][k]-beta*row[0u][k];
                if (!finite_interval(entry)) {
                    finite = false;
                    break;
                }
                alternative[k] = i == k ? entry.upper_raw() : abs(entry).upper_raw();
            }
            if (!finite) { continue; }
            const auto rate = weighted_rate(alternative);
            if (rate.has_value() && rate.value() < best_rate.value()) {
                best = std::move(alternative);
                best_rate = rate;
            }
        }
        for (SizeType k = 0u; k != n+1u; ++k) {
            comparison[i][k] = X(best[k]);
        }
    }
    CorrectionVector defect = physical_defect;
    defect.push_back(directional_defect);
    const auto radii = certify_comparison_slab(comparison, incoming, defect, length, chart_trial);
    if (!radii.has_value()) { return std::nullopt; }
    ComparisonSlabRadii physical;
    for (SizeType i = 0u; i != n; ++i) {
        if (!posterior_strict_self_inclusion(radii->tube[i], physical_trial)) {
            return std::nullopt;
        }
        physical.tube.push_back(radii->tube[i]);
        physical.endpoint.push_back(radii->endpoint[i]);
    }
    return DirectionalComparisonSlabRadii{radii.value(), std::move(physical)};
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_DIRECTIONAL_POSTERIOR_CORRECTION_HPP
