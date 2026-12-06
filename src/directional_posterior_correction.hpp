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
 *  @brief Fixed directional comparison coordinates within one certified step.
 */
#ifndef ARIADNE_DIRECTIONAL_POSTERIOR_CORRECTION_HPP
#define ARIADNE_DIRECTIONAL_POSTERIOR_CORRECTION_HPP

#include <optional>

#include "directional_flow_certificate.hpp"
#include "vector_posterior_correction.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Exact point change of coordinates for the correction, not the state.
//! \details Replace a row of the identity with the selected direction,
//! requiring a positive unit pivot. The inverse has the negative off-pivot
//! weights in that row. Both matrices are exact; no numerical inversion.
struct DirectionalCorrectionChart {
    Matrix<FloatDPBounds> forward;
    Matrix<FloatDPBounds> inverse;
};

//! \brief Construct an invertible chart from a finite point row with unit pivot.
inline std::optional<DirectionalCorrectionChart> directional_correction_chart(
    const Matrix<FloatDPBounds>& row) {
    using X = FloatDPBounds;
    const FloatDP one(1u, dp);
    const SizeType n = row.column_size();
    if (n < 2u || row.row_size() != 1u) {
        return std::nullopt;
    }
    SizeType pivot = n;
    DirectionalCorrectionChart result{Matrix<X>(n, n, X(0u, dp)),
                                      Matrix<X>(n, n, X(0u, dp))};
    for (SizeType i = 0u; i != n; ++i) {
        const X weight = row[0u][i];
        if (!finite_interval(weight) || weight.lower_raw() != weight.upper_raw()) {
            return std::nullopt;
        }
        if (pivot == n && weight.lower_raw() == one) {
            pivot = i;
        }
        result.forward[i][i] = X(one);
        result.inverse[i][i] = X(one);
    }
    if (pivot == n) {
        return std::nullopt;
    }
    for (SizeType j = 0u; j != n; ++j) {
        result.forward[pivot][j] = row[0u][j];
        if (j != pivot) {
            result.inverse[pivot][j] = -row[0u][j];
        }
    }
    return result;
}

//! \brief Outward bound for the image of a symmetric componentwise error box.
inline std::optional<CorrectionVector> directional_box_image(
    const Matrix<FloatDPBounds>& matrix, const CorrectionVector& radius) {
    using X = FloatDPBounds;
    if (matrix.column_size() != radius.size()) {
        return std::nullopt;
    }
    CorrectionVector result;
    result.reserve(matrix.row_size());
    for (SizeType i = 0u; i != matrix.row_size(); ++i) {
        X entry(0u, dp);
        for (SizeType j = 0u; j != matrix.column_size(); ++j) {
            if (!finite_interval(matrix[i][j]) || !PosteriorDetail::valid_bound(radius[j])) {
                return std::nullopt;
            }
            entry += abs(matrix[i][j])*X(radius[j]);
        }
        if (!finite_interval(entry)) {
            return std::nullopt;
        }
        result.push_back(entry.upper_raw());
    }
    return result;
}

//! \brief Construct the Metzler comparison of T*Df*T^-1.
//! \details Take absolute values only AFTER the signed validated products.
//! Interval Jacobian entries may lose cancellations, but never underbound.
inline std::optional<Matrix<FloatDPBounds>> directional_comparison_matrix(
    const DirectionalCorrectionChart& chart, const Matrix<FloatDPBounds>& jacobian) {
    using X = FloatDPBounds;
    const SizeType n = chart.forward.row_size();
    if (jacobian.row_size() != n || jacobian.column_size() != n) {
        return std::nullopt;
    }
    const Matrix<X> transformed = (chart.forward*jacobian)*chart.inverse;
    Matrix<X> comparison(n, n, X(0u, dp));
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            const X entry = transformed[i][j];
            if (!finite_interval(entry)) {
                return std::nullopt;
            }
            comparison[i][j] = X(i == j ? entry.upper_raw() : abs(entry).upper_raw());
        }
    }
    return comparison;
}

//! \brief A directional transfer and its conservative physical image.
struct DirectionalComparisonSlabRadii {
    ComparisonSlabRadii directional;
    ComparisonSlabRadii physical;
};

//! \brief Validate a directional transfer within the ORIGINAL physical trial box.
//! \details Set v=T*(x-z), where z is the exact forced reference. The
//! caller supplies the Metzler majorant of T*Df*T^-1 and the absolute
//! signed-transformed reference defect. The differential inequality for
//! |v| holds until the first exit of x-z from the physical trial box.
//! Positive comparison gives a tube bound in v. Map the entire tube
//! back using |T^-1| and demand strict containment in the physical trial
//! box. This precludes that first exit; hence the proof uses exactly the
//! original Jacobian domain, not a larger unvalidated rotated box.
//! The chart cap only limits the auxiliary comparison calculation. No
//! additional claim that the physical image fits follows from that cap.
//! Retain the directional endpoint for the next slab of the SAME step;
//! never map to physical radii and back for the next transfer.
//! \pre chart matrices are exact inverses and incoming is a valid bound
//!      on the actual directional correction at the slab start.
inline std::optional<DirectionalComparisonSlabRadii> certify_directional_comparison_slab(
    const DirectionalCorrectionChart& chart, const Matrix<FloatDPBounds>& comparison,
    const CorrectionVector& incoming, const CorrectionVector& defect,
    const FloatDPBounds& length, const FloatDP& physical_trial) {
    const SizeType n = chart.forward.row_size();
    if (!PosteriorDetail::valid_bound(physical_trial) || !(physical_trial > FloatDP(0u, dp))) {
        return std::nullopt;
    }
    const auto cap = directional_box_image(chart.forward, CorrectionVector(n, physical_trial));
    if (!cap.has_value()) {
        return std::nullopt;
    }
    FloatDP chart_trial(0u, dp);
    for (const auto& entry: cap.value()) {
        if (entry > chart_trial) { chart_trial = entry; }
    }
    const auto directional = certify_comparison_slab(comparison, incoming, defect, length, chart_trial);
    if (!directional.has_value()) {
        return std::nullopt;
    }
    const auto tube = directional_box_image(chart.inverse, directional->tube);
    const auto endpoint = directional_box_image(chart.inverse, directional->endpoint);
    if (!tube.has_value() || !endpoint.has_value()) {
        return std::nullopt;
    }
    for (const auto& radius: tube.value()) {
        if (!posterior_strict_self_inclusion(radius, physical_trial)) {
            return std::nullopt;
        }
    }
    return DirectionalComparisonSlabRadii{directional.value(), {tube.value(), endpoint.value()}};
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_DIRECTIONAL_POSTERIOR_CORRECTION_HPP
