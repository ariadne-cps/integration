/***************************************************************************
 *            src/vector_posterior_correction.hpp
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

/** @file src/vector_posterior_correction.hpp
 *  @brief Componentwise differential comparison for a posteriori correction.
 */
#ifndef ARIADNE_VECTOR_POSTERIOR_CORRECTION_HPP
#define ARIADNE_VECTOR_POSTERIOR_CORRECTION_HPP

#include <optional>
#include <vector>

#include "algebra/matrix_phi_functions.hpp"
#include "integration/posterior_correction.hpp"
#include "state_jacobian_bound.hpp"

namespace Ariadne {
namespace IntegrationDetail {

//! \brief Nonnegative componentwise upper bounds, at double precision.
using CorrectionVector = std::vector<FloatDP>;

//! \brief Uniform correction box and separate right endpoint box.
struct ComparisonSlabRadii {
    CorrectionVector tube;
    CorrectionVector endpoint;
};

//! \brief Enclose w'=C*w+d on a time slab and test a strict correction box.
//! \details C is a point Metzler matrix (nonnegative off-diagonal entries).
//! incoming and d are nonnegative point upper bounds for the incoming error
//! and the absolute defect. The caller must establish the componentwise
//! upper differential inequality D^+|e| <= C*|e|+d while the exact error
//! stays in the uniform trial box. Positivity gives |e(t)| <= w(t).
//! For H >= h, K=H*phi_1(H*C) is entrywise nonnegative and bounds the
//! integral of exp(s*C) on any [0,t] contained in [0,H]. Since
//! w(t)=incoming+integral_0^t exp(s*C)*(C*incoming+d) ds, a uniform
//! upper bound is incoming+K*positive_part(C*incoming+d). Strict
//! containment in the trial box precludes a first exit. At an exactly
//! representable right endpoint the sharper exp(H*C)*incoming+K*d
//! is also valid; otherwise retain the uniform bound. All arithmetic
//! used for the inequalities is outward-rounded. The caller must
//! supply the domain and regularity for ODE existence/continuation.
//! A failed calculation or an inconclusive inclusion gives nullopt.
inline std::optional<ComparisonSlabRadii> certify_comparison_slab(
    const Matrix<FloatDPBounds>& comparison, const CorrectionVector& incoming,
    const CorrectionVector& defect, const FloatDPBounds& length, const FloatDP& trial_radius) {
    using X = FloatDPBounds;
    const FloatDP zero(0u, dp);
    const SizeType n = comparison.row_size();
    if (n == 0u || comparison.column_size() != n || incoming.size() != n ||
        defect.size() != n || !PosteriorDetail::valid_bound(trial_radius) ||
        !finite_interval(length)) {
        return std::nullopt;
    }
    if (!(length.lower_raw() > zero) || !(trial_radius > zero)) {
        return std::nullopt;
    }
    bool zero_error = true;
    for (SizeType i = 0u; i != n; ++i) {
        if (!PosteriorDetail::valid_bound(incoming[i]) ||
            !PosteriorDetail::valid_bound(defect[i])) {
            return std::nullopt;
        }
        if (!(incoming[i] < trial_radius)) {
            return std::nullopt;
        }
        if (incoming[i] != zero || defect[i] != zero) {
            zero_error = false;
        }
        for (SizeType j = 0u; j != n; ++j) {
            const X entry = comparison[i][j];
            if (!finite_interval(entry) || entry.lower_raw() != entry.upper_raw()) {
                return std::nullopt;
            }
            if (i != j && entry.lower_raw() < zero) {
                return std::nullopt;
            }
        }
    }
    if (zero_error) {
        return ComparisonSlabRadii{CorrectionVector(n, zero), CorrectionVector(n, zero)};
    }
    const FloatDP horizon = length.upper_raw();
    const Matrix<X> argument(comparison * X(horizon));
    const auto phi = MatrixPhiFunctions<ValidatedTag, DoublePrecision>(dp)(argument, 1u);
    if (phi.status != MatrixExponentialStatus::SUCCESS || !phi.data.has_value()) {
        return std::nullopt;
    }
    const auto& exponential = phi.data.value()[0u];
    const auto& integral_factor = phi.data.value()[1u];
    CorrectionVector positive_rate(n, zero);
    for (SizeType i = 0u; i != n; ++i) {
        X rate(defect[i]);
        for (SizeType j = 0u; j != n; ++j) {
            rate += comparison[i][j] * X(incoming[j]);
        }
        if (!finite_interval(rate)) {
            return std::nullopt;
        }
        if (rate.upper_raw() > zero) {
            positive_rate[i] = rate.upper_raw();
        }
    }
    const bool exact_endpoint = length.lower_raw() == horizon;
    ComparisonSlabRadii result{CorrectionVector(n, zero), CorrectionVector(n, zero)};
    for (SizeType i = 0u; i != n; ++i) {
        X tube(incoming[i]);
        X endpoint(zero);
        for (SizeType j = 0u; j != n; ++j) {
            const X integral = X(horizon) * integral_factor[i][j];
            if (!finite_interval(integral) || !PosteriorDetail::valid_bound(integral.upper_raw())) {
                return std::nullopt;
            }
            const X k(integral.upper_raw());
            tube += k * X(positive_rate[j]);
            if (exact_endpoint) {
                const X factor = exponential[i][j];
                if (!finite_interval(factor) || !PosteriorDetail::valid_bound(factor.upper_raw())) {
                    return std::nullopt;
                }
                endpoint += X(factor.upper_raw()) * X(incoming[j]) + k * X(defect[j]);
            }
        }
        if (!finite_interval(tube) || !posterior_strict_self_inclusion(tube.upper_raw(), trial_radius)) {
            return std::nullopt;
        }
        result.tube[i] = tube.upper_raw();
        result.endpoint[i] = result.tube[i];
        if (exact_endpoint && finite_interval(endpoint) &&
            PosteriorDetail::valid_bound(endpoint.upper_raw()) &&
            endpoint.upper_raw() < result.endpoint[i]) {
            result.endpoint[i] = endpoint.upper_raw();
        }
    }
    return result;
}

} // namespace IntegrationDetail
} // namespace Ariadne

#endif // ARIADNE_VECTOR_POSTERIOR_CORRECTION_HPP
