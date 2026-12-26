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
template<class Raw>
using TypedCorrectionVector = std::vector<Raw>;
using CorrectionVector = TypedCorrectionVector<FloatDP>;

//! \brief Uniform correction box and separate right endpoint box.
template<class Raw>
struct TypedComparisonSlabRadii {
    TypedCorrectionVector<Raw> tube;
    TypedCorrectionVector<Raw> endpoint;
};
using ComparisonSlabRadii = TypedComparisonSlabRadii<FloatDP>;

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
template<class Raw>
inline std::optional<TypedComparisonSlabRadii<Raw>> certify_comparison_slab(
    const Matrix<Bounds<Raw>>& comparison, const TypedCorrectionVector<Raw>& incoming,
    const TypedCorrectionVector<Raw>& defect, const Bounds<Raw>& length, const Raw& trial_radius) {
    using X = Bounds<Raw>;
    const auto precision = trial_radius.precision();
    const Raw zero(0u, precision);
    const SizeType n = comparison.row_size();
    if (n == 0u || comparison.column_size() != n || incoming.size() != n ||
        defect.size() != n || !PosteriorDetail::valid_bound(trial_radius) ||
        length.precision() != precision || comparison.zero_element().precision() != precision ||
        !finite_interval(length)) {
        return std::nullopt;
    }
    if (!(length.lower_raw() > zero) || !(trial_radius > zero)) {
        return std::nullopt;
    }
    bool zero_error = true;
    for (SizeType i = 0u; i != n; ++i) {
        if (incoming[i].precision() != precision || defect[i].precision() != precision ||
            !PosteriorDetail::valid_bound(incoming[i]) || !PosteriorDetail::valid_bound(defect[i])) {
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
            if (entry.precision() != precision || !finite_interval(entry) || entry.lower_raw() != entry.upper_raw()) {
                return std::nullopt;
            }
            if (i != j && entry.lower_raw() < zero) {
                return std::nullopt;
            }
        }
    }
    if (zero_error) {
        return TypedComparisonSlabRadii<Raw>{TypedCorrectionVector<Raw>(n, zero), TypedCorrectionVector<Raw>(n, zero)};
    }
    const Raw horizon = length.upper_raw();
    const Matrix<X> argument(comparison * X(horizon));
    const auto phi = MatrixPhiFunctions<ValidatedTag, typename Raw::PrecisionType>(precision)(argument, 1u);
    if (phi.status != MatrixExponentialStatus::SUCCESS) {
        return std::nullopt;
    }
    // Success supplies finite enclosures. The positive horizon and Metzler
    // comparison ensure that the exponential and integral upper bounds are nonnegative.
    const auto& exponential = phi.data.value()[0u];
    const auto& integral_factor = phi.data.value()[1u];
    TypedCorrectionVector<Raw> positive_rate(n, zero);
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
    TypedComparisonSlabRadii<Raw> result{TypedCorrectionVector<Raw>(n, zero), TypedCorrectionVector<Raw>(n, zero)};
    for (SizeType i = 0u; i != n; ++i) {
        X tube(incoming[i]);
        X endpoint(zero);
        for (SizeType j = 0u; j != n; ++j) {
            const X integral = X(horizon) * integral_factor[i][j];
            if (!finite_interval(integral)) {
                return std::nullopt;
            }
            const X k(integral.upper_raw());
            tube += k * X(positive_rate[j]);
            if (exact_endpoint) {
                endpoint += X(exponential[i][j].upper_raw()) * X(incoming[j]) + k * X(defect[j]);
            }
        }
        if (!finite_interval(tube) || !posterior_strict_self_inclusion(tube.upper_raw(), trial_radius)) {
            return std::nullopt;
        }
        result.tube[i] = tube.upper_raw();
        result.endpoint[i] = result.tube[i];
        if (exact_endpoint && finite_interval(endpoint) && endpoint.upper_raw() < result.endpoint[i]) {
            result.endpoint[i] = endpoint.upper_raw();
        }
    }
    return result;
}

inline std::optional<ComparisonSlabRadii> certify_comparison_slab(
    const Matrix<FloatDPBounds>& comparison, const CorrectionVector& incoming,
    const CorrectionVector& defect, const FloatDPBounds& length, const FloatDP& trial_radius) {
    return certify_comparison_slab<FloatDP>(comparison, incoming, defect, length, trial_radius);
}

} // namespace IntegrationDetail
} // namespace Ariadne

#endif // ARIADNE_VECTOR_POSTERIOR_CORRECTION_HPP
