/***************************************************************************
 *            src/directional_flow_certificate.hpp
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

/** @file src/directional_flow_certificate.hpp
 *  @brief Directional error certificates from already validated autonomous flow maps.
 */
#ifndef ARIADNE_DIRECTIONAL_FLOW_CERTIFICATE_HPP
#define ARIADNE_DIRECTIONAL_FLOW_CERTIFICATE_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "integration/validated_integration_step.hpp"
#include "exponential_coefficient_matrix.hpp"
#include "state_jacobian_bound.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Choose a candidate approximate left null direction of a point Jacobian.
//! \details Row elimination is heuristic and is never used as a proof of
//! conservation. Scale columns before eliminating, track the row operations,
//! and normalize the first unused row by its largest absolute coefficient.
//! Round to a fixed dyadic grid to avoid unnecessarily complicated weights.
//! Every returned direction is simply an exact point row of weights; even
//! a completely erroneous rank decision cannot invalidate certification.
inline std::optional<Matrix<FloatDPBounds>> choose_near_null_direction(
    const Matrix<FloatDPBounds>& linear) {
    using X = FloatDPBounds;
    const SizeType n = linear.row_size();
    if (n == 0u || linear.column_size() != n) {
        return std::nullopt;
    }
    std::vector<std::vector<double>> a(n, std::vector<double>(n, 0.0));
    std::vector<std::vector<double>> weights(n, std::vector<double>(n, 0.0));
    for (SizeType i = 0u; i != n; ++i) {
        weights[i][i] = 1.0;
        for (SizeType j = 0u; j != n; ++j) {
            const X entry = linear[i][j];
            if (!finite_interval(entry) || entry.lower_raw() != entry.upper_raw()) {
                return std::nullopt;
            }
            a[i][j] = entry.lower_raw().get_d();
        }
    }
    for (SizeType j = 0u; j != n; ++j) {
        double scale = 0.0;
        for (SizeType i = 0u; i != n; ++i) {
            scale = std::max(scale, std::abs(a[i][j]));
        }
        if (scale > 0.0) {
            for (SizeType i = 0u; i != n; ++i) {
                a[i][j] /= scale;
            }
        }
    }
    const double threshold = 128.0 * std::numeric_limits<double>::epsilon() *
        static_cast<double>(n);
    SizeType rank = 0u;
    for (SizeType j = 0u; j != n && rank != n; ++j) {
        SizeType pivot = rank;
        for (SizeType i = rank + 1u; i != n; ++i) {
            if (std::abs(a[i][j]) > std::abs(a[pivot][j])) {
                pivot = i;
            }
        }
        if (std::abs(a[pivot][j]) <= threshold) {
            continue;
        }
        std::swap(a[rank], a[pivot]);
        std::swap(weights[rank], weights[pivot]);
        for (SizeType i = rank + 1u; i != n; ++i) {
            const double factor = a[i][j] / a[rank][j];
            for (SizeType k = 0u; k != n; ++k) {
                a[i][k] -= factor * a[rank][k];
                weights[i][k] -= factor * weights[rank][k];
                if (!std::isfinite(a[i][k]) || !std::isfinite(weights[i][k])) {
                    return std::nullopt;
                }
            }
        }
        ++rank;
    }
    if (rank == n) {
        return std::nullopt;
    }
    SizeType largest = 0u;
    for (SizeType j = 1u; j != n; ++j) {
        if (std::abs(weights[rank][j]) > std::abs(weights[rank][largest])) {
            largest = j;
        }
    }
    const double scale = weights[rank][largest];
    if (!std::isfinite(scale) || scale == 0.0) {
        return std::nullopt;
    }
    Matrix<X> direction(1u, n, X(0u, dp));
    for (SizeType j = 0u; j != n; ++j) {
        const double normalized = weights[rank][j] / scale;
        if (!std::isfinite(normalized) || std::abs(normalized) > 1.0) {
            return std::nullopt;
        }
        // 24 fractional bits fit in an ordinary signed int, including MSVC.
        const int numerator = static_cast<int>(std::round(std::ldexp(normalized, 24)));
        direction[0u][j] = X(FloatDP(Dyadic(numerator, 24u), dp));
    }
    return direction;
}

//! \brief Upper bounds on the directional error of the original point polynomials.
//! \details Tube entries follow the original ordered reach partition; the
//! independent endpoint is certified separately. The box radius is the
//! conventional projection of its native independent remainder box.
struct DirectionalFlowCertificate {
    std::vector<FloatDP> tube_radii;
    FloatDP endpoint_radius;
    FloatDP endpoint_box_radius;
    FloatDP maximum_derivative;
    std::vector<FloatDPBounds> tube_increments;
    FloatDPBounds endpoint_increment;
};

//! \brief Bound the support of a native independent error box in a fixed direction.
inline FloatDP directional_box_radius(
    const Matrix<FloatDPBounds>& direction,
    const ValidatedVectorMultivariateTaylorFunctionModelDP& patch) {
    using X = FloatDPBounds;
    X radius(0u, dp);
    for (SizeType i = 0u; i != patch.result_size(); ++i) {
        radius += abs(direction[0u][i]) * X(patch.model(i).error().raw());
    }
    return radius.upper_raw();
}

//! \brief Range of l*(P(x,t)-x) for the actual point polynomial P.
//! \details Do not retain the old native error box in this calculation:
//! the directional certificate independently bounds the difference between
//! the original point polynomial and the exact trajectory. The linear
//! action itself is outward, including coefficient rounding.
inline FloatDPBounds directional_polynomial_drift(
    const Matrix<FloatDPBounds>& direction,
    ValidatedVectorMultivariateTaylorFunctionModelDP patch) {
    using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
    const SizeType n = patch.result_size();
    const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
    patch.clobber();
    patch.set_properties(sweeper);
    const auto domain = patch.domain();
    const P identity = domain.dimension() == n ? P::identity(domain, sweeper)
        : P::projection(domain, range(0u, n), sweeper);
    const auto projected = coefficient_matrix_product(direction, patch - identity);
    return cast_singleton(projected.range()[0u]);
}

//! \brief Independently bound directional error on an already certified autonomous flow.
//! \details For any exact fixed row l, l*(x(t)-P(x0,t)) equals the integral
//! of l*f(x(s)) from 0 to t minus l*(P(x0,t)-x0).
//! Every exact trajectory stays in the corresponding validated reach slab.
//! Compose f with affine coordinates of its physical box, then apply l in
//! coefficient space BEFORE taking a range. This preserves polynomial
//! cancellation between field components; truncation and roundoff errors
//! remain included. Integrate the resulting interval over each slab,
//! using the uniform partial integral for the tube and full integral
//! for its endpoint. This proves an error bound even when l*f is nonzero
//! and even when l was a poor candidate. Intersect the symmetric bound
//! with the original error-box support by taking the smaller radius.
//! No state or polynomial is changed. No claim is made about preservation
//! of the directional constraint in downstream consumers of the box.
//! \pre The supplied step is a sound certificate for this field and its
//!       original initial domain. Only native DP autonomous maps with an
//!       ordered contiguous partition and time-last layout are supported.
//! \return nullopt on unsupported structure or nonfinite arithmetic.
inline std::optional<DirectionalFlowCertificate> certify_directional_flow_error(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationStep& step,
    const Matrix<FloatDPBounds>& direction,
    DegreeType field_degree = 5u) {
    using X = FloatDPBounds;
    using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
    const FloatDP zero(0u, dp);
    const SizeType n = field.result_size();
    if (n == 0u || field.argument_size() != n ||
        direction.row_size() != 1u || direction.column_size() != n ||
        step.has_explicit_time() || step.constant_parameter_domain().dimension() != 0u ||
        !step.has_evolve_model() || !step.has_reach_models() ||
        !step.reach_time_index().has_value() || step.reach_time_index().value() != n) {
        return std::nullopt;
    }
    bool nonzero = false;
    for (SizeType j = 0u; j != n; ++j) {
        const X entry = direction[0u][j];
        if (!finite_interval(entry) || entry.lower_raw() != entry.upper_raw()) {
            return std::nullopt;
        }
        if (entry.lower_raw() != zero) {
            nonzero = true;
        }
    }
    if (!nonzero) {
        return std::nullopt;
    }
    const auto* endpoint = dynamic_cast<const P*>(step.evolve_model().raw_pointer());
    if (endpoint == nullptr || endpoint->result_size() != n ||
        endpoint->argument_size() != n) {
        return std::nullopt;
    }
    const auto initial_domain = endpoint->domain();
    DirectionalFlowCertificate result{{}, zero, zero, zero, {}, X(zero)};
    result.tube_radii.reserve(step.reach_models().size());
    result.tube_increments.reserve(step.reach_models().size());
    const Sweeper<FloatDP> field_sweeper = GradedSweeper<FloatDP>(dp, field_degree);
    X accumulated(zero);
    StepSizeType previous_end = step.initial_time() - step.reach_time_offset();
    for (const auto& model: step.reach_models()) {
        const auto* native = dynamic_cast<const P*>(model.raw_pointer());
        if (native == nullptr || native->argument_size() != n + 1u ||
            native->result_size() != n) {
            return std::nullopt;
        }
        const auto domain = native->domain();
        for (SizeType j = 0u; j != n; ++j) {
            if (not(domain[j] == initial_domain[j])) {
                return std::nullopt;
            }
        }
        const StepSizeType left(domain[n].lower_bound());
        const StepSizeType right(domain[n].upper_bound());
        if (left != previous_end || !(right > left)) {
            return std::nullopt;
        }
        const X length(right-left, dp);
        if (!finite_interval(length) || !(length.lower_raw() > zero)) {
            return std::nullopt;
        }
        const auto physical_box = cast_exact_box(UpperBoxType(native->range()));
        const auto coordinates = P::identity(physical_box, field_sweeper);
        const auto evaluated = compose(field, coordinates);
        const auto projected = coefficient_matrix_product(direction, evaluated);
        const X derivative = cast_singleton(projected.range()[0u]);
        if (!finite_interval(derivative)) {
            return std::nullopt;
        }
        const FloatDP derivative_radius = abs(derivative).upper_raw();
        if (derivative_radius > result.maximum_derivative) {
            result.maximum_derivative = derivative_radius;
        }
        const X drift = directional_polynomial_drift(direction, *native);
        const X increment = accumulated + X(zero, length.upper_raw())*derivative;
        const X error = increment - drift;
        const FloatDP box = directional_box_radius(direction, *native);
        if (!finite_interval(error) || !is_finite(box) || box < zero) {
            return std::nullopt;
        }
        const FloatDP radius = abs(error).upper_raw();
        result.tube_radii.push_back(radius < box ? radius : box);
        result.tube_increments.push_back(increment);
        accumulated += length*derivative;
        if (!finite_interval(accumulated)) {
            return std::nullopt;
        }
        previous_end = right;
    }
    if (previous_end != step.final_time() - step.reach_time_offset()) {
        return std::nullopt;
    }
    result.endpoint_increment = accumulated;
    const X endpoint_error = accumulated - directional_polynomial_drift(direction, *endpoint);
    result.endpoint_box_radius = directional_box_radius(direction, *endpoint);
    if (!finite_interval(endpoint_error) || !is_finite(result.endpoint_box_radius) ||
        result.endpoint_box_radius < zero) {
        return std::nullopt;
    }
    const FloatDP radius = abs(endpoint_error).upper_raw();
    result.endpoint_radius = radius < result.endpoint_box_radius
        ? radius : result.endpoint_box_radius;
    return result;
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_DIRECTIONAL_FLOW_CERTIFICATE_HPP
