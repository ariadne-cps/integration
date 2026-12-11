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

#include "exponential_coefficient_matrix.hpp"
#include "integration/validated_integration_step.hpp"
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

//! \brief Enclose signed increments of a physical observable on a certified tube.
struct DirectionalFlowIncrements {
    std::vector<FloatDPBounds> tube;
    FloatDPBounds endpoint;
    FloatDP maximum_derivative;
};

struct DirectionalDerivativeSlab {
    StepSizeType left;
    StepSizeType right;
    FloatDPBounds derivative;
};

// Integrate chronologically ordered slabs, including point sections.
// Consecutive slabs need only a linear scan. For overlapping intervals,
// integrate disjoint time segments and record a bound for each original slab.
// Active slabs certify the same admissible trajectories on the overlapping
// time interval, so their physical derivative bounds can be intersected.
// They need not use the same free input coordinates.
inline std::optional<DirectionalFlowIncrements> integrate_directional_slabs(
    const std::vector<DirectionalDerivativeSlab>& slabs, const StepSizeType& start,
    const StepSizeType& finish) {
    using X = FloatDPBounds;
    const FloatDP zero(0u, dp);
    DirectionalFlowIncrements result{std::vector<X>(slabs.size(), X(zero)), X(zero), zero};
    const auto integrate_interval = [&](const X& derivative, const StepSizeType& duration) -> std::optional<X> {
        const X length(duration, dp);
        if (!finite_interval(length) || !(length.lower_raw() > zero)) {
            return std::nullopt;
        }
        result.maximum_derivative = max(result.maximum_derivative, abs(derivative).upper_raw());
        const X partial = result.endpoint + X(zero, length.upper_raw()) * derivative;
        result.endpoint += length * derivative;
        if (!finite_interval(partial) || !finite_interval(result.endpoint)) {
            return std::nullopt;
        }
        return partial;
    };

    auto cursor = start;
    bool consecutive = true;
    for (const auto& slab: slabs) {
        if (slab.left != cursor || !(slab.right > slab.left)) {
            consecutive = false;
            break;
        }
        cursor = slab.right;
    }
    if (consecutive && cursor == finish) {
        for (SizeType i = 0u; i != slabs.size(); ++i) {
            const auto& slab = slabs[i];
            const auto partial = integrate_interval(slab.derivative, slab.right - slab.left);
            if (!partial) {
                return std::nullopt;
            }
            result.tube[i] = *partial;
        }
        return result;
    }

    std::vector<StepSizeType> boundaries{start, finish};
    auto previous_start = start;
    for (const auto& slab: slabs) {
        if (slab.left < previous_start || slab.right > finish || slab.right < slab.left) {
            return std::nullopt;
        }
        previous_start = slab.left;
        boundaries.push_back(slab.left);
        boundaries.push_back(slab.right);
    }
    std::sort(boundaries.begin(), boundaries.end());
    boundaries.erase(std::unique(boundaries.begin(), boundaries.end()), boundaries.end());

    std::vector<SizeType> active;
    SizeType next_slab = 0u;
    for (SizeType i = 0u; i != boundaries.size(); ++i) {
        const auto& time = boundaries[i];
        std::erase_if(active, [&](SizeType slab) { return slabs[slab].right <= time; });
        while (next_slab != slabs.size()) {
            const SizeType slab = next_slab;
            if (slabs[slab].left != time) {
                break;
            }
            ++next_slab;
            result.tube[slab] = result.endpoint;
            if (slabs[slab].right > time) {
                active.push_back(slab);
            }
        }
        if (i + 1u == boundaries.size()) {
            break;
        }
        if (active.empty()) {
            return std::nullopt;
        }
        FloatDP lower = slabs[active.front()].derivative.lower_raw();
        FloatDP upper = slabs[active.front()].derivative.upper_raw();
        for (const SizeType slab: active) {
            lower = max(lower, slabs[slab].derivative.lower_raw());
            upper = min(upper, slabs[slab].derivative.upper_raw());
        }
        if (upper < lower) {
            return std::nullopt;
        }
        const auto partial = integrate_interval(X(lower, upper), boundaries[i + 1u] - time);
        if (!partial) {
            return std::nullopt;
        }
        for (const SizeType slab: active) {
            const X& previous = result.tube[slab];
            result.tube[slab] = X(min(previous.lower_raw(), partial->lower_raw()),
                                  max(previous.upper_raw(), partial->upper_raw()));
        }
    }
    return result;
}

//! \brief Original argument domain after removing the reach time coordinate.
inline BoxDomainType directional_parameter_domain(const BoxDomainType& reach_domain, SizeType time_index) {
    return product(reach_domain[range(0u, time_index)], reach_domain[range(time_index + 1u, reach_domain.size())]);
}

// Integrate a bound on the physical directional derivative over the ordered
// time partition. Equations retain their common non-time domain. Inclusion
// slabs can have independent input suffixes: the derivative enclosure is
// evaluated on each physical slab box, not on its input coordinates.
template<class ProjectDerivative>
std::optional<DirectionalFlowIncrements> integrate_directional_reach_slabs(
    const ValidatedIntegrationStep& step, const BoxDomainType* common_parameters,
    const ProjectDerivative& project_derivative) {
    using X = FloatDPBounds;
    const SizeType time_index = *step.reach_time_index();
    const auto offset = step.reach_time_offset();
    std::vector<DirectionalDerivativeSlab> slabs;
    slabs.reserve(step.reach_models().size());
    for (const auto& model: step.reach_models()) {
        const auto* native = dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP*>(model.raw_pointer());
        if (native == nullptr || time_index >= native->argument_size()) {
            return std::nullopt;
        }
        const auto domain = native->domain();
        // Ariadne domain comparisons can return validated logical values.
        // Do not rely on short-circuit evaluation of an overloaded &&.
        if (common_parameters != nullptr) {
            if (!(directional_parameter_domain(domain, time_index) == *common_parameters)) {
                return std::nullopt;
            }
        }
        const StepSizeType left(domain[time_index].lower_bound());
        const StepSizeType right(domain[time_index].upper_bound());
        X derivative(0u, dp);
        if (right > left) {
            derivative = project_derivative(UpperBoxType(native->range()), left + offset, right + offset);
            if (!finite_interval(derivative)) {
                return std::nullopt;
            }
        }
        slabs.push_back({left, right, derivative});
    }
    return integrate_directional_slabs(slabs, step.initial_time() - offset, step.final_time() - offset);
}

//! \brief Arguments of the physical equation over a certified reach slab.
inline BoxDomainType directional_field_domain(const ValidatedIntegrationStep& step,
                                              const ExactBoxType& physical,
                                              const StepSizeType& start, const StepSizeType& end) {
    if (!step.has_explicit_time()) {
        return physical;
    }
    return product(product(physical, outward_time_domain(start, end)), step.constant_parameter_domain());
}

// Keep the clock and parameters as functions of the same original arguments.
// The validated slab state box supplies the leading physical coordinates.
inline ValidatedVectorMultivariateTaylorFunctionModelDP conditioned_directional_arguments(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& physical,
    const StepSizeType& start, const StepSizeType& end,
    const ValidatedVectorMultivariateTaylorFunctionModelDP& conditioning,
    const Sweeper<FloatDP>& sweeper, const BoxDomainType& inputs = BoxDomainType(0u)) {
    using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
    using S = ValidatedScalarMultivariateTaylorFunctionModelDP;
    const SizeType n = physical.dimension();
    const SizeType count = conditioning.result_size();
    const SizeType timed_arity = n + count + inputs.dimension();
    if (count == 0u || (field.argument_size() != timed_arity && field.argument_size() != timed_arity - 1u)) {
        throw std::invalid_argument("Invalid clocked field for directional certification");
    }
    const auto leading = product(physical, outward_time_domain(start, end));
    const auto parameter_axes = product(leading, conditioning.domain());
    const auto domain = product(parameter_axes, inputs);
    P result = P::projection(domain, range(0u, n), sweeper);
    if (field.argument_size() == timed_arity) {
        auto clock = embed(leading, conditioning.get(0u), inputs);
        clock.set_properties(sweeper);
        result = join(result, clock + S::coordinate(domain, n, sweeper));
    }
    for (SizeType i = 1u; i != count; ++i) {
        auto parameter = embed(leading, conditioning.get(i), inputs);
        parameter.set_properties(sweeper);
        result = join(result, parameter);
    }
    if (inputs.dimension() != 0u) {
        result = join(result, P::projection(domain, range(parameter_axes.dimension(), domain.dimension()), sweeper));
    }
    return result;
}

//! \details Evaluate l*f on each physical slab before integrating over
//! a disjoint temporal partition. Apply the row before taking a range to
//! retain cancellations between field components. The slabs share the
//! original parameter domain. Their reported time index and offset give
//! the absolute time interval for each field evaluation.
inline std::optional<DirectionalFlowIncrements> integrate_directional_observable(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationStep& step,
    const Matrix<FloatDPBounds>& direction,
    DegreeType field_degree = 5u,
    const ValidatedVectorMultivariateTaylorFunctionModelDP* conditioning = nullptr) {
    using X = FloatDPBounds;
    using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
    const FloatDP zero(0u, dp);
    const SizeType n = field.result_size();
    const SizeType conditioning_size = step.has_explicit_time()
                                         ? 1u + step.constant_parameter_domain().dimension()
                                         : 0u;
    if (n == 0u || (conditioning == nullptr && field.argument_size() != n + conditioning_size) ||
        direction.row_size() != 1u || direction.column_size() != n ||
        !step.has_evolve_model() || !step.has_reach_models() || !step.reach_time_index()) {
        return std::nullopt;
    }
    const auto* endpoint = dynamic_cast<const P*>(step.evolve_model().raw_pointer());
    const SizeType time_index = *step.reach_time_index();
    if (endpoint == nullptr || endpoint->result_size() != n ||
        time_index > endpoint->argument_size()) {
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
    const auto initial_domain = endpoint->domain();
    if (conditioning != nullptr) {
        if (!(conditioning->domain() == initial_domain)) {
            return std::nullopt;
        }
    }
    const Sweeper<FloatDP> field_sweeper = GradedSweeper<FloatDP>(dp, field_degree);
    const auto project_derivative = [&](const UpperBoxType& box, const StepSizeType& start, const StepSizeType& end) {
        const auto physical = cast_exact_box(box);
        const auto coordinates = conditioning != nullptr
                                   ? conditioned_directional_arguments(field, physical, start, end, *conditioning, field_sweeper)
                                   : P::identity(directional_field_domain(step, physical, start, end), field_sweeper);
        return cast_singleton(coefficient_matrix_product(direction, compose(field, coordinates)).range()[0u]);
    };
    return integrate_directional_reach_slabs(step, &initial_domain, project_derivative);
}

//! \brief Independently bound directional error on an already certified local flow.
//! \details The error from the local point polynomial is the signed integral
//! of l*f minus l*(P(x0,t)-x0), capped by the ordinary error-box support.
inline std::optional<DirectionalFlowCertificate> certify_directional_flow_error(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationStep& step,
    const Matrix<FloatDPBounds>& direction,
    DegreeType field_degree = 5u) {
    using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
    using X = FloatDPBounds;
    const FloatDP zero(0u, dp);
    if (step.reach_time_index() != field.result_size()) {
        return std::nullopt;
    }
    auto increments = integrate_directional_observable(field, step, direction, field_degree);
    if (!increments) {
        return std::nullopt;
    }
    DirectionalFlowCertificate result{{}, zero, zero, increments->maximum_derivative, std::move(increments->tube), increments->endpoint};
    result.tube_radii.reserve(step.reach_models().size());
    SizeType slab = 0u;
    for (const auto& model: step.reach_models()) {
        const auto& native = dynamic_cast<const P&>(*model.raw_pointer());
        const X error = result.tube_increments[slab++] - directional_polynomial_drift(direction, native);
        const FloatDP box = directional_box_radius(direction, native);
        if (!finite_interval(error) || !is_finite(box) || box < zero) {
            return std::nullopt;
        }
        const FloatDP radius = abs(error).upper_raw();
        result.tube_radii.push_back(radius < box ? radius : box);
    }
    const auto& endpoint = dynamic_cast<const P&>(*step.evolve_model().raw_pointer());
    const X endpoint_error = result.endpoint_increment - directional_polynomial_drift(direction, endpoint);
    result.endpoint_box_radius = directional_box_radius(direction, endpoint);
    if (!finite_interval(endpoint_error) || !is_finite(result.endpoint_box_radius) ||
        result.endpoint_box_radius < zero) {
        return std::nullopt;
    }
    const FloatDP radius = abs(endpoint_error).upper_raw();
    result.endpoint_radius = radius < result.endpoint_box_radius
                               ? radius
                               : result.endpoint_box_radius;
    return result;
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_DIRECTIONAL_FLOW_CERTIFICATE_HPP
