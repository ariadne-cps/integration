/***************************************************************************
 *            src/directional_flow.hpp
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

/** @file src/directional_flow.hpp
 *  @brief Directional flow certificates and fixed-chart continuation.
 */
#ifndef ARIADNE_DIRECTIONAL_FLOW_HPP
#define ARIADNE_DIRECTIONAL_FLOW_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>
#include "exponential_polynomial.hpp"
#include "flow_argument_coordinates.hpp"
#include "integration/validated_integration_step.hpp"
#include "state_jacobian_bound.hpp"
#include <stdexcept>
#include <utility>
#include "integration/validated_integration_request.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Choose a candidate approximate left null direction of a point Jacobian.
//! \details Row elimination is heuristic and is never used as a proof of
//! conservation. Scale columns before eliminating, track the row operations,
//! and normalize the first unused row by its largest absolute coefficient.
//! Preserve the legacy DP dyadic grid; native MP keeps the selected bit count.
//! Every returned direction is simply an exact point row of weights; even
//! a completely erroneous rank decision cannot invalidate certification.
template<class Raw>
std::optional<Matrix<Bounds<Raw>>> choose_near_null_direction(
    const Matrix<Bounds<Raw>>& linear, typename Raw::PrecisionType precision) {
    using X = Bounds<Raw>;
    const SizeType n = linear.row_size();
    if (n == 0u || linear.column_size() != n) return std::nullopt;
    const auto rnd = Raw::ROUND_TO_NEAREST;
    const Raw zero(0u, precision), one(1u, precision);
    const auto magnitude = [&](const Raw& value) { return abs(rnd, value); };
    std::vector<std::vector<Raw>> a(n, std::vector<Raw>(n, zero));
    std::vector<std::vector<Raw>> weights(n, std::vector<Raw>(n, zero));
    for (SizeType i = 0u; i != n; ++i) {
        weights[i][i] = one;
        for (SizeType j = 0u; j != n; ++j) {
            const X entry = linear[i][j];
            if (entry.lower_raw().precision() != precision || entry.upper_raw().precision() != precision ||
                !finite_interval(entry) || entry.lower_raw() != entry.upper_raw())
                return std::nullopt;
            a[i][j] = entry.lower_raw();
        }
    }
    for (SizeType j = 0u; j != n; ++j) {
        Raw scale = zero;
        for (SizeType i = 0u; i != n; ++i) scale = max(scale, magnitude(a[i][j]));
        if (scale > zero)
            for (SizeType i = 0u; i != n; ++i) a[i][j] = div(rnd, a[i][j], scale);
    }
    const Raw threshold = mul(rnd, mul(rnd, Raw(128u, precision), Raw::eps(precision)), Raw(n, precision));
    SizeType rank = 0u;
    for (SizeType j = 0u; j != n && rank != n; ++j) {
        SizeType pivot = rank;
        for (SizeType i = rank + 1u; i != n; ++i)
            if (magnitude(a[i][j]) > magnitude(a[pivot][j])) pivot = i;
        if (magnitude(a[pivot][j]) <= threshold) continue;
        std::swap(a[rank], a[pivot]);
        std::swap(weights[rank], weights[pivot]);
        for (SizeType i = rank + 1u; i != n; ++i) {
            const Raw factor = div(rnd, a[i][j], a[rank][j]);
            for (SizeType k = 0u; k != n; ++k) {
                a[i][k] = sub(rnd, a[i][k], mul(rnd, factor, a[rank][k]));
                weights[i][k] = sub(rnd, weights[i][k], mul(rnd, factor, weights[rank][k]));
                if (!is_finite(a[i][k]) || !is_finite(weights[i][k])) return std::nullopt;
            }
        }
        ++rank;
    }
    if (rank == n) return std::nullopt;
    SizeType largest = 0u;
    for (SizeType j = 1u; j != n; ++j)
        if (magnitude(weights[rank][j]) > magnitude(weights[rank][largest])) largest = j;
    const Raw scale = weights[rank][largest];
    if (!is_finite(scale) || scale == zero) return std::nullopt;
    Matrix<X> direction(1u, n, X(zero));
    for (SizeType j = 0u; j != n; ++j) {
        Raw normalized = div(rnd, weights[rank][j], scale);
        // Keep the historical DP grid; MP retains the complete native row.
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            const Raw grid(16777216u, precision);
            normalized = div(rnd, round(mul(rnd, normalized, grid)), grid);
        }
        if (!is_finite(normalized)) return std::nullopt;
        direction[0u][j] = X(normalized);
    }
    return direction;
}

inline std::optional<Matrix<FloatDPBounds>> choose_near_null_direction(
    const Matrix<FloatDPBounds>& linear) {
    return choose_near_null_direction<FloatDP>(linear, dp);
}

//! \brief Upper bounds on the directional error of the original point polynomials.
//! \details Tube entries follow the original ordered reach partition; the
//! independent endpoint is certified separately. The box radius is the
//! conventional projection of its native independent remainder box.
template<class Raw>
struct TypedDirectionalFlowCertificate {
    std::vector<Raw> tube_radii;
    Raw endpoint_radius;
    Raw endpoint_box_radius;
    Raw maximum_derivative;
    std::vector<Bounds<Raw>> tube_increments;
    Bounds<Raw> endpoint_increment;
};

using DirectionalFlowCertificate = TypedDirectionalFlowCertificate<FloatDP>;

//! \brief Bound the support of a native independent error box in a fixed direction.
template<class Raw>
Raw directional_box_radius(
    const Matrix<Bounds<Raw>>& direction,
    const ValidatedVectorMultivariateTaylorFunctionModel<Raw>& patch) {
    using X = Bounds<Raw>;
    X radius(0u, patch.precision());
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
template<class Raw>
Bounds<Raw> directional_polynomial_drift(
    const Matrix<Bounds<Raw>>& direction,
    ValidatedVectorMultivariateTaylorFunctionModel<Raw> patch) {
    using P = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const SizeType n = patch.result_size();
    const Sweeper<Raw> sweeper = TrivialSweeper<Raw>(patch.precision());
    patch.clobber();
    patch.set_properties(sweeper);
    const auto domain = patch.domain();
    const P identity = domain.dimension() == n ? P::identity(domain, sweeper)
                                               : P::projection(domain, range(0u, n), sweeper);
    const auto projected = coefficient_matrix_product<Raw>(direction, patch - identity);
    const auto enclosure = projected.range()[0u];
    return Bounds<Raw>(enclosure.lower_bound().raw(), enclosure.upper_bound().raw());
}

//! \brief Enclose signed increments of a physical observable on a certified tube.
template<class Raw>
struct TypedDirectionalFlowIncrements {
    std::vector<Bounds<Raw>> tube;
    Bounds<Raw> endpoint;
    Raw maximum_derivative;
};

template<class Raw>
struct TypedDirectionalDerivativeSlab {
    StepSizeType left;
    StepSizeType right;
    Bounds<Raw> derivative;
};

using DirectionalFlowIncrements = TypedDirectionalFlowIncrements<FloatDP>;
using DirectionalDerivativeSlab = TypedDirectionalDerivativeSlab<FloatDP>;

// Integrate chronologically ordered slabs, including point sections.
// Consecutive slabs need only a linear scan. For overlapping intervals,
// integrate disjoint time segments and record a bound for each original slab.
// Active slabs certify the same admissible trajectories on the overlapping
// time interval, so their physical derivative bounds can be intersected.
// They need not use the same free input coordinates.
template<class Raw>
std::optional<TypedDirectionalFlowIncrements<Raw>> integrate_directional_slabs(
    const std::vector<TypedDirectionalDerivativeSlab<Raw>>& slabs, const StepSizeType& start,
    const StepSizeType& finish, typename Raw::PrecisionType precision) {
    using X = Bounds<Raw>;
    const Raw zero(0u, precision);
    // Precision belongs to the whole proof, including point sections.
    if (finish < start) return std::nullopt;
    for (const auto& slab: slabs) {
        if (slab.derivative.lower_raw().precision() != precision ||
            slab.derivative.upper_raw().precision() != precision ||
            !finite_interval(slab.derivative))
            return std::nullopt;
    }
    TypedDirectionalFlowIncrements<Raw> result{std::vector<X>(slabs.size(), X(zero)), X(zero), zero};
    const auto integrate_interval = [&](const X& derivative, const StepSizeType& duration) -> std::optional<X> {
        const X length(duration, precision);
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
        Raw lower = slabs[active.front()].derivative.lower_raw();
        Raw upper = slabs[active.front()].derivative.upper_raw();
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

//! \brief Compatibility adapter for existing DP directional producers.
inline std::optional<DirectionalFlowIncrements> integrate_directional_slabs(
    const std::vector<DirectionalDerivativeSlab>& slabs, const StepSizeType& start,
    const StepSizeType& finish) {
    return integrate_directional_slabs<FloatDP>(slabs, start, finish, dp);
}

//! \brief Original argument domain after removing the reach time coordinate.
inline BoxDomainType directional_parameter_domain(const BoxDomainType& reach_domain, SizeType time_index) {
    return product(reach_domain[range(0u, time_index)], reach_domain[range(time_index + 1u, reach_domain.size())]);
}

// Integrate a bound on the physical directional derivative over the ordered
// time partition. Equations retain their common non-time domain. Inclusion
// slabs can have independent input suffixes: the derivative enclosure is
// evaluated on each physical slab box, not on its input coordinates.
template<class Raw, class ProjectDerivative>
std::optional<TypedDirectionalFlowIncrements<Raw>> integrate_directional_reach_slabs(
    const ValidatedIntegrationStep& step, const BoxDomainType* common_parameters,
    const ProjectDerivative& project_derivative, typename Raw::PrecisionType precision) {
    using X = Bounds<Raw>;
    using Native = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    if (!step.reach_time_index()) return std::nullopt;
    const SizeType time_index = *step.reach_time_index();
    const auto offset = step.reach_time_offset();
    std::vector<TypedDirectionalDerivativeSlab<Raw>> slabs;
    slabs.reserve(step.reach_models().size());
    for (const auto& model: step.reach_models()) {
        const auto* native = dynamic_cast<const Native*>(model.raw_pointer());
        if (native == nullptr || native->precision() != precision || time_index >= native->argument_size()) {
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
        X derivative(0u, precision);
        if (right > left) {
            if constexpr (std::is_same_v<Raw, FloatDP>)
                derivative = project_derivative(UpperBoxType(native->range()), left + offset, right + offset);
            else
                derivative = project_derivative(native->range(), left + offset, right + offset);
            if (!finite_interval(derivative)) {
                return std::nullopt;
            }
        }
        slabs.push_back({left, right, derivative});
    }
    return integrate_directional_slabs<Raw>(slabs, step.initial_time() - offset, step.final_time() - offset, precision);
}

template<class ProjectDerivative>
std::optional<DirectionalFlowIncrements> integrate_directional_reach_slabs(
    const ValidatedIntegrationStep& step, const BoxDomainType* common_parameters,
    const ProjectDerivative& project_derivative) {
    return integrate_directional_reach_slabs<FloatDP>(step, common_parameters, project_derivative, dp);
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
template<class Raw>
ValidatedVectorMultivariateTaylorFunctionModel<Raw> conditioned_directional_arguments(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& physical,
    const StepSizeType& start, const StepSizeType& end,
    const ValidatedVectorMultivariateTaylorFunctionModel<Raw>& conditioning,
    const Sweeper<Raw>& sweeper, const BoxDomainType& inputs = BoxDomainType(0u)) {
    using P = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    using S = ValidatedScalarMultivariateTaylorFunctionModel<Raw>;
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

//! \brief Native evaluation box inside the outward DP function chart.
template<class Raw, class PhysicalBox>
Vector<Bounds<Raw>> directional_evaluation_arguments(const ExactBoxType& domain,
    const PhysicalBox& box, const StepSizeType& start, const StepSizeType& end,
    bool has_time_axis, typename Raw::PrecisionType precision) {
    using X = Bounds<Raw>;
    Vector<X> arguments(domain.dimension(), precision);
    for (SizeType i = 0u; i != domain.dimension(); ++i)
        arguments[i] = X(Raw(Dyadic(domain[i].lower_bound()), down, precision),
                         Raw(Dyadic(domain[i].upper_bound()), up, precision));
    for (SizeType i = 0u; i != box.dimension(); ++i)
        arguments[i] = X(box[i].lower_bound().raw(), box[i].upper_bound().raw());
    if (has_time_axis)
        arguments[box.dimension()] = X(Raw(start, down, precision), Raw(end, up, precision));
    return arguments;
}

//! \details Evaluate l*f on each physical slab before integrating over
//! a disjoint temporal partition. Apply the row before taking a range to
//! retain cancellations between field components. The slabs share the
//! original parameter domain. Their reported time index and offset give
//! the absolute time interval for each field evaluation.
template<class Raw>
std::optional<TypedDirectionalFlowIncrements<Raw>> integrate_directional_observable(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationStep& step,
    const Matrix<Bounds<Raw>>& direction, typename Raw::PrecisionType precision,
    DegreeType field_degree = 5u,
    const ValidatedVectorMultivariateTaylorFunctionModel<Raw>* conditioning = nullptr) {
    using X = Bounds<Raw>;
    using P = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const Raw zero(0u, precision);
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
    if (endpoint == nullptr || endpoint->precision() != precision || endpoint->result_size() != n ||
        time_index > endpoint->argument_size()) {
        return std::nullopt;
    }
    bool nonzero = false;
    for (SizeType j = 0u; j != n; ++j) {
        const X entry = direction[0u][j];
        if (entry.lower_raw().precision() != precision || entry.upper_raw().precision() != precision ||
            !finite_interval(entry) || entry.lower_raw() != entry.upper_raw()) {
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
        if (conditioning->precision() != precision || !(conditioning->domain() == initial_domain)) {
            return std::nullopt;
        }
    }
    const Sweeper<Raw> field_sweeper = GradedSweeper<Raw>(precision, field_degree);
    const auto project_derivative = [&](const auto& box, const StepSizeType& start, const StepSizeType& end) -> X {
        // DP is only the static function chart in the native MP path.
        const auto physical = [&]() {
            if constexpr (std::is_same_v<Raw, FloatDP>) return cast_exact_box(box);
            else return outward_function_chart(box, precision);
        }();
        const auto coordinates = conditioning != nullptr
                                   ? conditioned_directional_arguments<Raw>(field, physical, start, end, *conditioning, field_sweeper)
                                   : P::identity(directional_field_domain(step, physical, start, end), field_sweeper);
        const auto projected = coefficient_matrix_product<Raw>(direction, compose(field, coordinates));
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            return cast_singleton(projected.range()[0u]);
        } else {
            // Restrict the observation to the original native slab box and
            // exact time interval. The rounded chart is not the proof box.
            return projected(directional_evaluation_arguments<Raw>(projected.domain(), box, start, end,
                conditioning != nullptr || step.has_explicit_time(), precision))[0u];
        }
    };
    return integrate_directional_reach_slabs<Raw>(step, &initial_domain, project_derivative, precision);
}

inline std::optional<DirectionalFlowIncrements> integrate_directional_observable(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationStep& step,
    const Matrix<FloatDPBounds>& direction,
    DegreeType field_degree = 5u,
    const ValidatedVectorMultivariateTaylorFunctionModelDP* conditioning = nullptr) {
    return integrate_directional_observable<FloatDP>(field, step, direction, dp, field_degree, conditioning);
}

//! \brief Independently bound directional error on an already certified local flow.
//! \details The error from the local point polynomial is the signed integral
//! of l*f minus l*(P(x0,t)-x0), capped by the ordinary error-box support.
template<class Raw>
std::optional<TypedDirectionalFlowCertificate<Raw>> certify_directional_flow_error(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationStep& step,
    const Matrix<Bounds<Raw>>& direction, typename Raw::PrecisionType precision,
    DegreeType field_degree = 5u) {
    using P = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    using X = Bounds<Raw>;
    const Raw zero(0u, precision);
    if (step.reach_time_index() != field.result_size()) {
        return std::nullopt;
    }
    auto increments = integrate_directional_observable<Raw>(field, step, direction, precision, field_degree);
    if (!increments) {
        return std::nullopt;
    }
    TypedDirectionalFlowCertificate<Raw> result{{}, zero, zero, increments->maximum_derivative, std::move(increments->tube), increments->endpoint};
    result.tube_radii.reserve(step.reach_models().size());
    SizeType slab = 0u;
    for (const auto& model: step.reach_models()) {
        const auto& native = dynamic_cast<const P&>(*model.raw_pointer());
        const X error = result.tube_increments[slab++] - directional_polynomial_drift<Raw>(direction, native);
        const Raw box = directional_box_radius<Raw>(direction, native);
        if (!finite_interval(error) || !is_finite(box) || box < zero) {
            return std::nullopt;
        }
        const Raw radius = abs(error).upper_raw();
        result.tube_radii.push_back(radius < box ? radius : box);
    }
    const auto& endpoint = dynamic_cast<const P&>(*step.evolve_model().raw_pointer());
    const X endpoint_error = result.endpoint_increment - directional_polynomial_drift<Raw>(direction, endpoint);
    result.endpoint_box_radius = directional_box_radius<Raw>(direction, endpoint);
    if (!finite_interval(endpoint_error) || !is_finite(result.endpoint_box_radius) ||
        result.endpoint_box_radius < zero) {
        return std::nullopt;
    }
    const Raw radius = abs(endpoint_error).upper_raw();
    result.endpoint_radius = radius < result.endpoint_box_radius
                               ? radius
                               : result.endpoint_box_radius;
    return result;
}

inline std::optional<DirectionalFlowCertificate> certify_directional_flow_error(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationStep& step,
    const Matrix<FloatDPBounds>& direction, DegreeType field_degree = 5u) {
    return certify_directional_flow_error<FloatDP>(field, step, direction, dp, field_degree);
}

//! \brief Experimental direction for a general, possibly nonsingular field.
//! \details Prefer the existing near-null selector. Otherwise compare
//! every two-coordinate sum and difference by the L1 norm of l*J,
//! with global scaling to avoid overflow. This deliberately inexpensive
//! heuristic is NOT a certificate or a claim of conservation. Unit
//! dyadic weights give an exact invertible chart. No model-specific row.
//! A full-rank field can have no useful direction; measure that explicitly.
inline std::optional<Matrix<FloatDPBounds>> choose_chart_direction(
    const Matrix<FloatDPBounds>& linear) {
    using X = FloatDPBounds;
    const auto near_null = choose_near_null_direction(linear);
    if (near_null.has_value()) {
        return near_null;
    }
    const SizeType n = linear.row_size();
    if (n < 2u || linear.column_size() != n) {
        return std::nullopt;
    }
    double scale = 0.0;
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            const X entry = linear[i][j];
            if (!finite_interval(entry) || entry.lower_raw() != entry.upper_raw()) {
                return std::nullopt;
            }
            scale = std::max(scale, std::abs(entry.lower_raw().get_d()));
        }
    }
    double best = std::numeric_limits<double>::infinity();
    std::optional<Matrix<X>> result;
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = i + 1u; j != n; ++j) {
            for (const int sign: {-1, 1}) {
                double score = 0.0;
                for (SizeType k = 0u; k != n; ++k) {
                    score += std::abs(linear[i][k].lower_raw().get_d() / scale +
                                      sign * linear[j][k].lower_raw().get_d() / scale);
                }
                if (score < best) {
                    best = score;
                    Matrix<X> candidate(1u, n, X(0u, dp));
                    candidate[0u][i] = X(1u, dp);
                    candidate[0u][j] = X(sign, dp);
                    result = std::move(candidate);
                }
            }
        }
    }
    return result;
}

//! \brief Fixed exact linear chart replacing one state coordinate by l*x.
//! \details Require a unit pivot in the point row. The inverse is the
//! identity except for that row, which has negative off-pivot weights and
//! unit diagonal. Both matrices are exact dyadic point matrices. This
//! construction never assumes the direction is a conserved quantity.
class DirectionalFlowChart {
  public:
    using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
    using X = FloatDPBounds;

    explicit DirectionalFlowChart(const Matrix<X>& direction)
        : _direction(direction), _forward(direction.column_size(), direction.column_size(), X(0u, dp)),
          _inverse(_forward), _pivot(direction.column_size()) {
        const SizeType n = direction.column_size();
        const FloatDP one(1u, dp);
        if (n == 0u || direction.row_size() != 1u) {
            throw std::invalid_argument("Directional chart requires a nonempty row");
        }
        for (SizeType i = 0u; i != n; ++i) {
            const X weight = direction[0u][i];
            if (!finite_interval(weight) || weight.lower_raw() != weight.upper_raw()) {
                throw std::invalid_argument("Directional chart requires finite point weights");
            }
            if (_pivot == n && weight.lower_raw() == one) {
                _pivot = i;
            }
            _forward[i][i] = X(one);
            _inverse[i][i] = X(one);
        }
        if (_pivot == n) {
            throw std::invalid_argument("Directional chart requires a positive unit pivot");
        }
        for (SizeType j = 0u; j != n; ++j) {
            _forward[_pivot][j] = direction[0u][j];
            if (j != _pivot) {
                _inverse[_pivot][j] = -direction[0u][j];
            }
        }
    }

    SizeType pivot() const { return _pivot; }
    const Matrix<X>& direction() const { return _direction; }
    const Matrix<X>& inverse() const { return _inverse; }

    //! \brief Encode a physical patch, including all its native errors.
    P encode(const P& physical) const {
        return coefficient_matrix_product(_forward, physical);
    }

    //! \brief Materialize a conservative physical patch without altering the chart.
    P physical(const P& coordinates) const {
        return coefficient_matrix_product(_inverse, coordinates);
    }

    //! \brief Evaluate a linear physical observable directly in chart coordinates.
    //! \details Never box the physical components before applying the row.
    P observable(const Matrix<X>& row, const P& coordinates) const {
        const Matrix<X> projected(row * _inverse);
        return coefficient_matrix_product(projected, coordinates);
    }

  private:
    Matrix<X> _direction;
    Matrix<X> _forward;
    Matrix<X> _inverse;
    SizeType _pivot;
};

//! \brief A chart-valued tube and independently composed endpoint.
//! \details The coordinate maps share the original arguments. The
//! chart inverse, not their componentwise physical box, defines the
//! represented set. No common physical step is fabricated from them.
struct DirectionalChartStep {
    std::vector<DirectionalFlowChart::P> reaches;
    DirectionalFlowChart::P endpoint;
    bool endpoint_integral_used = true;
};

//! \brief Replace a single output model by the old directional map plus a certified integral.
//! \details A genuine signed interval increment is added in validated
//! Taylor arithmetic. For a conservative field no exact-zero assumption
//! is made. The other coordinates retain the independently composed
//! ordinary flow bounds. The two certificates hold for the same exact
//! trajectory and original parameter, hence their conjunction is sound.
inline DirectionalFlowChart::P directional_chart_update(
    DirectionalFlowChart::P physical,
    DirectionalFlowChart::P previous,
    SizeType pivot,
    const FloatDPBounds& increment) {
    if (not(physical.domain() == previous.domain()) ||
        physical.result_size() != previous.result_size() ||
        pivot >= physical.result_size() || !finite_interval(increment)) {
        throw std::invalid_argument("Incompatible directional coordinate update");
    }
    const auto sweeper = physical.model(pivot).sweeper();
    previous.set_properties(sweeper);
    const auto change = ValidatedTaylorModelDP::constant(
        physical.argument_size(), increment, sweeper);
    physical.model(pivot) = previous.model(pivot) + change;
    return physical;
}

//! \brief Continue a validated autonomous step in fixed chart coordinates.
//! \pre Local maps and integral certificate certify the same physical
//! field, initial domain, and direction. The caller must compute the
//! certificate from this very step. The previous chart map must
//! represent the carried physical state in that initial domain.
//! \details Ordinary composition on a conservative inverse image supplies
//! all nonpivot coordinates. The pivot is propagated independently by
//! integrating its derivative on the certified tube, not by projecting
//! the rounded local endpoint polynomial. Every reach patch uses the
//! same previous chart, never the preceding slab's endpoint.
inline DirectionalChartStep compose_directional_chart_step(
    const DirectionalFlowChart& chart,
    const DirectionalFlowChart::P& previous,
    const ValidatedIntegrationStep& local,
    const DirectionalFlowCertificate& certificate,
    bool prefer_smaller_error = false) {
    using P = DirectionalFlowChart::P;
    const auto physical = chart.physical(previous);
    const auto composed = compose_validated_flow_step(local,
                                                      ValidatedVectorMultivariateFunctionPatch(physical));
    if (composed.reach_models().size() != certificate.tube_increments.size()) {
        throw std::invalid_argument("Incompatible directional chart reach partition");
    }
    // Ordinary composition appends reach time after the carried arguments
    // and uses the carried DP Taylor patch as its composition backend.
    const auto native = [](const ValidatedVectorMultivariateFunctionPatch& patch) -> const P& {
        return dynamic_cast<const P&>(patch.reference());
    };
    // A nonconservative field can have a large, parameter-dependent
    // increment. Replacing the projected ordinary map by a uniform
    // integral then destroys dependence on the original arguments.
    // In the guarded experiment compare two independently certified
    // coordinate models and retain the one with smaller native error.
    // This is a selection heuristic, not a proof of smaller range.
    const auto update = [&](const P& ordinary, const P& prior,
                            const FloatDPBounds& increment, bool& used_integral) {
        auto updated = directional_chart_update(ordinary, prior, chart.pivot(), increment);
        used_integral = true;
        if (prefer_smaller_error) {
            const auto projected = coefficient_matrix_product(chart.direction(), ordinary);
            if (projected.model(0u).error().raw() < updated.model(chart.pivot()).error().raw()) {
                updated.model(chart.pivot()) = projected.model(0u);
                used_integral = false;
            }
        }
        return updated;
    };
    std::vector<P> reaches;
    reaches.reserve(composed.reach_models().size());
    SizeType index = 0u;
    for (const auto& model: composed.reach_models()) {
        const auto domain = model.domain();
        const auto lifted = embed(previous, domain[previous.argument_size()]);
        bool used_integral = false;
        reaches.push_back(update(native(model), lifted, certificate.tube_increments[index],
                                 used_integral));
        ++index;
    }
    bool endpoint_integral_used = false;
    auto endpoint = update(native(composed.evolve_model()), previous,
                           certificate.endpoint_increment, endpoint_integral_used);
    return {std::move(reaches), std::move(endpoint), endpoint_integral_used};
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_DIRECTIONAL_FLOW_HPP
