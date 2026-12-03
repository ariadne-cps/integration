/***************************************************************************
 *            src/exponential_series_integrator.cpp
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

/** @file src/exponential_series_integrator.cpp
 *  @brief First a posteriori exponential series solver.
 */

#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "algebra/matrix_semigroup.hpp"
#include "function/taylor_function.hpp"
#include "integration/exponential_bounder.hpp"
#include "integration/exponential_series_integrator.hpp"
#include "exponential_residual.hpp"

namespace Ariadne {
namespace {

using X = FloatDPBounds;
using P = ValidatedVectorMultivariateTaylorFunctionModelDP;

using ExponentialDetail::finite_interval;
using ExponentialDetail::residual_lipschitz;

//! \brief Require the native representation produced by the reference kernel.
const P& native_reference(const ValidatedVectorMultivariateFunctionPatch& patch) {
    const auto* concrete = dynamic_cast<const P*>(patch.raw_pointer());
    if (concrete == nullptr) {
        throw std::logic_error("Exponential reference is not a native DP Taylor patch");
    }
    return *concrete;
}

//! \brief Bound the infinity norm of a native patch's entire range.
FloatDP range_radius(const P& patch) {
    const auto values = patch.range();
    FloatDP result(0u, dp);
    for (SizeType i = 0u; i != patch.result_size(); ++i) {
        const X value = cast_singleton(values[i]);
        if (!finite_interval(value)) {
            throw FlowTimeStepException("Nonfinite exponential residual range");
        }
        const auto entry = abs(value).upper_raw();
        if (entry > result) {
            result = entry;
        }
    }
    return result;
}

//! \brief Enclose the initial states, reference path and correction ball.
//! \details Outward endpoints include the entire segment from each x0 to
//! its reference state and every segment from the latter to y+e.
ExactBoxType correction_domain(const ExactBoxType& initial, const UpperBoxType& reference,
                               const FloatDP& radius) {
    const auto reference_box = cast_exact_box(reference);
    ExactBoxType result(initial.dimension());
    for (SizeType i = 0u; i != initial.dimension(); ++i) {
        const X value = cast_singleton(reference_box[i]) + X(-radius, radius);
        const X original = cast_singleton(initial[i]);
        if (!finite_interval(value) || !finite_interval(original)) {
            throw FlowTimeStepException("Nonfinite exponential correction domain");
        }
        const FloatDP lower = original.lower_raw() < value.lower_raw() ? original.lower_raw() : value.lower_raw();
        const FloatDP upper = original.upper_raw() > value.upper_raw() ? original.upper_raw() : value.upper_raw();
        result[i] = IntervalDomainType(lower, upper);
    }
    return result;
}

//! \brief Add a certified correction once, preserving native polynomial data.
ValidatedVectorMultivariateFunctionPatch corrected(
    const ValidatedVectorMultivariateFunctionPatch& patch,
    const FloatDP& radius, const FloatDP& tolerance) {
    auto result = native_reference(patch);
    for (SizeType i = 0u; i != result.result_size(); ++i) {
        result.model(i).set_error(result.model(i).error() + P::ErrorType(radius));
    }
    if (!is_finite(result.error().raw()) || result.error().raw() > tolerance) {
        throw FlowTimeStepException("Exponential flow exceeds the requested accuracy");
    }
    // A finite uniform error does not by itself ensure a finite range.
    (void)range_radius(result);
    return ValidatedVectorMultivariateFunctionPatch(result);
}

} // namespace

ExponentialSeriesIntegrator::ExponentialSeriesIntegrator(
    StepMaximumError tolerance, SpacialOrder spatial_degree, TemporalOrder slab_degree,
    SizeType maximum_patches, MinimumStepSize minimum_step)
    : _tolerance(tolerance), _spatial_degree(spatial_degree), _slab_degree(slab_degree),
      _maximum_patches(maximum_patches), _minimum_step(minimum_step) {
    const FloatDP limit(cast_exact(tolerance.value()), dp);
    const FloatDP retry_limit(minimum_step.value(), dp);
    if (!is_finite(limit) || !(limit > FloatDP(0u, dp)) ||
        !is_finite(retry_limit) || !(retry_limit > FloatDP(0u, dp)) ||
        spatial_degree.value() == 0u || spatial_degree.value() > 64u ||
        slab_degree.value() == 0u || slab_degree.value() > 64u || maximum_patches == 0u) {
        throw std::invalid_argument("Invalid exponential series configuration");
    }
}

ValidatedIntegrationStep ExponentialSeriesIntegrator::step(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& duration, const StepSizeType& initial_time) const {
    const SizeType n = initial.dimension();
    if (n == 0u || field.result_size() != n || field.argument_size() != n ||
        !(duration > StepSizeType(0u))) {
        throw std::invalid_argument("Exponential series requires an autonomous equation and positive step");
    }
    const auto linear = exponential_linear_part(field, initial);
    const FloatDP limit(cast_exact(_tolerance.value()), dp);
    // Reserve room for the nonlinear correction and its outward addition.
    const FloatDP reference_limit = (X(limit) / X(8u, dp)).lower_raw();
    const FloatDP trial_radius = (X(limit) * X(3u, dp) / X(4u, dp)).lower_raw();
    if (!(reference_limit > FloatDP(0u, dp)) || !(trial_radius > FloatDP(0u, dp))) {
        throw FlowTimeStepException("Exponential accuracy budget underflow");
    }

    // Select the polynomial approximation to g(x0)=f(x0)-L*x0.
    // The chosen polynomial defines a deterministic reference forcing;
    // its approximation error is retained separately, not differentiated.
    const Sweeper<FloatDP> spatial_sweeper = GradedSweeper<FloatDP>(dp, _spatial_degree.value());
    const auto spatial_identity = P::identity(initial, spatial_sweeper);
    auto coefficient = compose(field, spatial_identity) - linear * spatial_identity;
    const Sweeper<FloatDP> reference_sweeper = TrivialSweeper<FloatDP>(dp);
    coefficient.set_properties(reference_sweeper);
    const FloatDP forcing_error = coefficient.error().raw();
    if (!is_finite(forcing_error)) {
        throw FlowTimeStepException("Nonfinite exponential forcing approximation");
    }
    for (SizeType i = 0u; i != n; ++i) {
        coefficient.model(i).set_error(0u);
    }
    const auto reference = exponential_polynomial_step(
        linear, std::vector<P>{coefficient}, duration, StepMaximumError(reference_limit.get_d()),
        _slab_degree, _maximum_patches, initial_time);

    // y is the exact forced linear reference, y'=L*y+p(x0), y(0)=x0.
    // g=f-L*x. Let d bound ||y-x0||, eps bound ||g(x0)-p(x0)||,
    // eta bound ||Dg|| on the hull of x0 and y+[-r,r], and K bound
    // the integral of ||exp(t*L)||. For each fixed x0 the correction
    // operator e -> integral exp((t-s)*L)*(g(y+e)-p(x0)) ds
    // maps the continuous-path ball of radius r into itself if
    // K*(eps+eta*(d+r)) < r, and is a contraction if K*eta < 1.
    // This establishes existence and the tube without any a priori
    // Euler or exponential bounder; neither y's derivative nor an
    // unknown Taylor-model remainder is differentiated.
    const auto identity = P::identity(initial, reference_sweeper);
    FloatDP displacement(0u, dp);
    for (const auto& patch: reference.reach_models()) {
        const auto& native = native_reference(patch);
        const auto domain = native.domain();
        const FloatDP entry = range_radius(native - embed(identity, domain[n]));
        if (entry > displacement) {
            displacement = entry;
        }
    }
    const auto eta = residual_lipschitz(field, correction_domain(initial, reference.reach(), trial_radius), linear);
    const auto logarithmic_norm = log_norm(linear);
    if (!eta || !is_finite(logarithmic_norm.raw())) {
        throw FlowTimeStepException("Inconclusive exponential residual Jacobian");
    }
    const X elapsed(duration, dp);
    if (!finite_interval(elapsed) || elapsed.lower_raw() <= FloatDP(0u, dp)) {
        throw FlowTimeStepException("Invalid exponential semigroup horizon");
    }
    const auto integral = semigroup_integral_bound(logarithmic_norm, elapsed);
    if (!is_finite(integral.raw())) {
        throw FlowTimeStepException("Nonfinite exponential semigroup integral");
    }
    const X contraction = X(integral.raw()) * X(*eta);
    const X defect = X(integral.raw()) * (X(forcing_error) + X(*eta) * X(displacement));
    const X image_radius = defect + contraction * X(trial_radius);
    const X one(1u, dp);
    if (!finite_interval(contraction) || !finite_interval(defect) || !finite_interval(image_radius) ||
        !(contraction.upper_raw() < one.lower_raw()) ||
        !(image_radius.upper_raw() < trial_radius)) {
        throw FlowTimeStepException("Exponential residual does not certify the requested step");
    }
    // The fixed point is already known to lie in the trial ball. The
    // inequality ||e|| <= defect+q*||e|| gives a tighter uniform radius.
    const X refined = defect / (one - contraction);
    const FloatDP radius = finite_interval(refined) && refined.upper_raw() < image_radius.upper_raw()
        ? refined.upper_raw() : image_radius.upper_raw();
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    std::optional<UpperBoxType> tube_box;
    for (const auto& patch: reference.reach_models()) {
        const auto reach = corrected(patch, radius, limit);
        const UpperBoxType reach_box(reach.range());
        tube_box = tube_box ? hull(*tube_box, reach_box) : reach_box;
        reaches.append(reach);
    }
    const auto endpoint = corrected(reference.evolve_model(), radius, limit);
    return ValidatedIntegrationStep(duration, *tube_box, UpperBoxType(endpoint.range()),
                                    {}, std::move(reaches), endpoint, initial_time,
                                    n, false, ExactBoxType(0u), initial_time);
}

ValidatedIntegrationStep ExponentialSeriesIntegrator::step(const ValidatedIntegrationRequest& request) const {
    const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
    if (field == nullptr || request.has_explicit_time() || request.has_initial_mapping() ||
        request.constant_parameter_domain().dimension() != 0u) {
        throw std::invalid_argument("Exponential series currently supports fresh autonomous equation steps only");
    }
    StepSizeType duration = request.time_step();
    const StepSizeType retry_limit(_minimum_step.value());
    for (unsigned retry = 0u; ; ++retry) {
        try {
            auto result = step(*field, request.initial(), duration, request.initial_time());
            if (request.has_bounding_box() &&
                not definitely(subset(cast_exact_box(result.reach()), cast_exact_box(request.bounding_box())))) {
                throw FlowTimeStepException("Exponential flow exceeds the supplied state bound");
            }
            return result;
        } catch (const FlowTimeStepException&) {
            if (!request.step_size_is_maximum() || retry >= 64u) {
                throw;
            }
            duration = hlf(duration);
            if (duration < retry_limit) {
                throw;
            }
        }
    }
}

} // namespace Ariadne
