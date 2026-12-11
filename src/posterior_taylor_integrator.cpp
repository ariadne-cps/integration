/***************************************************************************
 *            src/posterior_taylor_integrator.cpp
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

/** @file src/posterior_taylor_integrator.cpp
 *  @brief Classical polynomial flow candidates and independent correction proof.
 */

#include "integration/posterior_taylor_integrator.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

#include "function/taylor_function.hpp"
#include "graded_flow_candidate.hpp"
#include "integration/posterior_correction.hpp"
#include "state_jacobian_bound.hpp"

namespace Ariadne {
namespace {

using X = FloatDPBounds;
using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using S = ValidatedScalarMultivariateTaylorFunctionModelDP;

using IntegrationDetail::finite_interval;
using IntegrationDetail::residual_lipschitz;

//! \brief Enclose the infinity norm of every value of a native patch.
FloatDP patch_radius(const P& patch) {
    const auto enclosure = patch.range();
    FloatDP radius(0u, dp);
    for (SizeType i = 0u; i != patch.result_size(); ++i) {
        const X value = cast_singleton(enclosure[i]);
        if (!finite_interval(value)) {
            throw FlowTimeStepException("Nonfinite Taylor posterior patch range");
        }
        const FloatDP entry = abs(value).upper_raw();
        if (entry > radius) {
            radius = entry;
        }
    }
    return radius;
}

//! \brief A convex box containing every candidate state and trial correction.
ExactBoxType expanded_candidate(const P& patch, const FloatDP& radius) {
    const auto enclosure = cast_exact_box(UpperBoxType(patch.range()));
    ExactBoxType result(patch.result_size());
    for (SizeType i = 0u; i != patch.result_size(); ++i) {
        const X value = cast_singleton(enclosure[i]) + X(-radius, radius);
        if (!finite_interval(value)) {
            throw FlowTimeStepException("Nonfinite Taylor posterior trial domain");
        }
        result[i] = IntervalDomainType(value.lower_raw(), value.upper_raw());
    }
    return result;
}

//! \brief Construct a classical Taylor polynomial from the graded field jet.
//! \details For L=0, r_j=h^j*j!*[s^j]f(Y(s),t0+s,a). Integration of
//! the formal series gives p=x0+s*sum_j r_j*(s/h)^j/(j+1)!.
//! Horner evaluation and coefficient materialization may round. Select
//! the resulting point polynomial, then recalculate both p(0)-x0 and
//! p'-f(p) in the independent certificate.
P taylor_candidate(const ValidatedVectorMultivariateFunction& field,
                   const Matrix<X>& zero_linear, const ExactBoxType& initial,
                   const ExactBoxType& parameters, const StepSizeType& initial_time,
                   const StepSizeType& duration, DegreeType spatial_degree,
                   DegreeType temporal_degree) {
    const auto coefficients = graded_flow_residual_coefficients(
        field, zero_linear, initial, parameters, initial_time, duration,
        spatial_degree, static_cast<DegreeType>(temporal_degree - 1u));
    const auto domain = coefficients.front().domain();
    const SizeType n = initial.dimension();
    const SizeType time_index = domain.dimension();
    const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
    const auto identity = time_index == n ? P::identity(domain, sweeper)
                                          : P::projection(domain, range(0u, n), sweeper);
    const IntervalDomainType time_domain(StepSizeType(0u), duration);
    const auto embedded = embed(identity, time_domain);
    const auto time = S::coordinate(embedded.domain(), time_index, sweeper);
    const auto unit_time = time / X(duration, dp);
    auto integrated = embed(coefficients.back(), time_domain);
    for (SizeType j = coefficients.size() - 1u; j != 0u; --j) {
        integrated = embed(coefficients[j - 1u], time_domain) +
                     (unit_time / X(static_cast<unsigned>(j + 1u), dp)) * integrated;
    }
    auto candidate = embedded + time * integrated;
    if (!is_finite(candidate.error().raw())) {
        throw FlowTimeStepException("Nonfinite Taylor candidate coefficients");
    }
    for (SizeType i = 0u; i != n; ++i) {
        candidate.model(i).set_error(0u);
    }
    (void)patch_radius(candidate);
    return candidate;
}

//! \brief Evaluate the field on the point polynomial in physical argument order.
P field_on_candidate(const ValidatedVectorMultivariateFunction& field, P candidate,
                     const StepSizeType& initial_time, SizeType parameter_count,
                     bool timed, const Sweeper<FloatDP>& evaluation_sweeper) {
    candidate.set_properties(evaluation_sweeper);
    if (!timed) {
        return compose(field, candidate);
    }
    const auto domain = candidate.domain();
    const SizeType n = candidate.result_size();
    const auto clock = S::coordinate(domain, n + parameter_count, evaluation_sweeper) +
                       X(initial_time, dp);
    auto arguments = join(candidate, clock);
    for (SizeType j = 0u; j != parameter_count; ++j) {
        arguments = join(arguments, S::coordinate(domain, n + j, evaluation_sweeper));
    }
    return compose(field, arguments);
}

//! \brief Attach a separately proved uniform correction to one native patch.
P with_correction(P patch, const FloatDP& radius, const FloatDP& tolerance) {
    for (SizeType i = 0u; i != patch.result_size(); ++i) {
        patch.model(i).set_error(patch.model(i).error() + P::ErrorType(radius));
    }
    if (!is_finite(patch.error().raw()) || patch.error().raw() > tolerance) {
        throw FlowTimeStepException("Taylor posterior flow exceeds requested accuracy");
    }
    (void)patch_radius(patch);
    return patch;
}

} // namespace

PosteriorTaylorIntegrator::PosteriorTaylorIntegrator(
    StepMaximumError tolerance, SpacialOrder spatial_degree, TemporalOrder temporal_degree,
    MinimumStepSize minimum_step)
    : _tolerance(tolerance), _spatial_degree(spatial_degree),
      _temporal_degree(temporal_degree), _minimum_step(minimum_step) {
    const FloatDP limit(cast_exact(tolerance.value()), dp);
    const FloatDP retry_limit(minimum_step.value(), dp);
    if (!is_finite(limit) || !(limit > FloatDP(0u, dp)) ||
        !is_finite(retry_limit) || !(retry_limit > FloatDP(0u, dp)) ||
        spatial_degree.value() == 0u || spatial_degree.value() > 64u ||
        temporal_degree.value() == 0u || temporal_degree.value() > 9u) {
        throw std::invalid_argument("Invalid posterior Taylor configuration");
    }
}

PosteriorTaylorIntegrator* PosteriorTaylorIntegrator::clone() const {
    return new PosteriorTaylorIntegrator(*this);
}

OutputStream& PosteriorTaylorIntegrator::_write(OutputStream& os) const {
    os << "PosteriorTaylorIntegrator(tolerance=" << _tolerance.value()
       << ", spatial_degree=" << static_cast<unsigned>(_spatial_degree.value())
       << ", temporal_degree=" << static_cast<unsigned>(_temporal_degree.value())
       << ", minimum_step=" << _minimum_step.value()
       << ")";
    return os;
}

ValidatedIntegrationStep PosteriorTaylorIntegrator::step(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& duration, const StepSizeType& initial_time) const {
    return _step(field, initial, duration, initial_time, ExactBoxType(0u), false);
}

ValidatedIntegrationStep PosteriorTaylorIntegrator::step(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& initial_time, const StepSizeType& duration,
    const ExactBoxType& constant_parameters) const {
    return _step(field, initial, duration, initial_time, constant_parameters, true);
}

ValidatedIntegrationStep PosteriorTaylorIntegrator::_step(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& duration, const StepSizeType& initial_time,
    const ExactBoxType& parameters, bool timed) const {
    const SizeType n = initial.dimension();
    const SizeType np = parameters.dimension();
    const SizeType time_index = n + np;
    if (n == 0u || field.result_size() != n ||
        field.argument_size() != n + (timed ? 1u + np : 0u) ||
        !(duration > StepSizeType(0u))) {
        throw std::invalid_argument("Taylor posterior field does not match state, time and parameters");
    }
    const FloatDP limit(cast_exact(_tolerance.value()), dp);
    const FloatDP trial_radius = (X(limit) * X(3u, dp) / X(4u, dp)).lower_raw();
    const X h(duration, dp);
    const IntervalDomainType time_domain(StepSizeType(0u), duration);
    // The native scaled derivative divides by the interval radius.
    // Require exact representability of both the local horizon and h/2.
    const FloatDP half(hlf(duration), dp);
    if (!finite_interval(h) || !is_finite(half) || !(half > FloatDP(0u, dp)) ||
        Dyadic(time_domain.upper_bound()) != duration ||
        Dyadic(half) != hlf(duration) || !(trial_radius > FloatDP(0u, dp))) {
        throw FlowTimeStepException("Taylor posterior step or radius is not representable");
    }
    const ExactBoxType argument_domain = np == 0u ? initial : product(initial, parameters);
    for (SizeType j = 0u; j != argument_domain.dimension(); ++j) {
        if (!finite_interval(cast_singleton(argument_domain[j]))) {
            throw std::invalid_argument("Nonfinite Taylor posterior argument domain");
        }
    }
    const Matrix<X> zero_linear(n, n, X(0u, dp));
    const P candidate = taylor_candidate(field, zero_linear, initial, parameters,
                                         initial_time, duration, _spatial_degree.value(), _temporal_degree.value());
    const Sweeper<FloatDP> exact_sweeper = TrivialSweeper<FloatDP>(dp);
    const P identity = np == 0u ? P::identity(argument_domain, exact_sweeper)
                                : P::projection(argument_domain, range(0u, n), exact_sweeper);
    const FloatDP initial_defect = patch_radius(partial_evaluate(candidate, time_index, StepSizeType(0u)) - identity);

    // Differentiation is valid because candidate denotes a selected exact
    // polynomial. Sweep only AFTER differentiating, so its derivative
    // roundoff and every subsequent discarded term remain in the defect.
    const auto evaluation_degree = static_cast<DegreeType>(
        static_cast<unsigned>(_spatial_degree.value()) + static_cast<unsigned>(_temporal_degree.value()));
    const Sweeper<FloatDP> evaluation_sweeper = GradedSweeper<FloatDP>(dp, evaluation_degree);
    auto differential = derivative(candidate, time_index);
    differential.set_properties(evaluation_sweeper);
    const auto field_value = field_on_candidate(field, candidate, initial_time, np, timed, evaluation_sweeper);
    const FloatDP defect = patch_radius(field_value - differential);

    const ExactBoxType state_box = expanded_candidate(candidate, trial_radius);
    const ExactBoxType jacobian_box = timed
                                        ? product(state_box, IntegrationDetail::outward_time_domain(initial_time, initial_time + duration), parameters)
                                        : state_box;
    const auto eta = residual_lipschitz(field, jacobian_box, zero_linear);
    if (!eta.has_value()) {
        throw FlowTimeStepException("Inconclusive Taylor posterior Jacobian");
    }

    // Classical Picard correction on C([0,h],R^n) for each fixed (x0,a):
    // e(s)=x0-p(0)+int_0^s(f(p+e)-p')dv. Thus B=E0+h*D, Q=h*eta.
    // The state box contains p and every p+e in the trial ball. The
    // clock and fixed parameters are not perturbed. The shared proof
    // checks strict self-inclusion and contraction, not sample accuracy.
    const X b = X(initial_defect) + h * X(defect);
    const X q = h * X(eta.value());
    if (!finite_interval(b) || !finite_interval(q)) {
        throw FlowTimeStepException("Nonfinite Taylor posterior correction bounds");
    }
    const PosteriorCorrectionBounds observation{b.upper_raw(), q.upper_raw()};
    const auto radius = certify_contractive_correction({
                                                           {observation, observation}
    },
                                                       trial_radius);
    if (!radius.has_value()) {
        throw FlowTimeStepException("Taylor posterior residual does not certify the requested step");
    }

    // Evaluate the point candidate endpoint before adding the unknown
    // path correction. Account separately for endpoint evaluation roundoff.
    const P endpoint = with_correction(partial_evaluate(candidate, time_index, duration),
                                       radius.value(), limit);
    const P reach = with_correction(candidate, radius.value(), limit);
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    reaches.append(ValidatedVectorMultivariateFunctionPatch(reach));
    return ValidatedIntegrationStep(duration, UpperBoxType(reach.range()), UpperBoxType(endpoint.range()),
                                    {}, std::move(reaches), ValidatedVectorMultivariateFunctionPatch(endpoint), initial_time,
                                    time_index, timed, parameters, initial_time);
}

ValidatedIntegrationStep PosteriorTaylorIntegrator::_unconditioned_step(const ValidatedIntegrationRequest& request) const {
    const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
    if (field == nullptr) {
        throw std::invalid_argument("Taylor posterior solver requires a single-valued equation");
    }
    const ExactBoxType current = request.has_initial_mapping()
                                   ? cast_exact_box(UpperBoxType(request.initial_mapping().range()))
                                   : request.initial();
    if (request.has_bounding_box()) {
        if (not definitely(subset(current, cast_exact_box(request.bounding_box())))) {
            throw std::invalid_argument("Taylor posterior initial domain exceeds supplied state bound");
        }
    }
    StepSizeType duration = request.time_step();
    if (request.step_size_is_maximum() && request.has_explicit_time()) {
        duration = StepSizeType(FloatDP(duration, FloatDP::ROUND_DOWNWARD, dp));
        if (!(duration > StepSizeType(0u))) {
            throw FlowTimeStepException("The timed step has no positive representable duration");
        }
    }
    const StepSizeType retry_limit(_minimum_step.value());
    for (unsigned retry = 0u;; ++retry) {
        try {
            auto result = _step(*field, current, duration, request.initial_time(),
                                request.constant_parameter_domain(), request.has_explicit_time());
            if (request.has_bounding_box()) {
                if (not definitely(subset(cast_exact_box(result.reach()), cast_exact_box(request.bounding_box())))) {
                    throw FlowTimeStepException("Taylor posterior flow exceeds supplied state bound");
                }
            }
            if (request.has_initial_mapping()) {
                return compose_validated_flow_step(result, request.initial_mapping());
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
