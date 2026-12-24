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
#include "series_flow_evidence.hpp"
#include "integration/posterior_correction.hpp"
#include "posterior_flow_evidence.hpp"
#include "numerical_producer.hpp"
#include "state_jacobian_bound.hpp"

namespace Ariadne {
namespace {

using X = FloatDPBounds;
using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using S = ValidatedScalarMultivariateTaylorFunctionModelDP;

using IntegrationDetail::finite_interval;
using IntegrationDetail::residual_lipschitz;

//! \brief Enclose the infinity norm of every value of a native patch.
FloatDP patch_radius(const P& patch, const std::optional<ExactBoxType>& observation = std::nullopt) {
    const auto enclosure = observation
        ? patch.range(*observation, BoundingMethod::Bernstein, 0u)
        : patch.range();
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
ExactBoxType expanded_candidate(const P& patch, const FloatDP& radius,
                                const std::optional<ExactBoxType>& observation = std::nullopt) {
    const auto enclosure = cast_exact_box(UpperBoxType(observation
        ? patch.range(*observation, BoundingMethod::Bernstein, 0u)
        : patch.range()));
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

std::optional<LocalAccuracySettings> PosteriorTaylorIntegrator::_local_accuracy_settings() const {
    // The point arithmetic has no adjustable sweeping parameter. The
    // residual evaluation has its own fixed degree derived from the orders.
    return LocalAccuracySettings{cast_exact(_tolerance.value()), TrivialSweeper<FloatDP>(dp)};
}

Void PosteriorTaylorIntegrator::_apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                                                      const std::optional<Sweeper<FloatDP>>& sweeper) {
    if (sweeper)
        throw std::invalid_argument("Posterior Taylor does not support local sweeping retuning");
    if (tolerance)
        _tolerance = StepMaximumError(FloatDP(*tolerance, dp).get_d());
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

IntegrationDetail::PosteriorFlowEvidence IntegrationDetail::prepare_posterior_flow_evidence(
    const ValidatedVectorMultivariateFunction& field,
    const ExactBoxType& initial, const StepSizeType& duration,
    const StepSizeType& initial_time, const ExactBoxType& parameters,
    bool timed, const FloatDP& limit, DegreeType spatial_degree,
    DegreeType temporal_degree) {
    const SizeType n = initial.dimension();
    const SizeType np = parameters.dimension();
    const SizeType time_index = n + np;
    if (n == 0u || field.result_size() != n ||
        field.argument_size() != n + (timed ? 1u + np : 0u) ||
        !(duration > StepSizeType(0u))) {
        throw std::invalid_argument("Taylor posterior field does not match state, time and parameters");
    }
    const FloatDP trial_radius = (X(limit) * X(3u, dp) / X(4u, dp)).lower_raw();
    const X h(duration, dp), half(hlf(duration), dp);
    // The native scaled derivative divides by the interval radius.
    // Test representability with outward bounds before any exact conversion.
    if (!finite_interval(h) || h.lower_raw() != h.upper_raw() ||
        !(half.lower_raw() > FloatDP(0u, dp)) || half.lower_raw() != half.upper_raw() ||
        !(trial_radius > FloatDP(0u, dp))) {
        throw FlowTimeStepException("Taylor posterior step or radius is not representable");
    }
    const ExactBoxType argument_domain = np == 0u ? initial : product(initial, parameters);
    for (SizeType j = 0u; j != argument_domain.dimension(); ++j) {
        if (!finite_interval(cast_singleton(argument_domain[j]))) {
            throw std::invalid_argument("Nonfinite Taylor posterior argument domain");
        }
    }
    const Matrix<X> zero_linear(n, n, X(0u, dp));
    P candidate = taylor_candidate(field, zero_linear, initial, parameters,
                                   initial_time, duration, spatial_degree, temporal_degree);
    const Sweeper<FloatDP> exact_sweeper = TrivialSweeper<FloatDP>(dp);
    const P identity = np == 0u ? P::identity(argument_domain, exact_sweeper)
                                : P::projection(argument_domain, range(0u, n), exact_sweeper);
    auto initial_defect = partial_evaluate(candidate, time_index, StepSizeType(0u)) - identity;

    // Differentiation is valid because candidate denotes a selected exact
    // polynomial. Sweep only AFTER differentiating, so its derivative
    // roundoff and every subsequent discarded term remain in the defect.
    const auto evaluation_degree = static_cast<DegreeType>(
        static_cast<unsigned>(spatial_degree) + static_cast<unsigned>(temporal_degree));
    const Sweeper<FloatDP> evaluation_sweeper = GradedSweeper<FloatDP>(dp, evaluation_degree);
    auto differential = derivative(candidate, time_index);
    differential.set_properties(evaluation_sweeper);
    const auto field_value = field_on_candidate(field, candidate, initial_time, np, timed, evaluation_sweeper);
    auto residual = field_value - differential;

    return {duration, initial_time, parameters, timed, limit, trial_radius,
            field, std::move(candidate), std::move(initial_defect), std::move(residual)};
}

std::optional<FloatDP> IntegrationDetail::posterior_flow_radius(
    const PosteriorFlowEvidence& candidate, const std::optional<ExactBoxType>& observation) {
    const SizeType n = candidate.point.result_size();
    std::optional<ExactBoxType> tube_observation;
    if (observation) {
        const auto initial_domain = candidate.initial_defect.domain();
        if (observation->dimension() != initial_domain.dimension() ||
            observation->is_empty() || !observation->is_bounded() ||
            !definitely(subset(*observation, initial_domain))) {
            throw std::invalid_argument("Invalid Taylor posterior native observation");
        }
        tube_observation = product(*observation, candidate.point.domain()[initial_domain.dimension()]);
    }
    try {
        const auto initial_defect = patch_radius(candidate.initial_defect, observation);
        const auto defect = patch_radius(candidate.residual, tube_observation);
        const auto state_box = expanded_candidate(candidate.point, candidate.trial_radius, tube_observation);
        // Keep the full fixed parameter domain for the Jacobian proof; the
        // observed native parameter values are contained in it.
        const auto jacobian_box = candidate.timed
            ? product(state_box, outward_time_domain(candidate.initial_time,
                          candidate.initial_time + candidate.duration), candidate.parameters)
            : state_box;
        const Matrix<X> zero_linear(n, n, X(0u, dp));
        const auto eta = residual_lipschitz(candidate.field, jacobian_box, zero_linear);
        if (!eta.has_value()) {
            throw FlowTimeStepException("Inconclusive Taylor posterior Jacobian");
        }

        // The original Picard correction proof, now with domain-sensitive
        // defect and state-Jacobian evidence before the uniform remainder.
        // T(e)(s)=x0-p(0)+int_0^s(f(p+e)-p')dv; B=E0+hD, Q=h*eta.
        const X h(candidate.duration, dp);
        const X b = X(initial_defect) + h * X(defect);
        const X q = h * X(eta.value());
        if (!finite_interval(b) || !finite_interval(q)) {
            throw FlowTimeStepException("Nonfinite Taylor posterior correction bounds");
        }
        const PosteriorCorrectionBounds bounds{b.upper_raw(), q.upper_raw()};
        const auto radius = certify_contractive_correction({{bounds, bounds}}, candidate.trial_radius);
        if (!radius.has_value()) {
            throw FlowTimeStepException("Taylor posterior residual does not certify the requested step");
        }
        return radius;
    } catch (const FlowTimeStepException&) {
        // Keep the existing ordinary solver diagnostics. Only a numerical
        // failure of an explicitly observed region becomes a failed proof.
        if (!observation) throw;
        return std::nullopt;
    }
}

ValidatedIntegrationStep PosteriorTaylorIntegrator::_step(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& duration, const StepSizeType& initial_time,
    const ExactBoxType& parameters, bool timed) const {
    const FloatDP limit(cast_exact(_tolerance.value()), dp);
    const auto candidate = IntegrationDetail::prepare_posterior_flow_evidence(
        field, initial, duration, initial_time, parameters, timed, limit,
        _spatial_degree.value(), _temporal_degree.value());
    const auto radius = IntegrationDetail::posterior_flow_radius(candidate);
    const SizeType time_index = initial.dimension() + parameters.dimension();

    // Evaluate the point candidate endpoint before adding the unknown
    // path correction. Account separately for endpoint evaluation roundoff.
    const P endpoint = with_correction(partial_evaluate(candidate.point, time_index, duration),
                                       radius.value(), limit);
    const P reach = with_correction(candidate.point, radius.value(), limit);
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    reaches.append(ValidatedVectorMultivariateFunctionPatch(reach));
    return ValidatedIntegrationStep(duration, UpperBoxType(reach.range()), UpperBoxType(endpoint.range()),
                                    {}, std::move(reaches), ValidatedVectorMultivariateFunctionPatch(endpoint), initial_time,
                                    time_index, timed, parameters, initial_time);
}

std::unique_ptr<IntegrationDetail::NumericalProducer> PosteriorTaylorIntegrator::_numerical_producer() const {
    using namespace IntegrationDetail;
    struct Candidate {
        PosteriorFlowEvidence native;
        ValidatedVectorMultivariateFunctionPatch mapping;
        NativeParameterAdditiveMaps local;
        NativeParameterAdditiveMaps carried;
        std::shared_ptr<const NativeParameterAdditiveComposition> interval_composition;
        std::optional<UpperBoxType> supplied_bound;
        std::optional<ValidatedVectorMultivariateFunctionPatch> conditioning;
        std::shared_ptr<const SymbolicTaylorState> symbolic;
        const StepSizeType& time_step() const { return native.duration; }
        const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
    };
    const FloatDP limit(cast_exact(_tolerance.value()), dp);
    const auto generate = [this, limit](const FixedNumericalRequest& request) -> std::optional<Candidate> {
        const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
        const auto& parameters = request.constant_parameter_domain();
        if (field == nullptr || (!request.has_explicit_time() && parameters.dimension() != 0u) ||
            request.carried_parameter_domain().dimension() != parameters.dimension()) {
            throw std::invalid_argument("Invalid posterior equation chart");
        }
        const auto mapping = native_initial_mapping(request);
        const auto initial = native_initial_domain(request, mapping);
        // A certified Euler tube is not a hard constraint on the range
        // of a separately certified flow model.
        const auto supplied = request.has_state_bound_constraint()
            ? std::optional<UpperBoxType>(request.bounding_box()) : std::nullopt;
        if (request.has_bounding_box() &&
            !definitely(subset(initial, cast_exact_box(request.bounding_box())))) return std::nullopt;
        try {
            auto native = prepare_posterior_flow_evidence(*field, initial, request.time_step(),
                request.initial_time(), parameters, request.has_explicit_time(), limit,
                _spatial_degree.value(), _temporal_degree.value());
            const SizeType time_index = initial.dimension() + parameters.dimension();
            NativeParameterAdditiveMaps local{{native.point},
                partial_evaluate(native.point, time_index, request.time_step())};
            // The local budget is measured BEFORE inherited-map composition.
            const auto composition = request.has_initial_mapping() && !request.symbolic_state()
                ? std::make_shared<const NativeParameterAdditiveComposition>(NativeParameterAdditiveComposition{
                    {native_additive_branch(native.point, mapping, parameters, time_index,
                        ExactIntervalType(0u, request.time_step()), request.conditioning())},
                    native_additive_branch(local.endpoint, mapping, parameters, std::nullopt, std::nullopt, request.conditioning())})
                : nullptr;
            auto carried = composition ? prepare_native_additive_maps(*composition) : local;
            return Candidate{std::move(native), mapping, std::move(local), std::move(carried), composition, supplied,
                request.conditioning() != nullptr
                    ? std::optional<ValidatedVectorMultivariateFunctionPatch>(*request.conditioning()) : std::nullopt,
                request.symbolic_state()};
        } catch (const FlowTimeStepException&) {
            return std::nullopt;
        }
    };
    const auto radii = [](const Candidate& candidate, const FloatDP& radius) {
        const std::vector<FloatDP> components(candidate.native.point.result_size(), radius);
        return NativeParameterErrorEnvelope{{components}, components};
    };
    const auto certify = [radii](const Candidate& candidate, const ExactBoxType& domain)
        -> std::optional<NativeParameterErrorProof<FloatDP>> {
        const auto observation = carried_state_parameter_observation(candidate.mapping, candidate.native.parameters, domain,
            candidate.conditioning ? &*candidate.conditioning : nullptr);
        const auto radius = posterior_flow_radius(candidate.native, observation);
        if (!radius) return std::nullopt;
        const auto correction = radii(candidate, *radius);
        auto local_error = native_additive_error_envelope(candidate.local, correction);
        if (!local_error) return std::nullopt;
        // The carried map can include inherited uncertainty. It must remain
        // finite, but its error is not charged to the native step budget.
        auto carried_error = candidate.symbolic ? std::nullopt
            : native_additive_error_envelope(candidate.carried, correction);
        if (!candidate.symbolic && !carried_error) return std::nullopt;
        // The native solver also requires finite corrected patch ranges.
        // Observe the same global maps with the proposed errors, without
        // regenerating a candidate or applying the accuracy target here.
        const auto check_range = [](P patch, const std::vector<FloatDP>& errors) {
            for (SizeType i = 0u; i != patch.result_size(); ++i)
                patch.model(i).set_error(FloatDPError(errors[i]));
            (void)patch_radius(patch);
            return UpperBoxType(patch.range());
        };
        try {
            const auto local_tube = check_range(candidate.local.reaches.front(), local_error->reach.front());
            // Preserve the native supplied-bound condition on the complete
            // corrected local patch, before carried composition.
            if (candidate.supplied_bound &&
                !definitely(subset(cast_exact_box(local_tube), cast_exact_box(*candidate.supplied_bound))))
                return std::nullopt;
            check_range(candidate.local.endpoint, local_error->endpoint);
            if (carried_error) {
                check_range(candidate.carried.reaches.front(), carried_error->reach.front());
                check_range(candidate.carried.endpoint, carried_error->endpoint);
            }
        } catch (const FlowTimeStepException&) {
            return std::nullopt;
        }
        return NativeParameterErrorProof<FloatDP>{*radius, std::move(*local_error), std::move(carried_error)};
    };
    const auto assemble = [radii](const Candidate& candidate, const auto& certificates) {
        const auto correction = covering_parameter_errors(certificates, [&](const NativeParameterErrorProof<FloatDP>& proof) {
            return radii(candidate, proof.native);
        });
        if (candidate.symbolic)
            return PreparedSymbolicComposition::assemble(candidate.local, correction, *candidate.symbolic,
                candidate.conditioning ? &*candidate.conditioning : nullptr,
                candidate.native.initial_time, candidate.time_step(), candidate.local.endpoint.argument_size(),
                candidate.native.timed, candidate.native.parameters, candidate.native.initial_time);
        auto maps = assemble_native_additive_maps(candidate.carried, correction,
            candidate.native.initial_time, candidate.mapping.domain().dimension(), !candidate.conditioning && candidate.native.timed,
            candidate.conditioning ? ExactBoxType(0u) : candidate.native.parameters, candidate.native.initial_time);
        return retain_native_fresh_evidence(std::move(maps), candidate.local, correction,
            std::nullopt, candidate.interval_composition);
    };
    return make_numerical_producer<Candidate, FloatDP>(StepSizeType(_minimum_step.value()),
        limit, SizeType(64u), generate, certify, assemble);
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
            if (request.has_state_bound_constraint()) {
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
