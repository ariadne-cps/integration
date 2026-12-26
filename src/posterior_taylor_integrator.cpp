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
#include "ordinary_additive_producer.hpp"
#include "state_jacobian_bound.hpp"

namespace Ariadne {
namespace {

using X = FloatDPBounds;
using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using S = ValidatedScalarMultivariateTaylorFunctionModelDP;

using IntegrationDetail::finite_interval;
using IntegrationDetail::residual_lipschitz;

//! \brief Enclose the infinity norm of every value of a native patch.
template<class Raw>
Raw patch_radius(const ValidatedVectorMultivariateTaylorFunctionModel<Raw>& patch,
                 const std::optional<ExactBoxType>& observation = std::nullopt) {
    using NativeBounds = Bounds<Raw>;
    const auto precision = patch.precision();
    const auto enclosure = observation
        ? patch.range(*observation, BoundingMethod::Bernstein, 0u)
        : patch.range();
    Raw radius(0u, precision);
    for (SizeType i = 0u; i != patch.result_size(); ++i) {
        const NativeBounds value = cast_singleton(enclosure[i]);
        if (value.precision() != precision || !finite_interval(value)) {
            throw FlowTimeStepException("Nonfinite or incompatible Taylor posterior patch range");
        }
        const Raw entry = abs(value).upper_raw();
        if (entry > radius) {
            radius = entry;
        }
    }
    return radius;
}

//! \brief A convex box containing every candidate state and trial correction.
template<class Raw>
Vector<Bounds<Raw>> expanded_candidate(const ValidatedVectorMultivariateTaylorFunctionModel<Raw>& patch,
    const Raw& radius, const std::optional<ExactBoxType>& observation = std::nullopt) {
    using NativeBounds = Bounds<Raw>;
    const auto precision = patch.precision();
    if (radius.precision() != precision) throw std::invalid_argument("Posterior radius precision mismatch");
    const auto enclosure = observation
        ? patch.range(*observation, BoundingMethod::Bernstein, 0u) : patch.range();
    Vector<NativeBounds> result(patch.result_size(), precision);
    for (SizeType i = 0u; i != patch.result_size(); ++i) {
        const NativeBounds value = cast_singleton(enclosure[i]) + NativeBounds(-radius, radius);
        if (value.precision() != precision || !finite_interval(value))
            throw FlowTimeStepException("Nonfinite Taylor posterior trial domain");
        result.set(i, value);
    }
    return result;
}

//! \brief Construct a classical Taylor polynomial from the graded field jet.
//! \details For L=0, r_j=h^j*j!*[s^j]f(Y(s),t0+s,a). Integration of
//! the formal series gives p=x0+s*sum_j r_j*(s/h)^j/(j+1)!.
//! Horner evaluation and coefficient materialization may round. Select
//! the resulting point polynomial, then recalculate both p(0)-x0 and
//! p'-f(p) in the independent certificate.
template<class Raw>
ValidatedVectorMultivariateTaylorFunctionModel<Raw> taylor_candidate(const ValidatedVectorMultivariateFunction& field,
                   const Matrix<Bounds<Raw>>& zero_linear, const ExactBoxType& initial,
                   const ExactBoxType& parameters, const StepSizeType& initial_time,
                   const StepSizeType& duration, DegreeType spatial_degree,
                   DegreeType temporal_degree, typename Raw::PrecisionType precision) {
    using NativeBounds = Bounds<Raw>;
    using NativeVectorModel = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    using NativeScalarModel = ValidatedScalarMultivariateTaylorFunctionModel<Raw>;
    const auto coefficients = [&]() {
        if constexpr (std::is_same_v<Raw, FloatDP>)
            return graded_flow_residual_coefficients(field, zero_linear, initial, parameters,
                initial_time, duration, spatial_degree, static_cast<DegreeType>(temporal_degree - 1u));
        else
            return graded_flow_residual_coefficients(field, zero_linear, initial, parameters,
                initial_time, duration, spatial_degree, static_cast<DegreeType>(temporal_degree - 1u), precision);
    }();
    const auto domain = coefficients.front().domain();
    const SizeType n = initial.dimension();
    const SizeType time_index = domain.dimension();
    const Sweeper<Raw> sweeper = TrivialSweeper<Raw>(precision);
    const auto identity = time_index == n ? NativeVectorModel::identity(domain, sweeper)
                                          : NativeVectorModel::projection(domain, range(0u, n), sweeper);
    const IntervalDomainType time_domain(StepSizeType(0u), duration);
    const auto embedded = embed(identity, time_domain);
    const auto time = NativeScalarModel::coordinate(embedded.domain(), time_index, sweeper);
    const auto unit_time = time / NativeBounds(duration, precision);
    auto integrated = embed(coefficients.back(), time_domain);
    for (SizeType j = coefficients.size() - 1u; j != 0u; --j) {
        integrated = embed(coefficients[j - 1u], time_domain) +
                     (unit_time / NativeBounds(static_cast<unsigned>(j + 1u), precision)) * integrated;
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
template<class Raw>
ValidatedVectorMultivariateTaylorFunctionModel<Raw> field_on_candidate(
    const ValidatedVectorMultivariateFunction& field, ValidatedVectorMultivariateTaylorFunctionModel<Raw> candidate,
    const StepSizeType& initial_time, SizeType parameter_count,
    bool timed, const Sweeper<Raw>& evaluation_sweeper) {
    using NativeBounds = Bounds<Raw>;
    using NativeScalarModel = ValidatedScalarMultivariateTaylorFunctionModel<Raw>;
    candidate.set_properties(evaluation_sweeper);
    if (!timed) {
        return compose(field, candidate);
    }
    const auto domain = candidate.domain();
    const SizeType n = candidate.result_size();
    const auto clock = NativeScalarModel::coordinate(domain, n + parameter_count, evaluation_sweeper) +
                       NativeBounds(initial_time, evaluation_sweeper.precision());
    auto arguments = join(candidate, clock);
    for (SizeType j = 0u; j != parameter_count; ++j) {
        arguments = join(arguments, NativeScalarModel::coordinate(domain, n + j, evaluation_sweeper));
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

namespace {
template<class Raw>
IntegrationDetail::TypedPosteriorFlowEvidence<Raw> prepare_native_posterior_flow_evidence(
    const ValidatedVectorMultivariateFunction& field,
    const ExactBoxType& initial, const StepSizeType& duration,
    const StepSizeType& initial_time, const ExactBoxType& parameters,
    bool timed, const Raw& limit, DegreeType spatial_degree,
    DegreeType temporal_degree) {
    using NativeBounds = Bounds<Raw>;
    using NativeVectorModel = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const auto precision = limit.precision();
    if (!is_finite(limit) || !(limit > Raw(0u, precision)) ||
        spatial_degree == 0u || temporal_degree == 0u)
        throw std::invalid_argument("Invalid native posterior tolerance or orders");
    const SizeType n = initial.dimension();
    const SizeType np = parameters.dimension();
    const SizeType time_index = n + np;
    if (n == 0u || field.result_size() != n ||
        field.argument_size() != n + (timed ? 1u + np : 0u) ||
        !(duration > StepSizeType(0u))) {
        throw std::invalid_argument("Taylor posterior field does not match state, time and parameters");
    }
    const Raw trial_radius = (NativeBounds(limit) * NativeBounds(3u, precision) / NativeBounds(4u, precision)).lower_raw();
    const NativeBounds h(duration, precision), half(hlf(duration), precision);
    // The function domain is DP even when the polynomial is MP. Test
    // the domain and its scaled derivative radius separately from native arithmetic.
    const FloatDP domain_end(duration, down, dp), domain_radius(hlf(duration), down, dp);
    if (!is_finite(domain_end) || !is_finite(domain_radius) ||
        Dyadic(domain_end) != duration || Dyadic(domain_radius) != hlf(duration) ||
        !finite_interval(h) || h.lower_raw() != h.upper_raw() ||
        !(half.lower_raw() > Raw(0u, precision)) || half.lower_raw() != half.upper_raw() ||
        !(trial_radius > Raw(0u, precision))) {
        throw FlowTimeStepException("Taylor posterior step or radius is not representable");
    }
    const ExactBoxType argument_domain = np == 0u ? initial : product(initial, parameters);
    for (SizeType j = 0u; j != argument_domain.dimension(); ++j) {
        if (!finite_interval(NativeBounds(Dyadic(argument_domain[j].lower_bound()), Dyadic(argument_domain[j].upper_bound()), precision))) {
            throw std::invalid_argument("Nonfinite Taylor posterior argument domain");
        }
    }
    const Matrix<NativeBounds> zero_linear(n, n, NativeBounds(0u, precision));
    NativeVectorModel candidate = taylor_candidate<Raw>(field, zero_linear, initial, parameters,
                                   initial_time, duration, spatial_degree, temporal_degree, precision);
    const Sweeper<Raw> exact_sweeper = TrivialSweeper<Raw>(precision);
    const NativeVectorModel identity = np == 0u ? NativeVectorModel::identity(argument_domain, exact_sweeper)
                                : NativeVectorModel::projection(argument_domain, range(0u, n), exact_sweeper);
    auto initial_defect = partial_evaluate(candidate, time_index, StepSizeType(0u)) - identity;

    // Differentiation is valid because candidate denotes a selected exact
    // polynomial. Sweep only AFTER differentiating, so its derivative
    // roundoff and every subsequent discarded term remain in the defect.
    const auto evaluation_degree = static_cast<DegreeType>(
        static_cast<unsigned>(spatial_degree) + static_cast<unsigned>(temporal_degree));
    const Sweeper<Raw> evaluation_sweeper = GradedSweeper<Raw>(precision, evaluation_degree);
    auto differential = derivative(candidate, time_index);
    differential.set_properties(evaluation_sweeper);
    const auto field_value = field_on_candidate<Raw>(field, candidate, initial_time, np, timed, evaluation_sweeper);
    auto residual = field_value - differential;

    return {duration, initial_time, parameters, timed, limit, trial_radius,
            field, std::move(candidate), std::move(initial_defect), std::move(residual)};
}

template<class Raw>
std::optional<Raw> native_posterior_flow_radius(
    const IntegrationDetail::TypedPosteriorFlowEvidence<Raw>& candidate,
    const std::optional<ExactBoxType>& observation) {
    using NativeBounds = Bounds<Raw>;
    const auto precision = candidate.limit.precision();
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
        auto jacobian_box = state_box;
        if (candidate.timed) {
            // The clock endpoints are exact dyadics, embedded outward
            // directly in the selected precision (not through binary64).
            Vector<NativeBounds> parameters(candidate.parameters.dimension(), precision);
            for (SizeType j = 0u; j != parameters.size(); ++j)
                parameters.set(j, NativeBounds(Dyadic(candidate.parameters[j].lower_bound()),
                                    Dyadic(candidate.parameters[j].upper_bound()), precision));
            if constexpr (std::is_same_v<Raw, FloatDP>) {
                const auto time = IntegrationDetail::outward_time_domain(candidate.initial_time,
                    candidate.initial_time + candidate.duration);
                jacobian_box = join(state_box, cast_singleton(time), parameters);
            } else {
                const NativeBounds clock(candidate.initial_time, candidate.initial_time + candidate.duration, precision);
                jacobian_box = join(state_box, clock, parameters);
            }
        }
        const Matrix<NativeBounds> zero_linear(n, n, NativeBounds(0u, precision));
        const auto eta = residual_lipschitz<Raw>(candidate.field, jacobian_box, zero_linear, precision);
        if (!eta.has_value()) {
            throw FlowTimeStepException("Inconclusive Taylor posterior Jacobian");
        }

        // The original Picard correction proof, now with domain-sensitive
        // defect and state-Jacobian evidence before the uniform remainder.
        // T(e)(s)=x0-p(0)+int_0^s(f(p+e)-p')dv; B=E0+hD, Q=h*eta.
        const NativeBounds h(candidate.duration, precision);
        const NativeBounds b = NativeBounds(initial_defect) + h * NativeBounds(defect);
        const NativeBounds q = h * NativeBounds(eta.value());
        if (!finite_interval(b) || !finite_interval(q)) {
            throw FlowTimeStepException("Nonfinite Taylor posterior correction bounds");
        }
        const TypedPosteriorCorrectionBounds<Raw> bounds{b.upper_raw(), q.upper_raw()};
        const auto radius = certify_contractive_correction<Raw>({{bounds, bounds}}, candidate.trial_radius);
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

} // namespace

IntegrationDetail::PosteriorFlowEvidence IntegrationDetail::prepare_posterior_flow_evidence(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& duration, const StepSizeType& initial_time, const ExactBoxType& parameters,
    bool timed, const FloatDP& limit, DegreeType spatial_degree, DegreeType temporal_degree) {
    return prepare_native_posterior_flow_evidence<FloatDP>(field, initial, duration, initial_time,
        parameters, timed, limit, spatial_degree, temporal_degree);
}

IntegrationDetail::MPPosteriorFlowEvidence IntegrationDetail::prepare_posterior_flow_evidence(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& duration, const StepSizeType& initial_time, const ExactBoxType& parameters,
    bool timed, const FloatMP& limit, DegreeType spatial_degree, DegreeType temporal_degree) {
    return prepare_native_posterior_flow_evidence<FloatMP>(field, initial, duration, initial_time,
        parameters, timed, limit, spatial_degree, temporal_degree);
}

std::optional<FloatDP> IntegrationDetail::posterior_flow_radius(
    const PosteriorFlowEvidence& candidate, const std::optional<ExactBoxType>& observation) {
    return native_posterior_flow_radius(candidate, observation);
}

std::optional<FloatMP> IntegrationDetail::posterior_flow_radius(
    const MPPosteriorFlowEvidence& candidate, const std::optional<ExactBoxType>& observation) {
    return native_posterior_flow_radius(candidate, observation);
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

namespace {

template<class Raw>
std::unique_ptr<IntegrationDetail::NumericalProducerInterface<Raw>> make_posterior_producer(
    const PosteriorTaylorIntegrator& solver, const Raw& limit, DegreeType spatial_degree,
    DegreeType temporal_degree, const StepSizeType& minimum) {
    using namespace IntegrationDetail;
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    struct Candidate {
        TypedPosteriorFlowEvidence<Raw> evidence;
        ValidatedVectorMultivariateFunctionPatch mapping;
        const Model& point() const { return evidence.point; }
        const StepSizeType& time_step() const { return evidence.duration; }
        const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
    };
    struct Proof { std::vector<Raw> radii; };
    const auto prepare = [limit, spatial_degree, temporal_degree](const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
        SizeType, const std::optional<TypedNativeProposalFeedback<Raw>>&) -> std::optional<Candidate> {
        const auto precision = limit.precision();
        const auto& native_mapping = native_picard_model<Model>(mapping);
        if (native_mapping.precision() != precision || chart.affine || chart.mp_affine)
            throw std::invalid_argument("Invalid posterior precision or original Procedure provenance");
        if (!chart.elapsed_origin || StepSizeType(chart.time.lower_bound()) != StepSizeType(0u))
            throw std::logic_error("Elapsed-last proposal requires an exact clock origin");
        const auto& start = *chart.elapsed_origin;
        const auto duration = StepSizeType(chart.time.upper_bound());
        const bool timed = field.argument_size() == chart.initial.dimension() + chart.parameters.dimension() + 1u;
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            if (chart.supplied_bound && !definitely(subset(chart.initial, cast_exact_box(*chart.supplied_bound))))
                return std::nullopt;
        } else {
            const auto supplied = native_mp_supplied_flow_tube(chart, precision);
            if (supplied) {
                Vector<Bounds<Raw>> initial(chart.initial.dimension(), precision);
                for (SizeType j = 0u; j != initial.size(); ++j)
                    initial.set(j, Bounds<Raw>(Dyadic(chart.initial[j].lower_bound()), Dyadic(chart.initial[j].upper_bound()), precision));
                if (!native_mp_supplied_flow_tube_contains(chart, initial)) return std::nullopt;
            }
        }
        return Candidate{prepare_posterior_flow_evidence(field, chart.initial, duration,
            start, chart.parameters, timed, limit, spatial_degree, temporal_degree), mapping};
    };
    const auto certify = [](const Candidate& candidate, const ExactBoxType& observation) -> std::optional<Proof> {
        const auto radius = posterior_flow_radius(candidate.evidence, observation);
        if (!radius) return std::nullopt;
        return Proof{std::vector<Raw>(candidate.evidence.point.result_size(), *radius)};
    };
    const OrdinaryAdditiveLayout layout{true, true, minimum, 64u, false};
    if constexpr (std::is_same_v<Raw, FloatDP>) {
        const auto evaluate = [certify](const Candidate& candidate, const ExactBoxType& leaf,
            const ExactBoxType* observed_parameters) {
            auto observation = carried_state_parameter_observation(candidate.mapping,
                candidate.evidence.parameters, leaf);
            if (observed_parameters)
                for (SizeType j = 0u; j != observed_parameters->dimension(); ++j)
                    observation[candidate.evidence.point.result_size() + j] = (*observed_parameters)[j];
            return certify(candidate, observation);
        };
        return make_ordinary_additive_producer<Candidate, Proof, Raw>(limit,
            prepare, evaluate, 1u, false, true, nullptr, layout);
    } else {
        const auto evaluate = [certify](const Candidate& candidate, const typename Model::RangeType& states,
            const typename Model::RangeType& parameters) {
            const auto precision = candidate.evidence.limit.precision();
            // The DP chart is used solely as a restriction domain for the
            // native polynomial range operations, never as the Jacobian box.
            const auto observation = product(outward_function_chart(states, precision),
                                             outward_function_chart(parameters, precision));
            return certify(candidate, observation);
        };
        return make_ordinary_additive_producer<Candidate, Proof, Raw>(limit,
            prepare, evaluate, 1u, false, true, &solver.function_factory(), layout);
    }
}

} // namespace

std::unique_ptr<IntegrationDetail::NumericalProducer> PosteriorTaylorIntegrator::_numerical_producer() const {
    return make_posterior_producer(*this, FloatDP(cast_exact(_tolerance.value()), dp),
        _spatial_degree.value(), _temporal_degree.value(), StepSizeType(_minimum_step.value()));
}

std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
PosteriorTaylorIntegrator::_mp_numerical_producer(const FloatMP& native_limit) const {
    if (!is_finite(native_limit) || !(native_limit > FloatMP(0u, native_limit.precision())))
        throw std::invalid_argument("Native posterior Taylor requires a finite positive tolerance");
    return make_posterior_producer(*this, native_limit,
        _spatial_degree.value(), _temporal_degree.value(), StepSizeType(_minimum_step.value()));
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
