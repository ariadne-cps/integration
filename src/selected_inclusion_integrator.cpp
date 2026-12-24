/***************************************************************************
 *            src/selected_inclusion_integrator.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/selected_inclusion_integrator.cpp
 *  @brief Selected high-order inclusion method implementations.
 */

#include "flow_argument_coordinates.hpp"
#include "integration/validated_integration_request.hpp"
#include "integration/selected_inclusion_integrator.hpp"
#include "numerical_producer.hpp"
#include "native_flow_chart.hpp"

namespace Ariadne {

SelectedInclusionStep::Bounds SelectedInclusionStep::bounding_step() const {
    if (reach_models.empty()) {
        throw FlowBoundsException("The selected reach method did not return a reach model");
    }
    UpperBoxType reach_box(reach_models[0u].range());
    for (SizeType i = 1u; i != reach_models.size(); ++i) {
        reach_box = hull(reach_box, UpperBoxType(reach_models[i].range()));
    }
    return SelectedInclusionStep::Bounds{time_step, reach_box, UpperBoxType(evolve_model.range())};
}

SelectedInclusionIntegrator::SelectedInclusionIntegrator(const InclusionIntegratorFactory& factory,
                                                         const EffectiveVectorMultivariateFunction& field,
                                                         const BoxDomainType& inputs,
                                                         const InputApproximation& reach_approximation,
                                                         const InputApproximation& evolve_approximation)
    : _field(field),
      _inputs(inputs),
      _factory(factory),
      _reach_approximation(reach_approximation),
      _evolve_approximation(evolve_approximation) {
    if (field.argument_size() != field.result_size() + inputs.dimension()) {
        throw std::invalid_argument("Parametric inclusion field and input dimensions do not match");
    }
    if (not _reach_approximation.is_reach_rigorous()) {
        throw std::invalid_argument("The selected reach approximation does not certify the whole tube");
    }
}

Nat SelectedInclusionIntegrator::reach_index() const { return _reach_approximation.reference().index(); }

Nat SelectedInclusionIntegrator::evolve_index() const { return _evolve_approximation.reference().index(); }

SelectedInclusionStep SelectedInclusionIntegrator::step(const BoxDomainType& state_domain,
                                                        const ValidatedVectorMultivariateFunctionPatch& initial_mapping,
                                                        const UpperBoxType& state_bound,
                                                        const TimeStepType& initial_time,
                                                        const StepSizeType& time_step) const {
    if (not(time_step > StepSizeType(0u))) {
        throw std::invalid_argument("Inclusion integration requires a positive time step");
    }
    const SizeType n = _field.result_size();
    if (state_domain.dimension() != n || state_bound.dimension() != n ||
        initial_mapping.result_size() != n || initial_mapping.argument_size() < n) {
        throw std::invalid_argument("Inclusion step state and initial mapping dimensions do not match");
    }
    // Coordinates 0..n-1 encode the original state domain. Additional
    // arguments encode uncertainties retained from earlier steps.
    // The caller may append new parameters but must not rebase these.
    if (not(initial_mapping.domain()[range(0u, n)] == state_domain)) {
        throw std::invalid_argument("Inclusion step initial mapping has an incompatible state domain");
    }
    // The patch domain encodes original state coordinates and all
    // uncertainty parameters; it is NOT the current state enclosure.
    // The local flow must instead be certified on the image of the
    // incoming endpoint mapping. In a continuation these differ, and
    // reusing the original state box would evaluate the flow outside
    // its validated domain (or incorrectly discard the previous step).
    const ExactBoxType current_state = cast_exact_box(
        UpperBoxType(initial_mapping.range()));
    if (not definitely(subset(current_state, cast_exact_box(state_bound)))) {
        throw std::invalid_argument(
            "Current structured inclusion endpoint exceeds the certified state bound");
    }

    auto reach_method = _factory.create(_field, _inputs, _reach_approximation);
    if (not reach_method.is_reach_rigorous()) {
        throw std::invalid_argument("The selected reach implementation does not certify the whole tube");
    }
    auto reaches = reach_method.reach(current_state, initial_mapping, state_bound, initial_time, time_step);
    if (reaches.empty()) {
        throw FlowBoundsException("The selected reach implementation returned no reach model");
    }

    auto evolve_method = _factory.create(_field, _inputs, _evolve_approximation);
    const TimeStepType final_time = lower_bound(initial_time + time_step);
    if (reach_method.index() == evolve_method.index()) {
        if (reaches.size() != 1u) {
            throw FlowBoundsException("Endpoint evolution requires one model from the selected method");
        }
        auto endpoint = evolve_method.evolve(reaches[0u], final_time);
        return SelectedInclusionStep{time_step, std::move(reaches), std::move(endpoint)};
    }

    auto evolve_reaches = evolve_method.reach(current_state, initial_mapping, state_bound, initial_time, time_step);
    if (evolve_reaches.size() != 1u) {
        throw FlowBoundsException("The selected evolve method did not return exactly one endpoint source");
    }
    auto endpoint = evolve_method.evolve(evolve_reaches[0u], final_time);
    return SelectedInclusionStep{time_step, std::move(reaches), std::move(endpoint)};
}

ValidatedInputFieldBoxAdapterDP::ValidatedInputFieldBoxAdapterDP(const EffectiveVectorMultivariateFunction& field,
                                                                 const BoxDomainType& inputs,
                                                                 const BoxDomainType& state_domain)
    : _field(field), _inputs(inputs), _state_domain(state_domain) {
    if (inputs.dimension() == 0u || field.result_size() != state_domain.dimension() ||
        field.argument_size() != field.result_size() + inputs.dimension()) {
        throw std::invalid_argument("Parametric multifunction requires n states and at least one input");
    }
}

SizeType ValidatedInputFieldBoxAdapterDP::argument_size() const { return _field.result_size(); }

SizeType ValidatedInputFieldBoxAdapterDP::result_size() const { return _field.result_size(); }

BoxDomainType ValidatedInputFieldBoxAdapterDP::domain() const { return _state_domain; }

const EffectiveVectorMultivariateFunction& ValidatedInputFieldBoxAdapterDP::vector_field() const { return _field; }

const BoxDomainType& ValidatedInputFieldBoxAdapterDP::inputs() const { return _inputs; }

InclusionIntegratorFieldData ValidatedInputFieldBoxAdapterDP::inclusion_integrator_field() const {
    return InclusionIntegratorFieldData{_field, _inputs};
}

UpperBoxType ValidatedInputFieldBoxAdapterDP::evaluate(const UpperBoxType& box) const {
    if (box.dimension() != this->argument_size() ||
        not definitely(subset(box, _state_domain))) {
        throw std::invalid_argument("Parametric multifunction evaluation outside the state domain");
    }
    const SizeType n = this->argument_size();
    Vector<FloatDPBounds> arguments(n + _inputs.dimension(), [&](SizeType i) {
        if (i < n) {
            return FloatDPBounds(box[i].lower_bound(), box[i].upper_bound());
        }
        const auto& input = _inputs[i - n];
        return FloatDPBounds(input.lower_bound(), input.upper_bound());
    });
    const Vector<FloatDPBounds> values = _field(arguments);
    return UpperBoxType(values.size(), [&](SizeType i) {
        return UpperIntervalType(values[i].lower(), values[i].upper());
    });
}

SelectedParametricMultifunctionIntegrator::SelectedParametricMultifunctionIntegrator(const SingleFlowIntegratorBase& integrator,
                                                                                     const InputApproximation& reach_approximation,
                                                                                     const InputApproximation& evolve_approximation)
    : IntegratorBase(integrator.function_factory()), _factory(integrator),
      _reach_approximation(reach_approximation),
      _evolve_approximation(evolve_approximation) {
    if (not _reach_approximation.is_reach_rigorous()) {
        throw std::invalid_argument("High-order reach requires a tube-rigorous input approximation");
    }
}

Nat SelectedParametricMultifunctionIntegrator::reach_index() const { return _reach_approximation.reference().index(); }

Nat SelectedParametricMultifunctionIntegrator::evolve_index() const { return _evolve_approximation.reference().index(); }


namespace {

using namespace IntegrationDetail;

// The existing autonomous lift is needed for the input approximation theorem.
EffectiveVectorMultivariateFunction timed_lifted_field(
    const InclusionIntegratorFieldData& data, SizeType n, SizeType np) {
    const SizeType ns = n + 1u + np;
    const SizeType args = ns + data.inputs.dimension();
    if (data.inputs.dimension() == 0u || data.field.result_size() != n ||
        data.field.argument_size() != args)
        throw std::invalid_argument("Incompatible timed high-order inclusion dimensions");
    const Vector<EffectiveFormula> coordinates(args, [&](SizeType j) {
        return EffectiveFormula::coordinate(j);
    });
    const auto original = data.field(coordinates);
    const Vector<EffectiveFormula> derivatives(ns, [&](SizeType j) {
        return j < n ? original[j] : (j == n ? EffectiveFormula::constant(EffectiveNumber(1u)) : EffectiveFormula::zero());
    });
    return EffectiveVectorMultivariateFormulaFunction(args, derivatives);
}

// For the numerical solve both clock arguments are the same absolute time.
// Retain [state, time, persistent parameters, fresh input parameters].
InclusionSurrogateEquation physical_timed_surrogate(
    const InclusionSurrogateEquation& equation, SizeType n, const ExactBoxType& parameters) {
    const SizeType ns = n + 1u + parameters.dimension();
    const SizeType args = ns + equation.parameters.dimension();
    if (equation.field.result_size() != ns || equation.field.argument_size() != args + 1u)
        throw std::logic_error("Invalid lifted inclusion surrogate");
    const Vector<EffectiveFormula> coordinates(args + 1u, [&](SizeType j) {
        return EffectiveFormula::coordinate(j < ns ? j : (j == ns ? n : j - 1u));
    });
    const auto lifted = equation.field(coordinates);
    const Vector<EffectiveFormula> physical(n, [&](SizeType j) { return lifted[j]; });
    return {EffectiveVectorMultivariateFormulaFunction(args, physical),
        product(parameters, equation.parameters)};
}

// The two proposals share one carried chart, but their independent input
// domains may differ. The endpoint proposal is never a published reach map
// when its input approximation is only endpoint-rigorous.
struct SelectedSurrogateCandidate {
    StepSizeType duration;
    StepSizeType start;
    ValidatedVectorMultivariateFunctionPatch mapping;
    UpperBoxType bound;
    UpperBoxType velocities;
    bool explicit_time;
    ExactBoxType parameters;
    Vector<ErrorType> reach_intrinsic;
    Vector<ErrorType> endpoint_intrinsic;
    std::shared_ptr<const NumericalCandidate> reach;
    std::shared_ptr<const NumericalCandidate> endpoint;
    bool symbolic;
    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
};

struct SelectedSurrogateEvidence {
    NumericalCertificate reach;
    std::optional<NumericalCertificate> endpoint;
};

// Preserve every local numerical condition of each surrogate. For distinct
// methods the unused native sections still contribute to that method's
// accuracy budget; no intrinsic input or inherited error is charged here.
void include_native_radius(std::vector<FloatDP>& target, const std::vector<FloatDP>& source) {
    if (target.size() != source.size())
        throw std::logic_error("Incompatible selected surrogate error dimensions");
    for (SizeType j = 0u; j != target.size(); ++j)
        target[j] = max(target[j], source[j]);
}

NativeParameterErrorEnvelope selected_local_errors(const NumericalCertificate& reach,
                                                    const NumericalCertificate* endpoint) {
    if (endpoint == nullptr) return reach.errors;
    auto errors = reach.errors;
    errors.endpoint = endpoint->errors.endpoint;
    for (auto& slab : errors.reach)
        include_native_radius(slab, reach.errors.endpoint);
    for (const auto& slab : endpoint->errors.reach)
        include_native_radius(errors.endpoint, slab);
    return errors;
}

// Verify the actual additive arithmetic on the carried output, independently
// of the native solver's local accuracy target. Componentwise maxima of the
// accepted carried radii commute with this fixed, outward error addition.
bool include_intrinsic_radius(std::vector<FloatDP>& radii, const Vector<ErrorType>& intrinsic) {
    if (radii.size() != intrinsic.size())
        throw std::logic_error("Incompatible intrinsic inclusion error dimensions");
    for (SizeType j = 0u; j != radii.size(); ++j) {
        if (!is_finite(intrinsic[j].raw()) || intrinsic[j].raw() < FloatDP(0u, dp))
            return false;
        const auto sum = FloatDPError(radii[j]) + intrinsic[j];
        if (!is_finite(sum.raw())) return false;
        radii[j] = sum.raw();
    }
    return true;
}

std::optional<NativeParameterErrorEnvelope> selected_carried_errors(
    const SelectedSurrogateCandidate& candidate, const NumericalCertificate& reach,
    const NumericalCertificate* endpoint) {
    if (!reach.carried_errors || (endpoint != nullptr && !endpoint->carried_errors))
        throw std::invalid_argument("Surrogate producer does not expose carried additive arithmetic");
    auto errors = *reach.carried_errors;
    if (endpoint != nullptr) errors.endpoint = endpoint->carried_errors->endpoint;
    for (auto& slab : errors.reach) {
        if (!include_intrinsic_radius(slab, candidate.reach_intrinsic)) return std::nullopt;
    }
    if (!include_intrinsic_radius(errors.endpoint, candidate.endpoint_intrinsic)) return std::nullopt;
    return errors;
}

} // namespace

std::unique_ptr<IntegrationDetail::NumericalProducer> SelectedParametricMultifunctionIntegrator::_numerical_producer() const {
    using namespace IntegrationDetail;
    const bool same_method = reach_index() == evolve_index();
    const auto reach_backend = std::shared_ptr<NumericalProducer>(_factory._native_surrogate_producer());
    const auto endpoint_backend = same_method ? reach_backend
        : std::shared_ptr<NumericalProducer>(_factory._native_surrogate_producer());
    if (!reach_backend || !endpoint_backend)
        throw std::invalid_argument("Selected inclusion requires a native surrogate producer");
    // A shared method uses its own native sequence unchanged. Distinct
    // methods expose the ordered product of their independent sequences.
    const auto paired = same_method ? std::shared_ptr<PairedNumericalProposals>()
        : std::make_shared<PairedNumericalProposals>(reach_backend, endpoint_backend);
    const SizeType candidate_count = paired ? paired->candidate_count() : reach_backend->candidate_count();

    const auto generate = [this, same_method, reach_backend, paired](const FixedNumericalRequest& request,
        SizeType proposal_index, const std::optional<NativeProposalFeedback>& previous)
        -> std::optional<SelectedSurrogateCandidate> {
        const auto* field = request.field_as<ValidatedBoxMultifunctionInterface>();
        const auto* timed = request.field_as<ValidatedTimedBoxMultifunctionInterface>();
        const auto& parameters = request.constant_parameter_domain();
        if (!request.has_bounding_box() || (timed == nullptr && field == nullptr) ||
            request.has_explicit_time() != (timed != nullptr) ||
            (timed == nullptr && parameters.dimension() != 0u))
            throw std::invalid_argument("Selected native inclusion requires a prescribed step and state tube");
        const SizeType n = request.initial().dimension();
        const auto& bound = request.bounding_box();
        const auto exact_bound = cast_exact_box(bound);
        const auto start = request.initial_time();
        const auto duration = request.time_step();
        const Interval<TimeStepType> time(start, start + duration);
        const auto domain = timed != nullptr ? timed->domain() : field->domain();
        if ((timed != nullptr ? timed->argument_size() : field->argument_size()) != n ||
            (timed != nullptr ? timed->result_size() : field->result_size()) != n ||
            bound.dimension() != n || exact_bound.is_empty() || !exact_bound.is_bounded() ||
            !definitely(subset(bound, domain)))
            throw std::invalid_argument("Invalid selected inclusion state tube or field dimensions");
        if (timed != nullptr &&
            (parameters.dimension() != timed->parameter_domain().dimension() ||
             !definitely(subset(time, timed->time_domain())) ||
             !definitely(subset(parameters, timed->parameter_domain()))))
            throw std::invalid_argument("Timed selected inclusion outside its clock or parameter domain");

        const auto form = [&]() {
            if (timed != nullptr) {
                const auto* provider = dynamic_cast<const TimedInclusionIntegratorFieldProvider*>(timed);
                if (provider == nullptr)
                    throw std::invalid_argument("Timed selected inclusion requires structured numerical field data");
                return provider->timed_inclusion_integrator_field();
            }
            const auto* provider = dynamic_cast<const InclusionIntegratorFieldProvider*>(field);
            if (provider == nullptr)
                throw std::invalid_argument("Selected native inclusion requires structured numerical field data");
            return provider->inclusion_integrator_field();
        }();
        const auto mapping = request.has_initial_mapping() ? request.initial_mapping()
            : function_factory().create_projection(product(request.initial(), parameters), range(0u, n));
        const auto observed = hull(cast_exact_box(UpperBoxType(mapping.range())),
            carried_argument_observation(mapping, mapping.domain(), mapping.domain()));
        const auto current = request.symbolic_state() ? hull(request.initial(), observed) : observed;
        const auto velocities = timed != nullptr
            ? timed->evaluate(bound, UpperIntervalType(start, start + duration), UpperBoxType(parameters))
            : field->evaluate(bound);
        const auto exact_velocities = cast_exact_box(velocities);
        if (velocities.dimension() != n || exact_velocities.is_empty() || !exact_velocities.is_bounded())
            return std::nullopt;
        const auto formula_field = [&]() -> EffectiveVectorMultivariateFunction {
            if (timed != nullptr) return timed_lifted_field(form, n, parameters.dimension());
            if (form.field.result_size() != n || form.inputs.dimension() == 0u ||
                form.field.argument_size() != n + form.inputs.dimension())
                throw std::invalid_argument("Incompatible selected inclusion field data");
            const Vector<EffectiveFormula> coordinates(form.field.argument_size(), [&](SizeType j) {
                return EffectiveFormula::coordinate(j);
            });
            return EffectiveVectorMultivariateFormulaFunction(form.field.argument_size(), form.field(coordinates));
        }();
        const auto theorem_bound = timed != nullptr
            ? product(bound, UpperBoxType(1u, UpperIntervalType(timed->time_domain().lower_bound(),
                timed->time_domain().upper_bound())), UpperBoxType(timed->parameter_domain()))
            : bound;
        const auto reach_method = _factory.create(formula_field, form.inputs, _reach_approximation);
        const auto endpoint_method = same_method ? reach_method
            : _factory.create(formula_field, form.inputs, _evolve_approximation);
        if (!reach_method.is_reach_rigorous())
            throw std::invalid_argument("Selected reach approximation does not certify the whole tube");

        const auto equation_for = [&](const InclusionIntegrator& method) {
            auto equation = method.surrogate_equation(time);
            return timed != nullptr ? physical_timed_surrogate(equation, n, parameters) : equation;
        };
        const auto reach_equation = equation_for(reach_method);
        const auto endpoint_equation = same_method ? reach_equation : equation_for(endpoint_method);
        const auto subproblem = [&](const InclusionSurrogateEquation& equation) {
            return ValidatedIntegrationRequest(ValidatedVectorMultivariateFunction(equation.field),
                current, start, duration, equation.parameters, bound);
        };
        const auto reach_request = subproblem(reach_equation);
        std::shared_ptr<const NumericalCandidate> reach, endpoint;
        if (paired) {
            const auto endpoint_request = subproblem(endpoint_equation);
            const auto pair = paired->generate(FixedNumericalRequest(reach_request, mapping, parameters.dimension(), request.conditioning(), request.symbolic_state()),
                FixedNumericalRequest(endpoint_request, mapping, parameters.dimension(), request.conditioning(), request.symbolic_state()), proposal_index, previous);
            if (!pair) return std::nullopt;
            reach = pair->first;
            endpoint = pair->second;
        } else {
            reach = reach_backend->generate(FixedNumericalRequest(reach_request, mapping, parameters.dimension(), request.conditioning(), request.symbolic_state()), proposal_index, previous);
            if (!reach) return std::nullopt;
        }
        const auto validate_candidate = [&](const NumericalCandidate& result) {
            if (result.time_step() != duration ||
                !definitely(result.splitting_map().domain() == mapping.domain()))
                throw std::logic_error("Surrogate candidate did not preserve the outer duration and chart");
        };
        validate_candidate(*reach);
        if (endpoint) validate_candidate(*endpoint);

        // Evaluate the unchanged input-error formula on the supplied tube.
        // Its mathematical applicability is established in Certify for each
        // leaf, not assumed from the availability of these numerical values.
        const auto physical_errors = [&](const InclusionIntegrator& method) {
            const auto errors = method.input_approximation_errors(duration, theorem_bound);
            return Vector<ErrorType>(n, [&](SizeType j) { return errors[j]; });
        };
        auto reach_intrinsic = physical_errors(reach_method);
        auto endpoint_intrinsic = same_method ? reach_intrinsic : physical_errors(endpoint_method);
        return SelectedSurrogateCandidate{duration, start, mapping, bound, velocities,
            request.result_has_explicit_time(), request.result_parameter_domain(), std::move(reach_intrinsic), std::move(endpoint_intrinsic),
            std::move(reach), std::move(endpoint), static_cast<bool>(request.symbolic_state())};
    };
    const auto certify = [reach_backend, endpoint_backend, paired](const SelectedSurrogateCandidate& candidate,
                                                          const ExactBoxType& leaf)
        -> std::optional<NativeParameterErrorProof<SelectedSurrogateEvidence>> {
        const auto observation = carried_argument_observation(candidate.mapping, candidate.mapping.domain(), leaf);
        // Original inclusion trajectories, not merely surrogate solutions,
        // must remain in the tube used by the input-approximation theorem.
        if (!first_order_inclusion_holds(observation, candidate.duration, candidate.bound, candidate.velocities))
            return std::nullopt;
        auto reach = reach_backend->certify(*candidate.reach, leaf);
        auto endpoint = candidate.endpoint ? endpoint_backend->certify(*candidate.endpoint, leaf) : std::nullopt;
        // Observe both actual native proofs even when one is inconclusive.
        // Combined feedback cannot identify which branch failed or which
        // native numerical metric belongs to a particular proposal.
        if (paired && definitely(leaf == candidate.mapping.domain()))
            paired->observe_root(*candidate.reach, reach, *candidate.endpoint, endpoint);
        if (!reach || (candidate.endpoint && !endpoint)) return std::nullopt;
        auto errors = selected_local_errors(*reach, endpoint ? &*endpoint : nullptr);
        std::optional<NativeParameterErrorEnvelope> carried;
        if (candidate.symbolic) {
            // The inner symbolic producer keeps inherited error outside
            // the local numerical budget; there is no scalar carried
            // certificate to augment. Validate the independent input
            // radii here, and attach them only to the selected branches.
            std::vector<FloatDP> reach_radii(candidate.reach_intrinsic.size(), FloatDP(0u, dp));
            std::vector<FloatDP> endpoint_radii(candidate.endpoint_intrinsic.size(), FloatDP(0u, dp));
            if (!include_intrinsic_radius(reach_radii, candidate.reach_intrinsic) ||
                !include_intrinsic_radius(endpoint_radii, candidate.endpoint_intrinsic))
                return std::nullopt;
        } else {
            carried = selected_carried_errors(candidate, *reach, endpoint ? &*endpoint : nullptr);
            if (!carried) return std::nullopt;
        }
        return NativeParameterErrorProof<SelectedSurrogateEvidence>{
            {std::move(*reach), std::move(endpoint)}, std::move(errors), std::move(carried)};
    };
    const auto assemble = [reach_backend, endpoint_backend](const SelectedSurrogateCandidate& candidate,
                                                            const auto& certificates) {
        NumericalCovering reach_covering, endpoint_covering;
        reach_covering.reserve(certificates.size());
        endpoint_covering.reserve(certificates.size());
        for (const auto& leaf : certificates) {
            reach_covering.push_back({leaf.domain, leaf.evidence.native.reach});
            if (candidate.endpoint)
                endpoint_covering.push_back({leaf.domain, leaf.evidence.native.endpoint.value()});
        }
        auto maps = reach_backend->assemble(*candidate.reach, reach_covering);
        if (candidate.symbolic) {
            if (!maps.symbolic)
                throw std::logic_error("Selected reach surrogate lost its symbolic result");
            auto endpoint_symbolic = maps.symbolic;
            if (candidate.endpoint) {
                auto endpoint_maps = endpoint_backend->assemble(*candidate.endpoint, endpoint_covering);
                endpoint_symbolic = std::move(endpoint_maps.symbolic);
            }
            if (!endpoint_symbolic)
                throw std::logic_error("Selected endpoint surrogate lost its symbolic result");
            return PreparedSymbolicComposition::assemble_selected(*maps.symbolic, *endpoint_symbolic,
                candidate.reach_intrinsic, candidate.endpoint_intrinsic);
        }
        if (candidate.endpoint) {
            auto endpoint_maps = endpoint_backend->assemble(*candidate.endpoint, endpoint_covering);
            maps.endpoint = std::move(endpoint_maps.endpoint);
        }
        for (auto& reach : maps.reaches)
            add_errors(reach, candidate.reach_intrinsic);
        add_errors(maps.endpoint, candidate.endpoint_intrinsic);
        // Only the persistent prefix is trajectory-constant metadata.
        return NativeParameterStepMaps{std::move(maps.reaches), std::move(maps.endpoint),
            candidate.start, candidate.mapping.argument_size(), candidate.explicit_time,
            candidate.parameters, StepSizeType(0u)};
    };
    return make_numerical_producer<SelectedSurrogateCandidate, SelectedSurrogateEvidence>(
        reach_backend->minimum_duration(), reach_backend->maximum_error(), SizeType(0u),
        generate, certify, assemble, candidate_count, reach_backend->strict_maximum_error());
}

std::pair<InclusionLocalApproximation, InclusionLocalApproximation>
    SelectedParametricMultifunctionIntegrator::_local_approximations(
        const ValidatedBoxMultifunctionInterface& field, const ExactBoxType& initial,
        const TimeStepType& initial_time, const StepSizeType& time_step,
        const UpperBoxType& state_bound) const {
    const SizeType n = initial.dimension();
    if (field.argument_size() != n || field.result_size() != n ||
        state_bound.dimension() != n || !definitely(subset(initial, field.domain())) ||
        !definitely(subset(state_bound, field.domain())) ||
        !definitely(subset(initial, cast_exact_box(state_bound)))) {
        throw std::invalid_argument("Local high-order inclusion outside certified state domain");
    }
    const auto* provider = dynamic_cast<const InclusionIntegratorFieldProvider*>(&field);
    if (provider == nullptr) {
        throw std::invalid_argument("High-order inclusion requires structured numerical field data");
    }
    const auto form = provider->inclusion_integrator_field();
    if (form.field.result_size() != n || form.inputs.dimension() == 0u ||
        form.field.argument_size() != n + form.inputs.dimension()) {
        throw std::invalid_argument("Incompatible high-order inclusion field dimensions");
    }
    const Vector<EffectiveFormula> coordinates(form.field.argument_size(), [&](SizeType j) {
        return EffectiveFormula::coordinate(j);
    });
    const EffectiveVectorMultivariateFunction formula_field =
        EffectiveVectorMultivariateFormulaFunction(form.field.argument_size(), form.field(coordinates));
    const auto reach_method = _factory.create(formula_field, form.inputs, _reach_approximation);
    auto reach = reach_method.local_approximation(initial, state_bound, initial_time, time_step);
    if (!reach.reach_rigorous) {
        throw std::invalid_argument("Coordinated reach requires a tube-rigorous approximation");
    }
    if (reach_index() == evolve_index()) {
        return {reach, reach};
    }
    const auto evolve_method = _factory.create(formula_field, form.inputs, _evolve_approximation);
    auto endpoint = evolve_method.local_approximation(initial, state_bound, initial_time, time_step);
    return {std::move(reach), std::move(endpoint)};
}

std::pair<InclusionLocalApproximation, InclusionLocalApproximation>
    SelectedParametricMultifunctionIntegrator::_local_approximations(
        const ValidatedTimedBoxMultifunctionInterface& field, const ExactBoxType& initial,
        const TimeStepType& initial_time, const StepSizeType& time_step,
        const ExactBoxType& parameters, const UpperBoxType& state_bound) const {
    const SizeType n = initial.dimension();
    const SizeType np = parameters.dimension();
    const IntervalDomainType times(initial_time, initial_time + time_step);
    if (!(time_step > StepSizeType(0u)) || field.argument_size() != n ||
        field.result_size() != n || state_bound.dimension() != n ||
        field.parameter_domain().dimension() != np ||
        !definitely(subset(initial, field.domain())) ||
        !definitely(subset(state_bound, field.domain())) ||
        !definitely(subset(initial, cast_exact_box(state_bound))) ||
        !definitely(subset(times, field.time_domain())) ||
        !definitely(subset(parameters, field.parameter_domain()))) {
        throw std::invalid_argument("Timed local high-order inclusion outside certified domain");
    }
    const auto* provider = dynamic_cast<const TimedInclusionIntegratorFieldProvider*>(&field);
    if (provider == nullptr) {
        throw std::invalid_argument("Timed high-order inclusion requires structured numerical field data");
    }
    const auto data = provider->timed_inclusion_integrator_field();
    const auto lifted = timed_lifted_field(data, n, np);
    const auto augmented_initial = product(initial,
                                           BoxDomainType(1u, IntervalDomainType(initial_time, initial_time)), parameters);
    const auto augmented_bound = product(state_bound,
                                         UpperBoxType(1u, UpperIntervalType(field.time_domain().lower_bound(), field.time_domain().upper_bound())),
                                         UpperBoxType(field.parameter_domain()));
    const auto physical_source = [&](InclusionLocalApproximation local) {
        auto physical = local.surrogate_flow[range(0u, n)];
        auto reduced = partial_evaluate(physical, n, initial_time);
        const Vector<ErrorType> errors(n, [&](SizeType j) { return local.input_approximation_errors[j]; });
        return InclusionLocalApproximation{std::move(reduced), errors, local.reach_rigorous};
    };
    const auto reach_method = _factory.create(lifted, data.inputs, _reach_approximation);
    auto reach = physical_source(reach_method.local_approximation(
        augmented_initial, augmented_bound, initial_time, time_step));
    if (!reach.reach_rigorous) {
        throw std::invalid_argument("Coordinated reach requires a tube-rigorous approximation");
    }
    if (reach_index() == evolve_index()) {
        return {reach, reach};
    }
    const auto endpoint_method = _factory.create(lifted, data.inputs, _evolve_approximation);
    auto endpoint = physical_source(endpoint_method.local_approximation(
        augmented_initial, augmented_bound, initial_time, time_step));
    return {std::move(reach), std::move(endpoint)};
}

SelectedInclusionStep SelectedParametricMultifunctionIntegrator::structured_step(const ValidatedBoxMultifunctionInterface& field,
                                                                                 const ExactBoxType& initial,
                                                                                 const ValidatedVectorMultivariateFunctionPatch& initial_mapping,
                                                                                 const TimeStepType& initial_time,
                                                                                 const StepSizeType& time_step,
                                                                                 const UpperBoxType& state_bound) const {
    if (initial.dimension() != field.argument_size() ||
        state_bound.dimension() != field.argument_size()) {
        throw std::invalid_argument("Parametric multifunction state dimensions do not match");
    }
    if (not definitely(subset(initial, field.domain())) ||
        not definitely(subset(state_bound, field.domain()))) {
        throw std::invalid_argument("High-order integration requires the initial and bounding boxes inside the state domain");
    }

    // Query a separate numerical capability, never a concrete field type.
    // A box-only field remains valid for other algorithms but cannot be
    // silently converted or dispatched to a different solver.
    const auto* provider = dynamic_cast<const InclusionIntegratorFieldProvider*>(&field);
    if (provider == nullptr) {
        throw std::invalid_argument("This multifunction does not provide high-order inclusion solver field data");
    }
    const auto form = provider->inclusion_integrator_field();
    if (form.field.result_size() != initial.dimension() ||
        form.field.argument_size() != initial.dimension() + form.inputs.dimension() ||
        form.inputs.dimension() == 0u) {
        throw std::invalid_argument("The inclusion solver field data has incompatible dimensions");
    }

    // The original initial domain is retained even when the current
    // endpoint map has additional independent input parameters.
    if (initial_mapping.result_size() != initial.dimension() ||
        initial_mapping.argument_size() < initial.dimension() ||
        not(initial_mapping.domain()[range(0u, initial.dimension())] == initial)) {
        throw std::invalid_argument("Structured continuation has incompatible mapping coordinates");
    }
    if (not definitely(subset(UpperBoxType(initial_mapping.range()),
                              cast_exact_box(state_bound)))) {
        throw std::invalid_argument("Structured continuation endpoint is outside the certified state bound");
    }
    // The legacy backend analyses input additivity on a formula
    // function. A vector assembled from scalar functions is equally
    // valid input, but its wrapper does not expose that concrete type.
    // Materialise its symbolic representation here, at the solver boundary.
    const Vector<EffectiveFormula> coordinates(form.field.argument_size(), [&](SizeType i) {
        return EffectiveFormula::coordinate(i);
    });
    const EffectiveVectorMultivariateFunction formula_field =
        EffectiveVectorMultivariateFormulaFunction(form.field.argument_size(), form.field(coordinates));
    SelectedInclusionIntegrator selected(_factory, formula_field, form.inputs,
                                         _reach_approximation, _evolve_approximation);
    return selected.step(initial, initial_mapping, state_bound, initial_time, time_step);
}

SelectedInclusionStep SelectedParametricMultifunctionIntegrator::structured_step(const ValidatedBoxMultifunctionInterface& field,
                                                                                 const ExactBoxType& initial,
                                                                                 const TimeStepType& initial_time,
                                                                                 const StepSizeType& time_step,
                                                                                 const UpperBoxType& state_bound) const {
    const auto identity = function_factory().create_identity(initial);
    return this->structured_step(field, initial, identity,
                                 initial_time, time_step, state_bound);
}

SelectedInclusionStep SelectedParametricMultifunctionIntegrator::structured_step(const ValidatedBoxMultifunctionInterface& field,
                                                                                 const ExactBoxType& initial,
                                                                                 const StepSizeType& time_step,
                                                                                 const UpperBoxType& state_bound) const {
    return this->structured_step(field, initial, TimeStepType(0u),
                                 time_step, state_bound);
}

SelectedInclusionStep SelectedParametricMultifunctionIntegrator::timed_structured_step(
    const ValidatedTimedBoxMultifunctionInterface& field,
    const ExactBoxType& initial,
    const TimeStepType& initial_time,
    const StepSizeType& time_step,
    const ExactBoxType& parameters,
    const UpperBoxType& state_bound,
    const ValidatedVectorMultivariateFunctionPatch* previous) const {
    const SizeType n = initial.dimension();
    const SizeType np = parameters.dimension();
    const IntervalDomainType times(initial_time, initial_time + time_step);
    if (not(time_step > StepSizeType(0u)) || field.argument_size() != n ||
        field.result_size() != n || state_bound.dimension() != n ||
        field.parameter_domain().dimension() != np ||
        not definitely(subset(initial, field.domain())) ||
        not definitely(subset(state_bound, field.domain())) ||
        not definitely(subset(times, field.time_domain())) ||
        not definitely(subset(parameters, field.parameter_domain()))) {
        throw std::invalid_argument("Timed high-order inclusion request outside numerical field domain");
    }
    const auto* provider = dynamic_cast<const TimedInclusionIntegratorFieldProvider*>(&field);
    if (provider == nullptr) {
        throw std::invalid_argument("Timed field does not supply structured high-order solver data");
    }
    const auto data = provider->timed_inclusion_integrator_field();
    const auto lifted_field = timed_lifted_field(data, n, np);

    const BoxDomainType clock_start(1u,
                                    IntervalDomainType(initial_time, initial_time));
    const BoxDomainType augmented_initial = product(
        BoxDomainType(initial), clock_start, BoxDomainType(parameters));
    const UpperBoxType clock_bound(1u, UpperIntervalType(
                                           field.time_domain().lower_bound(), field.time_domain().upper_bound()));
    const UpperBoxType augmented_bound = product(
        state_bound, clock_bound, UpperBoxType(field.parameter_domain()));

    ValidatedVectorMultivariateFunctionPatch initial_mapping;
    if (previous == nullptr) {
        initial_mapping = function_factory().create_identity(augmented_initial);
    } else {
        const SizeType old_args = previous->argument_size();
        if (previous->result_size() != n || old_args < n + np ||
            not(previous->domain()[range(0u, n)] == BoxDomainType(initial)) ||
            not(previous->domain()[range(n, n + np)] == BoxDomainType(parameters))) {
            throw std::invalid_argument("Timed continuation must retain original state and parameter coordinates");
        }
        const BoxDomainType domain = product(
            BoxDomainType(initial), clock_start,
            previous->domain()[range(n, old_args)]);
        auto remap = function_factory().create_zeros(old_args, domain);
        for (SizeType i = 0u; i != old_args; ++i) {
            remap[i] = function_factory().create_coordinate(
                domain, i < n ? i : i + 1u);
        }
        initial_mapping = join(
            compose(*previous, remap),
            function_factory().create_coordinate(domain, n));
        for (SizeType i = 0u; i != np; ++i) {
            initial_mapping = join(initial_mapping,
                                   function_factory().create_coordinate(domain, n + 1u + i));
        }
    }

    SelectedInclusionIntegrator solver(_factory, lifted_field, data.inputs,
                                       _reach_approximation, _evolve_approximation);
    auto result = solver.step(
        augmented_initial, initial_mapping, augmented_bound, initial_time, time_step);
    List<ValidatedVectorMultivariateFunctionPatch> reach_models;
    for (const auto& model: result.reach_models) {
        auto copy = model;
        auto state = copy[range(0u, n)];
        reach_models.append(partial_evaluate(state, n, initial_time));
    }
    auto endpoint = result.evolve_model;
    auto state_endpoint = endpoint[range(0u, n)];
    return SelectedInclusionStep{
        time_step, std::move(reach_models),
        partial_evaluate(state_endpoint, n, initial_time)};
}

SelectedParametricMultifunctionIntegrator* SelectedParametricMultifunctionIntegrator::clone() const {
    return new SelectedParametricMultifunctionIntegrator(*this);
}

OutputStream& SelectedParametricMultifunctionIntegrator::_write(OutputStream& os) const {
    os << "SelectedParametricMultifunctionIntegrator(reach_index=" << reach_index()
       << ", evolve_index=" << evolve_index() << ")";
    return os;
}

ValidatedIntegrationStep SelectedParametricMultifunctionIntegrator::_unconditioned_step(const ValidatedIntegrationRequest& request) const {
    if (request.step_size_is_maximum()) {
        throw std::invalid_argument("This inclusion adapter requires an exact step and a state bound");
    }
    // The legacy selected backend inserts time after a positional state
    // prefix. General carried charts need not contain that prefix at all.
    // Certify the same local kernel on the physical image and compose each
    // independent reach/endpoint patch with the complete original map.
    if (request.has_initial_mapping()) {
        const auto& previous = request.initial_mapping();
        const SizeType n = previous.result_size();
        const auto* timed = request.field_as<ValidatedTimedBoxMultifunctionInterface>();
        const auto* field = request.field_as<ValidatedBoxMultifunctionInterface>();
        if (timed == nullptr && field == nullptr)
            throw std::invalid_argument("Structured inclusion integration requires a validated box multifunction");
        const auto field_domain = timed != nullptr ? timed->domain() : field->domain();
        const auto parameters = request.constant_parameter_domain();
        bool legacy = false;
        if (previous.argument_size() >= n)
            legacy = definitely(subset(previous.domain()[range(0u, n)], field_domain));
        if (!legacy) {
            if (parameters.dimension() != 0u)
                throw std::invalid_argument("General inclusion chart with fixed parameters requires external conditioning");
            const auto physical = cast_exact_box(UpperBoxType(previous.range()));
            const auto local = timed != nullptr
                                 ? validated_integration_step(this->timed_structured_step(*timed, physical, request.initial_time(),
                                                                                          request.time_step(), parameters, request.bounding_box()),
                                                              request.initial_time(), true, parameters, n)
                                 : validated_integration_step(this->structured_step(*field, physical, request.initial_time(),
                                                                                    request.time_step(), request.bounding_box()),
                                                              request.initial_time(), false, parameters);
            List<ValidatedVectorMultivariateFunctionPatch> reaches;
            std::optional<UpperBoxType> tube;
            for (const auto& model: local.reach_models()) {
                const ValidatedVectorMultivariateFunctionPatch reach(compose(
                    model, IntegrationDetail::carried_flow_arguments(previous, model.domain(), parameters, local.reach_time_index())));
                const UpperBoxType box(reach.range());
                tube = tube ? hull(*tube, box) : box;
                reaches.append(reach);
            }
            const auto& model = local.evolve_model();
            const ValidatedVectorMultivariateFunctionPatch endpoint(compose(
                model, IntegrationDetail::carried_flow_arguments(previous, model.domain(), parameters, std::nullopt)));
            return ValidatedIntegrationStep(local.time_step(), *tube, UpperBoxType(endpoint.range()), {},
                                            std::move(reaches), endpoint, local.initial_time(), previous.argument_size(),
                                            local.has_explicit_time(), parameters, local.reach_time_offset());
        }
    }
    if (const auto* timed = request.field_as<ValidatedTimedBoxMultifunctionInterface>()) {
        const auto* previous = request.has_initial_mapping()
                                 ? &request.initial_mapping()
                                 : nullptr;
        const auto native = this->timed_structured_step(
            *timed, previous != nullptr ? ExactBoxType(previous->domain()[range(0u, previous->result_size())]) : request.initial(), request.initial_time(), request.time_step(),
            request.constant_parameter_domain(), request.bounding_box(), previous);
        const SizeType time_index =
            request.initial().dimension() + request.constant_parameter_domain().dimension();
        return validated_integration_step(
            native, request.initial_time(), true,
            request.constant_parameter_domain(), time_index);
    }
    const auto* field = request.field_as<ValidatedBoxMultifunctionInterface>();
    if (field == nullptr) {
        throw std::invalid_argument("Structured inclusion integration requires a validated box multifunction");
    }
    if (request.has_initial_mapping()) {
        return validated_integration_step(this->structured_step(
                                              *field, ExactBoxType(request.initial_mapping().domain()[range(0u, request.initial_mapping().result_size())]), request.initial_mapping(),
                                              request.initial_time(), request.time_step(), request.bounding_box()),
                                          request.initial_time(), request.has_explicit_time(),
                                          request.constant_parameter_domain());
    }
    return validated_integration_step(this->structured_step(
                                          *field, request.initial(), request.initial_time(),
                                          request.time_step(), request.bounding_box()),
                                      request.initial_time(), request.has_explicit_time(),
                                      request.constant_parameter_domain());
}

} // namespace Ariadne
