/***************************************************************************
 *            src/symbolic_flow_step.cpp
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

/** @file src/symbolic_flow_step.cpp
 *  @brief Symbolic continuation of certified local Taylor flow steps.
 */

#include "integration/symbolic_flow_step.hpp"

#include <limits>
#include <memory>
#include <sstream>
#include <type_traits>

#include "affine_step_profile.hpp"
#include "coordinated_accuracy_controller.hpp"
#include "coordinated_composition.hpp"
#include "flow_argument_coordinates.hpp"
#include "integration/integrator_base.hpp"
#include "integration/multifunction_integrator.hpp"
#include "integration/selected_inclusion_integrator.hpp"
#include "native_parameter_step.hpp"
#include "native_interval_affine_frame.hpp"
#include "native_symbolic_flow.hpp"
#include "numerical_producer.hpp"
#include "sweeping_step_profile.hpp"

namespace Ariadne {
namespace {

using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using S = ValidatedScalarMultivariateTaylorFunctionModelDP;
using X = FloatDPBounds;
using Raw = FloatDP;

//! \brief Require an actual validated point-coefficient Taylor patch.
//! \details Other patch families cannot be silently approximated by a Taylor
//! polynomial with a claimed symbolic error.
const P& taylor_patch(const ValidatedVectorMultivariateFunctionPatch& patch) {
    const auto* concrete = dynamic_cast<const P*>(patch.raw_pointer());
    if (concrete == nullptr) {
        throw std::invalid_argument("Symbolic continuation requires a native DP Taylor flow patch");
    }
    return *concrete;
}

//! \brief Lift the carried state into the local flow's argument coordinates.
//! \details Use ordinary polynomial embedding and coordinate construction;
//! only the output-space remainder needs to be padded, without changing
//! the old residual radii or generator ordering.
template<class State>
State flow_arguments(const State& previous,
                                   const ExactBoxType& parameters,
                                   const std::optional<IntervalDomainType>& time,
                                   SizeType local_time_index,
                                   const typename State::Polynomial* conditioning,
                                   BoxDomainType& outer_domain,
                                   const BoxDomainType& fresh_inputs = BoxDomainType(0u)) {
    const SizeType n = previous.result_size();
    const SizeType np = parameters.dimension();
    const SizeType m = previous.argument_size();
    const auto domain = previous.domain();
    if (conditioning != nullptr) {
        if (conditioning->precision() != previous.precision() || conditioning->result_size() != np || !(conditioning->domain() == domain)) {
            throw std::invalid_argument("Symbolic conditioning must share the carried parameter domain");
        }
    } else {
        if (np != 0u && m < n + np) {
            throw std::invalid_argument("Symbolic state has too few fixed-parameter coordinates");
        }
        for (SizeType j = 0u; j != np; ++j) {
            if (!(domain[n + j] == parameters[j])) {
                throw std::invalid_argument("Symbolic state has an incompatible fixed-parameter domain");
            }
        }
    }
    if (!time && np == 0u && fresh_inputs.dimension() == 0u) {
        return previous;
    }
    // Append fresh inclusion axes before time so removing the reach
    // time coordinate gives the endpoint parameter order.
    auto polynomial = previous.polynomial_part();
    for (SizeType j = 0u; j != fresh_inputs.dimension(); ++j) {
        polynomial = embed(polynomial, fresh_inputs[j]);
    }
    if (time) {
        polynomial = embed(polynomial, *time);
    }
    const auto argument_domain = polynomial.domain();
    const auto properties = polynomial.properties();
    const SizeType prefix = n + np + (time.has_value() ? 1u : 0u);
    const SizeType count = prefix + fresh_inputs.dimension();
    SizeType parameter = 0u;
    for (SizeType i = n; i != count; ++i) {
        if (time && i == local_time_index) {
            polynomial = join(polynomial, IntegrationDetail::structural_flow_coordinate(argument_domain, m + fresh_inputs.dimension(),
                                                                                        i, outer_domain, properties));
        } else if (i >= prefix) {
            polynomial = join(polynomial, IntegrationDetail::structural_flow_coordinate(argument_domain, m + i - prefix,
                                                                                        i, outer_domain, properties));
        } else if (conditioning != nullptr) {
            auto value = conditioning->get(parameter++);
            for (SizeType j = 0u; j != fresh_inputs.dimension(); ++j) {
                value = embed(BoxDomainType(0u), value, BoxDomainType(1u, fresh_inputs[j]));
            }
            polynomial = join(polynomial, time ? embed(BoxDomainType(0u), value, BoxDomainType(1u, *time)) : value);
        } else {
            polynomial = join(polynomial, IntegrationDetail::structural_flow_coordinate(argument_domain, n + parameter++, i, outer_domain, properties));
        }
    }
    return IntegrationDetail::pad_symbolic_flow_arguments(std::move(polynomial), previous);
}

template<class State>
State translate_symbolic_mapping(const State& state,
                                 const Vector<typename State::Raw>& offset,
                                 SymbolicRemainderPolicy policy) {
    using F = typename State::Raw;
    const auto precision = state.precision();
    if (offset.size() != state.result_size() || offset.zero_element().precision() != precision)
        throw std::invalid_argument("Incompatible symbolic affine translation");
    auto polynomial = state.polynomial_part();
    for (SizeType i = 0u; i != state.result_size(); ++i) {
        if (offset[i].precision() != precision || !is_finite(offset[i]))
            throw std::invalid_argument("Invalid native symbolic affine centre");
        if (offset[i] != F(0u, precision))
            polynomial.model(i) += Bounds<F>(offset[i]);
    }
    return State(std::move(polynomial), state.symbolic_remainder(), policy);
}

template<class State, class F>
TypedSymbolicPreconditionedMapping<F> local_symbolic_mapping(const State& physical,
    const Vector<F>& centre, const Matrix<F>& linear_map) {
    const auto precision = physical.precision();
    if (centre.size() != physical.result_size() || linear_map.row_size() != centre.size() ||
        linear_map.column_size() != centre.size() || centre.zero_element().precision() != precision ||
        linear_map.zero_element().precision() != precision)
        throw std::invalid_argument("Invalid symbolic affine frame dimensions or precision");
    for (SizeType i = 0u; i != centre.size(); ++i)
        if (centre[i].precision() != precision || !is_finite(centre[i]))
            throw std::invalid_argument("Invalid native symbolic affine centre");
    // Delay reduction until the flow has been mapped back to physical space.
    const SymbolicRemainderPolicy unbounded(std::numeric_limits<SizeType>::max());
    const auto centred = translate_symbolic_mapping(physical, -centre, unbounded);
    return {centred.linear_image(IntegrationDetail::native_affine_inverse(linear_map)),
            physical.remainder_policy()};
}

void check_symbolic_initial_bound(const ExactBoxType& domain, const UpperBoxType& bound) {
    if (!definitely(subset(domain, cast_exact_box(bound)))) {
        throw FlowBoundsException("Symbolic initial domain exceeds the supplied state bound");
    }
}

// The explicit symbolic helper owns its carried state and its budget. Its
// backend must produce ordinary local maps even when configured symbolically.
ValidatedIntegrationStep ordinary_local_step(const IntegratorInterface& integrator,
                                             const ValidatedIntegrationRequest& request) {
    const auto* base = dynamic_cast<const IntegratorBase*>(&integrator);
    if (base != nullptr && std::holds_alternative<SymbolicRemainderPolicy>(base->remainder_policy())) {
        std::unique_ptr<IntegratorBase> local(base->clone());
        local->set_remainder_policy(IntervalRemainderPolicy{});
        return local->step(request);
    }
    return integrator.step(request);
}

} // namespace

template<class Raw>
PreconditionedState::PreconditionedState(Vector<Raw> centre, Matrix<Raw> linear_map,
    const TaylorRemainderDetail::SymbolicTaylorFunction<Raw>& physical_mapping)
    : _geometry(Geometry<Raw>{std::move(centre), std::move(linear_map)}),
      _symbolic_mapping(std::make_shared<const TypedSymbolicPreconditionedMapping<Raw>>(
          local_symbolic_mapping(physical_mapping, native_centre<Raw>(), native_linear_map<Raw>()))),
      _local_domain(0u), _normalised_mapping(native_symbolic_mapping<Raw>()->local.materialize()),
      _physical_mapping(std::make_shared<const ValidatedVectorMultivariateFunctionPatch>(
          physical_mapping.materialize())) {
    const UpperBoxType segment_domain(IntegrationDetail::native_symbolic_flow_domain(
        native_symbolic_mapping<Raw>()->local));
    // Only the external function chart is DP; the retained local and physical
    // maps, inverse, generators and residual radii remain native.
    _local_domain = cast_exact_box(widen(hull(segment_domain, UpperBoxType(_normalised_mapping.range()))));
}

template PreconditionedState::PreconditionedState(Vector<FloatDP>, Matrix<FloatDP>,
    const TaylorRemainderDetail::SymbolicTaylorFunction<FloatDP>&);
template PreconditionedState::PreconditionedState(Vector<FloatMP>, Matrix<FloatMP>,
    const TaylorRemainderDetail::SymbolicTaylorFunction<FloatMP>&);

template<class Raw>
TypedSymbolicTaylorFlowStep<Raw>::TypedSymbolicTaylorFlowStep(
    std::vector<State> reaches, State evolve,
    const ValidatedIntegrationStep& local, bool externally_conditioned)
    : TypedSymbolicTaylorFlowStep(std::move(reaches), std::move(evolve),
        local.initial_time(), local.time_step(), local.reach_time_offset(),
        !externally_conditioned && local.has_explicit_time(),
        externally_conditioned ? ExactBoxType(0u) : local.constant_parameter_domain()) {}

template<class Raw>
TypedSymbolicTaylorFlowStep<Raw>::TypedSymbolicTaylorFlowStep(
    std::vector<State> reaches, State evolve,
    const StepSizeType& initial_time, const StepSizeType& duration,
    const StepSizeType& reach_time_offset, bool explicit_time, ExactBoxType parameters)
    : _reach_models(std::move(reaches)), _evolve_model(std::move(evolve)),
      _initial_time(initial_time), _time_step(duration),
      _reach_time_offset(reach_time_offset), _has_explicit_time(explicit_time),
      _constant_parameter_domain(std::move(parameters)) {
    if (_reach_models.empty() || _reach_models.front().argument_size() == 0u ||
        !(duration > StepSizeType(0u)))
        throw std::invalid_argument("Invalid symbolic flow branch metadata");
    for (const auto& model : _reach_models) {
        if (model.precision() != precision() || model.result_size() != _evolve_model.result_size() ||
            model.argument_size() <= reach_time_index())
            throw std::invalid_argument("Incompatible symbolic flow branch characteristics");
    }
}

template<class Raw>
const typename TypedSymbolicTaylorFlowStep<Raw>::State&
TypedSymbolicTaylorFlowStep<Raw>::reach_model() const {
    if (_reach_models.size() != 1u)
        throw std::logic_error("Symbolic reach_model requires a single reach patch");
    return _reach_models.front();
}

template<class Raw>
std::vector<typename TypedSymbolicTaylorFlowStep<Raw>::State>
TypedSymbolicTaylorFlowStep<Raw>::reach_sections(const StepSizeType& absolute_time) const {
    return IntegrationDetail::native_symbolic_reach_sections(_reach_models, reach_time_index(),
        initial_time(), time_step(), reach_time_offset(), absolute_time);
}

template<class Raw>
typename TypedSymbolicTaylorFlowStep<Raw>::State
TypedSymbolicTaylorFlowStep<Raw>::reach_section(const StepSizeType& absolute_time) const {
    auto sections = IntegrationDetail::native_symbolic_reach_sections(_reach_models, reach_time_index(),
        initial_time(), time_step(), reach_time_offset(), absolute_time, true);
    return std::move(sections.front());
}

template<class Raw>
ValidatedIntegrationStep TypedSymbolicTaylorFlowStep<Raw>::materialize() const {
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    for (const auto& model : _reach_models)
        reaches.append(ValidatedVectorMultivariateFunctionPatch(model.materialize()));
    IntegrationDetail::TypedNativeParameterStepMaps<Raw> maps{
        std::move(reaches), ValidatedVectorMultivariateFunctionPatch(_evolve_model.materialize()),
        _initial_time, reach_time_index(), _has_explicit_time, _constant_parameter_domain, _reach_time_offset};
    IntegrationDetail::validate_native_step_precision(maps, precision());
    return IntegrationDetail::materialize_native_step_maps(_time_step, maps);
}

template class TypedSymbolicTaylorFlowStep<FloatDP>;
template class TypedSymbolicTaylorFlowStep<FloatMP>;

template<class Raw>
ValidatedIntegrationStep retain_native_symbolic_continuation(
    std::shared_ptr<const TypedSymbolicTaylorFlowStep<Raw>> symbolic) {
    if (symbolic == nullptr)
        throw std::invalid_argument("Missing native symbolic continuation");
    auto step = symbolic->materialize();
    step._symbolic_continuation = std::move(symbolic);
    return step;
}

template ValidatedIntegrationStep retain_native_symbolic_continuation<FloatDP>(
    std::shared_ptr<const TypedSymbolicTaylorFlowStep<FloatDP>>);
template ValidatedIntegrationStep retain_native_symbolic_continuation<FloatMP>(
    std::shared_ptr<const TypedSymbolicTaylorFlowStep<FloatMP>>);

ValidatedIntegrationStep retain_symbolic_continuation(std::shared_ptr<const SymbolicTaylorFlowStep> symbolic) {
    return retain_native_symbolic_continuation(std::move(symbolic));
}

ExactBoxType symbolic_flow_domain(const SymbolicTaylorState& state) {
    return IntegrationDetail::native_symbolic_flow_domain(state);
}

namespace {

//! \brief Enrich a failed inclusion check without changing its acceptance rule.
template<class Composition, class State>
State compose_with_domain_context(const Composition& compose_map,
                                                const typename State::Polynomial& outer,
                                                const State& inner,
                                                const State& previous,
                                                const char* stage) {
    try {
        return compose_map(outer, inner);
    } catch (const DomainException& failure) {
        const auto segment = IntegrationDetail::native_symbolic_flow_domain(inner);
        const auto before = IntegrationDetail::native_symbolic_flow_domain(previous);
        const auto domain = outer.domain();
        std::ostringstream message;
        message << failure.what() << " | stage=" << stage;
        for (SizeType i = 0u; i != segment.dimension(); ++i) {
            const auto& si = segment[i];
            const auto& di = domain[i];
            if (Dyadic(si.lower_bound()) < Dyadic(di.lower_bound()) ||
                Dyadic(si.upper_bound()) > Dyadic(di.upper_bound())) {
                message << " | coordinate=" << i
                        << " segment=[" << Dyadic(si.lower_bound()) << "," << Dyadic(si.upper_bound()) << "]"
                        << " outer=[" << Dyadic(di.lower_bound()) << "," << Dyadic(di.upper_bound()) << "]";
                if (i < before.dimension()) {
                    message << " before-lift=[" << Dyadic(before[i].lower_bound())
                            << "," << Dyadic(before[i].upper_bound()) << "]";
                }
            }
        }
        throw DomainException(message.str());
    }
}

// First-order inclusions use local velocity axes as an integration
// device, not as trajectory parameters. Abstract only these new axes
// into the output remainder after the certified numerical composition.
// Preserve every carried coordinate, including any earlier input axes
// from a different backend, and the reach time.
SymbolicTaylorState absorb_first_order_velocity_axes(const SymbolicTaylorState& state,
                                                     SizeType carried, SizeType count) {
    if (count == 0u) {
        return state;
    }
    std::vector<SizeType> discarded;
    for (SizeType i = 0u; i != count; ++i) {
        discarded.push_back(carried + i);
    }
    const ReconditioningPlan projection(state.domain(), discarded, 0u);
    const auto abstracted = projection.abstract_symbolic(state);
    return SymbolicTaylorState(abstracted.polynomial_part(), abstracted.symbolic_remainder(),
                               state.remainder_policy());
}

//! \brief Compose one local chart on the shared carried domain.
//! \details The caller specifies the branch's own fresh input axes.
//! The numerical kernel is independent of chart normalization and
//! conditioning; keep the outer model unchanged when no normalization
//! is necessary.
template<class Composition, class State>
State compose_local_chart(
    const typename State::Polynomial& outer, const State& previous,
    const ExactBoxType& parameters, std::optional<SizeType> time_index,
    const typename State::Polynomial* conditioning, const BoxDomainType& fresh_inputs,
    const Composition& operation) {
    if (outer.precision() != previous.precision())
        throw std::invalid_argument("Incompatible symbolic composition precision");
    auto chart = outer.domain();
    const auto time = time_index ? std::optional<IntervalDomainType>(chart[*time_index]) : std::nullopt;
    const auto arguments = flow_arguments(previous, parameters, time,
                                          time_index.value_or(previous.result_size()), conditioning, chart, fresh_inputs);
    const char* role = time_index ? "reach" : "endpoint";
    if (chart == outer.domain()) {
        return compose_with_domain_context(operation, outer, arguments, previous, role);
    }
    const typename State::Polynomial normalized(chart, outer.models());
    return compose_with_domain_context(operation, normalized, arguments, previous, role);
}

template<class Composition, class EndpointComposition>
auto compose_symbolic_maps(const ValidatedIntegrationStep& local,
                           const SymbolicTaylorState& previous,
                           const Composition& compose_map,
                           const EndpointComposition& compose_endpoint,
                           AffineEndpointEvaluation endpoint_evaluation,
                           const ValidatedVectorMultivariateFunctionPatch* conditioning,
                           bool first_order_inclusion = false) {
    const SizeType n = previous.result_size();
    const SizeType np = local.constant_parameter_domain().dimension();
    const auto time = local.reach_time_index();
    if (!local.has_reach_models() || !local.has_evolve_model() || !time.has_value()) {
        throw std::invalid_argument("Symbolic continuation requires local Taylor reach patches and endpoint");
    }
    const SizeType local_time_index = time.value();
    if (local_time_index < n || local_time_index > n + np) {
        throw std::invalid_argument("Symbolic continuation has an incompatible local time coordinate");
    }
    std::optional<P> endpoint_section;
    if (endpoint_evaluation == AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION) {
        const IntegrationDetail::ScopedSweepingStage sweeping(IntegrationDetail::SweepingStage::Endpoint);
        if (local.reach_models().size() != 1u || local.has_explicit_time() || np != 0u) {
            throw std::invalid_argument("Symbolic physical flow section requires one autonomous reach patch");
        }
        const auto final_time = local.final_time() - local.reach_time_offset();
        endpoint_section = partial_evaluate(taylor_patch(local.reach_models().front()), local_time_index, X(final_time, dp));
    }
    const P& endpoint = endpoint_section ? *endpoint_section : taylor_patch(local.evolve_model());
    if (endpoint.result_size() != n || endpoint.argument_size() < n + np ||
        (!first_order_inclusion && endpoint.argument_size() != n + np)) {
        throw std::invalid_argument("Local Taylor endpoint has incompatible state or parameter dimensions");
    }
    const auto fresh_inputs = BoxDomainType(endpoint.domain()[range(n + np, endpoint.argument_size())]);
    const auto parameters = local.constant_parameter_domain();
    const P* conditioning_patch = conditioning != nullptr ? &taylor_patch(*conditioning) : nullptr;
    std::vector<SymbolicTaylorState> reaches;
    reaches.reserve(local.reach_models().size());
    for (const auto& model: local.reach_models()) {
        const IntegrationDetail::ScopedSweepingStage sweeping(IntegrationDetail::SweepingStage::Reach);
        const P& reach = taylor_patch(model);
        if (reach.result_size() != n || reach.argument_size() != n + 1u + np + fresh_inputs.dimension()) {
            throw std::invalid_argument("Local Taylor reach patch has incompatible state, time or parameter dimensions");
        }
        const auto reach_domain = reach.domain();
        if (first_order_inclusion &&
            !(reach_domain[range(n + np + 1u, reach.argument_size())] == fresh_inputs)) {
            throw std::invalid_argument("First-order inclusion reach and endpoint must share fresh velocity axes");
        }
        // These are restrictions of one local flow, not successive ODE steps.
        // Each patch starts from the same carried symbolic state.
        reaches.push_back(compose_local_chart(reach, previous, parameters, local_time_index,
                                              conditioning_patch, fresh_inputs, compose_map));
    }
    // Keep the tighter endpoint error and linear image instead of reusing
    // any of the necessarily time-uniform propagated tube remainders.
    const IntegrationDetail::ScopedSweepingStage sweeping(IntegrationDetail::SweepingStage::Endpoint);
    return std::pair(std::move(reaches), compose_local_chart(endpoint, previous, parameters,
                                                             std::nullopt, conditioning_patch, fresh_inputs, compose_endpoint));
}

//! \brief Add an independent certified error to a symbolic branch.
//! \details Numerical corrections and intrinsic model errors remain separate
//! at the caller. Only this operation constructs, maps and adds their
//! independent remainder, with the selected carried generator policy.
template<class State>
State attach_independent_symbolic_error(
    const State& state, const Vector<typename State::Raw>& radii, SymbolicRemainderPolicy policy,
    const PreconditionedState* frame = nullptr, std::vector<typename State::Raw>* evidence = nullptr) {
    const SizeType n = state.result_size();
    if (radii.size() != n)
        throw std::invalid_argument("Invalid independent symbolic error dimension");
    using F = typename State::Raw;
    const F zero(0u, state.precision());
    if (radii.zero_element().precision() != state.precision())
        throw std::invalid_argument("Incompatible symbolic correction precision");
    for (SizeType i = 0u; i != n; ++i) {
        if (radii[i].precision() != state.precision() || !is_finite(radii[i]) || radii[i] < zero)
            throw std::invalid_argument("Invalid independent symbolic correction");
    }
    typename State::Remainder extra(Vector<F>(n, zero), Matrix<F>(n, 0u, zero), radii);
    if (frame != nullptr) {
        const auto& linear = frame->native_linear_map<F>();
        if (linear.zero_element().precision() != state.precision())
            throw std::invalid_argument("Incompatible symbolic correction frame precision");
        extra = extra.linear_image(linear);
    }
    auto result = State(state.polynomial_part(),
        state.symbolic_remainder().minkowski_sum(extra), policy);
    if (evidence != nullptr) {
        const auto box = extra.bounding_box();
        std::vector<F> physical_radii;
        physical_radii.reserve(n);
        for (SizeType i = 0u; i != n; ++i) {
            const Bounds<F> enclosure = cast_singleton(box[i]);
            physical_radii.push_back(max(-enclosure.lower_raw(), enclosure.upper_raw()));
        }
        *evidence = std::move(physical_radii);
    }
    return result;
}

//! \brief Materialize the public interval views of a prepared symbolic result.
//! \details Retain the authoritative joint state and metadata unchanged;
//! numerical evidence is attached separately by the producer.
template<class F>
IntegrationDetail::TypedNativeParameterStepMaps<F> prepared_symbolic_views(
    std::shared_ptr<const TypedSymbolicTaylorFlowStep<F>> symbolic) {
    List<ValidatedVectorMultivariateFunctionPatch> materialized;
    for (const auto& reach : symbolic->reach_models())
        materialized.append(ValidatedVectorMultivariateFunctionPatch(reach.materialize()));
    return IntegrationDetail::TypedNativeParameterStepMaps<F>{std::move(materialized),
        ValidatedVectorMultivariateFunctionPatch(symbolic->evolve_model().materialize()),
        symbolic->initial_time(), symbolic->reach_time_index(), symbolic->has_explicit_time(),
        symbolic->constant_parameter_domain(), symbolic->reach_time_offset(), {}, std::move(symbolic)};
}

//! \brief Compose a certified additive branch with the shared symbolic state.
//! \details The correction is valid on the covered fibres, not globally on
//! the numerical point's rectangle.
template<class State>
State compose_prepared_symbolic_branch(
    const typename State::Polynomial& point, const State& previous,
    const ExactBoxType& native_parameters, std::optional<SizeType> time,
    const typename State::Polynomial* conditioning, const std::vector<typename State::Raw>& radii,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated = nullptr,
    const IntegrationDetail::PreparedAffineOutput* output = nullptr,
    const SymbolicRemainderPolicy* physical_policy = nullptr,
    const PreconditionedState* correction_frame = nullptr) {
    using F = typename State::Raw;
    using Model = typename State::Polynomial;
    const SizeType n = previous.result_size();
    if (radii.size() != n)
        throw std::invalid_argument("Invalid prepared symbolic correction dimensions");
    const auto attach = [&](State composed, const std::vector<F>& correction) {
        const Vector<F> errors(n, [&](SizeType j) { return correction[j]; }, previous.precision());
        return attach_independent_symbolic_error(composed, errors,
            correction_frame != nullptr ? *physical_policy : previous.remainder_policy(), correction_frame);
    };
    const auto operation = [&](const Model& outer, const State& inner) {
      if constexpr (std::is_same_v<F, FloatDP>) {
        if (coordinated != nullptr && output != nullptr)
            return coordinated->compose_scoped_affine_branch(time.has_value(),
                [&](const auto& budget, auto& record, const auto& suggestions) {
                    return IntegrationDetail::compose_affine_with_scoped_accuracy(output->linear, output->offset,
                        outer, inner, *physical_policy, radii, budget, record, suggestions);
                });
        if (coordinated != nullptr)
            return coordinated->compose_scoped_branch(outer, inner, radii, time.has_value(), attach);
      } else {
        if (coordinated != nullptr || output != nullptr)
            throw std::invalid_argument("Native MP controlled symbolic assembly is not implemented");
      }
        return attach(compose(outer, inner), radii);
    };
    // A selected inclusion surrogate may append independent input axes
    // after the conditioned persistent prefix. They are not conditioning
    // outputs and must remain independent arguments of this branch.
    const SizeType persistent = conditioning != nullptr
        ? conditioning->result_size() : native_parameters.dimension();
    const SizeType prefix = n + persistent + (time ? 1u : 0u);
    if (persistent > native_parameters.dimension() || point.argument_size() < prefix ||
        (time && (*time < n || *time > n + persistent)))
        throw std::logic_error("Invalid prepared symbolic branch prefix");
    const auto fixed = ExactBoxType(native_parameters[range(0u, persistent)]);
    const auto fresh_inputs = BoxDomainType(point.domain()[range(prefix, point.argument_size())]);
    return compose_local_chart(point, previous, fixed, time,
        conditioning, fresh_inputs, operation);
}

} // namespace

template<class F>
IntegrationDetail::TypedNativeParameterStepMaps<F> IntegrationDetail::PreparedSymbolicComposition::assemble_native(
    const TypedNativeParameterAdditiveMaps<ValidatedVectorMultivariateTaylorFunctionModel<F>>& points,
    const TypedNativeParameterErrorEnvelope<F>& correction,
    const SymbolicRemainderPolicy::Function<F>& previous,
    const ValidatedVectorMultivariateFunctionPatch* conditioning,
    const StepSizeType& initial_time, const StepSizeType& duration,
    SizeType native_time_index, bool native_explicit_time,
    const ExactBoxType& native_parameters, const StepSizeType& time_offset,
    std::type_identity_t<std::optional<TypedNativeParameterOutputCompression<F>>> output_compression) {
    // Reuse the same symbolic branch chart lifting and composition. The
    // polynomial maps are globally defined; the new ODE correction is
    // not. It is valid on the carried fibres covered by the accepted leaves.
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<F>;
    using State = SymbolicRemainderPolicy::Function<F>;
    if (points.endpoint.precision() != previous.precision() ||
        !typed_native_additive_error_envelope(points, correction))
        throw std::logic_error("Nonfinite symbolic native correction");
    const Model* conditioning_patch = conditioning != nullptr
        ? dynamic_cast<const Model*>(conditioning->raw_pointer()) : nullptr;
    if (conditioning != nullptr && (conditioning_patch == nullptr ||
        conditioning_patch->precision() != previous.precision()))
        throw std::invalid_argument("Incompatible native symbolic conditioning");
    const SizeType n = previous.result_size();
    const SizeType np = native_parameters.dimension();
    const SizeType persistent = conditioning_patch != nullptr ? conditioning_patch->result_size() : np;
    if (persistent > np || native_time_index < n || native_time_index > n + persistent ||
        points.endpoint.argument_size() != n + np ||
        points.endpoint.result_size() != n) {
        throw std::logic_error("Invalid prepared symbolic native chart");
    }
    const auto branch = [&](const Model& point, std::optional<SizeType> time,
                            const std::vector<F>& radii) {
        return compose_prepared_symbolic_branch(point, previous, native_parameters,
            time, conditioning_patch, radii);
    };
    std::vector<State> reaches;
    reaches.reserve(points.reaches.size());
    for (SizeType slab = 0u; slab != points.reaches.size(); ++slab) {
        if (points.reaches[slab].argument_size() != n + np + 1u ||
            points.reaches[slab].result_size() != n)
            throw std::logic_error("Invalid prepared symbolic reach chart");
        reaches.push_back(branch(points.reaches[slab], native_time_index, correction.reach[slab]));
    }
    auto endpoint = branch(points.endpoint, std::nullopt, correction.endpoint);
    using Flow = TypedSymbolicTaylorFlowStep<F>;
    auto symbolic = std::make_shared<const Flow>(
        Flow::from_certified_branches(std::move(reaches), std::move(endpoint), initial_time,
            duration, time_offset, conditioning == nullptr && native_explicit_time,
            conditioning != nullptr ? ExactBoxType(0u) : native_parameters));
    return retain_native_fresh_evidence(prepared_symbolic_views(std::move(symbolic)),
        points, correction, native_time_index, nullptr, std::move(output_compression));
}

IntegrationDetail::NativeParameterStepMaps IntegrationDetail::PreparedSymbolicComposition::assemble(
    const NativeParameterAdditiveMaps& points,
    const NativeParameterErrorEnvelope& correction,
    const SymbolicTaylorState& previous,
    const ValidatedVectorMultivariateFunctionPatch* conditioning,
    const StepSizeType& initial_time, const StepSizeType& duration,
    SizeType native_time_index, bool native_explicit_time,
    const ExactBoxType& native_parameters, const StepSizeType& time_offset,
    std::optional<NativeParameterOutputCompression> output_compression) {
    return assemble_native<FloatDP>(points, correction, previous, conditioning, initial_time,
        duration, native_time_index, native_explicit_time, native_parameters, time_offset,
        std::move(output_compression));
}

template IntegrationDetail::TypedNativeParameterStepMaps<FloatMP>
IntegrationDetail::PreparedSymbolicComposition::assemble_native<FloatMP>(
    const TypedNativeParameterAdditiveMaps<ValidatedVectorMultivariateTaylorFunctionModel<FloatMP>>&,
    const TypedNativeParameterErrorEnvelope<FloatMP>&,
    const SymbolicRemainderPolicy::Function<FloatMP>&,
    const ValidatedVectorMultivariateFunctionPatch*, const StepSizeType&, const StepSizeType&,
    SizeType, bool, const ExactBoxType&, const StepSizeType&,
    std::optional<TypedNativeParameterOutputCompression<FloatMP>>);

ValidatedIntegrationStep IntegrationDetail::PreparedSymbolicComposition::complete_controlled(
    const ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh,
    const SymbolicTaylorState& previous, const ExactBoxType& native_parameters,
    const ValidatedVectorMultivariateFunctionPatch* conditioning,
    CoordinatedAccuracyCandidate& coordinated) {
    const auto* original = tentative.symbolic_continuation();
    if (original == nullptr || !fresh.symbolic_native_time_index || fresh.interval_composition ||
        !native_additive_error_envelope(fresh.points, fresh.correction) ||
        fresh.points.reaches.size() != original->reach_models().size() ||
        !definitely(previous.domain() == original->evolve_model().domain())) {
        throw std::logic_error("Inconsistent prepared symbolic composition evidence");
    }
    const auto& targets = coordinated.configuration.targets;
    const auto& parameters = original->constant_parameter_domain();
    const auto controlled = [&](const P& point, std::optional<SizeType> time,
                                const std::vector<FloatDP>& radii,
                                const SymbolicTaylorState& unchanged) {
        const auto& target = time ? targets.reach : targets.endpoint;
        if (!target) return unchanged;
        // The numerical clock/parameter axes are not the published
        // independent parameter domain. Reuse the prepared conditioning
        // map, including its inherited errors, on every targeted branch.
        auto result = compose_prepared_symbolic_branch(point, previous, native_parameters,
            time, conditioning != nullptr ? &taylor_patch(*conditioning) : nullptr, radii, &coordinated);
        if (!definitely(result.domain() == unchanged.domain()))
            throw std::logic_error("Prepared symbolic composition changed the carried branch chart");
        return result;
    };
    std::vector<SymbolicTaylorState> reaches;
    reaches.reserve(fresh.points.reaches.size());
    for (SizeType i = 0u; i != fresh.points.reaches.size(); ++i)
        reaches.push_back(controlled(fresh.points.reaches[i], fresh.symbolic_native_time_index,
            fresh.correction.reach[i], original->reach_models()[i]));
    auto endpoint = controlled(fresh.points.endpoint, std::nullopt, fresh.correction.endpoint,
                               original->evolve_model());
    auto symbolic = std::make_shared<const SymbolicTaylorFlowStep>(
        SymbolicTaylorFlowStep(std::move(reaches), std::move(endpoint), original->initial_time(),
            original->time_step(), original->reach_time_offset(), original->has_explicit_time(), parameters));
    auto maps = prepared_symbolic_views(std::move(symbolic));
    return materialize_native_step_maps(tentative.time_step(), maps);
}

IntegrationDetail::NativeParameterStepMaps IntegrationDetail::PreparedSymbolicComposition::assemble_selected(
    const SymbolicTaylorFlowStep& reach, const SymbolicTaylorFlowStep& endpoint,
    const Vector<FloatDPError>& reach_intrinsic, const Vector<FloatDPError>& endpoint_intrinsic) {
    if (reach.initial_time() != endpoint.initial_time() || reach.time_step() != endpoint.time_step() ||
        reach.reach_time_offset() != endpoint.reach_time_offset() ||
        reach.has_explicit_time() != endpoint.has_explicit_time() ||
        !definitely(reach.constant_parameter_domain() == endpoint.constant_parameter_domain()))
        throw std::logic_error("Incompatible selected symbolic surrogate metadata");
    const auto attach = [](const SymbolicTaylorState& branch, const Vector<FloatDPError>& intrinsic) {
        const SizeType n = branch.result_size();
        if (intrinsic.size() != n)
            throw std::logic_error("Invalid selected symbolic intrinsic error dimensions");
        const Raw zero(0u, branch.precision());
        const Vector<Raw> radii(n, [&](SizeType j) {
            const Raw radius = intrinsic[j].raw();
            if (!is_finite(radius) || radius < zero)
                throw std::logic_error("Nonfinite selected symbolic intrinsic error");
            return radius;
        });
        return attach_independent_symbolic_error(branch, radii, branch.remainder_policy());
    };
    std::vector<SymbolicTaylorState> reaches;
    reaches.reserve(reach.reach_models().size());
    for (const auto& slab : reach.reach_models())
        reaches.push_back(attach(slab, reach_intrinsic));
    auto symbolic = std::make_shared<const SymbolicTaylorFlowStep>(
        SymbolicTaylorFlowStep(std::move(reaches), attach(endpoint.evolve_model(), endpoint_intrinsic),
            reach.initial_time(), reach.time_step(), reach.reach_time_offset(),
            reach.has_explicit_time(), reach.constant_parameter_domain()));
    // Do not publish the surrogate's fresh ODE evidence as evidence of the
    // physical inclusion: the independent input theorem has now been added.
    return prepared_symbolic_views(std::move(symbolic));
}

template<class Raw>
TypedSymbolicTaylorFlowStep<Raw> IntegrationDetail::PreparedSymbolicComposition::reconstruct_physical_native(
    const TypedSymbolicTaylorFlowStep<Raw>& local, const PreconditionedState& frame) {
    using Flow = TypedSymbolicTaylorFlowStep<Raw>;
    using State = SymbolicRemainderPolicy::Function<Raw>;
    const auto* symbolic = frame.native_symbolic_mapping<Raw>();
    if (symbolic == nullptr ||
        !definitely(local.evolve_model().domain() == frame.parameter_domain()) ||
        local.evolve_model().result_size() != frame.native_centre<Raw>().size() ||
        local.precision() != symbolic->local.precision())
        throw std::invalid_argument("Incompatible prepared symbolic affine reconstruction");
    // Reconstruct the complete correlated remainder before applying the
    // physical generator budget. Do not box the local state.
    const auto reconstruct = [&](const State& branch) {
        return translate_symbolic_mapping(branch.linear_image(frame.native_linear_map<Raw>()),
            frame.native_centre<Raw>(), symbolic->physical_policy);
    };
    std::vector<State> reaches;
    reaches.reserve(local.reach_models().size());
    for (const auto& branch : local.reach_models())
        reaches.push_back(reconstruct(branch));
    return Flow::from_certified_branches(std::move(reaches), reconstruct(local.evolve_model()),
        local.initial_time(), local.time_step(), local.reach_time_offset(),
        local.has_explicit_time(), local.constant_parameter_domain());
}

SymbolicTaylorFlowStep IntegrationDetail::PreparedSymbolicComposition::reconstruct_physical(
    const SymbolicTaylorFlowStep& local, const PreconditionedState& frame) {
    return reconstruct_physical_native(local, frame);
}

template TypedSymbolicTaylorFlowStep<FloatMP>
IntegrationDetail::PreparedSymbolicComposition::reconstruct_physical_native<FloatMP>(
    const TypedSymbolicTaylorFlowStep<FloatMP>&, const PreconditionedState&);

template<class Raw>
IntegrationDetail::PreparedSymbolicComposition::TypedStationaryPreparation<Raw>
IntegrationDetail::PreparedSymbolicComposition::prepare_stationary_physical_native(
    const PreconditionedState& frame, const SymbolicRemainderPolicy::Function<Raw>& original) {
    using State = SymbolicRemainderPolicy::Function<Raw>;
    const SizeType n = original.result_size();
    const auto* symbolic = frame.native_symbolic_mapping<Raw>();
    if (symbolic == nullptr || n != frame.native_centre<Raw>().size() ||
        original.precision() != symbolic->local.precision() ||
        !definitely(original.domain() == frame.parameter_domain()))
        throw std::invalid_argument("Invalid stationary symbolic preparation");
    const SymbolicRemainderPolicy unlimited(std::numeric_limits<SizeType>::max());
    const State full(original.polynomial_part(), original.symbolic_remainder(), unlimited);
    // Name each original generator and nonzero independent residual
    // once. Retain the remainder centre separately, so a stationary
    // coordinate need not incur rounding by adding it to its polynomial.
    const auto exposed = full.expose_remainder(unlimited.max_generators);
    const Raw zero(0u, original.precision());
    for (SizeType i = 0u; i != n; ++i) {
        if (exposed.symbolic_remainder().error()[i] != zero)
            throw std::logic_error("Stationary reconstruction did not expose every residual axis");
    }
    if (exposed.symbolic_remainder().number_of_generators() != 0u)
        throw std::logic_error("Stationary reconstruction did not expose every generator");

    const auto normalized = local_symbolic_mapping(exposed, frame.native_centre<Raw>(), frame.native_linear_map<Raw>()).local;
    // Exposing generators before normalization changes interval arithmetic.
    // Even equivalent carried sets can have different polynomial-to-error
    // segment hulls. Generate on a rectangle containing BOTH representations.
    // This is a proposal domain only: leaf observations stay on the original
    // symbolic carried map and never acquire these temporary axes.
    const auto domain = hull(frame.local_domain(),
        cast_exact_box(widen(UpperBoxType(IntegrationDetail::native_symbolic_flow_domain(normalized)))));
    return {exposed, normalized, domain};
}

IntegrationDetail::PreparedSymbolicComposition::StationaryPreparation
IntegrationDetail::PreparedSymbolicComposition::prepare_stationary_physical(
    const PreconditionedState& frame, const SymbolicTaylorState& original) {
    return prepare_stationary_physical_native<FloatDP>(frame, original);
}

template IntegrationDetail::PreparedSymbolicComposition::TypedStationaryPreparation<FloatMP>
IntegrationDetail::PreparedSymbolicComposition::prepare_stationary_physical_native<FloatMP>(
    const PreconditionedState&, const SymbolicRemainderPolicy::Function<FloatMP>&);

template<class Raw>
TypedSymbolicTaylorFlowStep<Raw> IntegrationDetail::PreparedSymbolicComposition::restore_stationary_physical_native(
    const TypedSymbolicTaylorFlowStep<Raw>& local, const PreconditionedState& frame,
    const SymbolicRemainderPolicy::Function<Raw>& original,
    const TypedStationaryPreparation<Raw>& preparation,
    const Vector<Bool>& stationary, const TypedNativeParameterFreshEvidence<Raw>& fresh,
    const ExactBoxType& native_parameters,
    const ValidatedVectorMultivariateFunctionPatch* conditioning,
    CoordinatedAccuracyCandidate* coordinated,
    const std::type_identity_t<ValidatedVectorMultivariateTaylorFunctionModel<Raw>>* physical_section_point) {
    using State = SymbolicRemainderPolicy::Function<Raw>;
    using Flow = TypedSymbolicTaylorFlowStep<Raw>;
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const SizeType n = original.result_size();
    const auto* symbolic = frame.native_symbolic_mapping<Raw>();
    if constexpr (!std::is_same_v<Raw, FloatDP>) {
        if (coordinated != nullptr)
            throw std::invalid_argument("Native MP controlled stationary restoration is not implemented");
    }
    if (symbolic == nullptr || stationary.size() != n ||
        n != frame.native_centre<Raw>().size() ||
        original.precision() != symbolic->local.precision() ||
        local.precision() != original.precision() ||
        preparation.exposed.precision() != original.precision() ||
        preparation.normalized.precision() != original.precision() ||
        fresh.points.endpoint.precision() != original.precision() ||
        !definitely(original.domain() == frame.parameter_domain()) ||
        !fresh.symbolic_native_time_index ||
        fresh.points.reaches.size() != local.reach_models().size() ||
        !typed_native_additive_error_envelope(fresh.points, fresh.correction)) {
        throw std::invalid_argument("Invalid stationary symbolic reconstruction evidence");
    }
    if (physical_section_point != nullptr &&
        (coordinated != nullptr || conditioning != nullptr || local.has_explicit_time() ||
         native_parameters.dimension() != 0u || fresh.points.reaches.size() != 1u ||
         !definitely(physical_section_point->domain() == fresh.points.endpoint.domain()) ||
         physical_section_point->result_size() != n ||
         physical_section_point->precision() != original.precision())) {
        throw std::invalid_argument("Invalid prepared symbolic physical section");
    }
    const SymbolicRemainderPolicy unlimited(std::numeric_limits<SizeType>::max());
    const auto& exposed = preparation.exposed;
    const auto& normalized = preparation.normalized;
    const Raw zero(0u, original.precision());
    std::optional<PreparedAffineOutput> output;
    if constexpr (std::is_same_v<Raw, FloatDP>)
        output.emplace(frame, stationary, true);
    bool any_stationary = false;
    for (SizeType i = 0u; i != n; ++i)
        any_stationary = any_stationary || stationary[i];

    std::vector<SizeType> temporary;
    for (SizeType i = original.argument_size(); i != exposed.argument_size(); ++i)
        temporary.push_back(i);
    const auto extension = BoxDomainType(exposed.domain()[range(original.argument_size(), exposed.argument_size())]);
    std::optional<Model> expanded_conditioning;
    const auto* conditioning_patch = conditioning != nullptr
        ? dynamic_cast<const Model*>(conditioning->raw_pointer()) : nullptr;
    if (conditioning != nullptr) {
        if (conditioning_patch == nullptr || conditioning_patch->precision() != original.precision() ||
            !definitely(conditioning_patch->domain() == original.domain()))
            throw std::invalid_argument("Incompatible native stationary conditioning");
        expanded_conditioning.emplace(temporary.empty() ? *conditioning_patch : embed(*conditioning_patch, extension));
    }
    const auto branch = [&](const Model& point, std::optional<SizeType> time,
                            const std::vector<Raw>& radii, const State& local_branch,
                            bool physical_section = false) {
        // This is a new composition of the SAME certified global point
        // and covering correction, not a new local integration or proof.
        const bool controlled = coordinated != nullptr &&
            (time ? coordinated->configuration.targets.reach.has_value()
                  : coordinated->configuration.targets.endpoint.has_value());
        if (!any_stationary) {
            // No temporary axes are needed: use the original carried
            // symbolic frame, and preserve the ordinary reconstruction
            // exactly for an untargeted branch.
            const auto& policy = symbolic->physical_policy;
            if (physical_section) {
                // The point is already physical. Transport the native
                // correction as one joint linear image, not independent
                // physical radii; inherited uncertainty is composed once.
                return compose_prepared_symbolic_branch(point, symbolic->local,
                    native_parameters, std::nullopt, nullptr, radii, nullptr, nullptr, &policy, &frame);
            }
            if (!controlled)
                return translate_symbolic_mapping(local_branch.linear_image(frame.native_linear_map<Raw>()),
                    frame.native_centre<Raw>(), policy);
            return compose_prepared_symbolic_branch(point, symbolic->local,
                native_parameters, time, conditioning_patch,
                radii, coordinated, output ? &*output : nullptr, &policy);
        }
        const auto physical = [&] {
            if (physical_section)
                return compose_prepared_symbolic_branch(point, normalized, native_parameters,
                    std::nullopt, nullptr, radii, nullptr, nullptr, &unlimited, &frame);
            if (controlled)
                return compose_prepared_symbolic_branch(point, normalized, native_parameters,
                    time, expanded_conditioning ? &*expanded_conditioning : nullptr, radii,
                    coordinated, output ? &*output : nullptr, &unlimited);
            const auto composed = compose_prepared_symbolic_branch(point, normalized,
                native_parameters, time, expanded_conditioning ? &*expanded_conditioning : nullptr, radii);
            return translate_symbolic_mapping(composed.linear_image(frame.native_linear_map<Raw>()),
                frame.native_centre<Raw>(), unlimited);
        }();
        const auto initial = time ? embed(exposed.polynomial_part(), point.domain()[*time])
                                  : exposed.polynomial_part();
        if (!definitely(initial.domain() == physical.domain()))
            throw std::logic_error("Stationary reconstruction changed the branch chart");

        auto polynomial = physical.polynomial_part();
        const auto& remainder = physical.symbolic_remainder();
        auto centre = remainder.centre();
        auto generators = remainder.generators();
        auto residual = remainder.error();
        for (SizeType i = 0u; i != n; ++i) {
            if (!stationary[i]) continue;
            // Keep the SAME named remainder coordinates in the two kinds
            // of rows. The new arithmetic/ODE remainder has no stationary
            // contribution, because the exact derivative was proved zero.
            polynomial.model(i) = initial.model(i);
            centre[i] = exposed.symbolic_remainder().centre()[i];
            residual[i] = zero;
            for (SizeType j = 0u; j != generators.column_size(); ++j)
                generators[i][j] = zero;
        }
        State restored(std::move(polynomial),
            typename State::Remainder(centre, generators, residual), unlimited);
        // Abstract the temporary monomials jointly, not row by row. The
        // original chart and branch time survive; mixed nonlinear terms
        // become additional conservative shared directions.
        if (!temporary.empty()) {
            const ReconditioningPlan projection(restored.domain(), temporary, 0u);
            restored = projection.abstract_symbolic(restored);
        }
        restored.reduce_remainder(original.remainder_policy().max_generators);
        return restored;
    };
    std::vector<State> reaches;
    reaches.reserve(fresh.points.reaches.size());
    for (SizeType slab = 0u; slab != fresh.points.reaches.size(); ++slab)
        reaches.push_back(branch(fresh.points.reaches[slab], fresh.symbolic_native_time_index,
            fresh.correction.reach[slab], local.reach_models()[slab]));
    auto endpoint = physical_section_point != nullptr
        ? branch(*physical_section_point, std::nullopt, fresh.correction.reach.front(), local.evolve_model(), true)
        : branch(fresh.points.endpoint, std::nullopt, fresh.correction.endpoint, local.evolve_model());
    return Flow::from_certified_branches(std::move(reaches), std::move(endpoint),
        local.initial_time(), local.time_step(), local.reach_time_offset(),
        local.has_explicit_time(), local.constant_parameter_domain());
}

SymbolicTaylorFlowStep IntegrationDetail::PreparedSymbolicComposition::restore_stationary_physical(
    const SymbolicTaylorFlowStep& local, const PreconditionedState& frame,
    const SymbolicTaylorState& original, const StationaryPreparation& preparation,
    const Vector<Bool>& stationary, const NativeParameterFreshEvidence& fresh,
    const ExactBoxType& native_parameters,
    const ValidatedVectorMultivariateFunctionPatch* conditioning,
    CoordinatedAccuracyCandidate* coordinated, const P* physical_section_point) {
    return restore_stationary_physical_native<FloatDP>(local, frame, original, preparation,
        stationary, fresh, native_parameters, conditioning, coordinated, physical_section_point);
}

template TypedSymbolicTaylorFlowStep<FloatMP>
IntegrationDetail::PreparedSymbolicComposition::restore_stationary_physical_native<FloatMP>(
    const TypedSymbolicTaylorFlowStep<FloatMP>&, const PreconditionedState&,
    const SymbolicRemainderPolicy::Function<FloatMP>&, const TypedStationaryPreparation<FloatMP>&,
    const Vector<Bool>&, const TypedNativeParameterFreshEvidence<FloatMP>&, const ExactBoxType&,
    const ValidatedVectorMultivariateFunctionPatch*, CoordinatedAccuracyCandidate*,
    const ValidatedVectorMultivariateTaylorFunctionModelMP*);

SymbolicTaylorFlowStep compose_symbolic_flow_step(const ValidatedIntegrationStep& local,
                                                  const SymbolicTaylorState& previous,
                                                  const ValidatedVectorMultivariateFunctionPatch* conditioning) {
    const auto compose_reach = [](const P& outer, const SymbolicTaylorState& inner) { return compose(outer, inner); };
    auto [reaches, endpoint] = compose_symbolic_maps(local, previous, compose_reach, compose_reach,
                                                     AffineEndpointEvaluation::NATIVE_ENDPOINT, conditioning);
    return SymbolicTaylorFlowStep(std::move(reaches), std::move(endpoint), local, conditioning != nullptr);
}

namespace {
//! \brief The common branch allocator; an absent target means validated
//! composition without additional numerical accuracy control.
//! \details Reach slabs each have their own record and share the same
//! allowance; endpoint allocation is independent. Intrinsic inclusion
//! errors are added by the caller, never passed to these allocators.
SymbolicTaylorState compose_coordinated_branch(
    const P& outer, const SymbolicTaylorState& inner, bool tube,
    const IntegrationDetail::CoordinatedAccuracyTargets& targets,
    IntegrationDetail::CoordinatedAccuracyStepRecord& record,
    const IntegrationDetail::CoordinatedThresholdSuggestions& suggestions) {
    const auto& target = tube ? targets.reach : targets.endpoint;
    if (!target) {
        return compose(outer, inner);
    }
    auto& branch = tube ? record.reaches.emplace_back() : record.endpoint.emplace();
    return IntegrationDetail::compose_with_allocated_accuracy(
        outer, inner, *target, branch, tube ? suggestions.reach : suggestions.endpoint);
}

SymbolicTaylorState compose_coordinated_branch(
    const P& outer, const SymbolicTaylorState& inner, bool tube,
    const Matrix<X>& physical_output, const Vector<Raw>& centre, SymbolicRemainderPolicy policy,
    const IntegrationDetail::CoordinatedAccuracyTargets& targets,
    IntegrationDetail::CoordinatedAffineAccuracyStepRecord& record,
    const IntegrationDetail::CoordinatedThresholdSuggestions& suggestions) {
    const auto& target = tube ? targets.reach : targets.endpoint;
    if (!target) {
        return translate_symbolic_mapping(compose_linear_image(physical_output, outer, inner), centre, policy);
    }
    auto& branch = tube ? record.reaches.emplace_back() : record.endpoint.emplace();
    return IntegrationDetail::compose_affine_with_allocated_accuracy(
        physical_output, centre, outer, inner, policy, *target, branch,
        tube ? suggestions.reach : suggestions.endpoint);
}

void abstract_first_order_inputs(std::vector<SymbolicTaylorState>& reaches,
                                 SymbolicTaylorState& endpoint, SizeType carried) {
    const SizeType count = endpoint.argument_size() - carried;
    for (auto& reach: reaches) {
        reach = absorb_first_order_velocity_axes(reach, carried, count);
    }
    endpoint = absorb_first_order_velocity_axes(endpoint, carried, count);
}
} // namespace

IntegrationDetail::NativeParameterStepMaps IntegrationDetail::PreparedSymbolicComposition::assemble_first_order(
    const NativeParameterStepMaps& polynomial_maps, const SymbolicTaylorState& previous,
    const StepSizeType& duration) {
    const SizeType carried = previous.argument_size();
    const auto& endpoint = taylor_patch(polynomial_maps.endpoint);
    if (polynomial_maps.reaches.empty() || endpoint.argument_size() < carried ||
        endpoint.result_size() != previous.result_size() ||
        !definitely(ExactBoxType(endpoint.domain()[range(0u, carried)]) == previous.domain()))
        throw std::logic_error("Invalid prepared first-order symbolic endpoint chart");
    const auto extended = endpoint.domain();
    const SizeType time_index = extended.dimension();
    if (polynomial_maps.time_index != time_index)
        throw std::logic_error("Prepared first-order symbolic time must be last");
    // Each mean velocity is independently admissible over the current
    // step. It is not a derivative of the inherited remainder. The exact
    // integral is enclosed by p(s)+R+elapsed*V on the proved carried fibres.
    const auto add_history = [&](const P& polynomial) {
        return SymbolicTaylorState(polynomial, previous.symbolic_remainder(),
                                   previous.remainder_policy());
    };
    std::vector<SymbolicTaylorState> reaches;
    reaches.reserve(polynomial_maps.reaches.size());
    for (const auto& map : polynomial_maps.reaches) {
        const auto& reach = taylor_patch(map);
        if (reach.result_size() != previous.result_size() ||
            reach.argument_size() != time_index + 1u ||
            !definitely(ExactBoxType(reach.domain()[range(0u, time_index)]) == extended))
            throw std::logic_error("Incompatible prepared first-order symbolic reach chart");
        reaches.push_back(add_history(reach));
    }
    auto evolved = add_history(endpoint);
    abstract_first_order_inputs(reaches, evolved, carried);
    auto symbolic = std::make_shared<const SymbolicTaylorFlowStep>(
        SymbolicTaylorFlowStep(std::move(reaches), std::move(evolved),
            polynomial_maps.initial_time, duration, polynomial_maps.time_offset,
            polynomial_maps.has_explicit_time, polynomial_maps.constant_parameters));
    return prepared_symbolic_views(std::move(symbolic));
}

SymbolicTaylorFlowStep IntegrationDetail::CoordinatedSymbolicComposition::compose(
    const ValidatedIntegrationStep& local, const SymbolicTaylorState& previous,
    const CoordinatedAccuracyTargets& targets, CoordinatedAccuracyStepRecord& record,
    const CoordinatedThresholdSuggestions& suggestions,
    const ValidatedVectorMultivariateFunctionPatch* conditioning, bool first_order_inclusion) {
    record = CoordinatedAccuracyStepRecord{};
    if (targets.reach) {
        validate_composition_accuracy_targets(previous.result_size(), *targets.reach);
    }
    if (targets.endpoint) {
        validate_composition_accuracy_targets(previous.result_size(), *targets.endpoint);
    }
    const auto compose_reach = [&](const P& outer, const SymbolicTaylorState& inner) {
        return compose_coordinated_branch(outer, inner, true, targets, record, suggestions);
    };
    const auto compose_endpoint = [&](const P& outer, const SymbolicTaylorState& inner) {
        return compose_coordinated_branch(outer, inner, false, targets, record, suggestions);
    };
    auto [reaches, endpoint] = compose_symbolic_maps(local, previous, compose_reach, compose_endpoint,
                                                     AffineEndpointEvaluation::NATIVE_ENDPOINT,
                                                     conditioning, first_order_inclusion);
    if (first_order_inclusion) {
        abstract_first_order_inputs(reaches, endpoint, previous.argument_size());
    }
    return SymbolicTaylorFlowStep(std::move(reaches), std::move(endpoint), local, conditioning != nullptr);
}

SymbolicTaylorFlowStep IntegrationDetail::CoordinatedSymbolicComposition::compose_affine(
    const ValidatedIntegrationStep& local, const PreconditionedState& previous,
    const CoordinatedAccuracyTargets& targets, CoordinatedAffineAccuracyStepRecord& record,
    const CoordinatedThresholdSuggestions& suggestions,
    const ValidatedVectorMultivariateFunctionPatch* conditioning, bool first_order_inclusion) {
    record = CoordinatedAffineAccuracyStepRecord{};
    const auto* symbolic = previous.symbolic_mapping();
    if (symbolic == nullptr) {
        throw std::invalid_argument("Coordinated affine composition requires a native symbolic frame");
    }
    const Matrix<X> physical_output(previous.linear_map());
    if (targets.reach) {
        validate_composition_accuracy_targets(physical_output.row_size(), *targets.reach);
    }
    if (targets.endpoint) {
        validate_composition_accuracy_targets(physical_output.row_size(), *targets.endpoint);
    }
    const auto compose_reach = [&](const P& outer, const SymbolicTaylorState& inner) {
        return compose_coordinated_branch(outer, inner, true, physical_output, previous.centre(),
                                          symbolic->physical_policy, targets, record, suggestions);
    };
    const auto compose_endpoint = [&](const P& outer, const SymbolicTaylorState& inner) {
        return compose_coordinated_branch(outer, inner, false, physical_output, previous.centre(),
                                          symbolic->physical_policy, targets, record, suggestions);
    };
    auto [reaches, endpoint] = compose_symbolic_maps(local, symbolic->local, compose_reach, compose_endpoint,
                                                     AffineEndpointEvaluation::NATIVE_ENDPOINT, conditioning, first_order_inclusion);
    if (first_order_inclusion) {
        abstract_first_order_inputs(reaches, endpoint, symbolic->local.argument_size());
    }
    return SymbolicTaylorFlowStep(std::move(reaches), std::move(endpoint), local, conditioning != nullptr);
}

SymbolicTaylorFlowStep compose_affine_symbolic_flow_step(const ValidatedIntegrationStep& local,
                                                         const PreconditionedState& previous,
                                                         AffineEndpointEvaluation endpoint_evaluation,
                                                         const ValidatedVectorMultivariateFunctionPatch* conditioning) {
    const auto* symbolic = previous.symbolic_mapping();
    if (symbolic == nullptr) {
        throw std::invalid_argument("Affine symbolic composition requires a native local symbolic state");
    }
    const Matrix<X> physical_output(previous.linear_map());
    const auto compose_physical = [&](const P& outer, const SymbolicTaylorState& inner) {
        return translate_symbolic_mapping(compose_linear_image(physical_output, outer, inner),
                                          previous.centre(), symbolic->physical_policy);
    };
    auto [reaches, endpoint] = compose_symbolic_maps(local, symbolic->local, compose_physical, compose_physical,
                                                     endpoint_evaluation, conditioning);
    return SymbolicTaylorFlowStep(std::move(reaches), std::move(endpoint), local, conditioning != nullptr);
}

SymbolicTaylorFlowStep symbolic_flow_step(const IntegratorInterface& integrator,
                                          const ValidatedVectorMultivariateFunction& field,
                                          const SymbolicTaylorState& previous,
                                          const StepSizeType& time_step,
                                          const UpperBoxType& bounding_box,
                                          const StepSizeType& initial_time) {
    const auto domain = symbolic_flow_domain(previous);
    check_symbolic_initial_bound(domain, bounding_box);
    const ValidatedIntegrationRequest request(field, domain, time_step, bounding_box, initial_time);
    return compose_symbolic_flow_step(ordinary_local_step(integrator, request), previous);
}

SymbolicTaylorFlowStep symbolic_flow_step(const IntegratorInterface& integrator,
                                          const ValidatedVectorMultivariateFunction& field,
                                          const SymbolicTaylorState& previous,
                                          const Suggestion<StepSizeType>& maximum_step,
                                          const StepSizeType& initial_time) {
    const ValidatedIntegrationRequest request(field, symbolic_flow_domain(previous), maximum_step, initial_time);
    return compose_symbolic_flow_step(ordinary_local_step(integrator, request), previous);
}

SymbolicTaylorFlowStep symbolic_flow_step(const IntegratorInterface& integrator,
                                          const ValidatedVectorMultivariateFunction& field,
                                          const SymbolicTaylorState& previous,
                                          const StepSizeType& initial_time,
                                          const StepSizeType& time_step,
                                          const ExactBoxType& constant_parameters,
                                          const UpperBoxType& bounding_box) {
    const auto domain = symbolic_flow_domain(previous);
    check_symbolic_initial_bound(domain, bounding_box);
    const ValidatedIntegrationRequest request(field, domain, initial_time, time_step, constant_parameters, bounding_box);
    return compose_symbolic_flow_step(ordinary_local_step(integrator, request), previous);
}

SymbolicTaylorState IntegratorBase::_symbolic_initial_state(const ValidatedIntegrationRequest& request,
                                                            SymbolicRemainderPolicy policy,
                                                            bool first_order_inclusion) const {
    if ((!first_order_inclusion && request.field_as<ValidatedVectorMultivariateFunction>() == nullptr) ||
        request.has_affine_local_bound()) {
        throw std::invalid_argument("Symbolic continuation requires a single-valued equation");
    }

    return IntegrationDetail::prepare_native_symbolic_initial_state<FloatDP>(
        request, this->function_factory(), policy, dp);
}

namespace {

//! \brief Select a positive native tolerance proposal independently of proof.
//! \details Reserve half of each positive controlled branch allowance,
//! respecting the native baseline and the independent local limit.
//! A zero target is still certified exactly by composition. The historical
//! configurable ratio supplies a starting sweep cap, not an aggregate bound.
LocalAccuracyProposal initial_local_accuracy(const IntegratorBase& integrator,
                                             const IntegrationDetail::CoordinatedAccuracyCandidate& candidate) {
    const auto settings = integrator.local_accuracy_settings();
    if (!settings) {
        throw std::invalid_argument("Coordinated local accuracy requires a retunable native solver");
    }
    const FloatDP zero(0u, dp), half(0.5_x, dp);
    FloatDP goal = candidate.configuration.local->maximum_error;
    for (const auto* targets: {&candidate.configuration.targets.reach, &candidate.configuration.targets.endpoint}) {
        if (*targets) {
            for (const auto& budget: **targets) {
                const auto reserved = (FloatDPBounds(budget) * FloatDPBounds(half)).lower_raw();
                if (reserved > zero && reserved < goal) {
                    goal = reserved;
                }
            }
        }
    }
    if (settings->step_maximum_error) {
        const FloatDP baseline(*settings->step_maximum_error, dp);
        if (!is_finite(baseline) || !(baseline > zero)) {
            throw std::invalid_argument("Invalid native step accuracy baseline");
        }
        if (baseline < goal) {
            goal = baseline;
        }
    }
    const auto& history = candidate.history.local;
    const auto relax_prior = [&](const FloatDP& value) {
        if (candidate.configuration.local->recover && candidate.history.local_recovery_margin) {
            return (FloatDPBounds(value) * FloatDPBounds(1.25_x, dp)).lower_raw();
        }
        return value;
    };
    if (history && history->step_maximum_error) {
        const FloatDP prior = relax_prior(FloatDP(*history->step_maximum_error, dp));
        if (prior > zero && prior < goal) {
            goal = prior;
        }
    }
    LocalAccuracyProposal proposal;
    proposal.step_maximum_error = ExactDouble(goal.get_d());
    const auto divisor = candidate.configuration.local->initial_sweep_divisor;
    std::optional<FloatDP> sweep_goal;
    if (divisor) {
        sweep_goal = (FloatDPBounds(goal) / FloatDPBounds(*divisor, dp)).lower_raw();
    }
    const auto sweep_proposal = [&](const FloatDP& baseline, const std::optional<FloatDP>& prior) {
        FloatDP next = baseline;
        if (sweep_goal && *sweep_goal < next) {
            next = *sweep_goal;
        }
        if (prior) {
            const FloatDP recovered = relax_prior(*prior);
            if (recovered < next) {
                next = recovered;
            }
        }
        return next;
    };
    if (const auto threshold = settings->sweeper.absolute_sweep_threshold()) {
        proposal.absolute_sweep_threshold = sweep_proposal(
            *threshold, history ? history->absolute_sweep_threshold : std::nullopt);
    } else if (const auto budget = settings->sweeper.ordinary_sweep_budget()) {
        proposal.ordinary_sweep_budget = sweep_proposal(
            *budget, history ? history->ordinary_sweep_budget : std::nullopt);
    }
    return proposal;
}

//! \brief Extract legacy native patch radii before any composition.
IntegrationDetail::NativeParameterErrorEnvelope local_patch_errors(const ValidatedIntegrationStep& local) {
    if (!local.has_reach_models() || !local.has_evolve_model()) {
        throw std::invalid_argument("Coordinated local accuracy requires reach and endpoint Taylor patches");
    }
    const FloatDP zero(0u, dp);
    const auto radii = [&](const ValidatedVectorMultivariateFunctionPatch& patch) {
        const auto& polynomial = taylor_patch(patch);
        std::vector<FloatDP> values;
        values.reserve(polynomial.result_size());
        for (SizeType i = 0u; i != polynomial.result_size(); ++i) {
            const FloatDP radius = polynomial.model(i).error().raw();
            if (!is_finite(radius) || radius < zero) {
                throw std::invalid_argument("Invalid native local scalar certificate");
            }
            values.push_back(radius);
        }
        return values;
    };
    IntegrationDetail::NativeParameterErrorEnvelope errors{{}, radii(local.evolve_model())};
    for (const auto& reach: local.reach_models()) {
        errors.reach.push_back(radii(reach));
    }
    return errors;
}

//! \brief One scalar local allowance check for legacy and covering evidence.
void certify_local_accuracy(const FloatDP& limit,
                            const IntegrationDetail::CoordinatedLocalAccuracyEvidence& evidence) {
    (void)IntegrationDetail::native_parameter_errors_fit({evidence.reaches, evidence.endpoint}, std::nullopt);
    const auto check = [&](const std::vector<FloatDP>& values) {
        for (std::size_t i = 0u; i != values.size(); ++i) {
            if (values[i] > limit) {
                throw IntegrationDetail::CompositionAccuracyExceeded(
                    IntegrationDetail::CompositionAccuracyFailure::LocalError, i);
            }
        }
    };
    for (const auto& reach: evidence.reaches) {
        check(reach);
    }
    check(evidence.endpoint);
}

//! \brief Establish headroom for a bounded, speculative next native proposal.
//! \details Require every certified local and controlled branch radius to
//! use at most three quarters of its own allowance. A rejected outer
//! candidate suppresses immediate relaxation. The check is conservative,
//! not a guarantee about the next flow or its duration.
bool local_recovery_margin(const IntegrationDetail::CoordinatedAccuracyAttemptReport& attempt,
                           const FloatDP& limit) {
    if (!attempt.local || !attempt.rejected_steps.empty()) {
        return false;
    }
    const auto margin = [](const FloatDP& bound) {
        return (FloatDPBounds(bound) * FloatDPBounds(0.75_x, dp)).lower_raw();
    };
    const FloatDP local_cap = margin(limit);
    const auto local_fits = [&](const std::vector<FloatDP>& radii) {
        for (const auto& radius: radii) {
            if (radius > local_cap) {
                return false;
            }
        }
        return true;
    };
    if (!local_fits(attempt.local->endpoint)) {
        return false;
    }
    for (const auto& reach: attempt.local->reaches) {
        if (!local_fits(reach)) {
            return false;
        }
    }
    const auto branch_fits = [&](const auto& record) {
        const auto evidence = IntegrationDetail::composition_certificate(record);
        if (!evidence.complete()) {
            throw std::logic_error("Cannot recover from incomplete composition certificates");
        }
        for (std::size_t i = 0u; i != evidence.physical_targets.size(); ++i) {
            if (evidence.physical_total_errors[i] > margin(evidence.physical_targets[i])) {
                return false;
            }
        }
        return true;
    };
    const auto step_fits = [&](const auto& record) {
        for (const auto& reach: record.reaches) {
            if (!branch_fits(reach)) {
                return false;
            }
        }
        return !record.endpoint || branch_fits(*record.endpoint);
    };
    if (!step_fits(attempt.record)) {
        return false;
    }
    if (attempt.affine_record && !step_fits(*attempt.affine_record)) {
        return false;
    }
    return true;
}

//! \brief Retune only if a positive local radius could release allowance.
//! \details A mandatory Horner tail with zero local error cannot benefit
//! from tightening the native solver. Use the actual failing branch when
//! composition was entered, otherwise the independently inspected patches.
bool can_release_local_error(const IntegrationDetail::CoordinatedAccuracyAttemptReport& attempt,
                             const IntegrationDetail::CompositionAccuracyExceeded& failure) {
    const auto output = failure.output();
    if (!attempt.local) {
        return false;
    }
    const FloatDP zero(0u, dp);
    const auto positive = [&](const std::vector<FloatDP>& radii) {
        return output < radii.size() && radii[output] > zero;
    };
    if (attempt.affine_record) {
        const auto& affine = *attempt.affine_record;
        const auto* branch = affine.endpoint ? &*affine.endpoint : affine.reaches.empty() ? nullptr
                                                                                          : &affine.reaches.back();
        if (branch != nullptr) {
            if (failure.coordinates() == IntegrationDetail::CompositionAccuracyCoordinates::Physical) {
                return positive(branch->mapped_local_errors);
            }
            // Native Horner allowance can depend on several local radii
            // in a physical row. Never interpret its column as a row.
            for (const auto& radius: branch->native_local_errors) {
                if (radius > zero) {
                    return true;
                }
            }
            return false;
        }
    }
    if (attempt.record.endpoint) {
        return positive(attempt.local->endpoint);
    }
    if (!attempt.record.reaches.empty()) {
        return positive(attempt.local->reaches.at(attempt.record.reaches.size() - 1u));
    }
    if (positive(attempt.local->endpoint)) {
        return true;
    }
    for (const auto& reach: attempt.local->reaches) {
        if (positive(reach)) {
            return true;
        }
    }
    return false;
}

//! \brief Strictly tighten a proposal with downward-rounded arithmetic.
//! \details The native tolerance must stay positive; a sweep parameter
//! may reach exact zero. No retry is requested if neither can change.
std::optional<LocalAccuracyProposal> tighten_local_accuracy(const LocalAccuracyProposal& current) {
    auto next = current;
    const FloatDP zero(0u, dp), half(0.5_x, dp);
    const auto halve = [&](const FloatDP& value) {
        return (FloatDPBounds(value) * FloatDPBounds(half)).lower_raw();
    };
    bool changed = false;
    if (current.step_maximum_error) {
        const FloatDP value(*current.step_maximum_error, dp);
        const FloatDP smaller = halve(value);
        if (smaller > zero && smaller < value) {
            next.step_maximum_error = ExactDouble(smaller.get_d());
            changed = true;
        }
    }
    const auto tighten_sweep = [&](std::optional<FloatDP>& parameter) {
        if (parameter) {
            const auto smaller = halve(*parameter);
            if (smaller < *parameter) {
                parameter = smaller;
                changed = true;
            }
        }
    };
    tighten_sweep(next.absolute_sweep_threshold);
    tighten_sweep(next.ordinary_sweep_budget);
    return changed ? std::optional<LocalAccuracyProposal>(next) : std::nullopt;
}

} // namespace

std::optional<LocalAccuracyProposal> IntegrationDetail::CoordinatedAccuracyCandidate::initial_proposal(
    const IntegratorBase& integrator) const {
    return configuration.local ? std::optional(initial_local_accuracy(integrator, *this)) : std::nullopt;
}

void IntegrationDetail::CoordinatedAccuracyCandidate::inspect_local(const ValidatedIntegrationStep& local) {
    attempt.local_duration = local.time_step();
    if (attempt.local) {
        const auto errors = local_patch_errors(local);
        inspect_local_errors(local.time_step(), errors.reach, errors.endpoint);
    }
}

void IntegrationDetail::CoordinatedAccuracyCandidate::inspect_local_errors(
    const StepSizeType& duration, const std::vector<std::vector<FloatDP>>& reaches,
    const std::vector<FloatDP>& endpoint) {
    attempt.local_duration = duration;
    if (attempt.local) {
        attempt.local->reaches = reaches;
        attempt.local->endpoint = endpoint;
        certify_local_accuracy(configuration.local->maximum_error, *attempt.local);
    }
}

void IntegrationDetail::CoordinatedAccuracyCandidate::clear_completion_evidence() {
    attempt.record = CoordinatedAccuracyStepRecord{};
    attempt.affine_record.reset();
    attempt.local.reset();
    attempt.local_duration.reset();
    attempt.reach_input_approximation_errors.clear();
    attempt.endpoint_input_approximation_errors.clear();
    if (auto* profile = ScopedSweepingStepProfile::current()) {
        profile->composition(SweepingStage::Reach).symbolic_samples.clear();
        profile->composition(SweepingStage::Endpoint).symbolic_samples.clear();
    }
}

bool IntegrationDetail::CoordinatedAccuracyCandidate::retry_accuracy(
    const CompositionAccuracyExceeded& failure, StepSizeType& cap, const StepSizeType& minimum,
    unsigned retry_limit, unsigned& retries, unsigned& local_retries,
    std::optional<LocalAccuracyProposal>& proposal) {
    const auto duration = attempt.local_duration.value();
    bool retry = false;
    if (proposal && local_retries < configuration.local->retry_limit &&
        can_release_local_error(attempt, failure)) {
        if (const auto tighter = tighten_local_accuracy(*proposal)) {
            reject_step(duration, cap, failure, CoordinatedAccuracyRetry::LocalRetuning);
            proposal = *tighter;
            ++local_retries;
            retry = true;
        }
    }
    if (!retry && retries < retry_limit) {
        const StepSizeType smaller(FloatDP(hlf(duration), FloatDP::ROUND_DOWNWARD, dp));
        if (smaller > StepSizeType(0u) && smaller < duration && smaller < cap && smaller >= minimum) {
            reject_step(duration, smaller, failure);
            cap = smaller;
            ++retries;
            retry = true;
        }
    }
    return retry;
}

ValidatedIntegrationStep IntegrationDetail::CoordinatedAccuracyController::step(
    const IntegratorBase& integrator, const ValidatedIntegrationRequest& request) {
    if (request.native_symbolic_initial_mapping<FloatMP>() != nullptr)
        throw std::invalid_argument("Native MP coordinated symbolic dispatch is not implemented");
    _attempt = CoordinatedAccuracyAttemptReport{};
    _attempt.requested_duration = request.time_step();
    if (integrator._directional_directions &&
        integrator._directional_directions->column_size() != request.initial().dimension()) {
        throw std::invalid_argument("Explicit directional rows must have the physical state dimension");
    }
    const auto* policy = std::get_if<SymbolicRemainderPolicy>(&integrator._remainder_policy);
    const bool affine = integrator._affine_configuration.has_value();
    const bool equation = request.field_as<ValidatedVectorMultivariateFunction>() != nullptr;
    const bool first_order_inclusion = !equation &&
                                       dynamic_cast<const TaylorMultifunctionIntegrator*>(&integrator) != nullptr;
    const bool high_order_inclusion = !equation &&
                                      dynamic_cast<const SelectedParametricMultifunctionIntegrator*>(&integrator) != nullptr;
    if (high_order_inclusion &&
        (request.step_size_is_maximum() || !request.has_bounding_box() || _configuration.local)) {
        throw std::invalid_argument("Coordinated high-order inclusion requires a prescribed step with a bound and no native retuning");
    }
    if (request.has_affine_local_bound() || (!equation && !first_order_inclusion && !high_order_inclusion)) {
        throw std::invalid_argument("Coordinated accuracy requires a supported physical backend without a caller-supplied local bound");
    }
    if (first_order_inclusion &&
        (request.step_size_is_maximum() || !request.has_bounding_box() || _configuration.local)) {
        throw std::invalid_argument("Coordinated first-order inclusions require prescribed steps with a bound and no native retuning");
    }
    if (equation && request.has_external_conditioning() &&
        (!request.step_size_is_maximum() || request.has_bounding_box())) {
        throw std::invalid_argument("Coordinated correlated equations require an adaptive request without a supplied bound");
    }
    if (_configuration.targets.reach) {
        validate_composition_accuracy_targets(request.initial().dimension(), *_configuration.targets.reach);
    }
    if (_configuration.targets.endpoint) {
        validate_composition_accuracy_targets(request.initial().dimension(), *_configuration.targets.endpoint);
    }
    const auto dispatched = request.step_size_is_maximum()
                              ? propose_maximum_duration(request.time_step())
                              : request.time_step();
    _attempt.dispatched_duration = dispatched;
    const auto previous_history = _history;
    auto candidate_history = *previous_history;
    const bool duration_only = policy == nullptr && !_configuration.local &&
                               !has_composition_targets() && !high_order_inclusion;
    if (duration_only) {
        // Duration proposals need no composition certificate. High-order
        // inclusions still use the common candidate to report intrinsic radii.
        // Preserve the interval policy and execute exactly the standalone
        // physical dispatch with the capped request, including directional
        // evidence. Publish history only after successful certification.
        auto numerical = request;
        numerical._time_step = dispatched;
        numerical.validate();
        auto result = integrator._dispatch_step(numerical, nullptr);
        const auto accepted = result.time_step();
        _attempt.local_duration = accepted;
        if (!(accepted > StepSizeType(0u)) || accepted > dispatched ||
            (!request.step_size_is_maximum() && accepted != dispatched)) {
            throw std::logic_error("Invalid duration of coordinated interval result");
        }
        candidate_history.clear_native_predictions();
        if (request.step_size_is_maximum() && candidate_history.duration)
            candidate_history.duration->accept(dispatched, accepted);
        _history = std::make_shared<const CoordinatedAccuracyHistory>(std::move(candidate_history));
        _attempt.accepted = true;
        return result;
    }
    if (affine) {
        // Only a carried compatible frame can be the continuation of the
        // previous native chart. A freshly factored request starts clean.
        const auto* frame = request._affine_continuation.get();
        // Do not mix nullable-object guards with Ariadne numeric comparisons
        // in one logical expression: overloaded logical operators need not
        // short-circuit. Establish existence before inspecting a frame.
        const bool compatible = [&]() -> bool {
            // Elapsed clocks restart at zero. Until history carries a
            // correlated clock identity, do not transfer affine proposals.
            if (request.has_external_conditioning() ||
                (!_configuration.predict_compatible_affine && !_configuration.predict_affine_scalar) || frame == nullptr ||
                !candidate_history.affine_frame.has_value() ||
                !candidate_history.affine_final_time.has_value()) {
                return false;
            }
            if (*candidate_history.affine_final_time != request.initial_time()) {
                return false;
            }
            if (frame->strategy != integrator.affine_preconditioning().value()) {
                return false;
            }
            const auto* symbolic = frame->state.symbolic_mapping();
            if (policy != nullptr) {
                if (symbolic == nullptr)
                    return false;
                if (symbolic->physical_policy.max_generators != policy->max_generators)
                    return false;
            } else if (symbolic != nullptr) {
                return false;
            }
            return candidate_history.affine_frame->compatible(AffinePredictionFrame::from(frame->strategy, frame->state));
        }();
        if (compatible) {
            _attempt.reused_affine_scalar = _configuration.predict_affine_scalar &&
                                            candidate_history.local.has_value() && candidate_history.local->step_maximum_error.has_value();
            _attempt.reused_affine_prediction = _configuration.predict_compatible_affine &&
                                                (!candidate_history.suggestions.reach.empty() || !candidate_history.suggestions.endpoint.empty() ||
                                                 (candidate_history.local.has_value() && !candidate_history.scalar_only));
        } else {
            candidate_history.clear_native_predictions();
        }
    } else if (candidate_history.affine_frame) {
        candidate_history.clear_native_predictions();
    }
    CoordinatedAccuracyCandidate candidate{_configuration, candidate_history, _attempt};
    // The prepared path consumes the same dispatched cap in all coordinate
    // representations, including its separate conditioned result request.
    auto result = [&]() {
        if (integrator._qualify_numerical_producer) {
            auto capped = request;
            capped._time_step = dispatched;
            capped.validate();
            return integrator._dispatch_step(capped, &candidate);
        }
        return integrator._dispatch_step(request, &candidate);
    }();

    // Check duration semantics before publishing either kind of history.
    const auto accepted = result.time_step();
    if (!(accepted > StepSizeType(0u)) || accepted > dispatched ||
        (!request.step_size_is_maximum() && accepted != dispatched)) {
        throw std::logic_error("Invalid duration of coordinated accuracy result");
    }
    auto next = candidate_history;
    bool publish_affine = false;
    bool publish_scalar = false;
    if (affine) {
        next.clear_native_predictions();
        const auto* frame = result.affine_continuation();
        if (!request.has_external_conditioning() &&
            (_configuration.predict_compatible_affine || _configuration.predict_affine_scalar) &&
            _attempt.affine_input_frame && frame != nullptr) {
            auto outgoing = AffinePredictionFrame::from(frame->strategy, frame->state);
            const auto& input = *_attempt.affine_input_frame;
            publish_affine = _configuration.predict_compatible_affine && input.compatible(outgoing);
            publish_scalar = _configuration.predict_affine_scalar && input.same_context(outgoing) &&
                             _attempt.local.has_value() && _attempt.local->proposal.step_maximum_error.has_value();
            if (publish_affine || publish_scalar) {
                next.affine_final_time = result.final_time();
                next.affine_frame.emplace(std::move(outgoing));
            }
            if (publish_affine) {
                if (_configuration.predict_thresholds && input.graded_trials && input.carried_threshold &&
                    _attempt.affine_record) {
                    next.suggestions = predict_coordinated_thresholds(*_attempt.affine_record, *input.carried_threshold);
                }
            }
        }
    } else if (_configuration.predict_thresholds) {
        const auto properties = policy != nullptr
                                  ? result.symbolic_continuation()->evolve_model().properties()
                                  : taylor_patch(result.evolve_model()).properties();
        const auto carried_threshold = properties.absolute_sweep_threshold();
        if (properties.supports_graded_threshold_trials() && carried_threshold) {
            next.suggestions = predict_coordinated_thresholds(_attempt.record, *carried_threshold);
        } else {
            next.suggestions = CoordinatedThresholdSuggestions{};
        }
    }
    if ((!affine || publish_affine) && _configuration.local && _configuration.local->predict && _attempt.local) {
        next.local = _attempt.local->proposal;
        next.local_recovery_margin = _configuration.local->recover &&
                                     local_recovery_margin(_attempt, _configuration.local->maximum_error);
    } else if (publish_scalar) {
        // Retain only the uniform tolerance. Recompute sweep settings
        // from the next solver baseline and divisor; do not infer a
        // recovery margin from the previous orientation.
        next.local.emplace();
        next.local->step_maximum_error = _attempt.local->proposal.step_maximum_error;
        next.scalar_only = true;
    }
    if (request.step_size_is_maximum() && next.duration) {
        next.duration->accept(dispatched, accepted);
    }
    // Directional evidence is derived once from the accepted physical
    // step, irrespective of its native solver or accuracy retry path.
    // It does not participate in the composition budgets or predictions.
    if (integrator.directional_continuation_enabled()) {
        if (policy != nullptr) {
            const auto initial = integrator._symbolic_initial_state(request, *policy, !equation);
            integrator._attach_directional_continuation(request, result, &initial);
        } else {
            integrator._attach_directional_continuation(request, result);
        }
    }
    // Allocate the replacement snapshot before changing the current one.
    // A failure in assembly, prediction or duration acceptance publishes
    // neither proposals nor an accepted report.
    const bool published_affine_prediction = publish_affine &&
                                             (!next.suggestions.reach.empty() || !next.suggestions.endpoint.empty() || next.local.has_value());
    _history = std::make_shared<const CoordinatedAccuracyHistory>(std::move(next));
    _attempt.published_affine_prediction = published_affine_prediction;
    _attempt.published_affine_scalar = publish_scalar;
    _attempt.accepted = true;
    return result;
}

struct IntegratorBase::PreparedReconditionedRequest {
    std::optional<ValidatedIntegrationRequest> request;
    ReconditionedIntegrationStep result;
};

IntegratorBase::PreparedReconditionedRequest IntegratorBase::_prepare_reconditioned_request(
    const ValidatedIntegrationRequest& request, const AdaptiveReconditioningPolicy& reconditioning,
    const std::vector<bool>& protected_axes,
    const std::vector<ReconditioningAuxiliaryMap>& auxiliary) const {
    if (request.native_symbolic_initial_mapping<FloatMP>() != nullptr)
        throw std::invalid_argument("Native MP symbolic reconditioning is not implemented");
    const auto* policy = std::get_if<SymbolicRemainderPolicy>(&_remainder_policy);
    const bool equation = request.field_as<ValidatedVectorMultivariateFunction>() != nullptr;
    const bool inclusion = !equation &&
                           (dynamic_cast<const TaylorMultifunctionIntegrator*>(this) != nullptr ||
                            dynamic_cast<const SelectedParametricMultifunctionIntegrator*>(this) != nullptr);
    if (request.has_affine_local_bound() || (!equation && !inclusion))
        throw std::invalid_argument("Reconditioning requires a supported physical backend without a caller-supplied local bound");
    if (inclusion && (request.step_size_is_maximum() || !request.has_bounding_box()))
        throw std::invalid_argument("Inclusion reconditioning requires a prescribed step with a bound");

    const auto prepare = [&](const auto& physical) -> PreparedReconditionedRequest {
        constexpr bool symbolic = std::is_same_v<std::decay_t<decltype(physical)>, SymbolicTaylorState>;
        const SizeType dimension = physical.argument_size();
        if (!protected_axes.empty() && protected_axes.size() != dimension) {
            throw std::invalid_argument("Invalid reconditioning protection mask");
        }
        auto protection = protected_axes.empty() ? std::vector<bool>(dimension, false) : protected_axes;
        const SizeType parameters = request.constant_parameter_domain().dimension();
        if (parameters != 0u) {
            // Only the explicit legacy fixed-parameter representation
            // needs the positional prefix. General carried charts do not.
            const SizeType n = physical.result_size();
            if (n > dimension || parameters > dimension - n) {
                throw std::invalid_argument("Invalid fixed-parameter reconditioning prefix");
            }
            for (SizeType i = 0u; i != n + parameters; ++i) {
                protection[i] = true;
            }
        }
        // The request owns its correlated maps; include them in the very
        // same plan as caller-supplied auxiliary maps. Protect dependencies
        // of both the clock and constant parameters from independent abstraction.
        auto maps = auxiliary;
        const S* clock = nullptr;
        const P* parameters_map = nullptr;
        if (request.has_external_conditioning()) {
            clock = dynamic_cast<const S*>(request.initial_clock().raw_pointer());
            parameters_map = dynamic_cast<const P*>(request.parameter_mapping().raw_pointer());
            if (clock == nullptr || parameters_map == nullptr ||
                !(clock->domain() == physical.domain()) || !(parameters_map->domain() == physical.domain())) {
                throw std::invalid_argument("Correlated reconditioning requires native DP maps on the carried domain");
            }
            const auto append = [&](const S& map) {
                for (const auto& term: map.model().expansion()) {
                    for (SizeType axis = 0u; axis != dimension; ++axis) {
                        if (term.index()[axis] != 0u) {
                            protection[axis] = true;
                        }
                    }
                }
                // Expose existing independent radii only when the common
                // policy requests a plan; no new clock/parameter trigger.
                maps.push_back({map, true});
            };
            append(*clock);
            for (SizeType i = 0u; i != parameters_map->result_size(); ++i) {
                append(parameters_map->get(i));
            }
        }
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(physical.properties()));
        auto prepared = prepare_reconditioning(reconditioning, physical, factory,
                                               this->affine_preconditioning(), protection, maps);
        if (prepared.decision.status == ReconditioningDecisionStatus::ParameterLimitBlocked) {
            return {
                std::nullopt, ReconditionedIntegrationStep{std::move(prepared.decision), std::nullopt, {}}
            };
        }

        auto numerical = request;
        std::vector<ReconditioningPlan::ScalarPatch> transformed;
        transformed.reserve(auxiliary.size());
        const bool changed = prepared.decision.status == ReconditioningDecisionStatus::Ready;
        if (changed) {
            for (SizeType i = 0u; i != auxiliary.size(); ++i) {
                transformed.push_back(prepared.decision.plan->apply(auxiliary[i].map,
                                                                    prepared.decision.auxiliary_error_slots.at(i)));
            }
            if (clock != nullptr) {
                const auto& plan = *prepared.decision.plan;
                const auto& slots = prepared.decision.auxiliary_error_slots;
                const SizeType offset = auxiliary.size();
                std::vector<std::optional<SizeType>> parameter_slots;
                for (SizeType i = 0u; i != parameters_map->result_size(); ++i) {
                    parameter_slots.push_back(slots.at(offset + 1u + i));
                }
                numerical._external_conditioning.emplace(ValidatedIntegrationRequest::ExternalConditioning{
                    ValidatedScalarMultivariateFunctionPatch(plan.apply(*clock, slots.at(offset))),
                    ValidatedVectorMultivariateFunctionPatch(plan.apply(*parameters_map, parameter_slots))});
            }
            // The previous partition describes the retired chart, not the
            // new coordinates (even if some interval endpoints coincide).
            numerical._inherited_parameter_partition.reset();
            // Keep the field, physical bound, clock semantics, fixed-parameter
            // metadata and requested duration; replace only the carried chart.
            if constexpr (symbolic) {
                numerical._initial = symbolic_flow_domain(*prepared.physical);
                numerical._initial_mapping.reset();
                numerical._set_symbolic_initial_mapping(*prepared.physical);
            } else {
                numerical._clear_symbolic_initial_mapping();
                numerical._initial_mapping.emplace(*prepared.physical);
                numerical._initial = cast_exact_box(UpperBoxType(prepared.physical->range()));
            }
            // The preceding reach slabs belong to the retired chart. Carry
            // only their independent endpoint observable, transformed by the
            // same plan as the physical state and conditioning maps. Its
            // error stays uniform; do not allocate another uncertainty axis.
            if (request._directional_continuations) {
                List<DirectionalContinuation> carried;
                for (const auto& certificate: *request._directional_continuations) {
                    const auto* endpoint = dynamic_cast<const S*>(certificate.evolve_model.raw_pointer());
                    if (endpoint != nullptr && endpoint->domain() == prepared.decision.plan->source_domain()) {
                        carried.append(DirectionalContinuation{
                            certificate.direction, {}, ValidatedScalarMultivariateFunctionPatch(prepared.decision.plan->apply(*endpoint)), certificate.dynamically_selected});
                    }
                }
                numerical._directional_continuations = carried.empty()
                                                         ? nullptr
                                                         : std::make_shared<const List<DirectionalContinuation>>(std::move(carried));
            }
            numerical._affine_continuation = prepared.affine
                                               ? std::make_shared<const AffineContinuation>(std::move(*prepared.affine))
                                               : nullptr;
            numerical.validate();
        } else {
            for (const auto& entry: auxiliary) {
                transformed.push_back(entry.map);
            }
        }

        ReconditionedIntegrationStep result{std::move(prepared.decision), std::nullopt, std::move(transformed)};
        if (changed) {
            if constexpr (symbolic)
                result.initial_state.emplace(prepared.physical->materialize());
            else
                result.initial_state.emplace(*prepared.physical);
        }
        if (numerical.has_external_conditioning()) {
            result.initial_clock = numerical.initial_clock();
            result.parameters = numerical.parameter_mapping();
        }
        return {std::move(numerical), std::move(result)};
    };
    if (policy != nullptr)
        return prepare(this->_symbolic_initial_state(request, *policy, inclusion));
    if (request.has_symbolic_initial_mapping() && !request.has_initial_mapping())
        throw std::invalid_argument("Interval reconditioning requires a materialized initial map");
    const auto mapping = request.has_initial_mapping()
                           ? request.initial_mapping()
                           : this->function_factory().create_projection(
                                 product(request.initial(), request.constant_parameter_domain()),
                                 range(0u, request.initial().dimension()));
    return prepare(taylor_patch(mapping));
}

ReconditionedIntegrationStep IntegratorBase::step_reconditioned(
    const ValidatedIntegrationRequest& request, const AdaptiveReconditioningPolicy& reconditioning,
    const std::vector<bool>& protected_axes,
    const std::vector<ReconditioningAuxiliaryMap>& auxiliary) const {
    auto prepared = this->_prepare_reconditioned_request(request, reconditioning, protected_axes, auxiliary);
    if (prepared.request)
        prepared.result.step.emplace(this->step(*prepared.request));
    return std::move(prepared.result);
}

IntegrationDetail::ReconditionedAccuracyStep IntegrationDetail::CoordinatedAccuracyController::step_reconditioned(
    const IntegratorBase& integrator, const ValidatedIntegrationRequest& request,
    const AdaptiveReconditioningPolicy& reconditioning,
    const std::vector<bool>& protected_axes,
    const std::vector<ReconditioningAuxiliaryMap>& auxiliary) {
    _attempt = CoordinatedAccuracyAttemptReport{};
    _attempt.requested_duration = request.time_step();
    const bool equation = request.field_as<ValidatedVectorMultivariateFunction>() != nullptr;
    const bool inclusion = !equation &&
                           (dynamic_cast<const TaylorMultifunctionIntegrator*>(&integrator) != nullptr ||
                            dynamic_cast<const SelectedParametricMultifunctionIntegrator*>(&integrator) != nullptr);
    if (request.has_affine_local_bound() || (!equation && !inclusion)) {
        throw std::invalid_argument("Coordinated reconditioning requires a supported physical backend without a caller-supplied local bound");
    }
    if (inclusion && (request.step_size_is_maximum() || !request.has_bounding_box() || _configuration.local)) {
        throw std::invalid_argument("Coordinated inclusion reconditioning requires a prescribed step with a bound and no native retuning");
    }
    auto prepared = integrator._prepare_reconditioned_request(request, reconditioning, protected_axes, auxiliary);
    if (!prepared.request)
        return std::move(prepared.result);

    // Only the controller owns the transactional proposal history.
    auto trial = *this;
    if (prepared.result.decision.status == ReconditioningDecisionStatus::Ready)
        trial.reset_history();
    try {
        prepared.result.step.emplace(trial.step(integrator, *prepared.request));
    } catch (...) {
        _attempt = std::move(trial._attempt);
        _attempt.accepted = false;
        throw;
    }
    _attempt = std::move(trial._attempt);
    _history = std::move(trial._history);
    return std::move(prepared.result);
}

IntegratorBase::HighOrderInclusionLocalStep IntegratorBase::_high_order_inclusion_local_step(
    const ValidatedIntegrationRequest& numerical, const ExactBoxType& domain,
    IntegrationDetail::CoordinatedAccuracyCandidate* candidate) const {
    const auto& solver = dynamic_cast<const SelectedParametricMultifunctionIntegrator&>(*this);
    const auto* field = numerical.field_as<ValidatedBoxMultifunctionInterface>();
    const auto* timed = numerical.field_as<ValidatedTimedBoxMultifunctionInterface>();
    if (field == nullptr && timed == nullptr)
        throw std::invalid_argument("High-order inclusion requires a box multifunction");
    const auto& bound = numerical.bounding_box();
    if (!definitely(subset(domain, cast_exact_box(bound))))
        throw FlowBoundsException("High-order inclusion initial domain exceeds the supplied bound");
    const auto h = numerical.time_step();
    const auto start = numerical.initial_time();
    const auto parameters = numerical.constant_parameter_domain();
    auto [reach, endpoint] = timed != nullptr
                               ? solver._local_approximations(*timed, domain, start, h, parameters, bound)
                               : solver._local_approximations(*field, domain, start, h, bound);
    if (candidate != nullptr)
        candidate->attempt.local_duration = h;
    return {taylor_patch(reach.surrogate_flow),
            partial_evaluate(taylor_patch(endpoint.surrogate_flow),
                             domain.dimension() + parameters.dimension(), X(start + h, dp)),
            std::move(reach.input_approximation_errors), std::move(endpoint.input_approximation_errors)};
}

ValidatedIntegrationStep IntegratorBase::_symbolic_high_order_step(
    const ValidatedIntegrationRequest& numerical, SymbolicRemainderPolicy policy,
    IntegrationDetail::CoordinatedAccuracyCandidate* candidate,
    const SymbolicTaylorState& previous, const ExactBoxType& domain,
    const ValidatedVectorMultivariateFunctionPatch* conditioning,
    const PreconditionedState* frame,
    ValidatedVectorMultivariateFunctionPatch* fresh_endpoint) const {
    const auto h = numerical.time_step();
    const auto start = numerical.initial_time();
    const auto parameters = numerical.constant_parameter_domain();
    const auto* conditioning_patch = conditioning != nullptr ? &taylor_patch(*conditioning) : nullptr;
    const auto local = this->_high_order_inclusion_local_step(numerical, domain, candidate);
    const SizeType n = previous.result_size();
    const auto add_input_error = [&](const SymbolicTaylorState& state, const Vector<ErrorType>& errors,
                                     std::vector<FloatDP>* evidence) {
        if (errors.size() != n) {
            throw std::invalid_argument("Invalid inclusion approximation error dimension");
        }
        const Vector<Raw> radii(n, [&](SizeType i) { return errors[i].raw(); });
        return attach_independent_symbolic_error(state, radii, policy, frame, evidence);
    };
    if (frame != nullptr && candidate != nullptr)
        candidate->attempt.affine_record.emplace();
    const auto compose_branch = [&](const P& outer, bool tube) {
        const IntegrationDetail::ScopedSweepingStage sweeping(
            tube ? IntegrationDetail::SweepingStage::Reach : IntegrationDetail::SweepingStage::Endpoint);
        const SizeType time_index = n + parameters.dimension();
        const SizeType prefix = time_index + (tube ? 1u : 0u);
        if (outer.result_size() != n || outer.argument_size() < prefix) {
            throw std::invalid_argument("Invalid high-order surrogate chart");
        }
        const BoxDomainType inputs(outer.domain()[range(prefix, outer.argument_size())]);
        const auto operation = [&](const P& normalized, const SymbolicTaylorState& arguments) {
            if (candidate == nullptr) {
                if (frame != nullptr)
                    return translate_symbolic_mapping(compose_linear_image(Matrix<X>(frame->linear_map()), normalized, arguments),
                                                      frame->centre(), policy);
                return compose(normalized, arguments);
            }
            const auto& targets = candidate->configuration.targets;
            const auto& suggestions = candidate->history.suggestions;
            if (frame != nullptr) {
                return compose_coordinated_branch(normalized, arguments, tube, Matrix<X>(frame->linear_map()),
                                                  frame->centre(), policy, targets, *candidate->attempt.affine_record, suggestions);
            }
            return compose_coordinated_branch(normalized, arguments, tube, targets, candidate->attempt.record, suggestions);
        };
        return compose_local_chart(outer, previous, parameters,
                                   tube ? std::optional<SizeType>(time_index) : std::nullopt,
                                   conditioning_patch, inputs, operation);
    };
    if (fresh_endpoint != nullptr) {
        *fresh_endpoint = ValidatedVectorMultivariateFunctionPatch(local.endpoint);
    }
    auto reach_result = add_input_error(compose_branch(local.reach, true), local.reach_input_errors,
                                        candidate != nullptr ? &candidate->attempt.reach_input_approximation_errors : nullptr);
    auto endpoint_result = add_input_error(compose_branch(local.endpoint, false), local.endpoint_input_errors,
                                           candidate != nullptr ? &candidate->attempt.endpoint_input_approximation_errors : nullptr);
    // Assemble the actual certified physical maps, not a surrogate step.
    // Time is already absolute in the local chart (elapsed for conditioning).
    // The common materialization validates the maps and their hulls once.
    std::vector<SymbolicTaylorState> reaches;
    reaches.push_back(std::move(reach_result));
    return retain_symbolic_continuation(std::shared_ptr<const SymbolicTaylorFlowStep>(
        new SymbolicTaylorFlowStep(std::move(reaches), std::move(endpoint_result),
                                   start, h, StepSizeType(0u), numerical.has_explicit_time() && conditioning == nullptr,
                                   conditioning != nullptr ? ExactBoxType(0u) : parameters)));
}

ValidatedIntegrationStep IntegratorBase::_symbolic_step(const ValidatedIntegrationRequest& request,
                                                        SymbolicRemainderPolicy policy,
                                                        IntegrationDetail::CoordinatedAccuracyCandidate* coordinated) const {
    const bool equation = request.field_as<ValidatedVectorMultivariateFunction>() != nullptr;
    const bool first_order_inclusion = !equation && dynamic_cast<const TaylorMultifunctionIntegrator*>(this) != nullptr;
    const bool high_order_inclusion = !equation && dynamic_cast<const SelectedParametricMultifunctionIntegrator*>(this) != nullptr;
    if ((first_order_inclusion || high_order_inclusion) &&
        (request.step_size_is_maximum() || !request.has_bounding_box()))
        throw std::invalid_argument("Symbolic inclusion requires a prescribed step with a bound");
    const auto previous = this->_symbolic_initial_state(request, policy, first_order_inclusion || high_order_inclusion);

    // Certify a fresh local flow on all of the carried perturbation segments.
    // The local solver receives a numerical request with the dispatched
    // duration cap, not the controller or any accepted history.
    auto numerical = request;
    if (coordinated != nullptr) {
        numerical._time_step = coordinated->attempt.dispatched_duration.value();
    }
    numerical._initial = symbolic_flow_domain(previous);
    if (request.has_bounding_box()) {
        check_symbolic_initial_bound(numerical._initial, request.bounding_box());
    }
    numerical._inherited_parameter_partition.reset();
    numerical._initial_mapping.reset();
    numerical._affine_continuation.reset();
    numerical._directional_continuations.reset();
    numerical._clear_symbolic_initial_mapping();
    numerical.validate();

    if (high_order_inclusion) {
        auto result = this->_symbolic_high_order_step(numerical, policy, coordinated, previous, numerical.initial());
        if (coordinated == nullptr && this->directional_continuation_enabled())
            this->_attach_directional_continuation(request, result, &previous);
        return result;
    }
    return this->_symbolic_numerical_step(request, std::move(numerical), previous, nullptr, coordinated);
}

ValidatedIntegrationStep IntegratorBase::_symbolic_numerical_step(
    const ValidatedIntegrationRequest& request, ValidatedIntegrationRequest numerical,
    const SymbolicTaylorState& previous,
    const ValidatedVectorMultivariateFunctionPatch* conditioning,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated) const {
    if (_qualify_numerical_producer &&
        request.field_as<ValidatedVectorMultivariateFunction>() != nullptr) {
        // Materialization is used ONLY to observe the actual values of
        // each original leaf, never as the state for symbolic composition.
        const ValidatedVectorMultivariateFunctionPatch observation(previous.materialize());
        const IntegrationDetail::PreparedNumericalStep prepared(numerical, previous.domain(),
            request.inherited_parameter_partition(), observation, conditioning,
            conditioning != nullptr ? &request : nullptr, &previous);
        return this->_accept_numerical_producer(prepared, [&](ValidatedIntegrationStep& tentative) {
            if (coordinated == nullptr && this->directional_continuation_enabled())
                this->_attach_directional_continuation(request, tentative, &previous);
            return true;
        }, {}, coordinated);
    }
    IntegrationDetail::CoordinatedNativeTrials trials(
        *this, coordinated, numerical.step_size_is_maximum(), StepSizeType(DEFAULT_MINIMUM_STEP_SIZE.value()));
    for (;;) {
        trials.record_proposal();
        auto trial = trials.retuned_clone(*this);
        const auto local = trial ? trial->_unconditioned_step(numerical) : this->_unconditioned_step(numerical);
        if (coordinated != nullptr) {
            coordinated->attempt.local_duration = local.time_step();
            // The local chart may put time before or after the parameters,
            // and may use absolute or elapsed time. Its step metadata must
            // nevertheless describe the same request, including every retry.
            IntegrationDetail::validate_local_step_metadata(
                local, numerical.initial_time(), numerical.time_step(),
                numerical.step_size_is_maximum() ? IntegrationDetail::LocalDurationContract::AtMost
                                                 : IntegrationDetail::LocalDurationContract::Exact,
                numerical.has_explicit_time(), numerical.constant_parameter_domain(),
                "Incompatible coordinated local step metadata");
        }
        // Both reach and endpoint are rebuilt from the same immutable
        // previous state. Only typed accuracy exceptions permit this extra
        // retry; ordinary local solver and domain failures keep their semantics.
        std::shared_ptr<const SymbolicTaylorFlowStep> symbolic_flow;
        try {
            if (coordinated != nullptr) {
                coordinated->inspect_local(local);
            }
            IntegrationDetail::AffineProfileTimer composition_timer(IntegrationDetail::AffineProfileStage::Composition);
            symbolic_flow = std::make_shared<const SymbolicTaylorFlowStep>([&]() {
                const bool inclusion = request.field_as<ValidatedVectorMultivariateFunction>() == nullptr;
                if (coordinated != nullptr)
                    return IntegrationDetail::CoordinatedSymbolicComposition::compose(
                        local, previous, coordinated->configuration.targets, coordinated->attempt.record,
                        coordinated->history.suggestions, conditioning, inclusion);
                if (inclusion) {
                    // The common composition accepts absent targets; retain
                    // the first-order velocity abstraction without a controller.
                    IntegrationDetail::CoordinatedAccuracyStepRecord unused;
                    return IntegrationDetail::CoordinatedSymbolicComposition::compose(
                        local, previous, {}, unused, {}, conditioning, true);
                }
                return compose_symbolic_flow_step(local, previous, conditioning);
            }());
        } catch (const IntegrationDetail::CompositionAccuracyExceeded& failure) {
            if (!trials.retry(failure, numerical._time_step)) {
                throw;
            }
            numerical.validate();
            continue;
        }
        auto result = [&] {
            IntegrationDetail::AffineProfileTimer assembly_timer(IntegrationDetail::AffineProfileStage::FlowAssembly);
            const IntegrationDetail::ScopedSweepingStage sweeping(IntegrationDetail::SweepingStage::Assembly);
            return retain_symbolic_continuation(std::move(symbolic_flow));
        }();
        if (coordinated == nullptr && this->directional_continuation_enabled()) {
            this->_attach_directional_continuation(request, result, &previous);
        }
        return result;
    }
}

} // namespace Ariadne
