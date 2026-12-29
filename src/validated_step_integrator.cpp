/***************************************************************************
 *            src/validated_step_integrator.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/validated_step_integrator.cpp
 *  @brief Validated numerical integration requests and solver bridges.
 */

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>
#include <chrono>
#include <sstream>

#include "coordinated_accuracy_controller.hpp"
#include "affine_step_profile.hpp"
#include "flow_argument_coordinates.hpp"
#include "function/symbolic_function.hpp"
#include "function/taylor_function.hpp"
#include "integration/flow_composition_profile.hpp"
#include "integration/integrator.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "integration/validated_integration_request.hpp"
#include "native_parameter_step.hpp"
#include "native_interval_affine_frame.hpp"
#include "native_symbolic_flow.hpp"
#include "numerical_producer.hpp"
#include "step_orchestration.hpp"

namespace Ariadne {

using IntegrationDetail::StepOrchestration::compose_interval_flow_step;
using IntegrationDetail::StepOrchestration::physical_flow_patch;
using IntegrationDetail::StepOrchestration::restore_carried_stationary_components;
using IntegrationDetail::StepOrchestration::conditioned_equation_field;
using IntegrationDetail::StepOrchestration::prepare_conditioning;
using IntegrationDetail::StepOrchestration::ConditioningChart;
using IntegrationDetail::StepOrchestration::compose_conditioned_flow;
using IntegrationDetail::StepOrchestration::compose_interval_inclusion_branch;
using IntegrationDetail::StepOrchestration::ClockedTimedInclusion;

namespace {

//! \brief Time the actual production operation only when diagnostics are active.
template<class Operation>
auto measured_composition_operation(double* seconds, Operation operation) {
    if (seconds == nullptr) {
        return operation();
    }
    const auto start = std::chrono::steady_clock::now();
    auto result = operation();
    *seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

//! \brief Inspect stored polynomials, never simplify or modify them.
void observe_composition_shape(FlowCompositionProfile& profile, const char* role,
                               const ValidatedVectorMultivariateFunctionPatch& patch) {
    using Native = ValidatedVectorMultivariateTaylorFunctionModelDP;
    const auto* native = dynamic_cast<const Native*>(patch.raw_pointer());
    if (native == nullptr) {
        ++profile.nonnative_patches;
        return;
    }
    for (SizeType i = 0u; i != native->result_size(); ++i) {
        const auto& model = native->model(i);
        std::ostringstream sweeper;
        sweeper << model.sweeper();
        auto& shape = profile.shapes[{role, sweeper.str()}];
        const auto arguments = static_cast<std::size_t>(model.argument_size());
        const auto model_degree = static_cast<std::size_t>(model.degree());
        const auto terms = static_cast<std::size_t>(model.number_of_terms());
        if (shape.components == 0u) {
            shape.minimum_arguments = arguments;
            shape.minimum_degree = model_degree;
            shape.minimum_terms = terms;
        }
        shape.minimum_arguments = std::min(shape.minimum_arguments, arguments);
        shape.maximum_arguments = std::max(shape.maximum_arguments, arguments);
        shape.minimum_degree = std::min(shape.minimum_degree, model_degree);
        shape.maximum_degree = std::max(shape.maximum_degree, model_degree);
        shape.minimum_terms = std::min(shape.minimum_terms, terms);
        shape.maximum_terms = std::max(shape.maximum_terms, terms);
        shape.total_terms += terms;
        ++shape.components;
    }
}

//! \brief Native chart and lifted arguments of one controlled interval branch.
//! \details Independent coordinates are represented exactly whenever their
//! certified domains coincide. Supplied clock/parameter errors remain inherited.
struct IntervalCompositionChart {
    ValidatedVectorMultivariateFunctionPatch outer;
    ValidatedVectorMultivariateFunctionPatch arguments;
};

IntervalCompositionChart prepare_interval_composition_chart(
    const ValidatedVectorMultivariateFunctionPatch& outer,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    const ExactBoxType& parameters, const std::optional<SizeType>& time,
    const ValidatedVectorMultivariateFunctionPatch* conditioning);

bool controls_interval_branch(const IntegrationDetail::CoordinatedAccuracyCandidate* coordinated,
                              bool reach) {
    if (coordinated == nullptr)
        return false;
    const auto& targets = coordinated->configuration.targets;
    return reach ? targets.reach.has_value() : targets.endpoint.has_value();
}

//! \brief Certify one interval branch using the same physical allocator as symbolic composition.
ValidatedVectorMultivariateFunctionPatch compose_interval_branch(
    const ValidatedVectorMultivariateFunctionPatch& physical_outer,
    const ValidatedVectorMultivariateFunctionPatch& native_outer,
    const ValidatedVectorMultivariateFunctionPatch& arguments, bool reach,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated,
    const PreconditionedState* frame) {
    IntegrationDetail::AffineProfileTimer kernel_timer(IntegrationDetail::AffineProfileStage::CompositionKernel);
    if (coordinated != nullptr) {
        const auto& targets = coordinated->configuration.targets;
        const auto& target = reach ? targets.reach : targets.endpoint;
        if (target) {
            using Native = ValidatedVectorMultivariateTaylorFunctionModelDP;
            const auto* outer = dynamic_cast<const Native*>(native_outer.raw_pointer());
            const auto* inner = dynamic_cast<const Native*>(arguments.raw_pointer());
            if (outer == nullptr || inner == nullptr) {
                throw std::invalid_argument("Interval composition accuracy requires native DP Taylor patches");
            }
            const auto& suggestions = reach ? coordinated->history.suggestions.reach
                                            : coordinated->history.suggestions.endpoint;
            if (frame != nullptr) {
                auto& attempt = coordinated->attempt.affine_record;
                if (!attempt)
                    attempt.emplace();
                auto& branch = reach ? attempt->reaches.emplace_back() : attempt->endpoint.emplace();
                return ValidatedVectorMultivariateFunctionPatch(
                    IntegrationDetail::compose_affine_with_allocated_accuracy(
                        Matrix<FloatDPBounds>(frame->linear_map()), frame->centre(),
                        *outer, *inner, *target, branch, suggestions, reach));
            }
            auto& record = coordinated->attempt.record;
            auto& branch = reach ? record.reaches.emplace_back() : record.endpoint.emplace();
            return ValidatedVectorMultivariateFunctionPatch(
                IntegrationDetail::compose_with_allocated_accuracy(*outer, *inner, *target, branch, suggestions));
        }
    }
    return ValidatedVectorMultivariateFunctionPatch(compose(physical_outer, arguments));
}

//! \brief Prepare one carried branch, independent of the field and the controller.
IntervalCompositionChart interval_branch_chart(
    const ValidatedVectorMultivariateFunctionPatch& physical_outer,
    const ValidatedVectorMultivariateFunctionPatch& native_outer,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    const ExactBoxType& parameters, const std::optional<SizeType>& time,
    const ValidatedVectorMultivariateFunctionPatch* conditioning,
    const IntegrationDetail::CoordinatedAccuracyCandidate* coordinated) {
    if (controls_interval_branch(coordinated, time.has_value()))
        return prepare_interval_composition_chart(native_outer, previous, parameters, time, conditioning);
    return IntervalCompositionChart{native_outer, IntegrationDetail::carried_flow_arguments(
        previous, physical_outer.domain(), parameters, time, conditioning)};
}

//! \brief Common chart preparation for controlled interval equation and inclusion branches.
IntervalCompositionChart prepare_interval_composition_chart(
    const ValidatedVectorMultivariateFunctionPatch& outer,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    const ExactBoxType& parameters, const std::optional<SizeType>& time,
    const ValidatedVectorMultivariateFunctionPatch* conditioning) {
    using Native = ValidatedVectorMultivariateTaylorFunctionModelDP;
    const auto* native = dynamic_cast<const Native*>(outer.raw_pointer());
    if (native == nullptr)
        throw std::invalid_argument("Controlled interval composition requires a native DP Taylor patch");
    auto chart = native->domain();
    auto arguments = IntegrationDetail::carried_flow_arguments(previous, outer.domain(), parameters, time, conditioning, &chart);
    if (chart == native->domain())
        return {outer, std::move(arguments)};
    return {ValidatedVectorMultivariateFunctionPatch(Native(chart, native->models())), std::move(arguments)};
}

} // namespace

ValidatedIntegrationStep IntegrationDetail::StepOrchestration::compose_interval_flow_step(
    const ValidatedIntegrationStep& local,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated,
    const PreconditionedState* frame,
    const ValidatedIntegrationStep* native_local,
    const ValidatedVectorMultivariateFunctionPatch* conditioning) {
    const SizeType n = previous.result_size();
    const auto parameters = local.constant_parameter_domain();
    const SizeType np = parameters.dimension();
    const auto local_time = local.reach_time_index();
    if (!local.has_reach_models() || !local.has_evolve_model() || !local_time.has_value()) {
        throw std::invalid_argument("Interval continuation requires local reach and endpoint maps");
    }
    const SizeType index = local_time.value();
    const auto& endpoint = local.evolve_model();
    if (conditioning != nullptr) {
        if (index < n || index > n + np ||
            endpoint.argument_size() != n + np ||
            conditioning->result_size() != np ||
            !(previous.domain() == conditioning->domain())) {
            throw std::invalid_argument("Incompatible external conditioning coordinates");
        }
    } else {
        if (index < n || index > n + np || (np != 0u && previous.argument_size() < n + np)) {
            throw std::invalid_argument("Ordinary continuation has incompatible argument coordinates");
        }
        const auto previous_domain = previous.domain();
        for (SizeType j = 0u; j != np; ++j) {
            if (not(previous_domain[n + j] == parameters[j])) {
                throw std::invalid_argument("Ordinary continuation has an incompatible fixed-parameter domain");
            }
        }
        if (endpoint.result_size() != n || endpoint.argument_size() != n + np) {
            throw std::invalid_argument("Local endpoint has incompatible state or parameter coordinates");
        }
    }
    // Preserve the established profiling scope: the previous conditioned
    // entry point did not contribute to the ordinary composition profile.
    auto* profile = conditioning == nullptr ? ScopedFlowCompositionProfile::current() : nullptr;
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    std::optional<UpperBoxType> tube;
    for (const auto& model: local.reach_models()) {
        if ((conditioning == nullptr && model.result_size() != n) || model.argument_size() != n + np + 1u) {
            throw std::invalid_argument("Local reach has incompatible state, time or parameter coordinates");
        }
        const auto& native = native_local != nullptr ? native_local->reach_models()[reaches.size()] : model;
        const auto chart = measured_composition_operation(
            profile ? &profile->reach.arguments_seconds : nullptr, [&] {
                return interval_branch_chart(model, native, previous, parameters, index, conditioning, coordinated);
            });
        const auto& arguments = chart.arguments;
        const auto reach = measured_composition_operation(
            profile ? &profile->reach.composition_seconds : nullptr, [&] {
                return compose_interval_branch(model, chart.outer, arguments, true, coordinated, frame);
            });
        const auto box = measured_composition_operation(
            profile ? &profile->reach.range_seconds : nullptr, [&] {
                return UpperBoxType(reach.range());
            });
        if (profile) {
            ++profile->reach.calls;
            observe_composition_shape(*profile, "reach outer", model);
            observe_composition_shape(*profile, "reach inner", arguments);
            observe_composition_shape(*profile, "reach result", reach);
        }
        tube = tube.has_value() ? hull(tube.value(), box) : box;
        reaches.append(reach);
    }
    const auto& native = native_local != nullptr ? native_local->evolve_model() : endpoint;
    const auto chart = measured_composition_operation(
        profile ? &profile->endpoint.arguments_seconds : nullptr, [&] {
            return interval_branch_chart(endpoint, native, previous, parameters, std::nullopt, conditioning, coordinated);
        });
    const auto& arguments = chart.arguments;
    const auto evolve = measured_composition_operation(
        profile ? &profile->endpoint.composition_seconds : nullptr, [&] {
            return compose_interval_branch(endpoint, chart.outer, arguments, false, coordinated, frame);
        });
    const auto endpoint_box = measured_composition_operation(
        profile ? &profile->endpoint.range_seconds : nullptr, [&] {
            return UpperBoxType(evolve.range());
        });
    if (profile) {
        ++profile->endpoint.calls;
        observe_composition_shape(*profile, "endpoint outer", endpoint);
        observe_composition_shape(*profile, "endpoint inner", arguments);
        observe_composition_shape(*profile, "endpoint result", evolve);
    }
    return ValidatedIntegrationStep(local.time_step(), tube.value(), endpoint_box,
                                    {}, std::move(reaches), evolve,
                                    conditioning != nullptr ? StepSizeType(0u) : local.initial_time(), previous.argument_size(),
                                    conditioning == nullptr && local.has_explicit_time(),
                                    conditioning != nullptr ? ExactBoxType(0u) : parameters, local.reach_time_offset());
}

ValidatedIntegrationStep compose_validated_flow_step(
    const ValidatedIntegrationStep& local,
    const ValidatedVectorMultivariateFunctionPatch& previous) {
    return compose_interval_flow_step(local, previous);
}

// In the numerical chart the elapsed time and the initial clock are
// separate coordinates. The original field uses their sum as absolute time.
ValidatedVectorMultivariateFunction IntegrationDetail::StepOrchestration::conditioned_equation_field(
    const ValidatedVectorMultivariateFunction& field, SizeType n, SizeType parameter_count) {
    const bool uses_time = field.argument_size() == n + 1u + parameter_count;
    if (field.result_size() != n || (!uses_time && field.argument_size() != n + parameter_count)) {
        throw std::invalid_argument("Incompatible clocked equation arity");
    }
    const auto coordinates = ValidatedScalarMultivariateFunction::coordinates(n + 2u + parameter_count);
    List<ValidatedScalarMultivariateFunction> arguments;
    for (SizeType i = 0u; i != n; ++i) {
        arguments.append(coordinates[i]);
    }
    if (uses_time) {
        arguments.append(coordinates[n] + coordinates[n + 1u]);
    }
    for (SizeType j = 0u; j != parameter_count; ++j) {
        arguments.append(coordinates[n + 2u + j]);
    }
    return compose(field, ValidatedVectorMultivariateFunction(arguments));
}


namespace {

//! \brief Construct the numerical DP chart from a joint native carried map.
//! \details Both input patches must agree in actual precision. The outward
//! DP chart does not replace the original native clock/parameter polynomials.
template<class Raw>
ConditioningChart prepare_native_conditioning(
    const ValidatedScalarMultivariateFunctionPatch& initial_clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters, bool symbolic) {
    using Scalar = ValidatedScalarMultivariateTaylorFunctionModel<Raw>;
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const auto* clock = dynamic_cast<const Scalar*>(initial_clock.raw_pointer());
    const auto* values = dynamic_cast<const Model*>(parameters.raw_pointer());
    if (clock == nullptr || values == nullptr || clock->precision() != values->precision())
        throw std::invalid_argument("Incompatible native clock and parameter precision");
    if (!definitely(clock->domain() == values->domain()))
        throw std::invalid_argument("Incompatible native conditioning parameter chart");
    const auto mapping = join(Model(1u, *clock), *values);
    if (mapping.precision() != clock->precision())
        throw std::logic_error("Native conditioning changed arithmetic precision");
    if (symbolic) {
        auto domain = IntegrationDetail::native_symbolic_flow_domain(
            make_taylor_function_with_remainder(mapping, SymbolicRemainderPolicy(0u)));
        return {ValidatedVectorMultivariateFunctionPatch(mapping), std::move(domain)};
    }
    auto domain = [&]() {
        if constexpr (std::is_same_v<Raw, FloatMP>)
            return IntegrationDetail::outward_function_chart(mapping.range(), mapping.precision());
        else
            return cast_exact_box(UpperBoxType(mapping.range()));
    }();
    return {ValidatedVectorMultivariateFunctionPatch(mapping), std::move(domain)};
}

} // namespace

ConditioningChart IntegrationDetail::StepOrchestration::prepare_conditioning(
    const ValidatedScalarMultivariateFunctionPatch& initial_clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    bool symbolic) {
    const bool mp = dynamic_cast<const ValidatedScalarMultivariateTaylorFunctionModelMP*>(initial_clock.raw_pointer()) != nullptr ||
        dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelMP*>(parameters.raw_pointer()) != nullptr;
    if (mp) return prepare_native_conditioning<FloatMP>(initial_clock, parameters, symbolic);
    if (dynamic_cast<const ValidatedScalarMultivariateTaylorFunctionModelDP*>(initial_clock.raw_pointer()) != nullptr &&
        dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP*>(parameters.raw_pointer()) != nullptr)
        return prepare_native_conditioning<FloatDP>(initial_clock, parameters, symbolic);
    // Retain the existing non-Taylor DP compatibility path.
    if (symbolic) throw std::invalid_argument("Symbolic conditioning requires native DP Taylor maps");
    auto mapping = join(initial_clock, parameters);
    auto domain = cast_exact_box(UpperBoxType(mapping.range()));
    return {std::move(mapping), std::move(domain)};
}

// Lift the original maps into the local state/time/conditioning order.
ValidatedIntegrationStep IntegrationDetail::StepOrchestration::compose_conditioned_flow(
    const ValidatedIntegrationStep& local,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    const ValidatedVectorMultivariateFunctionPatch& conditioning,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated,
    const PreconditionedState* frame,
    const ValidatedIntegrationStep* native_local) {
    return compose_interval_flow_step(local, previous, coordinated, frame, native_local, &conditioning);
}

//! \brief Lift each inclusion branch on its own independent input chart.
//! \details Only a controlled branch needs native chart normalization.
ValidatedVectorMultivariateFunctionPatch IntegrationDetail::StepOrchestration::compose_interval_inclusion_branch(
    const ValidatedVectorMultivariateFunctionPatch& physical_outer,
    const ValidatedVectorMultivariateFunctionPatch& native_outer,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    const ExactBoxType& parameters, const std::optional<SizeType>& time,
    const ValidatedVectorMultivariateFunctionPatch* conditioning,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated,
    const PreconditionedState* frame) {
    const auto chart = interval_branch_chart(physical_outer, native_outer, previous, parameters, time, conditioning, coordinated);
    return compose_interval_branch(physical_outer, chart.outer, chart.arguments,
                                   time.has_value(), coordinated, frame);
}

ValidatedIntegrationStep IntegratorBase::_conditioned_equation_step(
    const ValidatedIntegrationRequest& request, const SymbolicRemainderPolicy* policy,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated) const {
    const auto& field = *request.field_as<ValidatedVectorMultivariateFunction>();
    const auto& parameters = request.parameter_mapping();
    const auto [conditioning, domain] = prepare_conditioning(request.initial_clock(), parameters, policy != nullptr);
    const auto clocked = conditioned_equation_field(field, request.initial().dimension(), parameters.result_size());
    const auto symbolic = policy != nullptr
                            ? std::optional(this->_symbolic_initial_state(request, *policy))
                            : std::nullopt;
    const auto physical = symbolic ? symbolic_flow_domain(*symbolic) : cast_exact_box(UpperBoxType(request.initial_mapping().range()));
    const auto maximum = coordinated != nullptr ? coordinated->attempt.dispatched_duration.value() : request.time_step();
    const ValidatedIntegrationRequest numerical(clocked, physical, StepSizeType(0u),
                                                suggest(maximum), domain);
    if (coordinated != nullptr && !_qualify_numerical_producer) {
        if (!request.step_size_is_maximum() || request.has_bounding_box()) {
            throw std::invalid_argument("Coordinated correlated equations require an adaptive request without a supplied bound");
        }
        // Clock/parameter map errors are inherited input uncertainty.
        if (symbolic)
            return this->_symbolic_numerical_step(request, numerical, *symbolic, &conditioning, coordinated);
        return this->_interval_equation_step(request, numerical, &conditioning, coordinated);
    }
    if (_qualify_numerical_producer) {
        if (!request.step_size_is_maximum() || request.has_bounding_box())
            throw std::invalid_argument("Qualified correlated equation requires an adaptive request");
        if (symbolic)
            return this->_symbolic_numerical_step(request, numerical, *symbolic, &conditioning, coordinated);
        const IntegrationDetail::PreparedNumericalStep prepared(numerical, request.initial_mapping().domain(),
            request.inherited_parameter_partition(), request.initial_mapping(), &conditioning, &request);
        return this->_accept_numerical_producer(prepared, [&](ValidatedIntegrationStep& tentative) {
            if (coordinated == nullptr && this->directional_continuation_enabled())
                this->_attach_directional_continuation(request, tentative);
            return true;
        }, {}, coordinated);
    }
    const auto local = this->_unconditioned_step(numerical);
    IntegrationDetail::validate_local_step_metadata(
        local, StepSizeType(0u), request.time_step(), IntegrationDetail::LocalDurationContract::AtMost,
        true, domain, "Incompatible conditioned equation step metadata");
    auto result = symbolic
                    ? retain_symbolic_continuation(std::make_shared<const SymbolicTaylorFlowStep>(
                          compose_symbolic_flow_step(local, *symbolic, &conditioning)))
                    : compose_conditioned_flow(local, request.initial_mapping(), conditioning);
    if (this->directional_continuation_enabled()) {
        this->_attach_directional_continuation(request, result, symbolic ? &*symbolic : nullptr);
    }
    return result;
}

ValidatedIntegrationStep IntegratorBase::_conditioned_inclusion_step(
    const ValidatedIntegrationRequest& request, const SymbolicRemainderPolicy* policy,
    IntegrationDetail::CoordinatedAccuracyCandidate* candidate) const {
    const auto* field = request.field_as<ValidatedTimedBoxMultifunctionInterface>();
    const bool high_order = dynamic_cast<const SelectedParametricMultifunctionIntegrator*>(this) != nullptr;
    if (field == nullptr || request.step_size_is_maximum() || !request.has_bounding_box() ||
        (!high_order && dynamic_cast<const TaylorMultifunctionIntegrator*>(this) == nullptr))
        throw std::invalid_argument("Correlated inclusion requires a supported timed field, prescribed duration and bound");
    const auto previous = policy != nullptr
                            ? std::optional(this->_symbolic_initial_state(request, *policy, true))
                            : std::nullopt;
    const auto [conditioning, domain] = prepare_conditioning(
        request.initial_clock(), request.parameter_mapping(), previous.has_value());
    const ClockedTimedInclusion clocked(*field, domain, request.time_step());
    const auto physical = previous ? symbolic_flow_domain(*previous)
                                   : cast_exact_box(UpperBoxType(request.initial_mapping().range()));
    if (!definitely(subset(physical, cast_exact_box(request.bounding_box()))))
        throw FlowBoundsException("Correlated inclusion initial enclosure exceeds the supplied bound");
    const ValidatedIntegrationRequest numerical(
        std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(clocked)),
        physical, StepSizeType(0u), request.time_step(), domain, request.bounding_box());
    if (_qualify_numerical_producer) {
        if (candidate != nullptr)
            throw std::invalid_argument("Qualified correlated inclusion does not yet support coordinated accuracy");
        const auto observation = previous
            ? ValidatedVectorMultivariateFunctionPatch(previous->materialize()) : request.initial_mapping();
        const IntegrationDetail::PreparedNumericalStep prepared(numerical, observation.domain(),
            request.inherited_parameter_partition(), observation, &conditioning, &request,
            previous ? &*previous : nullptr);
        return this->_accept_numerical_producer(prepared, [&](ValidatedIntegrationStep& tentative) {
            if (this->directional_continuation_enabled())
                this->_attach_directional_continuation(request, tentative, previous ? &*previous : nullptr);
            return true;
        });
    }
    if (previous) {
        if (high_order) {
            auto result = this->_symbolic_high_order_step(numerical, *policy, candidate, *previous, physical, &conditioning);
            if (candidate == nullptr && this->directional_continuation_enabled())
                this->_attach_directional_continuation(request, result, &*previous);
            return result;
        }
        return this->_symbolic_numerical_step(request, numerical, *previous, &conditioning, candidate);
    }

    if (candidate != nullptr)
        return this->_interval_inclusion_step(numerical, request.initial_mapping(), &conditioning, candidate);

    // Ordinary validated composition retains each slab's own input suffix.
    const auto local = this->_unconditioned_step(numerical);
    IntegrationDetail::validate_local_step_metadata(
        local, StepSizeType(0u), request.time_step(), IntegrationDetail::LocalDurationContract::Exact,
        true, domain, "Inconsistent conditioned inclusion certificate metadata");
    if (!local.has_reach_models() || !local.has_evolve_model() || !local.reach_time_index())
        throw std::invalid_argument("Conditioned inclusion requires structured local certificates");
    const auto& initial = request.initial_mapping();
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    std::optional<UpperBoxType> tube;
    for (const auto& model: local.reach_models()) {
        const auto arguments = IntegrationDetail::carried_flow_arguments(initial, model.domain(), domain,
                                                        local.reach_time_index(), &conditioning);
        const ValidatedVectorMultivariateFunctionPatch reach(compose(model, arguments));
        const UpperBoxType box(reach.range());
        tube = tube ? hull(*tube, box) : box;
        reaches.append(reach);
    }
    const auto arguments = IntegrationDetail::carried_flow_arguments(initial, local.evolve_model().domain(), domain,
                                                    std::nullopt, &conditioning);
    const ValidatedVectorMultivariateFunctionPatch endpoint(compose(local.evolve_model(), arguments));
    ValidatedIntegrationStep result(local.time_step(), *tube, UpperBoxType(endpoint.range()), {},
                                    std::move(reaches), endpoint, StepSizeType(0u), initial.argument_size(),
                                    false, ExactBoxType(0u), local.reach_time_offset());
    if (this->directional_continuation_enabled())
        this->_attach_directional_continuation(request, result);
    return result;
}

//! \brief Complete controlled interval branches on the certified carried chart.
//! \details The operands are those of this candidate, not its materialized
//! carried result or the possibly differently restricted local budget patch.
//! Uncontrolled branches retain their existing assembled maps exactly.
//! No geometry, time, solver or retry policy is owned here.
template<class Raw>
ValidatedIntegrationStep IntegrationDetail::complete_prepared_interval_composition_native(
    const ValidatedIntegrationStep& tentative,
    const IntegrationDetail::TypedNativeParameterFreshEvidence<Raw>& fresh,
    IntegrationDetail::PreparedAccuracyCandidate<Raw>& coordinated,
    const PreconditionedState* frame,
    const Vector<Bool>* stationary) {
    using namespace IntegrationDetail;
    using Native = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    if (!fresh.interval_composition || tentative.native_symbolic_continuation<Raw>() != nullptr)
        throw std::invalid_argument("Controlled prepared interval composition requires retained interval operands");
    const auto& operands = *fresh.interval_composition;
    const auto& targets = coordinated.configuration.targets;
    if (operands.reaches.size() != tentative.reach_models().size() ||
        operands.reaches.size() != fresh.correction.reach.size() ||
        !typed_native_additive_error_envelope(*fresh.points, fresh.correction) ||
        !tentative.reach_time_index())
        throw std::logic_error("Inconsistent prepared interval branch evidence");
    // A stationary physical row is the original carried map, not an
    // approximation to the native flow. Suppress its fresh charge only
    // when the original map is available for exact restoration below.
    std::optional<TypedPreparedAffineOutput<Raw>> output;
    if (frame != nullptr) {
        if (stationary == nullptr)
            throw std::logic_error("Missing prepared affine stationarity evidence");
        output.emplace(*frame, *stationary, frame->has_physical_mapping());
    }
    const auto branch = [&](const TypedNativeParameterAdditiveBranch<Native>& operand,
                            const ValidatedVectorMultivariateFunctionPatch& original,
                            const std::vector<Raw>& radii, bool reach) {
        const auto& target = reach ? targets.reach : targets.endpoint;
        if (!target) return original;
        if (!definitely(operand.arguments.domain() == original.domain()))
            throw std::logic_error("Prepared composition changed the carried branch chart");
        if (frame != nullptr) {
            auto result = coordinated.compose_scoped_affine_branch(reach,
                [&](const auto& budget, auto& record, const auto& suggestions) {
                    return compose_affine_with_scoped_accuracy(output->linear, output->offset,
                        operand.point, operand.arguments, radii, budget, record, suggestions, reach);
                });
            ValidatedVectorMultivariateFunctionPatch physical(result);
            // Restore the exact proved stationary rows before constructing
            // any public bounds. No fresh arithmetic is performed on them.
            if (frame->has_physical_mapping())
                restore_native_carried_stationary_components<Raw>(physical, *stationary, frame->physical_mapping());
            return physical;
        }
        const auto result = coordinated.compose_scoped_branch(operand.point, operand.arguments,
            radii, reach, [](Native composed, const std::vector<Raw>& correction) {
                for (SizeType i = 0u; i != composed.result_size(); ++i)
                    composed.model(i).error() += typename Native::ErrorType(correction[i]);
                return composed;
            });
        return ValidatedVectorMultivariateFunctionPatch(result);
    };
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    for (SizeType i = 0u; i != operands.reaches.size(); ++i)
        reaches.append(branch(operands.reaches[i], tentative.reach_models()[i], fresh.correction.reach[i], true));
    auto endpoint = branch(operands.endpoint, tentative.evolve_model(), fresh.correction.endpoint, false);
    TypedNativeParameterStepMaps<Raw> maps{std::move(reaches), std::move(endpoint), tentative.initial_time(),
        *tentative.reach_time_index(), tentative.has_explicit_time(), tentative.constant_parameter_domain(),
        tentative.reach_time_offset()};
    // The old method-specific representation describes the previous
    // assembly, not the new certified maps. Do not retain it.
    return materialize_native_step_maps(tentative.time_step(), maps);
}

ValidatedIntegrationStep IntegrationDetail::complete_prepared_interval_composition(
    const ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh,
    CoordinatedAccuracyCandidate& coordinated, const PreconditionedState* frame,
    const Vector<Bool>* stationary) {
    return complete_prepared_interval_composition_native<FloatDP>(tentative, fresh, coordinated,
        frame, stationary);
}

template ValidatedIntegrationStep IntegrationDetail::complete_prepared_interval_composition_native<FloatMP>(
    const ValidatedIntegrationStep&, const TypedNativeParameterFreshEvidence<FloatMP>&,
    PreparedAccuracyCandidate<FloatMP>&, const PreconditionedState*, const Vector<Bool>*);

ValidatedIntegrationStep IntegratorBase::_interval_inclusion_step(
    const ValidatedIntegrationRequest& numerical,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    const ValidatedVectorMultivariateFunctionPatch* conditioning,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated,
    const PreconditionedState* frame,
    ValidatedVectorMultivariateFunctionPatch* fresh_endpoint) const {
    const auto parameters = numerical.constant_parameter_domain();
    const auto start = numerical.initial_time();
    const auto h = numerical.time_step();
    const SizeType n = previous.result_size();
    const SizeType m = previous.argument_size();
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    std::optional<UpperBoxType> tube;
    if (dynamic_cast<const SelectedParametricMultifunctionIntegrator*>(this) != nullptr) {
        // Use the same native local surrogates and independent endpoint
        // section as the symbolic remainder path.
        const auto local = this->_high_order_inclusion_local_step(numerical, numerical.initial(), coordinated);
        using Native = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const SizeType time_index = n + parameters.dimension();
        const ValidatedVectorMultivariateFunctionPatch native_reach(local.reach), native_endpoint(local.endpoint);
        if (fresh_endpoint != nullptr)
            *fresh_endpoint = native_endpoint;

        const auto compose_branch = [&](const ValidatedVectorMultivariateFunctionPatch& outer,
                                        const Vector<ErrorType>& intrinsic, bool reach_branch) {
            const auto physical_outer = frame != nullptr
                                          ? physical_flow_patch(outer, *frame, this->function_factory())
                                          : outer;
            const auto composed = compose_interval_inclusion_branch(
                physical_outer, outer, previous, parameters,
                reach_branch ? std::optional<SizeType>(time_index) : std::nullopt,
                conditioning, coordinated, frame);
            const auto* native = dynamic_cast<const Native*>(composed.raw_pointer());
            if (native == nullptr || intrinsic.size() != n)
                throw std::invalid_argument("Invalid native inclusion input approximation error");
            Native result(*native);
            auto& evidence = reach_branch ? coordinated->attempt.reach_input_approximation_errors
                                          : coordinated->attempt.endpoint_input_approximation_errors;
            std::vector<FloatDP> radii;
            radii.reserve(n);
            for (SizeType i = 0u; i != n; ++i) {
                FloatDPBounds radius(0u, dp);
                if (frame != nullptr) {
                    for (SizeType j = 0u; j != n; ++j)
                        radius += abs(FloatDPBounds(frame->linear_map()[i][j])) * FloatDPBounds(intrinsic[j].raw());
                } else {
                    radius = FloatDPBounds(intrinsic[i].raw());
                }
                const FloatDP charge = radius.upper_raw();
                if (!is_finite(charge) || charge < FloatDP(0u, dp))
                    throw std::overflow_error("Invalid intrinsic inclusion error radius");
                result.model(i).error() += Native::ErrorType(charge);
                radii.push_back(charge);
            }
            evidence = std::move(radii);
            return ValidatedVectorMultivariateFunctionPatch(result);
        };
        auto physical_reach = compose_branch(native_reach, local.reach_input_errors, true);
        auto physical_endpoint = compose_branch(native_endpoint, local.endpoint_input_errors, false);
        const UpperBoxType box(physical_reach.range());
        reaches.append(physical_reach);
        return ValidatedIntegrationStep(h, box, UpperBoxType(physical_endpoint.range()), {},
                                        std::move(reaches), physical_endpoint, start, m,
                                        numerical.has_explicit_time() && conditioning == nullptr,
                                        conditioning != nullptr ? ExactBoxType(0u) : parameters, StepSizeType(0u));
    }

    // First-order mean velocities are exact independent enclosure coordinates,
    // not high-order approximation radii. Keep them in the native interval chart.
    const auto local = this->_unconditioned_step(numerical);
    IntegrationDetail::validate_local_step_metadata(
        local, start, h, IntegrationDetail::LocalDurationContract::Exact,
        numerical.has_explicit_time(), parameters, "Inconsistent controlled interval inclusion metadata");
    coordinated->inspect_local(local);
    if (!local.has_reach_models() || !local.has_evolve_model() || !local.reach_time_index())
        throw std::invalid_argument("Controlled inclusion requires structured local certificates");
    for (const auto& model: local.reach_models()) {
        const auto result = compose_interval_inclusion_branch(
            model, model, previous, parameters, local.reach_time_index(), conditioning, coordinated);
        const UpperBoxType box(result.range());
        tube = tube ? hull(*tube, box) : box;
        reaches.append(result);
    }
    const auto endpoint = compose_interval_inclusion_branch(
        local.evolve_model(), local.evolve_model(), previous, parameters, std::nullopt, conditioning, coordinated);
    return ValidatedIntegrationStep(h, *tube, UpperBoxType(endpoint.range()), {},
                                    std::move(reaches), endpoint, start, m,
                                    numerical.has_explicit_time() && conditioning == nullptr,
                                    conditioning != nullptr ? ExactBoxType(0u) : parameters, local.reach_time_offset());
}

ValidatedIntegrationStep IntegratorBase::_interval_equation_step(
    const ValidatedIntegrationRequest& request, ValidatedIntegrationRequest numerical,
    const ValidatedVectorMultivariateFunctionPatch* conditioning,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated) const {
    // The local solve starts on the certified physical image, not on the
    // old map. Inspect its actual radii before inherited errors enter.
    IntegrationDetail::CoordinatedNativeTrials trials(
        *this, coordinated, numerical.step_size_is_maximum(), StepSizeType(DEFAULT_MINIMUM_STEP_SIZE.value()));
    for (;;) {
        trials.record_proposal();
        auto trial = trials.retuned_clone(*this);
        const auto local = trial ? trial->_unconditioned_step(numerical) : this->_unconditioned_step(numerical);
        IntegrationDetail::validate_local_step_metadata(
            local, numerical.initial_time(), numerical.time_step(),
            numerical.step_size_is_maximum() ? IntegrationDetail::LocalDurationContract::AtMost
                                             : IntegrationDetail::LocalDurationContract::Exact,
            numerical.has_explicit_time(), numerical.constant_parameter_domain(),
            "Incompatible coordinated interval local step metadata");
        try {
            coordinated->inspect_local(local);
            const auto& targets = coordinated->configuration.targets;
            if (!request.has_initial_mapping() && !targets.reach && !targets.endpoint)
                return local;
            const auto previous = request.has_initial_mapping()
                                    ? request.initial_mapping()
                                    : this->function_factory().create_projection(
                                          product(request.initial(), request.constant_parameter_domain()),
                                          range(0u, request.initial().dimension()));
            return conditioning != nullptr
                     ? compose_conditioned_flow(local, previous, *conditioning, coordinated)
                     : compose_interval_flow_step(local, previous, coordinated);
        } catch (const IntegrationDetail::CompositionAccuracyExceeded& failure) {
            if (!trials.retry(failure, numerical._time_step))
                throw;
            numerical.validate();
        }
    }
}

} // namespace Ariadne
