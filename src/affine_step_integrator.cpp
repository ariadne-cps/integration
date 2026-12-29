/***************************************************************************
 *            src/affine_step_integrator.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/affine_step_integrator.cpp
 *  @brief Affine validated integration orchestration and physical completion.
 */

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "affine_step_profile.hpp"
#include "coordinated_accuracy_controller.hpp"
#include "flow_argument_coordinates.hpp"
#include "function/symbolic_function.hpp"
#include "function/taylor_function.hpp"
#include "integration/integrator.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "integration/validated_integration_request.hpp"
#include "native_parameter_step.hpp"
#include "native_interval_affine_frame.hpp"
#include "native_affine_completion.hpp"
#include "numerical_producer.hpp"
#include "sweeping_step_profile.hpp"
#include "timed_step.hpp"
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

// Map only the output. Local time and fixed parameter arguments are unchanged.
ValidatedVectorMultivariateFunctionPatch IntegrationDetail::StepOrchestration::physical_flow_patch(
    const ValidatedVectorMultivariateFunctionPatch& local,
    const PreconditionedState& previous,
    const ValidatedFunctionPatchFactory& factory) {
    return IntegrationDetail::reconstruct_native_affine_patch<FloatDP>(
        local, previous.centre(), previous.linear_map(), factory);
}


namespace {

using IntegrationDetail::physical_flow_section;

// Reconstruct each certified reach slab in the same frame and compute
// its physical tube. The caller retains ownership of the time/chart
// metadata, stationarity proof, and accuracy checks.
struct PhysicalReachSlabs {
    List<ValidatedVectorMultivariateFunctionPatch> maps;
    UpperBoxType tube;
};

PhysicalReachSlabs physical_reach_slabs(
    const ValidatedIntegrationStep& local,
    const PreconditionedState& previous,
    const ValidatedFunctionPatchFactory& factory) {
    List<ValidatedVectorMultivariateFunctionPatch> maps;
    std::optional<UpperBoxType> tube;
    for (const auto& model : local.reach_models()) {
        const auto physical = physical_flow_patch(model, previous, factory);
        const UpperBoxType box(physical.range());
        tube = tube ? hull(*tube, box) : box;
        maps.append(physical);
    }
    if (!tube)
        throw std::invalid_argument("Physical reconstruction requires a certified reach slab");
    return {std::move(maps), std::move(*tube)};
}

template<class Raw = FloatDP, class Tolerance = ExactDouble>
void check_preconditioned_arguments(const ValidatedVectorMultivariateFunction& field,
                                    const PreconditionedState& previous,
                                    const ExactBoxType& parameters,
                                    bool timed,
                                    const Tolerance& tolerance,
                                    bool external_conditioning = false) {
    const bool positive_tolerance = [&]() {
        if constexpr (std::is_same_v<Tolerance, ExactDouble>) return tolerance > 0.0_x;
        else return is_finite(tolerance) && tolerance > Raw(0u, tolerance.precision());
    }();
    const SizeType n = previous.native_centre<Raw>().size();
    const SizeType np = parameters.dimension();
    const auto& mapping = previous.normalised_mapping();
    if (n == 0u || field.result_size() != n ||
        field.argument_size() != n + (timed ? 1u + np : 0u) ||
        mapping.result_size() != n ||
        (!external_conditioning && np != 0u && mapping.argument_size() < n + np) ||
        previous.local_domain().dimension() != n ||
        previous.native_linear_map<Raw>().row_size() != n || previous.native_linear_map<Raw>().column_size() != n ||
        !positive_tolerance) {
        throw std::invalid_argument("Incompatible preconditioned equation arguments or tolerance");
    }
    const auto [native_range, precision] = IntegrationDetail::native_step_map_range<Raw>(mapping);
    (void)precision;
    // The local domain is an exact DP chart. Compare its exact endpoints
    // with the native enclosure without rounding the latter to DP.
    for (SizeType i = 0u; i != n; ++i) {
        const auto lo = native_range[i].lower_bound().raw();
        const auto hi = native_range[i].upper_bound().raw();
        if (!is_finite(lo) || !is_finite(hi) || !(lo <= hi) ||
            Dyadic(lo) < Dyadic(previous.local_domain()[i].lower_bound()) ||
            Dyadic(hi) > Dyadic(previous.local_domain()[i].upper_bound()))
            throw std::invalid_argument("Carried preconditioned map exceeds its local initial domain");
    }
    const auto domain = mapping.domain();
    for (SizeType j = 0u; !external_conditioning && j != np; ++j) {
        if (!(domain[n + j] == parameters[j])) {
            throw std::invalid_argument("Preconditioning must retain the original fixed parameter domain");
        }
    }
}

// Certify exact zero physical derivatives over a whole physical tube.
template<class Raw = FloatDP>
Vector<Bool> stationary_physical_components(
    const ValidatedVectorMultivariateFunction& field,
    const Box<Interval<UpperBound<Raw>>>& tube,
    const ValidatedIntegrationStep& step,
    const ExactBoxType* conditioning_domain = nullptr) {
    // A conditioned result exposes elapsed time only, but the clocked
    // equation still consumes elapsed time and the fixed clock/parameter
    // box. Prove stationarity on that entire physical argument enclosure.
    const auto trailing = step.has_explicit_time() || conditioning_domain != nullptr
        ? product(ExactBoxType(1u, ExactIntervalType(step.initial_time(), step.final_time())),
            conditioning_domain != nullptr ? *conditioning_domain : step.constant_parameter_domain())
        : ExactBoxType(0u);
    const auto precision = [&]() {
        if constexpr (std::is_same_v<Raw, FloatDP>) return dp;
        else return tube[0u].lower_bound().raw().precision();
    }();
    return IntegrationDetail::native_stationary_physical_components<Raw>(field, tube, trailing, precision);
}

// On the complete local initial box a stationary physical coordinate
// equals its INITIAL affine expression, not necessarily a singleton.
void restore_local_stationary_components(
    ValidatedVectorMultivariateFunctionPatch& physical,
    const Vector<Bool>& stationary,
    const PreconditionedState& previous,
    const ValidatedFunctionPatchFactory& factory) {
    IntegrationDetail::restore_native_local_stationary_components<FloatDP>(
        physical, stationary, previous.centre(), previous.linear_map(), factory);
}

// A singleton in the original physical map may be narrower than the
// local initial box. Specialize ONLY the carried transition, after the
// full local certificate and its error have been checked.
void specialize_carried_constants(
    ValidatedVectorMultivariateFunctionPatch& endpoint,
    const Vector<Bool>& stationary,
    const PreconditionedState& previous,
    const ValidatedFunctionPatchFactory& factory) {
    if (previous.has_physical_mapping())
        IntegrationDetail::specialize_native_carried_constants<FloatDP>(
            endpoint, stationary, previous.physical_mapping(), factory);
}

} // namespace

// Reach and endpoint can have different appended time/input axes.
// Preserve the original scalar map on each patch's own domain.
void IntegrationDetail::StepOrchestration::restore_carried_stationary_components(
    ValidatedVectorMultivariateFunctionPatch& patch,
    const Vector<Bool>& stationary,
    const PreconditionedState& previous) {
    if (previous.has_physical_mapping())
        IntegrationDetail::restore_native_carried_stationary_components<FloatDP>(
            patch, stationary, previous.physical_mapping());
}

namespace {

// A zero physical derivative on the complete certified tube proves that
// the corresponding original physical map is valid at every time.
// Do not infer this property from a local coordinate or a midpoint.
ValidatedIntegrationStep preserve_stationary_components(
    const Vector<Bool>& stationary,
    const ValidatedIntegrationStep& physical,
    const PreconditionedState& previous) {
    if (!previous.has_physical_mapping()) return physical;
    return IntegrationDetail::preserve_native_stationary_components<FloatDP>(
        stationary, physical, previous.physical_mapping());
}

PreconditionedState carry_interval_endpoint_in_frame(
    const ValidatedVectorMultivariateFunctionPatch& endpoint,
    const PreconditionedState& previous, const PreconditionedState& transition) {
    return IntegrationDetail::retain_native_interval_frame(IntegrationDetail::carry_native_interval_endpoint_in_frame<FloatDP>(
        endpoint, previous.normalised_mapping(), transition.centre(), transition.linear_map()));
}

PreconditionedState factor_conditioned_endpoint(
    const ValidatedVectorMultivariateFunctionPatch& endpoint,
    const ValidatedFunctionPatchFactory& factory,
    AffinePreconditioningStrategy strategy) {
    return IntegrationDetail::retain_native_interval_frame(IntegrationDetail::factor_native_conditioned_endpoint<FloatDP>(
        endpoint, factory, strategy));
}

void check_inclusion_geometry(
    const PreconditionedState& previous,
    const ExactBoxType& parameters,
    const UpperBoxType& local_bound,
    const StepSizeType& duration,
    bool external_conditioning = false) {
    const SizeType n = previous.centre().size(), np = parameters.dimension();
    const auto& mapping = previous.normalised_mapping();
    if (!(duration > StepSizeType(0u)) || n == 0u ||
        mapping.result_size() != n || (!external_conditioning && np != 0u && mapping.argument_size() < n + np) ||
        local_bound.dimension() != n ||
        !definitely(subset(previous.local_domain(), cast_exact_box(local_bound))) ||
        !definitely(subset(cast_exact_box(UpperBoxType(mapping.range())), previous.local_domain()))) {
        throw std::invalid_argument("Invalid preconditioned inclusion geometry or bound");
    }
    const auto domain = mapping.domain();
    for (SizeType j = 0u; j != np; ++j) {
        if (!(domain[n + j] == parameters[j])) {
            throw std::invalid_argument("Inclusion fixed parameter domain changed");
        }
    }
}

// An optional stationarity proof must use the ORIGINAL physical
// multifunction, including all admissible input values. If an outer
// tube overshoots the field domain, retain the original certificate.
Vector<Bool> stationary_inclusion_components(
    const ValidatedBoxMultifunctionInterface& field,
    const UpperBoxType& tube,
    const ValidatedIntegrationStep&) {
    Vector<Bool> stationary(tube.dimension(), false);
    const auto box = cast_exact_box(tube);
    if (!definitely(subset(box, field.domain()))) {
        return stationary;
    }
    const auto ranges = field.evaluate(UpperBoxType(box));
    if (ranges.dimension() != tube.dimension()) {
        throw std::invalid_argument("Invalid multifunction result dimension");
    }
    for (SizeType i = 0u; i != tube.dimension(); ++i) {
        stationary[i] = definitely(subset(ranges[i], ExactIntervalType(0, 0)));
    }
    return stationary;
}

Vector<Bool> stationary_inclusion_components(
    const ValidatedTimedBoxMultifunctionInterface& field,
    const UpperBoxType& tube,
    const ValidatedIntegrationStep& step) {
    Vector<Bool> stationary(tube.dimension(), false);
    const auto box = cast_exact_box(tube);
    const ExactIntervalType time(step.initial_time(), step.final_time());
    const auto parameters = step.constant_parameter_domain();
    if (!definitely(subset(box, field.domain())) ||
        !definitely(subset(time, field.time_domain())) ||
        !definitely(subset(parameters, field.parameter_domain()))) {
        return stationary;
    }
    const auto ranges = field.evaluate(UpperBoxType(box), UpperIntervalType(time),
                                       UpperBoxType(parameters));
    if (ranges.dimension() != tube.dimension()) {
        throw std::invalid_argument("Invalid timed multifunction result dimension");
    }
    for (SizeType i = 0u; i != tube.dimension(); ++i) {
        stationary[i] = definitely(subset(ranges[i], ExactIntervalType(0, 0)));
    }
    return stationary;
}

//! \brief Carry the certified physical symbolic endpoint in a newly chosen frame.
//! \details The transition contributes only its centre and orientation. Its
//! normalized mapping is not the accepted carried enclosure. All branches
//! retain the physical result and its native symbolic continuation.
PreconditionedFlowStep assemble_symbolic_preconditioned_flow(
    ValidatedIntegrationStep physical, const PreconditionedState& transition) {
    const auto& symbolic = physical.symbolic_continuation();
    if (symbolic == nullptr) {
        throw std::logic_error("Symbolic affine assembly requires a retained continuation");
    }
    PreconditionedState next(transition.centre(), transition.linear_map(), symbolic->evolve_model());
    return PreconditionedFlowStep{std::move(physical), std::move(next)};
}

template<class Field>
PreconditionedFlowStep finish_preconditioned_inclusion(
    const IntegratorInterface& integrator,
    const Field& field,
    const ValidatedIntegrationStep& local,
    const PreconditionedState& previous,
    AffinePreconditioningStrategy strategy,
    const StepSizeType& initial_time,
    const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated = nullptr) {
    if (!local.has_reach_models() || !local.has_evolve_model() || !local.reach_time_index()) {
        throw std::invalid_argument("Carried preconditioning requires structured inclusion certificates");
    }
    const auto& factory = integrator.function_factory();
    const auto& old = previous.normalised_mapping();
    const auto parameters = local.constant_parameter_domain();
    const auto reconstructed = physical_reach_slabs(local, previous, factory);
    const auto& raw_reaches = reconstructed.maps;
    const auto stationary = stationary_inclusion_components(field, reconstructed.tube, local);
    if (previous.symbolic_mapping() != nullptr) {
        if (coordinated != nullptr)
            coordinated->inspect_local(local);
        // Use the common symbolic composition with or without error targets.
        IntegrationDetail::CoordinatedAffineAccuracyStepRecord unused;
        const auto symbolic = std::make_shared<const SymbolicTaylorFlowStep>(
            IntegrationDetail::CoordinatedSymbolicComposition::compose_affine(
                local, previous,
                coordinated != nullptr ? coordinated->configuration.targets : CoordinatedAccuracyTargets{},
                coordinated != nullptr ? coordinated->attempt.affine_record.emplace() : unused,
                coordinated != nullptr ? coordinated->history.suggestions : IntegrationDetail::CoordinatedThresholdSuggestions{},
                conditioning, true));
        auto physical = retain_symbolic_continuation(symbolic);
        // Choose the next orientation from the fresh local transition;
        // never use its independently rounded patch as the carried state.
        auto endpoint = physical_flow_patch(local.evolve_model(), previous, factory);
        restore_local_stationary_components(endpoint, stationary, previous, factory);
        specialize_carried_constants(endpoint, stationary, previous, factory);
        const auto transition = factor_conditioned_endpoint(endpoint, factory, strategy);
        return assemble_symbolic_preconditioned_flow(std::move(physical), transition);
    }
    if (coordinated != nullptr)
        coordinated->inspect_local(local);
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    std::optional<UpperBoxType> tube;
    for (const auto& raw: raw_reaches) {
        auto physical_local = raw;
        restore_local_stationary_components(physical_local, stationary, previous, factory);
        const auto reach = compose_interval_inclusion_branch(
            physical_local, local.reach_models()[reaches.size()], old, parameters,
            local.reach_time_index(), conditioning, coordinated, &previous);
        const UpperBoxType box(reach.range());
        tube = tube ? hull(*tube, box) : box;
        reaches.append(reach);
    }
    auto endpoint = physical_flow_patch(local.evolve_model(), previous, factory);
    restore_local_stationary_components(endpoint, stationary, previous, factory);
    const auto arguments = IntegrationDetail::carried_flow_arguments(old, endpoint.domain(), parameters, std::nullopt, conditioning);
    auto physical_endpoint = compose_interval_inclusion_branch(
        endpoint, local.evolve_model(), old, parameters, std::nullopt, conditioning, coordinated, &previous);

    // The local proof also applies to the actual carried initial states.
    // A narrower composed tube may certify additional stationary rows.
    auto carried_stationary = stationary_inclusion_components(field, *tube, local);
    for (SizeType i = 0u; i != stationary.size(); ++i) {
        carried_stationary[i] = carried_stationary[i] || stationary[i];
    }
    restore_carried_stationary_components(physical_endpoint, carried_stationary, previous);
    List<ValidatedVectorMultivariateFunctionPatch> restored_reaches;
    tube.reset();
    for (const auto& model: reaches) {
        auto reach = model;
        restore_carried_stationary_components(reach, carried_stationary, previous);
        const UpperBoxType box(reach.range());
        tube = tube ? hull(*tube, box) : box;
        restored_reaches.append(reach);
    }

    // Only the full local proof may specialize the fresh transition.
    // A structurally constant carried row must not become a free axis.
    auto carried_endpoint = endpoint;
    specialize_carried_constants(carried_endpoint, stationary, previous, factory);
    const auto transition = factor_conditioned_endpoint(carried_endpoint, factory, strategy);
    auto next = [&]() {
        if (coordinated != nullptr) {
            return carry_interval_endpoint_in_frame(physical_endpoint, previous, transition);
        }
        ValidatedVectorMultivariateFunctionPatch next_mapping(compose(transition.normalised_mapping(), arguments));
        return PreconditionedState(transition.centre(), transition.linear_map(),
                                   cast_exact_box(widen(next_mapping.range())), next_mapping, physical_endpoint);
    }();
    ValidatedIntegrationStep physical(local.time_step(), *tube,
                                      UpperBoxType(physical_endpoint.range()), {}, std::move(restored_reaches), physical_endpoint,
                                      initial_time, old.argument_size(), conditioning ? false : local.has_explicit_time(),
                                      conditioning ? ExactBoxType(0u) : parameters,
                                      local.reach_time_offset() + initial_time - local.initial_time());
    return PreconditionedFlowStep{std::move(physical), std::move(next)};
}

// Count native backend failures separately from physical reconstruction failures.
PreconditionedFlowStep finish_preconditioned_flow(
    const IntegratorInterface& integrator,
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationStep& local,
    const PreconditionedState& previous,
    AffinePreconditioningStrategy strategy,
    const ExactDouble& tolerance,
    const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr,
    AffineEndpointEvaluation endpoint_evaluation = AffineEndpointEvaluation::NATIVE_ENDPOINT,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated = nullptr) {
    using IntegrationDetail::AffineProfileStage;
    using IntegrationDetail::AffineProfileTimer;
    AffineProfileTimer affine_phase(AffineProfileStage::Reconstruction);
    const auto& factory = integrator.function_factory();
    if (!local.has_reach_models() || !local.has_evolve_model() || !local.reach_time_index()) {
        throw std::invalid_argument("Preconditioned equation step requires structured local certificates");
    }
    if (coordinated != nullptr) {
        coordinated->inspect_local(local);
    }
    // A controlled branch is certified on the actual symbolic physical
    // output by compose_affine below, including mapped native radii and
    // reconstruction arithmetic. The intermediate physical patch is
    // still validated and used for geometry, but its independent legacy
    // radius limit must not preempt the coordinated certificate.
    const bool controlled_reach = coordinated != nullptr && coordinated->configuration.targets.reach.has_value();
    const bool controlled_endpoint = coordinated != nullptr && coordinated->configuration.targets.endpoint.has_value();
    const auto reconstructed = physical_reach_slabs(local, previous, factory);
    const auto& raw_reaches = reconstructed.maps;
    const auto stationary = stationary_physical_components(field, reconstructed.tube, local);
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    std::optional<UpperBoxType> tube;
    for (const auto& raw: raw_reaches) {
        auto physical = raw;
        restore_local_stationary_components(physical, stationary, previous, factory);
        if (!controlled_reach && !definitely(physical.error() <= tolerance)) {
            IntegrationDetail::record_affine_profile_event(IntegrationDetail::AffineProfileEvent::PhysicalReachRejected);
            throw FlowTimeStepException("Preconditioned local reach exceeds physical error tolerance");
        }
        const UpperBoxType box(physical.range());
        tube = tube.has_value() ? hull(*tube, box) : box;
        reaches.append(physical);
    }
    auto endpoint = [&]() -> ValidatedVectorMultivariateFunctionPatch {
        if (endpoint_evaluation == AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION) {
            // This branch is explicitly enabled only for single-flow
            // solvers whose endpoint is already defined by this section.
            // Never replace an independently certified endpoint of another
            // backend, or compose the space-time map before evaluating h.
            if (conditioning != nullptr || local.has_explicit_time() ||
                local.constant_parameter_domain().dimension() != 0u ||
                reaches.size() != 1u) {
                throw std::invalid_argument("Physical flow section requires an autonomous single-flow certificate");
            }
            const auto time_index = local.reach_time_index().value();
            const auto time = local.final_time() - local.reach_time_offset();
            return physical_flow_section(reaches[0u], time_index, time, local.evolve_model().domain());
        }
        auto physical_endpoint = physical_flow_patch(local.evolve_model(), previous, factory);
        restore_local_stationary_components(physical_endpoint, stationary, previous, factory);
        return physical_endpoint;
    }();
    if (!controlled_endpoint && !definitely(endpoint.error() <= tolerance)) {
        IntegrationDetail::record_affine_profile_event(IntegrationDetail::AffineProfileEvent::PhysicalEndpointRejected);
        throw FlowTimeStepException("Preconditioned local endpoint exceeds physical error tolerance");
    }
    const auto factor_transition = [&]() {
        auto carried_endpoint = endpoint;
        specialize_carried_constants(carried_endpoint, stationary, previous, factory);
        return factor_conditioned_endpoint(carried_endpoint, factory, strategy);
    };
    if (previous.symbolic_mapping() != nullptr) {
        affine_phase.switch_to(AffineProfileStage::Composition);
        auto symbolic = std::make_shared<const SymbolicTaylorFlowStep>(
            coordinated != nullptr
                ? IntegrationDetail::CoordinatedSymbolicComposition::compose_affine(
                      local, previous, coordinated->configuration.targets,
                      coordinated->attempt.affine_record.emplace(), coordinated->history.suggestions, conditioning)
                : compose_affine_symbolic_flow_step(local, previous, endpoint_evaluation, conditioning));
        auto physical = retain_symbolic_continuation(symbolic);
        affine_phase.switch_to(AffineProfileStage::Transition);
        const auto transition = factor_transition();
        return assemble_symbolic_preconditioned_flow(std::move(physical), transition);
    }

    const auto parameters = local.constant_parameter_domain();
    const ValidatedIntegrationStep physical_local(
        local.time_step(), *tube, UpperBoxType(endpoint.range()), {},
        std::move(reaches), endpoint, local.initial_time(), local.reach_time_index(),
        local.has_explicit_time(), parameters, local.reach_time_offset());
    affine_phase.switch_to(AffineProfileStage::Composition);
    auto physical = conditioning
                      ? compose_conditioned_flow(physical_local, previous.normalised_mapping(), *conditioning,
                                                 coordinated, &previous, &local)
                      : compose_interval_flow_step(physical_local, previous.normalised_mapping(),
                                                   coordinated, &previous, &local);
    // The full local certificate also covers every correlated choice of
    // external conditioning arguments. Do not evaluate the clocked field
    // using the output's elapsed-time-only metadata.
    const auto carried_stationary = conditioning ? stationary
                                                 : stationary_physical_components(field, physical.reach(), physical);
    physical = preserve_stationary_components(carried_stationary, physical, previous);

    // Factor the fresh local transition before carrying the old map.
    // The local endpoint's argument domain is [old local state, parameters].
    affine_phase.switch_to(AffineProfileStage::Transition);
    const auto transition = factor_transition();
    if (controlled_endpoint) {
        auto next = carry_interval_endpoint_in_frame(physical.evolve_model(), previous, transition);
        return PreconditionedFlowStep{std::move(physical), std::move(next)};
    }
    const auto arguments = IntegrationDetail::carried_flow_arguments(
        previous.normalised_mapping(), transition.normalised_mapping().domain(),
        parameters, std::nullopt, conditioning);
    auto next_mapping = ValidatedVectorMultivariateFunctionPatch(
        compose(transition.normalised_mapping(), arguments));
    auto next_domain = cast_exact_box(widen(next_mapping.range()));
    PreconditionedState next(transition.centre(), transition.linear_map(),
                             std::move(next_domain), std::move(next_mapping), physical.evolve_model());
    return PreconditionedFlowStep{std::move(physical), std::move(next)};
}

PreconditionedFlowStep native_preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedState& previous,
    const Suggestion<StepSizeType>& maximum_step,
    AffinePreconditioningStrategy strategy,
    const ExactDouble& physical_maximum_error,
    const StepSizeType& initial_time,
    const MinimumStepSize& minimum_step,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated = nullptr,
    bool adaptive = true) {
    using IntegrationDetail::AffineProfileStage;
    using IntegrationDetail::AffineProfileTimer;
    AffineProfileTimer preparation(AffineProfileStage::FieldPreparation);
    check_preconditioned_arguments(field, previous, ExactBoxType(0u), false, physical_maximum_error);
    auto duration = maximum_step.suggestion();
    const StepSizeType minimum(minimum_step.value());
    if (!(duration > StepSizeType(0u)) || !(minimum > StepSizeType(0u))) {
        throw std::invalid_argument("Preconditioned adaptive duration and minimum must be positive");
    }
    const auto transformed = precondition_vector_field(field, previous.centre(), previous.linear_map());
    preparation.stop();
    for (;;) {
        StepSizeType attempted = duration;
        try {
            const auto local = [&] {
                AffineProfileTimer local_attempt(AffineProfileStage::LocalAttempt);
                const IntegrationDetail::ScopedSweepingStage sweeping(IntegrationDetail::SweepingStage::LocalFlow);
                const auto* graded = dynamic_cast<const GradedTaylorSeriesIntegrator*>(&integrator);
                if (graded != nullptr &&
                    graded->affine_evaluation() == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE) {
                    if (graded->correction() != GradedTaylorSeriesCorrection::SERIES ||
                        graded->candidate_construction() != GradedTaylorSeriesCandidate::DIRECT) {
                        throw std::invalid_argument("Native coordinated original Procedure requires direct SERIES");
                    }
                    const auto bounded = graded->affine_bounder().compute(
                        transformed, previous.local_domain(), suggest(duration));
                    if (!(bounded.first > StepSizeType(0u)) || bounded.first > duration) {
                        throw FlowBoundsException("Invalid native affine flow bound duration");
                    }
                    if (!adaptive && bounded.first != duration) {
                        throw FlowTimeStepException("Could not certify the prescribed native affine duration");
                    }
                    attempted = bounded.first;
                    const UpperBoxType physical_bound(affine_physical_state_box(
                        cast_exact_box(bounded.second), previous.centre(), previous.linear_map(),
                        graded->function_factory()));
                    return graded->original_affine_series_step(field, previous, attempted, bounded.second,
                                                               physical_bound, initial_time, false, ExactBoxType(0u));
                }
                return integrator.step(ValidatedIntegrationRequest(
                    transformed, previous.local_domain(), suggest(duration), initial_time));
            }();
            IntegrationDetail::validate_local_step_metadata(
                local, initial_time, duration, IntegrationDetail::LocalDurationContract::AtMost,
                false, ExactBoxType(0u), "Preconditioned backend returned inconsistent step metadata");
            attempted = local.time_step();
            if (!(attempted > StepSizeType(0u)) || (!adaptive && attempted != duration)) {
                throw FlowTimeStepException("Preconditioned backend did not certify the requested duration");
            }
            return finish_preconditioned_flow(integrator, field, local, previous, strategy, physical_maximum_error,
                                              nullptr, AffineEndpointEvaluation::NATIVE_ENDPOINT, coordinated);
        } catch (const FlowTimeStepException&) {
            duration = hlf(attempted);
            if (!adaptive || !(duration > StepSizeType(0u)) || duration < minimum) {
                throw;
            }
            IntegrationDetail::record_affine_profile_event(IntegrationDetail::AffineProfileEvent::AffineAutonomousRetry);
        }
    }
}

} // namespace

PreconditionedFlowStep preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedState& previous,
    const Suggestion<StepSizeType>& maximum_step,
    AffinePreconditioningStrategy strategy,
    const ExactDouble& physical_maximum_error,
    const StepSizeType& initial_time,
    const MinimumStepSize& minimum_step) {
    return native_preconditioned_flow_step(integrator, field, previous, maximum_step, strategy,
                                           physical_maximum_error, initial_time, minimum_step);
}

namespace {

PreconditionedFlowStep timed_preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const BounderInterface& bounder,
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedState& previous,
    const StepSizeType& initial_time,
    const StepSizeType& duration,
    const ExactBoxType& constant_parameters,
    AffinePreconditioningStrategy strategy,
    const ExactDouble& physical_maximum_error,
    bool adaptive, const MinimumStepSize& minimum_step,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated = nullptr,
    const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr) {
    const auto equation = IntegrationDetail::timed_equation_field(field, previous.centre().size(), constant_parameters.dimension());
    if (conditioning == nullptr) {
        check_preconditioned_arguments(equation, previous, constant_parameters, true, physical_maximum_error);
    }
    if (!(duration > StepSizeType(0u))) {
        throw std::invalid_argument("Preconditioned timed duration must be positive");
    }
    const auto transformed = precondition_vector_field(equation, previous.centre(), previous.linear_map());
    return IntegrationDetail::certify_timed_step(bounder, transformed, previous.local_domain(), initial_time, constant_parameters,
                              duration, adaptive, minimum_step, [&](const StepSizeType& accepted, const UpperBoxType& bound) {
                                  const auto local = IntegrationDetail::profile_timed_native_attempt([&] {
                                      const auto* graded = dynamic_cast<const GradedTaylorSeriesIntegrator*>(&integrator);
                                      if (graded != nullptr &&
                                          graded->affine_evaluation() == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE) {
                                          if (graded->correction() != GradedTaylorSeriesCorrection::SERIES ||
                                              graded->candidate_construction() != GradedTaylorSeriesCandidate::DIRECT) {
                                              throw std::invalid_argument("Timed original Procedure requires direct SERIES");
                                          }
                                          IntegrationDetail::AffineProfileTimer local_attempt(IntegrationDetail::AffineProfileStage::LocalAttempt);
                                          const IntegrationDetail::ScopedSweepingStage sweeping(IntegrationDetail::SweepingStage::LocalFlow);
                                          const UpperBoxType physical_bound(affine_physical_state_box(
                                              cast_exact_box(bound), previous.centre(), previous.linear_map(),
                                              graded->function_factory()));
                                          return graded->original_affine_series_step(
                                              equation, previous, accepted, bound, physical_bound,
                                              initial_time, true, constant_parameters);
                                      }
                                      return integrator.step(IntegrationDetail::CertifiedFlowBoundAccess::fixed(
                                          ValidatedIntegrationRequest(transformed, previous.local_domain(), initial_time,
                                              suggest(accepted), constant_parameters), bound));
                                  });
                                  IntegrationDetail::validate_local_step_metadata(
                                      local, initial_time, accepted, IntegrationDetail::LocalDurationContract::Exact,
                                      true, constant_parameters, "Preconditioned backend returned inconsistent timed metadata");
                                  return finish_preconditioned_flow(integrator, equation, local, previous, strategy, physical_maximum_error,
                                                                    conditioning, AffineEndpointEvaluation::NATIVE_ENDPOINT, coordinated);
                              });
}

} // namespace

PreconditionedFlowStep preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const BounderInterface& bounder,
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedState& previous,
    const StepSizeType& initial_time,
    const StepSizeType& duration,
    const ExactBoxType& constant_parameters,
    AffinePreconditioningStrategy strategy,
    const ExactDouble& physical_maximum_error) {
    return timed_preconditioned_flow_step(integrator, bounder, field, previous, initial_time,
                                          duration, constant_parameters, strategy, physical_maximum_error,
                                          false, DEFAULT_MINIMUM_STEP_SIZE);
}

namespace {

PreconditionedFlowStep conditioned_preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const BounderInterface& bounder,
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedState& previous,
    const ValidatedScalarMultivariateFunctionPatch& initial_clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    const Suggestion<StepSizeType>& maximum_step,
    AffinePreconditioningStrategy strategy,
    const ExactDouble& physical_maximum_error,
    const MinimumStepSize& minimum_step,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated) {
    const SizeType n = previous.centre().size();
    if (!(initial_clock.domain() == previous.parameter_domain()) ||
        !(parameters.domain() == previous.parameter_domain())) {
        throw std::invalid_argument("Incompatible external clock or parameter maps");
    }
    const auto clocked = conditioned_equation_field(field, n, parameters.result_size());
    const auto [conditioning, conditioning_domain] = prepare_conditioning(
        initial_clock, parameters, previous.symbolic_mapping() != nullptr);
    const auto& mapping = previous.normalised_mapping();
    if (n == 0u || mapping.result_size() != n ||
        previous.local_domain().dimension() != n ||
        previous.linear_map().row_size() != n || previous.linear_map().column_size() != n ||
        !definitely(subset(cast_exact_box(UpperBoxType(mapping.range())), previous.local_domain())) ||
        conditioning_domain.is_empty() || !conditioning_domain.is_bounded() ||
        !(physical_maximum_error > 0.0_x)) {
        throw std::invalid_argument("Invalid preconditioned geometry or conditioning domain");
    }
    if (coordinated != nullptr) {
        // The numerical clock is elapsed time; initial absolute time and
        // model parameters are local axes composed with their carried maps.
        return timed_preconditioned_flow_step(integrator, bounder, clocked, previous,
                                              StepSizeType(0u), maximum_step.suggestion(), conditioning_domain,
                                              strategy, physical_maximum_error, true, minimum_step,
                                              coordinated, &conditioning);
    }
    const auto transformed = precondition_vector_field(clocked, previous.centre(), previous.linear_map());
    auto duration = maximum_step.suggestion();
    const StepSizeType minimum(minimum_step.value());
    if (!(duration > StepSizeType(0u)) || !(minimum > StepSizeType(0u))) {
        throw std::invalid_argument("Preconditioned adaptive duration and minimum must be positive");
    }
    for (;;) {
        StepSizeType attempted = duration;
        try {
            const auto bounded = bounder.compute(transformed, previous.local_domain(),
                                                 StepSizeType(0u), conditioning_domain, suggest(duration));
            attempted = min(duration, bounded.first);
            if (!(attempted > StepSizeType(0u))) {
                throw std::invalid_argument("Conditioned bounder returned a nonpositive duration");
            }
            const auto local = integrator.step(IntegrationDetail::CertifiedFlowBoundAccess::fixed(
                ValidatedIntegrationRequest(transformed, previous.local_domain(), StepSizeType(0u),
                    suggest(attempted), conditioning_domain), bounded.second));
            IntegrationDetail::validate_local_step_metadata(
                local, StepSizeType(0u), attempted, IntegrationDetail::LocalDurationContract::Exact,
                true, conditioning_domain, "Preconditioned backend returned inconsistent conditioned metadata");
            return finish_preconditioned_flow(integrator, clocked, local, previous,
                                              strategy, physical_maximum_error, &conditioning);
        } catch (const FlowTimeStepException&) {
            duration = hlf(attempted);
            if (duration < minimum) {
                throw;
            }
        }
    }
}

} // namespace

PreconditionedFlowStep preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const BounderInterface& bounder,
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedState& previous,
    const ValidatedScalarMultivariateFunctionPatch& initial_clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    const Suggestion<StepSizeType>& maximum_step,
    AffinePreconditioningStrategy strategy,
    const ExactDouble& physical_maximum_error,
    const MinimumStepSize& minimum_step) {
    return conditioned_preconditioned_flow_step(integrator, bounder, field, previous, initial_clock,
                                                parameters, maximum_step, strategy, physical_maximum_error,
                                                minimum_step, nullptr);
}

PreconditionedFlowStep preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const ValidatedBoxMultifunctionInterface& field,
    const PreconditionedState& previous,
    const StepSizeType& duration,
    const UpperBoxType& local_bound,
    AffinePreconditioningStrategy strategy,
    const StepSizeType& initial_time) {
    check_inclusion_geometry(previous, ExactBoxType(0u), local_bound, duration);
    const PreconditionedBoxMultifunction transformed(field, previous.centre(),
                                                     previous.linear_map(), cast_exact_box(local_bound));
    // The autonomous request starts its numerical clock at zero.
    const auto local = integrator.step(ValidatedIntegrationRequest(
        std::cref(static_cast<const ValidatedBoxMultifunctionInterface&>(transformed)),
        previous.local_domain(), duration, local_bound));
    IntegrationDetail::validate_local_step_metadata(
        local, StepSizeType(0u), duration, IntegrationDetail::LocalDurationContract::Exact,
        false, ExactBoxType(0u), "Inconsistent autonomous inclusion certificate metadata");
    return finish_preconditioned_inclusion(integrator, field, local, previous, strategy, initial_time);
}

PreconditionedFlowStep preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const ValidatedTimedBoxMultifunctionInterface& field,
    const PreconditionedState& previous,
    const StepSizeType& initial_time,
    const StepSizeType& duration,
    const ExactBoxType& constant_parameters,
    const UpperBoxType& local_bound,
    AffinePreconditioningStrategy strategy) {
    check_inclusion_geometry(previous, constant_parameters, local_bound, duration);
    const PreconditionedTimedBoxMultifunction transformed(field, previous.centre(),
                                                          previous.linear_map(), cast_exact_box(local_bound));
    const auto local = integrator.step(ValidatedIntegrationRequest(
        std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(transformed)),
        previous.local_domain(), initial_time, duration, constant_parameters, local_bound));
    IntegrationDetail::validate_local_step_metadata(
        local, initial_time, duration, IntegrationDetail::LocalDurationContract::Exact,
        true, constant_parameters, "Inconsistent timed inclusion certificate metadata");
    return finish_preconditioned_inclusion(integrator, field, local, previous, strategy, initial_time);
}

PreconditionedFlowStep preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const ValidatedTimedBoxMultifunctionInterface& field,
    const PreconditionedState& previous,
    const ValidatedScalarMultivariateFunctionPatch& initial_clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    const StepSizeType& duration,
    const UpperBoxType& local_bound,
    AffinePreconditioningStrategy strategy) {
    if (!(initial_clock.domain() == previous.parameter_domain()) ||
        !(parameters.domain() == previous.parameter_domain()) ||
        parameters.result_size() != field.parameter_domain().dimension()) {
        throw std::invalid_argument("Incompatible external inclusion clock or parameter maps");
    }
    check_inclusion_geometry(previous, ExactBoxType(0u), local_bound, duration, true);
    const auto [conditioning, conditioning_domain] = prepare_conditioning(initial_clock, parameters, false);
    const ClockedTimedInclusion clocked(field, conditioning_domain, duration);
    const PreconditionedTimedBoxMultifunction transformed(clocked, previous.centre(),
                                                          previous.linear_map(), cast_exact_box(local_bound));
    const auto local = integrator.step(ValidatedIntegrationRequest(
        std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(transformed)),
        previous.local_domain(), StepSizeType(0u), duration, conditioning_domain, local_bound));
    IntegrationDetail::validate_local_step_metadata(
        local, StepSizeType(0u), duration, IntegrationDetail::LocalDurationContract::Exact,
        true, conditioning_domain, "Inconsistent conditioned inclusion certificate metadata");
    return finish_preconditioned_inclusion(integrator, clocked, local, previous,
                                           strategy, StepSizeType(0u), &conditioning);
}

PreconditionedFlowStep IntegratorBase::_affine_autonomous_step(
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedState& previous,
    const Suggestion<StepSizeType>& maximum_step,
    AffinePreconditioningStrategy strategy, const ExactDouble& physical_error,
    const StepSizeType& initial_time, const MinimumStepSize& minimum_step) const {
    if (this->affine_bounding_coordinates() == AffineBoundingCoordinates::PHYSICAL ||
        this->affine_endpoint_evaluation() == AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION) {
        return this->_explicit_affine_autonomous_step(field, previous, maximum_step,
                                                      strategy, physical_error, initial_time, minimum_step);
    }
    return preconditioned_flow_step(*this, field, previous, maximum_step,
                                    strategy, physical_error, initial_time, minimum_step);
}

ValidatedIntegrationStep IntegratorBase::_affine_bounded_local_step(
    const ValidatedVectorMultivariateFunction&,
    const ValidatedVectorMultivariateFunction& transformed,
    const PreconditionedState& previous,
    const StepSizeType& duration, const UpperBoxType& local_bound,
    const UpperBoxType&, const ExactDouble&, const StepSizeType& initial_time) const {
    return this->_unconditioned_step(ValidatedIntegrationRequest(
        transformed, previous.local_domain(), duration, local_bound, initial_time));
}

PreconditionedFlowStep IntegratorBase::_explicit_affine_autonomous_step(
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedState& previous,
    const Suggestion<StepSizeType>& maximum_step,
    AffinePreconditioningStrategy strategy, const ExactDouble& physical_error,
    const StepSizeType& initial_time, const MinimumStepSize& minimum_step) const {
    using IntegrationDetail::AffineProfileStage;
    using IntegrationDetail::AffineProfileTimer;
    AffineProfileTimer preparation(AffineProfileStage::FieldPreparation);
    check_preconditioned_arguments(field, previous, ExactBoxType(0u), false, physical_error);
    const auto cap = maximum_step.suggestion();
    const StepSizeType minimum(minimum_step.value());
    if (!(cap > StepSizeType(0u)) || !(minimum > StepSizeType(0u))) {
        throw std::invalid_argument("Invalid explicit affine duration");
    }
    const auto& factory = this->function_factory();
    const auto transformed = precondition_vector_field(field, previous.centre(), previous.linear_map());
    preparation.switch_to(AffineProfileStage::Bounds);
    StepSizeType h;
    UpperBoxType physical_bound, local_bound;
    if (this->affine_bounding_coordinates() == AffineBoundingCoordinates::PHYSICAL) {
        // Bound the entire affine initial box, not merely the narrower
        // physical image of the accumulated carried parameterization.
        const auto initial = affine_physical_state_box(previous.local_domain(),
                                                       previous.centre(), previous.linear_map(), factory);
        make_lpair(h, physical_bound) = this->affine_bounder().compute(field, initial, maximum_step);
        local_bound = precondition_state_box(physical_bound, previous.centre(), previous.linear_map());
    } else {
        make_lpair(h, local_bound) = this->affine_bounder().compute(transformed, previous.local_domain(), maximum_step);
        physical_bound = UpperBoxType(affine_physical_state_box(cast_exact_box(local_bound),
                                                                previous.centre(), previous.linear_map(), factory));
    }
    if (!(h > StepSizeType(0u)) || h > cap ||
        !definitely(subset(previous.local_domain(), cast_exact_box(local_bound)))) {
        throw FlowBoundsException("Invalid explicit affine flow bound");
    }

    preparation.stop();

    // Match the existing graded/native reduction sequence and retain the
    // original bound for all smaller trials. Both numeric and physical
    // tolerances still apply; no certificate is accepted implicitly.
    StepSizeType previous_h = h * 1.5_dy;
    for (unsigned attempt = 0u; attempt != 64u; ++attempt) {
        try {
            const auto local = [&] {
                AffineProfileTimer local_attempt(AffineProfileStage::LocalAttempt);
                const IntegrationDetail::ScopedSweepingStage sweeping(IntegrationDetail::SweepingStage::LocalFlow);
                return this->_affine_bounded_local_step(field, transformed,
                                                        previous, h, local_bound, physical_bound, physical_error, initial_time);
            }();
            IntegrationDetail::validate_local_step_metadata(
                local, initial_time, h, IntegrationDetail::LocalDurationContract::Exact,
                false, ExactBoxType(0u), "Explicit affine kernel returned inconsistent time metadata");
            return finish_preconditioned_flow(*this, field, local, previous, strategy, physical_error,
                                              nullptr, this->affine_endpoint_evaluation());
        } catch (const FlowTimeStepException&) {
            const StepSizeType smaller(FloatDP(hlf(previous_h), FloatDP::ROUND_DOWNWARD, dp));
            if (attempt == 63u || !(smaller > StepSizeType(0u)) || !(smaller < h) || smaller < minimum) {
                throw;
            }
            previous_h = h;
            h = smaller;
        }
    }
    throw FlowTimeStepException("Explicit affine retry limit");
}

namespace {

// A physical bound proposes a local box, but does not certify the
// enlarged affine initial set. Independently prove a strict enclosure
// of all trajectories from that local box of initial values. Use the
// same box extension that the inclusion solver will receive.
void certify_affine_inclusion_bound(const PreconditionedState& state,
                                    const StepSizeType& duration, const UpperBoxType& bound, const UpperBoxType& velocities) {
    const SizeType n = state.local_domain().dimension();
    const auto exact_bound = cast_exact_box(bound);
    const auto exact_velocities = cast_exact_box(velocities);
    if (bound.dimension() != n || velocities.dimension() != n ||
        exact_bound.is_empty() || !exact_bound.is_bounded() ||
        exact_velocities.is_empty() || !exact_velocities.is_bounded()) {
        throw FlowBoundsException("Invalid affine inclusion bound or velocity enclosure");
    }
    const UpperIntervalType time(0u, duration);
    const UpperBoxType tube(n, [&](SizeType i) {
        return UpperIntervalType(state.local_domain()[i]) + time * velocities[i];
    });
    if (!definitely(inside(tube, exact_bound))) {
        throw FlowBoundsException("Could not certify the widened affine inclusion initial box");
    }
}

} // namespace

namespace {

using PreparedPhysicalFreshMaps = IntegrationDetail::TypedPreparedPhysicalFreshMaps<FloatDP>;

std::optional<PreparedPhysicalFreshMaps> prepared_physical_fresh_maps(
    const IntegrationDetail::NativeParameterFreshEvidence& fresh, const PreconditionedState& frame,
    const ValidatedFunctionPatchFactory& factory, const Vector<Bool>* stationary,
    const std::optional<StepSizeType>& section_time = std::nullopt) {
    return IntegrationDetail::prepare_native_affine_fresh_maps<FloatDP>(
        fresh, frame.centre(), frame.linear_map(), factory, stationary, section_time);
}

} // namespace

std::optional<IntegrationDetail::NativeParameterErrorEnvelope> IntegrationDetail::prepared_affine_fresh_errors(
    const NativeParameterFreshEvidence& fresh, const PreconditionedState& frame,
    const ValidatedFunctionPatchFactory& factory, const Vector<Bool>* stationary) {
    const auto physical = prepared_physical_fresh_maps(fresh, frame, factory, stationary);
    return physical ? native_additive_error_envelope(physical->points, physical->correction) : std::nullopt;
}

template<class Raw>
ValidatedIntegrationStep IntegratorBase::_affine_step_native(
    const ValidatedIntegrationRequest& request, const SymbolicRemainderPolicy* symbolic_policy,
    IntegrationDetail::PreparedAccuracyCandidate<Raw>* coordinated, const Raw* native_limit) const {
    using namespace IntegrationDetail;
    using NativeMapping = typename TypedNativeParameterFreshEvidence<Raw>::Model;
    constexpr bool mp = std::is_same_v<Raw, FloatMP>;
    const auto precision = [&]() {
        if constexpr (mp) {
            if (native_limit == nullptr)
                throw std::invalid_argument("Native MP affine step requires a native tolerance");
            return native_limit->precision();
        } else {
            return dp;
        }
    }();
    this->_validate_affine_request(request);
    if (_qualify_numerical_producer || mp) {
        if ((coordinated != nullptr && !coordinated->supports_prepared_local_only() &&
             !(coordinated->supports_prepared_composition() &&
               (symbolic_policy != nullptr || request.has_initial_mapping()))) ||
            request.field_as<ValidatedVectorMultivariateFunction>() == nullptr) {
            throw std::invalid_argument("Unsupported prepared affine equation or controller configuration");
        }
    }
    if (coordinated != nullptr) {
        const auto* graded = dynamic_cast<const GradedTaylorSeriesIntegrator*>(this);
        if ((request.field_as<ValidatedVectorMultivariateFunction>() == nullptr &&
             dynamic_cast<const TaylorMultifunctionIntegrator*>(this) == nullptr &&
             dynamic_cast<const SelectedParametricMultifunctionIntegrator*>(this) == nullptr) ||
            affine_bounding_coordinates() != AffineBoundingCoordinates::NATIVE ||
            affine_endpoint_evaluation() != AffineEndpointEvaluation::NATIVE_ENDPOINT ||
            (!_qualify_numerical_producer && graded != nullptr &&
             graded->affine_evaluation() == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE &&
             graded->correction() != GradedTaylorSeriesCorrection::SERIES)) {
            throw std::invalid_argument("Coordinated affine accuracy requires native equation bounding and endpoint evaluation");
        }
    }
    const auto& configuration = *_affine_configuration;
    const auto physical_limit = [&]() {
        if constexpr (mp) return this->native_affine_physical_maximum_error(precision);
        else return Raw(this->affine_physical_maximum_error(), precision);
    }();
    if (!is_finite(physical_limit) || !(physical_limit > Raw(0u, precision)))
        throw std::invalid_argument("Physical affine budget is not positive at selected precision");
    const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
    const auto* autonomous = request.field_as<ValidatedBoxMultifunctionInterface>();
    const auto* timed = request.field_as<ValidatedTimedBoxMultifunctionInterface>();
    const auto& patch_factory = this->function_factory();
    const auto parameters = request.constant_parameter_domain();
    using State = SymbolicRemainderPolicy::Function<Raw>;
    using Flow = TypedSymbolicTaylorFlowStep<Raw>;
    const auto symbolic_initial = [&]() -> std::optional<State> {
        if (symbolic_policy == nullptr) return std::nullopt;
        if constexpr (mp)
            return prepare_native_symbolic_initial_state<Raw>(request, patch_factory, *symbolic_policy, precision);
        else
            return this->_symbolic_initial_state(request, *symbolic_policy,
                field == nullptr && (dynamic_cast<const TaylorMultifunctionIntegrator*>(this) != nullptr ||
                                     dynamic_cast<const SelectedParametricMultifunctionIntegrator*>(this) != nullptr));
    }();
    const auto mapping = [&]() -> ValidatedVectorMultivariateFunctionPatch {
        if (symbolic_initial) {
            return ValidatedVectorMultivariateFunctionPatch(symbolic_initial->materialize());
        }
        return request.has_initial_mapping() ? request.initial_mapping()
                                             : patch_factory.create_projection(product(request.initial(), parameters),
                                                                               range(0u, request.initial().dimension()));
    }();
    if constexpr (mp) {
        const auto* native = dynamic_cast<const NativeMapping*>(mapping.raw_pointer());
        const auto factory_probe = patch_factory.create_zeros(mapping.result_size(), mapping.domain());
        const auto* probe = dynamic_cast<const NativeMapping*>(factory_probe.raw_pointer());
        if (native == nullptr || probe == nullptr || native->precision() != precision || probe->precision() != precision)
            throw std::invalid_argument("Native affine map, factory and budget precision differ");
        if (!request.has_initial_mapping() && !request.has_symbolic_initial_mapping()) {
            for (SizeType i = 0u; i != native->result_size(); ++i)
                if (native->model(i).error().raw() != Raw(0u, precision))
                    throw std::invalid_argument("Inexact native affine initial projection");
        }
    }
    if (request.has_bounding_box() || request.has_native_mp_bounding_box()) {
        if (symbolic_initial) {
            if (!native_compression_box_fits<Raw>(native_symbolic_segment_box(*symbolic_initial),
                precision, request))
                throw std::invalid_argument("Symbolic initial segment exceeds the supplied physical bound");
        }
        const auto [initial_range, initial_precision] = native_step_map_range<Raw>(mapping);
        if (!native_compression_box_fits<Raw>(initial_range, initial_precision, request))
            throw std::invalid_argument("Preconditioned initial map exceeds the supplied physical bound");
    }
    // Carry the frame in the numerical result, not in mutable solver state.
    const auto* frame = request._affine_continuation &&
                                request._affine_continuation->strategy == configuration.strategy
                          ? &request._affine_continuation->state
                          : nullptr;
    const auto state = [&]() {
        if (frame != nullptr && (frame->uses_native_mp() != mp ||
            frame->native_centre<Raw>().zero_element().precision() != precision))
            throw std::invalid_argument("Affine continuation precision differs from requested arithmetic");
        const auto* carried = frame != nullptr ? frame->native_symbolic_mapping<Raw>() : nullptr;
        if (symbolic_initial) {
            if (carried != nullptr &&
                carried->physical_policy.max_generators == symbolic_policy->max_generators) {
                return *frame;
            }
            if (frame != nullptr) {
                return PreconditionedState(frame->native_centre<Raw>(), frame->native_linear_map<Raw>(), *symbolic_initial);
            }
            const ValidatedVectorMultivariateFunctionPatch polynomial(symbolic_initial->polynomial_part());
            const auto chosen = factor_native_interval_state<Raw>(polynomial, patch_factory, configuration.strategy);
            return PreconditionedState(chosen.centre, chosen.linear_map, *symbolic_initial);
        }
        if (frame != nullptr && carried == nullptr) {
            return *frame;
        }
        // The carried map and the local numerical solver can intentionally
        // use different sweepers. Preserve the map's own policy when
        // creating its initial normalized representation. The local
        // transition and numerical certification still use patch_factory.
        if (const auto* native_mapping = dynamic_cast<const NativeMapping*>(mapping.raw_pointer())) {
            const ValidatedFunctionPatchFactory carried_factory(
                new ScaledFunctionPatchFactory<ValidatedTaylorModel<Raw>>(native_mapping->properties()));
            return retain_native_interval_frame(factor_native_interval_state<Raw>(
                mapping, carried_factory, configuration.strategy));
        }
        if constexpr (mp)
            throw std::invalid_argument("Native MP affine state requires its concrete Taylor map");
        else
            return precondition_state(mapping, patch_factory, configuration.strategy);
    }();

    const auto strategy = configuration.strategy;
    // Record the actual prepared input frame once for either numerical
    // path. The controller alone decides whether the accepted outgoing
    // frame permits native-column or scalar-only history transfer.
    if (coordinated != nullptr &&
        (coordinated->configuration.predict_compatible_affine || coordinated->configuration.predict_affine_scalar)) {
        coordinated->attempt.affine_input_frame.emplace(
            IntegrationDetail::TypedAffinePredictionFrame<Raw>::from(strategy, state));
    }
    if (_qualify_numerical_producer || mp) {
        // Keep the existing frame preparation and transform the equation
        // once. Independent fixed parameters retain their original axes;
        // external conditioning retains the explicit carried clock and
        // parameter maps instead. Neither case adds a nested solver.
        const bool external = request.has_external_conditioning();
        // Symbolic composition also requires the polynomial-to-error
        // segments of the conditioning maps, not just their value hull.
        const auto conditioning = external
            ? std::optional(prepare_conditioning(request.initial_clock(), request.parameter_mapping(), symbolic_initial.has_value()))
            : std::nullopt;
        if (conditioning &&
            (!request.step_size_is_maximum() || request.has_bounding_box() || request.has_native_mp_bounding_box() ||
             !definitely(conditioning->mapping.domain() == state.parameter_domain()) ||
             conditioning->domain.is_empty() || !conditioning->domain.is_bounded())) {
            throw std::invalid_argument("Qualified correlated affine equation requires an adaptive request on the original chart");
        }
        if constexpr (mp) {
            if (conditioning)
                validate_native_mp_step_patch_precision(conditioning->mapping, precision);
        }
        const auto& centre = state.template native_centre<Raw>();
        const auto& linear_map = state.template native_linear_map<Raw>();
        const auto physical_equation = external
            ? conditioned_equation_field(*field, centre.size(), request.parameter_mapping().result_size())
            : (request.has_explicit_time()
                ? IntegrationDetail::timed_equation_field(*field, centre.size(), parameters.dimension())
                : *field);
        const auto& native_parameters = conditioning ? conditioning->domain : parameters;
        const bool numerical_timed = external || request.has_explicit_time();
        check_preconditioned_arguments<Raw>(physical_equation, state, native_parameters,
                                       numerical_timed, physical_limit, external);
        const auto transformed = precondition_native_vector_field<Raw>(physical_equation, centre, linear_map);
        const auto start = external ? StepSizeType(0u) : request.initial_time();
        // Completion may need to restore stationary rows using named shared
        // remainder coordinates. Prepare their composition domain now, not
        // after the native point has already been generated and certified.
        const auto stationary_preparation = [&]()
            -> std::optional<PreparedSymbolicComposition::TypedStationaryPreparation<Raw>> {
            if (!symbolic_initial) return std::nullopt;
            if constexpr (mp)
                return PreparedSymbolicComposition::prepare_stationary_physical_native<Raw>(state, *symbolic_initial);
            else
                return PreparedSymbolicComposition::prepare_stationary_physical(state, *symbolic_initial);
        }();
        const auto& numerical_domain = stationary_preparation
            ? stationary_preparation->numerical_domain : state.local_domain();
        ValidatedIntegrationRequest numerical = numerical_timed
            ? ValidatedIntegrationRequest(transformed, numerical_domain, start,
                                          suggest(request.time_step()), native_parameters)
            : ValidatedIntegrationRequest(transformed, numerical_domain, suggest(request.time_step()), start);
        numerical._maximum_step = request.step_size_is_maximum();
        numerical.validate();
        const auto* symbolic_frame = state.template native_symbolic_mapping<Raw>();
        const auto* graded = dynamic_cast<const GradedTaylorSeriesIntegrator*>(this);
        std::shared_ptr<const AffineNumericalContext> affine;
        std::shared_ptr<const MPAffineNumericalContext> mp_affine;
        if (graded != nullptr &&
            graded->affine_evaluation() == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE) {
            auto context = std::make_shared<const TypedAffineNumericalContext<Raw>>(TypedAffineNumericalContext<Raw>{
                physical_equation, centre, linear_map, native_affine_inverse<Raw>(linear_map), patch_factory});
            if constexpr (mp) mp_affine = std::move(context);
            else affine = std::move(context);
        }
        const PreparedNumericalStep prepared(numerical, state.parameter_domain(),
            request.inherited_parameter_partition(), state.normalised_mapping(),
            conditioning ? &conditioning->mapping : nullptr, external ? &request : nullptr,
            symbolic_frame != nullptr ? &symbolic_frame->local : nullptr, affine, mp_affine);
        // Explicit affine bounding selects the coordinates and the
        // configured bounder before the numerical method is invoked.
        // Certify exactly the current common trial duration, including
        // the whole numerical initial box (not merely the carried image).
        // The producer still performs its own native error/existence proof.
        using NativeBox = Box<Interval<UpperBound<Raw>>>;
        using B = Bounds<Raw>;
        std::function<std::optional<TypedPreparedFlowBounds<Raw>>(const StepSizeType&)> prepare_bound;
        if (affine_bounding_coordinates() == AffineBoundingCoordinates::PHYSICAL || _affine_bounder_override) {
            prepare_bound = [&](const StepSizeType& duration) -> std::optional<TypedPreparedFlowBounds<Raw>> {
                AffineProfileTimer timer(AffineProfileStage::Bounds);
                const auto embed_chart = [&](const ExactBoxType& chart) {
                    return NativeBox(chart.dimension(), [&](SizeType i) {
                        return make_interval(B(Dyadic(chart[i].lower_bound()), Dyadic(chart[i].upper_bound()), precision));
                    });
                };
                const auto certify = [&](const ValidatedVectorMultivariateFunction& equation,
                    const NativeBox& initial, const ExactBoxType& parameter_chart, bool timed_equation)
                    -> std::optional<NativeBox> {
                    std::optional<NativeBox> result;
                    if constexpr (mp) {
                        // Autonomous equations have no parameter coordinates. Allocate
                        // with explicit native precision even for a zero-dimensional chart.
                        Vector<B> parameters_box(parameter_chart.dimension(), precision);
                        for (SizeType i = 0u; i != parameter_chart.dimension(); ++i)
                            parameters_box.set(i, B(Dyadic(parameter_chart[i].lower_bound()),
                                Dyadic(parameter_chart[i].upper_bound()), precision));
                        const auto proof = affine_bounder().try_compute_fixed_mp(equation,
                            cast_singleton(initial), start, parameters_box,
                            timed_equation, duration, precision);
                        if (!proof) return std::nullopt;
                        if (proof->size() != initial.dimension())
                            throw std::logic_error("Native affine bounder changed tube dimension");
                        for (SizeType i = 0u; i != proof->size(); ++i) {
                            const auto lo = (*proof)[i].lower_raw(), hi = (*proof)[i].upper_raw();
                            if (lo.precision() != precision || hi.precision() != precision ||
                                !is_finite(lo) || !is_finite(hi) || !(lo <= hi))
                                throw std::logic_error("Native affine bounder returned invalid MP tube");
                        }
                        result.emplace(proof->size(), [&](SizeType i) { return make_interval((*proof)[i]); });
                    } else {
                        result = affine_bounder().try_compute_fixed(equation, cast_exact_box(initial),
                            start, parameter_chart, timed_equation, duration);
                    }
                    if (!result) return std::nullopt;
                    if (result->dimension() != initial.dimension())
                        throw std::logic_error("Affine bounder changed tube dimension");
                    for (SizeType i = 0u; i != result->dimension(); ++i) {
                        const auto lo = (*result)[i].lower_bound().raw();
                        const auto hi = (*result)[i].upper_bound().raw();
                        if (lo.precision() != precision || hi.precision() != precision ||
                            !is_finite(lo) || !is_finite(hi) ||
                            !(lo <= initial[i].lower_bound().raw() && initial[i].upper_bound().raw() <= hi))
                            throw std::logic_error("Affine bounder returned invalid or incomplete tube");
                    }
                    return result;
                };
                std::optional<NativeBox> local_bound, physical_bound;
                if (affine_bounding_coordinates() == AffineBoundingCoordinates::PHYSICAL) {
                    const auto initial = [&]() {
                        if constexpr (mp)
                            return native_affine_physical_box<Raw>(numerical_domain, centre, linear_map, patch_factory);
                        else
                            return NativeBox(affine_physical_state_box(numerical_domain, centre, linear_map, patch_factory));
                    }();
                    physical_bound = certify(physical_equation, initial, ExactBoxType(0u), false);
                    if (physical_bound)
                        local_bound = precondition_native_state_box<Raw>(*physical_bound, centre, linear_map);
                } else {
                    local_bound = certify(transformed, embed_chart(numerical_domain), native_parameters, numerical_timed);
                }
                if (!local_bound) return std::nullopt;
                // The proof must cover the entire local DP chart, not only
                // the carried image or the inward-rounded native endpoints.
                for (SizeType i = 0u; i != local_bound->dimension(); ++i) {
                    const auto lo = (*local_bound)[i].lower_bound().raw();
                    const auto hi = (*local_bound)[i].upper_bound().raw();
                    if (!is_finite(lo) || !is_finite(hi) ||
                        Dyadic(lo) > Dyadic(numerical_domain[i].lower_bound()) ||
                        Dyadic(hi) < Dyadic(numerical_domain[i].upper_bound()))
                        return std::nullopt;
                }
                return TypedPreparedFlowBounds<Raw>{std::move(*local_bound), std::move(physical_bound)};
            };
        }
        std::string last_completion_rejection;
        const auto complete = [&](ValidatedIntegrationStep& tentative, const TypedNativeParameterFreshEvidence<Raw>& fresh) {
            // The maps already live on the original chart. Reconstruct them
            // there; no leaf-certified correction is ever advertised as a
            // validated flow on the full native rectangle.
            auto physical = [&]() -> ValidatedIntegrationStep {
                if (symbolic_frame != nullptr) {
                    const auto* local = tentative.native_symbolic_continuation<Raw>();
                    if (local == nullptr)
                        throw std::logic_error("Prepared affine symbolic step lost its native continuation");
                    auto reconstructed = [&]() {
                        if constexpr (mp)
                            return PreparedSymbolicComposition::reconstruct_physical_native(*local, state);
                        else
                            return PreparedSymbolicComposition::reconstruct_physical(*local, state);
                    }();
                    return retain_native_symbolic_continuation<Raw>(
                        std::make_shared<const Flow>(std::move(reconstructed)));
                }
                return reconstruct_native_affine_step<Raw>(
                    tentative, centre, linear_map, patch_factory);
            }();
            const auto stationary = stationary_physical_components<Raw>(physical_equation, physical.template native_reach<Raw>(), physical,
                conditioning ? &conditioning->domain : nullptr);
            const bool section_endpoint = affine_endpoint_evaluation() == AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION;
            const auto fresh_physical = prepare_native_affine_fresh_maps<Raw>(
                fresh, centre, linear_map, patch_factory, &stationary,
                section_endpoint ? std::optional<StepSizeType>(tentative.time_step()) : std::nullopt);
            if (!fresh_physical) {
                last_completion_rejection = "nonfinite fresh physical evidence";
                return false;
            }
            if (symbolic_frame != nullptr) {
                bool any_stationary = false;
                for (SizeType i = 0u; i != stationary.size(); ++i)
                    any_stationary = any_stationary || stationary[i];
                const bool controlled = coordinated != nullptr && coordinated->supports_prepared_composition();
                if (any_stationary || controlled || section_endpoint) {
                    try {
                        const auto* local = tentative.native_symbolic_continuation<Raw>();
                        auto restored = PreparedSymbolicComposition::restore_stationary_physical_native<Raw>(
                            *local, state, *symbolic_initial, *stationary_preparation, stationary,
                            fresh, native_parameters, conditioning ? &conditioning->mapping : nullptr,
                            controlled ? coordinated : nullptr,
                            section_endpoint ? &fresh_physical->points.endpoint : nullptr);
                        physical = retain_native_symbolic_continuation<Raw>(
                            std::make_shared<const Flow>(std::move(restored)));
                    } catch (const DomainException& failure) {
                        // Keep the common rejection and retry semantics, but
                        // retain the actual reason if the transaction fails.
                        last_completion_rejection = std::string("stationary symbolic composition: ") + failure.what();
                        return false;
                    }
                }
            }
            // Only after joint symbolic restoration may stationary rows
            // use the same physical fresh-error rule as interval rows.
            const auto errors = typed_native_additive_error_envelope(fresh_physical->points, fresh_physical->correction);
            if (!errors) {
                last_completion_rejection = "nonfinite fresh physical error envelope";
                return false;
            }
            // A controlled branch has its own independent physical certificate.
            // Retain the intermediate affine physical-local guard only on
            // untargeted branches; never charge a targeted branch twice.
            (void)typed_native_parameter_errors_fit(*errors, std::nullopt);
            const auto within_physical_limit = [&](const std::vector<Raw>& radii) {
                for (const auto& radius : radii)
                    if (radius > physical_limit) return false;
                return true;
            };
            const bool controlled_reach = coordinated != nullptr && coordinated->configuration.targets.reach.has_value();
            const bool controlled_endpoint = coordinated != nullptr && coordinated->configuration.targets.endpoint.has_value();
            if (!controlled_reach) {
                for (const auto& reach : errors->reach) {
                    if (!within_physical_limit(reach)) {
                        last_completion_rejection = "fresh physical reach error budget";
                        return false;
                    }
                }
            }
            if (!controlled_endpoint && !within_physical_limit(errors->endpoint)) {
                last_completion_rejection = "fresh physical endpoint error budget";
                return false;
            }
            if (section_endpoint && symbolic_frame == nullptr) {
                // Compose the reconstructed native section on the original
                // carried chart; attach the mapped reach correction only
                // afterwards, since it is proved on these fibres alone.
                if (!fresh.interval_composition ||
                    tentative.has_explicit_time() || tentative.constant_parameter_domain().dimension() != 0u)
                    throw std::logic_error("Invalid prepared interval physical section");
                const auto branch = native_additive_branch(fresh_physical->points.endpoint,
                    state.normalised_mapping(), ExactBoxType(0u), std::nullopt, std::nullopt);
                auto endpoint = compose_native_parameter_branch(branch);
                for (SizeType i = 0u; i != endpoint.result_size(); ++i)
                    endpoint.model(i).set_error(NativeParameterStepDetail::augmented_native_error(
                        endpoint, i, fresh_physical->correction.endpoint[i]));
                const ValidatedVectorMultivariateFunctionPatch section(endpoint);
                const auto [section_range, section_precision] = native_step_map_range<Raw>(section);
                if (!native_compression_box_fits<Raw>(section_range, section_precision, request, false)) {
                    last_completion_rejection = "nonfinite physical endpoint section";
                    return false;
                }
                TypedNativeParameterStepMaps<Raw> section_maps{
                    physical.reach_models(), section, physical.initial_time(), *physical.reach_time_index(),
                    physical.has_explicit_time(), physical.constant_parameter_domain(), physical.reach_time_offset()};
                physical = materialize_native_step_maps(physical.time_step(), section_maps);
            }
            if (symbolic_frame == nullptr) {
                if (state.has_physical_mapping())
                    physical = preserve_native_stationary_components<Raw>(stationary, physical, state.physical_mapping());
                if (coordinated != nullptr && coordinated->supports_prepared_composition())
                    physical = complete_prepared_interval_composition_native<Raw>(
                        physical, fresh, *coordinated, &state, &stationary);
            }
            if (!native_compression_box_fits<Raw>(physical.template native_reach<Raw>(), precision, request) ||
                !native_compression_box_fits<Raw>(physical.template native_evolve<Raw>(), precision, request)) {
                last_completion_rejection = "supplied physical bound or nonfinite enclosure";
                return false;
            }
            // Fresh native points select an orientation only. Normalize the
            // ENTIRE certified carried endpoint in that frame. In particular
            // do not compose a local flow carrying a fibre-scoped correction.
            auto seed = section_endpoint
                ? ValidatedVectorMultivariateFunctionPatch(fresh_physical->points.endpoint)
                : reconstruct_native_affine_patch<Raw>(
                    ValidatedVectorMultivariateFunctionPatch(fresh.points->endpoint), centre, linear_map, patch_factory);
            if (!section_endpoint)
                restore_native_local_stationary_components<Raw>(seed, stationary, centre, linear_map, patch_factory);
            if (state.has_physical_mapping())
                specialize_native_carried_constants<Raw>(seed, stationary, state.physical_mapping(), patch_factory);
            const auto transition = retain_native_interval_frame(
                factor_native_conditioned_endpoint<Raw>(seed, patch_factory, strategy));
            auto next = [&]() -> PreconditionedState {
                if (symbolic_frame != nullptr) {
                    return PreconditionedState(transition.template native_centre<Raw>(), transition.template native_linear_map<Raw>(),
                        physical.template native_symbolic_continuation<Raw>()->evolve_model());
                }
                return retain_native_interval_frame(carry_native_interval_endpoint_in_frame<Raw>(
                    physical.evolve_model(), state.normalised_mapping(),
                    transition.template native_centre<Raw>(), transition.template native_linear_map<Raw>()));
            }();
            physical._affine_continuation = std::make_shared<const AffineContinuation>(
                AffineContinuation{strategy, std::move(next)});
            if constexpr (!mp) {
                if (coordinated == nullptr && this->directional_continuation_enabled())
                    this->_attach_directional_continuation(request, physical,
                        symbolic_initial ? &*symbolic_initial : nullptr);
            }
            tentative = std::move(physical);
            return true;
        };
        try {
            if constexpr (mp)
                return this->_accept_mp_producer(prepared, *native_limit, complete, prepare_bound,
                    nullptr, coordinated);
            else
                return this->_accept_numerical_producer(prepared, {}, complete, coordinated, prepare_bound);
        } catch (const FlowTimeStepException& failure) {
            if (last_completion_rejection.empty()) throw;
            throw FlowTimeStepException(std::string(failure.what()) +
                " | last affine completion rejection: " + last_completion_rejection);
        }
    }
    if constexpr (mp) {
        throw std::logic_error("Native MP affine step cannot use the legacy solver path");
    } else {
    auto duration = coordinated != nullptr ? coordinated->attempt.dispatched_duration.value() : request.time_step();
    IntegrationDetail::CoordinatedNativeTrials trials(
        *this, coordinated, request.step_size_is_maximum(), StepSizeType(configuration.minimum_step.value()));
    for (;;) {
        auto local = trials.retuned_clone(*this);
        if (!local) {
            local.reset(this->clone());
        }
        local->clear_affine_preconditioning();
        local->set_remainder_policy(IntervalRemainderPolicy{});
        local->set_dynamic_directional_continuation(false);
        local->clear_directional_directions();
        trials.record_proposal();
        try {
            auto result = [&]() -> PreconditionedFlowStep {
                if (field != nullptr) {
                    if (request.has_affine_local_bound()) {
                        throw std::invalid_argument("Equation affine bounds are computed by the numerical bounder");
                    }
                    if (request.has_external_conditioning()) {
                        return conditioned_preconditioned_flow_step(
                            *local, affine_bounder(), *field, state, request.initial_clock(),
                            request.parameter_mapping(), suggest(duration), strategy,
                            this->affine_physical_maximum_error(), configuration.minimum_step, coordinated);
                    }
                    if (request.has_explicit_time()) {
                        return timed_preconditioned_flow_step(*local, affine_bounder(), *field, state,
                                                              request.initial_time(), duration, parameters, strategy,
                                                              this->affine_physical_maximum_error(),
                                                              request.step_size_is_maximum(), configuration.minimum_step, coordinated);
                    }
                    if (coordinated != nullptr) {
                        return native_preconditioned_flow_step(*local, *field, state, suggest(duration), strategy,
                                                               this->affine_physical_maximum_error(), request.initial_time(), configuration.minimum_step,
                                                               coordinated, request.step_size_is_maximum());
                    }
                    return local->_affine_autonomous_step(*field, state, suggest(duration),
                                                          strategy, this->affine_physical_maximum_error(), request.initial_time(),
                                                          configuration.minimum_step);
                }

                if (request.step_size_is_maximum() || !request.has_bounding_box()) {
                    throw std::invalid_argument("Affine inclusion requires a prescribed duration and a physical state bound");
                }
                const auto bound = request._affine_local_bound
                                     ? *request._affine_local_bound
                                     : precondition_state_box(request.bounding_box(), state.centre(), state.linear_map());
                const auto local_domain = cast_exact_box(bound);
                if (!definitely(subset(state.local_domain(), local_domain))) {
                    throw FlowBoundsException("Affine inclusion bound excludes the widened initial box");
                }
                const auto* selected = dynamic_cast<const SelectedParametricMultifunctionIntegrator*>(local.get());
                // The numerical request is prepared once per chart and borrows
                // its transformed field until this synchronous dispatch returns.
                const auto finish_carried_inclusion = [&](const auto& physical_field,
                                                          const ValidatedIntegrationRequest& numerical,
                                                          const ValidatedVectorMultivariateFunctionPatch* conditioning,
                                                          const char* metadata_error) -> PreconditionedFlowStep {
                    if (selected != nullptr) {
                        const auto* symbolic = state.symbolic_mapping();
                        if (symbolic == nullptr) {
                            ValidatedVectorMultivariateFunctionPatch fresh_endpoint;
                            auto physical = local->_interval_inclusion_step(
                                numerical, state.normalised_mapping(), conditioning, coordinated, &state, &fresh_endpoint);
                            const auto transition = factor_conditioned_endpoint(
                                physical_flow_patch(fresh_endpoint, state, patch_factory), patch_factory, strategy);
                            auto next = carry_interval_endpoint_in_frame(physical.evolve_model(), state, transition);
                            return PreconditionedFlowStep{std::move(physical), std::move(next)};
                        }
                        const auto& previous = symbolic->local;
                        const auto domain = symbolic_flow_domain(previous);
                        ValidatedVectorMultivariateFunctionPatch fresh_endpoint;
                        auto physical = local->_symbolic_high_order_step(numerical, *symbolic_policy,
                                                                         coordinated, previous, domain, conditioning, &state, &fresh_endpoint);
                        // The fresh surrogate determines only the orientation, not
                        // the physical enclosure or the accepted continuation.
                        const auto transition = factor_conditioned_endpoint(
                            physical_flow_patch(fresh_endpoint, state, patch_factory), patch_factory, strategy);
                        return assemble_symbolic_preconditioned_flow(std::move(physical), transition);
                    }
                    const auto native = local->step(numerical);
                    IntegrationDetail::validate_local_step_metadata(
                        native, numerical.initial_time(), numerical.time_step(),
                        IntegrationDetail::LocalDurationContract::Exact, numerical.has_explicit_time(),
                        numerical.constant_parameter_domain(), metadata_error);
                    return finish_preconditioned_inclusion(*local, physical_field, native, state,
                                                           strategy, numerical.initial_time(), conditioning, coordinated);
                };
                if (autonomous != nullptr) {
                    if (request.has_external_conditioning() || request.has_explicit_time() ||
                        parameters.dimension() != 0u) {
                        throw std::invalid_argument("Autonomous inclusion cannot use timed conditioning");
                    }
                    const PreconditionedBoxMultifunction transformed(*autonomous, state.centre(),
                                                                     state.linear_map(), local_domain);
                    certify_affine_inclusion_bound(state, duration, bound, transformed.evaluate(bound));
                    if (symbolic_initial || coordinated != nullptr) {
                        // Preserve the actual absolute start in metadata;
                        // the native mean-velocity patch uses elapsed time.
                        const ValidatedIntegrationRequest numerical(
                            std::cref(static_cast<const ValidatedBoxMultifunctionInterface&>(transformed)),
                            state.local_domain(), duration, bound, request.initial_time());
                        return finish_carried_inclusion(*autonomous, numerical, nullptr,
                                                        "Inconsistent coordinated autonomous inclusion metadata");
                    }
                    return preconditioned_flow_step(*local, *autonomous, state, duration, bound,
                                                    strategy, request.initial_time());
                }
                if (timed != nullptr) {
                    if (request.has_external_conditioning()) {
                        const auto [conditioning, conditioning_domain] = prepare_conditioning(
                            request.initial_clock(), request.parameter_mapping(), symbolic_initial.has_value());
                        const ClockedTimedInclusion clocked(*timed, conditioning_domain, duration);
                        const PreconditionedTimedBoxMultifunction transformed(clocked, state.centre(),
                                                                              state.linear_map(), local_domain);
                        certify_affine_inclusion_bound(state, duration, bound, transformed.evaluate(bound, UpperIntervalType(0u, duration), UpperBoxType(conditioning_domain)));
                        if (symbolic_initial || coordinated != nullptr) {
                            const ValidatedIntegrationRequest numerical(
                                std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(transformed)),
                                state.local_domain(), StepSizeType(0u), duration, conditioning_domain, bound);
                            return finish_carried_inclusion(clocked, numerical, &conditioning,
                                                            "Inconsistent coordinated correlated inclusion metadata");
                        }
                        return preconditioned_flow_step(*local, *timed, state, request.initial_clock(),
                                                        request.parameter_mapping(), duration, bound, strategy);
                    }
                    const PreconditionedTimedBoxMultifunction transformed(*timed, state.centre(),
                                                                          state.linear_map(), local_domain);
                    certify_affine_inclusion_bound(state, duration, bound, transformed.evaluate(bound, UpperIntervalType(request.initial_time(), request.initial_time() + duration), UpperBoxType(parameters)));
                    if (symbolic_initial || coordinated != nullptr) {
                        const ValidatedIntegrationRequest numerical(
                            std::cref(static_cast<const ValidatedTimedBoxMultifunctionInterface&>(transformed)),
                            state.local_domain(), request.initial_time(), duration, parameters, bound);
                        return finish_carried_inclusion(*timed, numerical, nullptr,
                                                        "Inconsistent coordinated timed inclusion metadata");
                    }
                    return preconditioned_flow_step(*local, *timed, state, request.initial_time(),
                                                    duration, parameters, bound, strategy);
                }
                throw std::invalid_argument("Unsupported affine numerical field");
            }();

            if (!request.step_size_is_maximum() && result.physical.time_step() != duration) {
                throw FlowTimeStepException("Preconditioned solver could not certify the full prescribed duration");
            }
            if (request.has_bounding_box()) {
                const auto bound = cast_exact_box(request.bounding_box());
                if (!definitely(subset(cast_exact_box(result.physical.reach()), bound)) ||
                    !definitely(subset(cast_exact_box(result.physical.evolve()), bound))) {
                    throw FlowTimeStepException("Preconditioned flow exceeds the supplied physical bound");
                }
            }
            result.physical._affine_continuation = std::make_shared<const AffineContinuation>(
                AffineContinuation{strategy, std::move(result.next)});
            if (coordinated == nullptr && this->directional_continuation_enabled()) {
                this->_attach_directional_continuation(request, result.physical,
                                                       symbolic_initial ? &*symbolic_initial : nullptr);
            }
            return std::move(result.physical);
        } catch (const IntegrationDetail::CompositionAccuracyExceeded& failure) {
            if (!trials.retry(failure, duration)) {
                throw;
            }
        }
    }
    }
}

// Both precisions use the same prepared affine orchestration. The legacy
// DP dispatch remains available until the migration's default switch.
ValidatedIntegrationStep IntegratorBase::_affine_step(
    const ValidatedIntegrationRequest& request, const SymbolicRemainderPolicy* policy,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated, const FloatMP* native_limit) const {
    if (native_limit != nullptr) {
        if (coordinated != nullptr)
            throw std::invalid_argument("DP controller cannot dispatch an MP affine step");
        return _affine_step_native<FloatMP>(request, policy, nullptr, native_limit);
    }
    return _affine_step_native<FloatDP>(request, policy, coordinated, nullptr);
}

} // namespace Ariadne
