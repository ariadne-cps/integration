/***************************************************************************
 *            integrator_base.cpp
 *
 *  Copyright  2006-20  Pieter Collins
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

/** @file src/integrator_base.cpp
 *  @brief Common integrator configuration and factory management.
 */

#include "coordinated_accuracy_controller.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "integration/integrator_base.hpp"
#include "integration/integrator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <typeinfo>
#include <utility>
#include <variant>

#include "affine_step_profile.hpp"
#include "bounding_search_context.hpp"
#include "algebra/algebra.hpp"
#include "algebra/differential.hpp"
#include "algebra/expansion.inl.hpp"
#include "algebra/matrix.hpp"
#include "algebra/polynomial.hpp"
#include "algebra/sweeper.hpp"
#include "algebra/vector.hpp"
#include "function/formula.hpp"
#include "function/function.hpp"
#include "function/function_model.hpp"
#include "function/function_patch.hpp"
#include "function/functional.hpp"
#include "function/scaling.hpp"
#include "function/taylor_function.hpp"
#include "function/taylor_model.hpp"
#include "series_flow_evidence.hpp"
#include "flow_box_arithmetic.hpp"
#include "ordinary_additive_producer.hpp"
#include "numerical_producer.hpp"
#include "native_flow_chart.hpp"
#include "step_orchestration.hpp"
#include "integration/bounder.hpp"
#include "integration/validated_integration_request.hpp"
#include "interval/interval.hpp"
#include "logging/logging.hpp"
#include "numeric/numeric.hpp"
#include "sweeping_step_profile.hpp"
#include "utility/container.hpp"
#include "utility/stopwatch.hpp"
#include "utility/tuple.hpp"

namespace Ariadne {

IntegratorBase::IntegratorBase()
    : IntegratorBase(ThresholdSweeper<FloatDP>(dp, 1e-10)) {}

IntegratorBase::IntegratorBase(Sweeper<FloatDP> s)
    : _function_factory(make_taylor_function_patch_factory(s)), _native_taylor_factory(true) {}

IntegratorBase::IntegratorBase(const ValidatedFunctionPatchFactory& factory)
    : _function_factory(factory) {}

Void IntegratorBase::set_function_factory(const ValidatedFunctionPatchFactory& factory) {
    this->_function_factory = factory;
    this->_native_taylor_factory = false;
    this->_explicit_native_mp_factory = false;
}

Void IntegratorBase::set_native_mp_sweeper(const Sweeper<FloatMP>& sweeper) {
    this->set_function_factory(ValidatedFunctionPatchFactory(
        new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper)));
    this->_explicit_native_mp_factory = true;
}

Void IntegratorBase::_set_native_taylor_factory(const Sweeper<FloatDP>& sweeper) {
    this->_function_factory = ValidatedFunctionPatchFactory(make_taylor_function_patch_factory(sweeper));
    this->_native_taylor_factory = true;
    this->_explicit_native_mp_factory = false;
}

std::optional<LocalAccuracySettings> IntegratorBase::local_accuracy_settings() const {
    if (!_native_taylor_factory) {
        return std::nullopt;
    }
    return _local_accuracy_settings();
}

Void IntegratorBase::_apply_local_accuracy(const std::optional<ExactDouble>&,
                                           const std::optional<Sweeper<FloatDP>>&) {
    throw std::invalid_argument("Local accuracy retuning is not supported by this integrator");
}

std::unique_ptr<IntegratorBase> IntegratorBase::with_local_accuracy(const LocalAccuracyProposal& proposal) const {
    const auto settings = local_accuracy_settings();
    if (!settings) {
        throw std::invalid_argument("Local accuracy retuning requires a supported native solver and factory");
    }
    if (proposal.absolute_sweep_threshold && proposal.ordinary_sweep_budget) {
        throw std::invalid_argument("Specify only one local sweeping parameter");
    }
    if (proposal.step_maximum_error) {
        const FloatDP tolerance(*proposal.step_maximum_error, dp);
        if (!is_finite(tolerance) || !(tolerance > FloatDP(0u, dp))) {
            throw std::invalid_argument("Local step accuracy tolerance must be finite and positive");
        }
    }
    const auto sweeper = IntegrationDetail::retuned_native_sweeper(settings->sweeper,
        proposal.absolute_sweep_threshold, proposal.ordinary_sweep_budget);
    std::unique_ptr<IntegratorBase> trial(this->clone());
    trial->_apply_local_accuracy(proposal.step_maximum_error, sweeper);
    return trial;
}

namespace IntegrationDetail {
namespace {

//! \brief Only the recognized native MP Taylor factory may be retuned.
Sweeper<FloatMP> native_mp_factory_sweeper(const IntegratorBase& solver,
    const FloatMP& limit) {
    using Factory = ScaledFunctionPatchFactory<ValidatedTaylorModelMP>;
    const auto& interface = static_cast<const ValidatedFunctionPatchFactory::Interface&>(
        solver.function_factory());
    const auto* factory = dynamic_cast<const Factory*>(&interface);
    if (factory == nullptr || typeid(interface) != typeid(Factory))
        throw std::invalid_argument("Native MP retuning requires the native MP Taylor factory");
    const auto sweeper = factory->properties();
    if (sweeper.precision() != limit.precision())
        throw std::invalid_argument("Native MP factory and tolerance precision differ");
    return sweeper;
}

} // namespace

TypedNativeLocalAccuracyProposal<FloatMP> native_mp_local_accuracy_baseline(
    const IntegratorBase& solver, const FloatMP& limit) {
    const auto sweeper = native_mp_factory_sweeper(solver, limit);
    TypedNativeLocalAccuracyProposal<FloatMP> baseline{
        limit, sweeper.absolute_sweep_threshold(), sweeper.ordinary_sweep_budget()};
    validate_native_local_accuracy_proposal(baseline, limit.precision());
    return baseline;
}

NativeMPProducerTrial retune_native_mp_producer(const IntegratorBase& solver,
    const FloatMP& limit, const TypedNativeLocalAccuracyProposal<FloatMP>& proposal) {
    const auto precision = limit.precision();
    validate_native_local_accuracy_proposal(proposal, precision);
    (void)native_mp_local_accuracy_baseline(solver, limit);
    const auto sweeper = retuned_native_sweeper(native_mp_factory_sweeper(solver, limit),
        proposal.absolute_sweep_threshold, proposal.ordinary_sweep_budget);
    NativeMPProducerTrial trial{nullptr, proposal.step_maximum_error.value_or(limit)};
    if (sweeper) {
        trial.solver.reset(solver.clone());
        trial.solver->set_native_mp_sweeper(*sweeper);
    }
    return trial;
}

} // namespace IntegrationDetail

NativeMPLocalAccuracyProposal IntegratorBase::native_local_accuracy_settings(const FloatMP& limit) const {
    return IntegrationDetail::native_mp_local_accuracy_baseline(*this, limit);
}

NativeMPLocalAccuracyTrial IntegratorBase::with_native_local_accuracy(
    const FloatMP& limit, const NativeMPLocalAccuracyProposal& proposal) const {
    auto trial = IntegrationDetail::retune_native_mp_producer(*this, limit, proposal);
    if (!trial.solver) trial.solver.reset(this->clone());
    return trial;
}

const ValidatedFunctionPatchFactory&
    IntegratorBase::function_factory() const {
    return this->_function_factory;
}

void IntegratorBase::_set_numerical_retry_floor(std::optional<StepSizeType> floor) {
    if (floor && (!is_finite(*floor) || !(*floor > StepSizeType(0u))))
        throw std::invalid_argument("Invalid exact numerical retry floor");
    _numerical_retry_floor = std::move(floor);
}

StepSizeType IntegratorBase::_effective_numerical_retry_floor(const StepSizeType& method_floor) const {
    if (!is_finite(method_floor) || !(method_floor > StepSizeType(0u)))
        throw std::invalid_argument("Invalid numerical producer retry floor");
    return _numerical_retry_floor && *_numerical_retry_floor > method_floor
        ? *_numerical_retry_floor : method_floor;
}

Void IntegratorBase::set_affine_preconditioning(
    AffinePreconditioningStrategy strategy, const ExactDouble& physical_maximum_error,
    const MinimumStepSize& minimum_step) {
    if ((strategy != AffinePreconditioningStrategy::TRANSLATE &&
         strategy != AffinePreconditioningStrategy::QR) ||
        !std::isfinite(physical_maximum_error.get_d()) ||
        !(physical_maximum_error > 0.0_x) ||
        !std::isfinite(minimum_step.value().get_d()) ||
        !(minimum_step.value() > 0.0_x)) {
        throw std::invalid_argument("Invalid affine preconditioning configuration");
    }
    _affine_configuration.emplace(AffineConfiguration{strategy, physical_maximum_error, minimum_step});
}

Void IntegratorBase::set_native_affine_preconditioning(
    AffinePreconditioningStrategy strategy, const FloatMP& physical_maximum_error,
    const MinimumStepSize& minimum_step) {
    if ((strategy != AffinePreconditioningStrategy::TRANSLATE &&
         strategy != AffinePreconditioningStrategy::QR) ||
        !is_finite(physical_maximum_error) ||
        !(physical_maximum_error > FloatMP(0u, physical_maximum_error.precision())) ||
        !std::isfinite(minimum_step.value().get_d()) ||
        !(minimum_step.value() > 0.0_x)) {
        throw std::invalid_argument("Invalid native affine preconditioning configuration");
    }
    _affine_configuration.emplace(AffineConfiguration{strategy, physical_maximum_error, minimum_step});
}

Void IntegratorBase::clear_affine_preconditioning() { _affine_configuration.reset(); }

std::optional<AffinePreconditioningStrategy> IntegratorBase::affine_preconditioning() const {
    if (!_affine_configuration) {
        return std::nullopt;
    }
    return _affine_configuration->strategy;
}

ExactDouble IntegratorBase::affine_physical_maximum_error() const {
    if (!_affine_configuration) {
        throw std::logic_error("Affine preconditioning is disabled");
    }
    const auto* exact = std::get_if<ExactDouble>(&_affine_configuration->physical_maximum_error);
    if (!exact) throw std::invalid_argument("Affine physical budget uses native MP arithmetic");
    return *exact;
}

FloatMP IntegratorBase::native_affine_physical_maximum_error(MultiplePrecision precision) const {
    if (!_affine_configuration)
        throw std::logic_error("Affine preconditioning is disabled");
    const auto& budget = _affine_configuration->physical_maximum_error;
    if (const auto* native = std::get_if<FloatMP>(&budget)) {
        if (native->precision() != precision)
            throw std::invalid_argument("Affine physical budget and selected arithmetic differ");
        return *native;
    }
    // A legacy exact dyadic allowance is embedded conservatively into the
    // selected arithmetic, never increased by rounding.
    return FloatMP(Dyadic(std::get<ExactDouble>(budget)), down, precision);
}

ExactDouble IntegratorBase::affine_minimum_step() const {
    if (!_affine_configuration) {
        throw std::logic_error("Affine preconditioning is disabled");
    }
    return _affine_configuration->minimum_step.value();
}

Void IntegratorBase::set_affine_bounder(const BounderInterface& bounder) {
    _affine_bounder_override.reset(bounder.clone());
}

Void IntegratorBase::clear_affine_bounder() { _affine_bounder_override.reset(); }

const BounderInterface& IntegratorBase::_default_affine_bounder() const {
    static const EulerBounder default_bounder;
    return default_bounder;
}

const BounderInterface& IntegratorBase::affine_bounder() const {
    return _affine_bounder_override ? *_affine_bounder_override : _default_affine_bounder();
}

Void IntegratorBase::set_affine_bounding_coordinates(AffineBoundingCoordinates coordinates) {
    if (coordinates != AffineBoundingCoordinates::NATIVE && coordinates != AffineBoundingCoordinates::PHYSICAL) {
        throw std::invalid_argument("Unknown affine bounding coordinates");
    }
    _affine_bounding_coordinates = coordinates;
}

AffineBoundingCoordinates IntegratorBase::affine_bounding_coordinates() const {
    return _affine_bounding_coordinates;
}

Void IntegratorBase::set_affine_endpoint_evaluation(AffineEndpointEvaluation evaluation) {
    if (evaluation != AffineEndpointEvaluation::NATIVE_ENDPOINT &&
        evaluation != AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION) {
        throw std::invalid_argument("Unknown affine endpoint evaluation");
    }
    _affine_endpoint_evaluation = evaluation;
}

AffineEndpointEvaluation IntegratorBase::affine_endpoint_evaluation() const {
    return _affine_endpoint_evaluation;
}

Void IntegratorBase::_validate_affine_request(const ValidatedIntegrationRequest& request) const {
    if (this->affine_bounding_coordinates() == AffineBoundingCoordinates::PHYSICAL &&
        (request.field_as<ValidatedVectorMultivariateFunction>() == nullptr ||
         request.has_explicit_time() || request.has_external_conditioning())) {
        throw std::invalid_argument("Physical affine bounding currently requires an autonomous equation");
    }
    if (this->affine_endpoint_evaluation() == AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION &&
        (!this->_supports_affine_flow_section_endpoint() ||
         request.field_as<ValidatedVectorMultivariateFunction>() == nullptr ||
         request.has_explicit_time() || request.has_external_conditioning())) {
        throw std::invalid_argument("Physical flow section requires an autonomous single-flow solver");
    }
}

ValidatedIntegrationStep IntegratorBase::step(const ValidatedIntegrationRequest& request) const {
    return this->_dispatch_step(request, nullptr);
}

ValidatedIntegrationStep IntegratorBase::step_at_precision(
    const ValidatedIntegrationRequest& request, const IntegrationStepSelection& selection) const {
    // The explicit DP facade is strict even while historical direct dispatch
    // still permits the legacy externally supplied factory representation.
    if (selection.native_mp_limit() == nullptr)
        this->_validate_step_precision(request);
    return this->_dispatch_step(request, nullptr, selection.native_mp_limit());
}

ValidatedIntegrationStep IntegratorBase::step_native(
    const ValidatedIntegrationRequest& request, const FloatMP& native_limit) const {
    return this->step_at_precision(request, IntegrationStepSelection(native_limit));
}

Void IntegratorBase::_validate_step_precision(
    const ValidatedIntegrationRequest& request, const FloatMP* native_limit) const {
    this->_validate_directional_request(request, native_limit);
    // A native prescribed tube is part of the arithmetic contract, even
    // if reconditioning subsequently blocks the numerical transaction.
    if (request.has_native_mp_bounding_box()) {
        if (native_limit == nullptr)
            throw std::invalid_argument("Native MP state tube requires native MP integration");
        const auto& bound = request.native_mp_bounding_box();
        for (SizeType i = 0u; i != bound.size(); ++i)
            if (bound[i].lower_raw().precision() != native_limit->precision() ||
                bound[i].upper_raw().precision() != native_limit->precision())
                throw std::invalid_argument("Native MP state tube and tolerance precision differ");
    }
    if (_affine_configuration) {
        if (native_limit != nullptr)
            (void)this->native_affine_physical_maximum_error(native_limit->precision());
        else
            (void)this->affine_physical_maximum_error();
    }
    using MPFactory = ScaledFunctionPatchFactory<ValidatedTaylorModelMP>;
    using MPVector = ValidatedVectorMultivariateTaylorFunctionModelMP;
    using MPScalar = ValidatedScalarMultivariateTaylorFunctionModelMP;
    const auto& interface = static_cast<const ValidatedFunctionPatchFactory::Interface&>(this->function_factory());
    const auto* mp_factory = dynamic_cast<const MPFactory*>(&interface);
    if (native_limit == nullptr) {
        if (mp_factory != nullptr ||
            (request.has_initial_mapping() && dynamic_cast<const MPVector*>(request.initial_mapping().raw_pointer()) != nullptr) ||
            request.native_symbolic_initial_mapping<FloatMP>() != nullptr ||
            (request._affine_continuation && request._affine_continuation->state.uses_native_mp()) ||
            (request.has_external_conditioning() &&
             (dynamic_cast<const MPScalar*>(request.initial_clock().raw_pointer()) != nullptr ||
              dynamic_cast<const MPVector*>(request.parameter_mapping().raw_pointer()) != nullptr)))
            throw std::invalid_argument("Native MP operands require explicit MP arithmetic");
        return;
    }
    const auto precision = native_limit->precision();
    if (!is_finite(*native_limit) || !(*native_limit > FloatMP(0u, precision)))
        throw std::invalid_argument("Native MP step requires a finite positive tolerance");
    // A producer can supply its own native representation without consulting
    // the configured patch factory. Check factory compatibility at its actual
    // use, rather than rejecting a producer merely for an unused DP factory.
    if (mp_factory != nullptr && mp_factory->properties().precision() != precision)
        throw std::invalid_argument("Native MP factory and selected arithmetic differ");
    const auto require_vector = [&](const ValidatedVectorMultivariateFunctionPatch& map) {
        const auto* native = dynamic_cast<const MPVector*>(map.raw_pointer());
        if (native == nullptr || native->precision() != precision)
            throw std::invalid_argument("Native MP vector map and selected arithmetic differ");
    };
    if (request.has_initial_mapping()) require_vector(request.initial_mapping());
    if (const auto* state = request.native_symbolic_initial_mapping<FloatMP>())
        if (state->precision() != precision)
            throw std::invalid_argument("Native MP symbolic state and selected arithmetic differ");
    if (request.has_external_conditioning()) {
        require_vector(request.parameter_mapping());
        const auto* clock = dynamic_cast<const MPScalar*>(request.initial_clock().raw_pointer());
        if (clock == nullptr || clock->precision() != precision)
            throw std::invalid_argument("Native MP clock and selected arithmetic differ");
    }
    if (request._affine_continuation && request._affine_continuation->state.uses_native_mp())
        require_vector(request._affine_continuation->state.normalised_mapping());
}

ValidatedIntegrationStep IntegratorBase::_dispatch_step(
    const ValidatedIntegrationRequest& source,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated,
    const FloatMP* native_limit,
    IntegrationDetail::TypedNativeCoordinatedAccuracyCandidate<FloatMP>* native_coordinated) const {
    IntegrationDetail::AffineProfileTimer step_timer(IntegrationDetail::AffineProfileStage::Step);
    if (native_coordinated != nullptr && native_limit == nullptr)
        throw std::invalid_argument("Native MP controller requires a native numerical tolerance");
    const auto* native_symbolic_policy = std::get_if<SymbolicRemainderPolicy>(&_remainder_policy);
    // Preserve only the historical direct external-factory contract pending
    // retirement of legacy dispatch. Explicit selection and common evidence
    // transactions must not inherit that representation-dependent behaviour.
    const bool legacy_direct = native_limit == nullptr && !_explicit_native_mp_factory &&
        !_qualify_numerical_producer && coordinated == nullptr && !_affine_configuration &&
        native_symbolic_policy == nullptr && !source.has_external_conditioning() &&
        !source.inherited_parameter_partition().has_value() && !source.has_native_mp_bounding_box();
    if (legacy_direct)
        this->_validate_directional_request(source);
    else
        this->_validate_step_precision(source, native_limit);
    if (native_limit == nullptr && source.native_symbolic_initial_mapping<FloatMP>() != nullptr)
        throw std::invalid_argument("Native MP symbolic state requires native MP dispatch");
    if (native_limit != nullptr) {
        if (!is_finite(*native_limit) || !(*native_limit > FloatMP(0u, native_limit->precision())))
            throw std::invalid_argument("Native MP step requires a finite positive tolerance");
        if (coordinated != nullptr ||
            (native_symbolic_policy != nullptr && !_affine_configuration && source._affine_continuation) ||
            (native_symbolic_policy == nullptr && source.has_symbolic_initial_mapping()) ||
            source.native_symbolic_initial_mapping<FloatDP>() != nullptr ||
            (source._affine_continuation && !source._affine_continuation->state.uses_native_mp()) ||
            source.has_affine_local_bound() ||
            source.field_as<ValidatedVectorMultivariateFunction>() == nullptr) {
            throw std::invalid_argument("Native MP step requires supported equation policies");
        }
        if (native_coordinated != nullptr) {
            const auto& configuration = native_coordinated->configuration;
            IntegrationDetail::validate_coordinated_accuracy_precision(configuration, native_limit->precision());
            for (const auto* target : {&configuration.targets.reach, &configuration.targets.endpoint}) {
                if (*target)
                    IntegrationDetail::validate_composition_accuracy_targets(source.initial().dimension(), **target);
            }
        }
    }
    // A box-only controlled first step needs an actual carried chart for
    // Horner composition, not the producer's internal trivial observation.
    // Take its policy from the original configured factory, before any
    // numerical retuning. Never replace a caller's explicit map or policy.
    std::optional<ValidatedIntegrationRequest> prepared_initial;
    const bool controlled_projection =
        (native_coordinated != nullptr && native_coordinated->supports_prepared_composition()) ||
        (_qualify_numerical_producer && coordinated != nullptr && coordinated->supports_prepared_composition());
    if (controlled_projection &&
        source.field_as<ValidatedVectorMultivariateFunction>() != nullptr &&
        !source.has_initial_mapping() && !source.has_symbolic_initial_mapping() &&
        !source.has_external_conditioning() && !source.has_affine_local_bound()) {
        const auto chart = product(source.initial(), source.constant_parameter_domain());
        const auto projection = [&]<class Raw>(typename Raw::PrecisionType precision) {
            using Native = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
            auto mapping = IntegrationDetail::checked_typed_native_factory_projection<Raw>(
                this->function_factory(), chart, source.initial().dimension(), precision);
            const auto& native = dynamic_cast<const Native&>(*mapping.raw_pointer());
            const auto properties = native.properties();
            if (!properties.supports_graded_threshold_trials() ||
                !properties.hard_degree_cap() || !properties.absolute_sweep_threshold())
                throw std::invalid_argument("Composition budget requires a carried sweeper supporting graded threshold trials");
            return mapping;
        };
        auto mapping = native_limit != nullptr
            ? projection.template operator()<FloatMP>(native_limit->precision())
            : projection.template operator()<FloatDP>(dp);
        prepared_initial.emplace(source);
        prepared_initial->_initial_mapping = std::move(mapping);
        prepared_initial->validate();
    }
    const auto& request = prepared_initial ? *prepared_initial : source;
    // All internal synchronous local solver calls belong to the same
    // top-level numerical transaction. Only its returned result may
    // publish a bounding hint. No mutable integrator/clone history.
    auto dispatch = [&]() -> ValidatedIntegrationStep {
        if (native_limit != nullptr) {
            if (_affine_configuration)
                return this->_affine_step_native<FloatMP>(request, native_symbolic_policy,
                    native_coordinated, native_limit);
            if (request.has_external_conditioning()) {
                // Use the same prepared equation and explicit conditioning
                // maps as the affine transaction, but keep physical state
                // coordinates. The numerical time is elapsed time; the
                // clock and fixed parameters remain correlated with the map.
                using namespace IntegrationDetail;
                if (!request.step_size_is_maximum() || request.has_bounding_box() ||
                    request.has_native_mp_bounding_box() ||
                    (!request.has_initial_mapping() && !request.has_symbolic_initial_mapping()))
                    throw std::invalid_argument("Native MP correlated equation requires an adaptive unbounded request");
                using ConditionedModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
                const auto precision = native_limit->precision();
                const auto symbolic = native_symbolic_policy != nullptr
                    ? std::optional(prepare_native_symbolic_initial_state<FloatMP>(
                          request, this->function_factory(), *native_symbolic_policy, precision))
                    : std::nullopt;
                // The materialized state is only the observation map. The
                // actual symbolic state and its perturbation segment remain
                // part of the same prepared transaction.
                const auto mapping = symbolic
                    ? ValidatedVectorMultivariateFunctionPatch(symbolic->materialize())
                    : request.initial_mapping();
                const auto* native_mapping = dynamic_cast<const ConditionedModel*>(mapping.raw_pointer());
                if (native_mapping == nullptr || native_mapping->precision() != precision)
                    throw std::invalid_argument("Conditioned state and native tolerance precision differ");
                const auto conditioning = StepOrchestration::prepare_conditioning(
                    request.initial_clock(), request.parameter_mapping(), symbolic.has_value());
                const auto* native_conditioning = dynamic_cast<const ConditionedModel*>(conditioning.mapping.raw_pointer());
                if (native_conditioning == nullptr || native_conditioning->precision() != precision)
                    throw std::invalid_argument("Conditioning and native tolerance precision differ");
                const auto physical = symbolic
                    ? native_symbolic_flow_domain(*symbolic)
                    : outward_function_chart(native_mapping->range(), precision);
                const auto clocked = StepOrchestration::conditioned_equation_field(
                    *request.field_as<ValidatedVectorMultivariateFunction>(), mapping.result_size(),
                    request.parameter_mapping().result_size());
                const ValidatedIntegrationRequest numerical(clocked, physical, StepSizeType(0u),
                    suggest(request.time_step()), conditioning.domain);
                const PreparedNumericalStep prepared(numerical, mapping.domain(),
                    request.inherited_parameter_partition(), mapping, &conditioning.mapping, &request,
                    symbolic ? &*symbolic : nullptr);
                return this->_accept_mp_producer(prepared, *native_limit, {}, {}, nullptr, native_coordinated);
            }
            if (native_symbolic_policy != nullptr) {
                using namespace IntegrationDetail;
                const auto previous = prepare_native_symbolic_initial_state<FloatMP>(
                    request, this->function_factory(), *native_symbolic_policy, native_limit->precision());
                auto numerical = request;
                numerical._initial = native_symbolic_flow_domain(previous);
                if (request.has_bounding_box() || request.has_native_mp_bounding_box()) {
                    if (!native_compression_box_fits<FloatMP>(native_symbolic_segment_box(previous),
                        previous.precision(), request))
                        throw std::invalid_argument("Symbolic initial segment is outside the supplied state bound");
                }
                numerical._inherited_parameter_partition.reset();
                numerical._initial_mapping.reset();
                numerical._affine_continuation.reset();
                numerical._directional_continuations.reset();
                numerical._clear_symbolic_initial_mapping();
                numerical.validate();
                const ValidatedVectorMultivariateFunctionPatch observation(previous.materialize());
                const PreparedNumericalStep prepared(numerical, previous.domain(),
                    request.inherited_parameter_partition(), observation, nullptr, nullptr, &previous);
                return this->_accept_mp_producer(prepared, *native_limit, {}, {}, nullptr, native_coordinated);
            }
            return this->_accept_mp_producer(IntegrationDetail::PreparedNumericalStep(request),
                *native_limit, {}, {}, nullptr, native_coordinated);
        }
        const auto* symbolic_policy = std::get_if<SymbolicRemainderPolicy>(&_remainder_policy);
        if (_qualify_numerical_producer &&
            ((coordinated != nullptr &&
              ((!coordinated->supports_prepared_local_only() &&
                !(coordinated->supports_prepared_composition() &&
                  (symbolic_policy != nullptr || request.has_initial_mapping()))) ||
               request.field_as<ValidatedVectorMultivariateFunction>() == nullptr)) ||
             ((symbolic_policy != nullptr || request.has_external_conditioning()) &&
                 request.field_as<ValidatedVectorMultivariateFunction>() == nullptr &&
                 !(!_affine_configuration && request.has_external_conditioning() &&
                   request.field_as<ValidatedTimedBoxMultifunctionInterface>() != nullptr &&
                   (symbolic_policy == nullptr || dynamic_cast<const TaylorMultifunctionIntegrator*>(this) != nullptr ||
                    dynamic_cast<const SelectedParametricMultifunctionIntegrator*>(this) != nullptr))) ||
             request.has_affine_local_bound() ||
             (symbolic_policy == nullptr && request.has_symbolic_initial_mapping()))) {
            throw std::invalid_argument("Numerical producer qualification does not support this dispatch configuration");
        }
        if (symbolic_policy == nullptr && request.has_symbolic_initial_mapping() && !request.has_initial_mapping()) {
            throw std::invalid_argument("A native symbolic initial map requires the symbolic remainder policy");
        }
        if (!_affine_configuration && request.has_external_conditioning() && !request.has_affine_local_bound()) {
            if (request.field_as<ValidatedVectorMultivariateFunction>() != nullptr)
                return this->_conditioned_equation_step(request, symbolic_policy, coordinated);
            return this->_conditioned_inclusion_step(request, symbolic_policy, coordinated);
        }
        if (symbolic_policy != nullptr && !_affine_configuration) {
            return this->_symbolic_step(request, *symbolic_policy, coordinated);
        }
        if (!_affine_configuration) {
            if (request.has_external_conditioning() || request.has_affine_local_bound()) {
                throw std::invalid_argument("External affine conditioning and local bounds require enabled affine continuation");
            }
            if (coordinated != nullptr && !_qualify_numerical_producer) {
                auto numerical = request;
                numerical._time_step = coordinated->attempt.dispatched_duration.value();
                if (request.has_initial_mapping())
                    numerical._initial = cast_exact_box(UpperBoxType(request.initial_mapping().range()));
                numerical._inherited_parameter_partition.reset();
                numerical._initial_mapping.reset();
                numerical._affine_continuation.reset();
                numerical._clear_symbolic_initial_mapping();
                numerical._directional_continuations.reset();
                numerical.validate();
                if (request.field_as<ValidatedVectorMultivariateFunction>() == nullptr) {
                    const auto previous = request.has_initial_mapping()
                                            ? request.initial_mapping()
                                            : this->function_factory().create_projection(
                                                  product(request.initial(), request.constant_parameter_domain()),
                                                  range(0u, request.initial().dimension()));
                    return this->_interval_inclusion_step(numerical, previous, nullptr, coordinated);
                }
                return this->_interval_equation_step(request, std::move(numerical), nullptr, coordinated);
            }
            const auto finish = [&](ValidatedIntegrationStep& result) {
                if (coordinated == nullptr && this->directional_continuation_enabled())
                    this->_attach_directional_continuation(request, result);
                return true;
            };
            // Both paths share the ordinary preparation and completion
            // boundary. The qualified path owns the entire tentative step.
            if (_qualify_numerical_producer)
                return this->_accept_numerical_producer(IntegrationDetail::PreparedNumericalStep(request), finish, {}, coordinated);
            auto result = this->_unconditioned_step(request);
            (void)finish(result);
            return result;
        }
        return this->_affine_step(request, symbolic_policy, coordinated);
    };
    // Attach optional physical observables only to the assembled native result,
    // never to tentative local candidates or affine coordinate representations.
    auto finish = [&]() {
        auto result = dispatch();
        if (native_limit != nullptr && this->directional_continuation_enabled()) {
            const auto precision = native_limit->precision();
            const auto symbolic = native_symbolic_policy != nullptr
                ? std::optional(IntegrationDetail::prepare_native_symbolic_initial_state<FloatMP>(
                    request, this->function_factory(), *native_symbolic_policy, precision))
                : std::nullopt;
            this->_attach_native_directional_continuation<FloatMP>(
                request, result, precision, symbolic ? &*symbolic : nullptr);
        }
        return result;
    };
    if (IntegrationDetail::ScopedBoundingSearch::current() != nullptr)
        return finish();
    IntegrationDetail::ScopedBoundingSearch search(request._inherited_bounding_partition_history,
        _affine_configuration.has_value() || static_cast<bool>(request._affine_continuation) ||
        request.has_external_conditioning());
    auto result = finish();
    result._bounding_partition_history = search.accepted(result.time_step());
    return result;
}

} // namespace Ariadne
