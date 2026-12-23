/***************************************************************************
 *            src/validated_step_integrator.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/validated_step_integrator.cpp
 *  @brief Validated numerical integration requests and solver bridges.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>

#include "affine_step_profile.hpp"
#include "bounding_search_context.hpp"
#include "coordinated_accuracy_controller.hpp"
#include "flow_argument_coordinates.hpp"
#include "function/symbolic_function.hpp"
#include "function/taylor_function.hpp"
#include "integration/exponential_integration_profile.hpp"
#include "integration/flow_composition_profile.hpp"
#include "integration/integrator.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "integration/validated_integration_request.hpp"
#include "local_step_metadata.hpp"
#include "numerical_producer.hpp"
#include "sweeping_step_profile.hpp"

namespace Ariadne {

namespace {

// The prescribed numerical chart always contains absolute time. A
// parameter-only equation needs only a projection, not a new uncertain
// input or a change to the original trajectory-constant parameter domain.
ValidatedVectorMultivariateFunction timed_equation_field(
    const ValidatedVectorMultivariateFunction& field, SizeType n, SizeType np) {
    if (np == 0u || field.result_size() != n || field.argument_size() != n + np) {
        return field;
    }
    const auto coordinates = ValidatedScalarMultivariateFunction::coordinates(n + 1u + np);
    List<ValidatedScalarMultivariateFunction> arguments;
    for (SizeType i = 0u; i != n; ++i) {
        arguments.append(coordinates[i]);
    }
    for (SizeType i = 0u; i != np; ++i) {
        arguments.append(coordinates[n + 1u + i]);
    }
    return compose(field, ValidatedVectorMultivariateFunction(arguments));
}

} // namespace

ValidatedIntegrationRequest::ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                                         const ExactBoxType& initial,
                                                         const Suggestion<StepSizeType>& maximum_step,
                                                         const StepSizeType& initial_time)
    : _field(field), _initial(initial), _time_step(static_cast<const StepSizeType&>(maximum_step)),
      _initial_time(initial_time), _maximum_step(true) {
    this->validate();
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& initial,
    const Suggestion<StepSizeType>& maximum_step, const StepSizeType& initial_time)
    : _field(field), _initial(0u), _time_step(maximum_step.suggestion()),
      _initial_time(initial_time), _initial_mapping(initial), _maximum_step(true) {
    const SizeType n = initial.result_size();
    if (n == 0u) {
        throw std::invalid_argument("Initial state mapping must have a physical state");
    }
    _initial = cast_exact_box(UpperBoxType(initial.range()));
    this->validate();
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(
    const ValidatedVectorMultivariateFunction& field, const SymbolicTaylorState& initial,
    const Suggestion<StepSizeType>& maximum_step, const StepSizeType& initial_time)
    : ValidatedIntegrationRequest(field, symbolic_flow_domain(initial), maximum_step, initial_time) {
    _symbolic_initial_mapping = std::make_shared<const SymbolicTaylorState>(initial);
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(
    const ValidatedVectorMultivariateFunction& field, const SymbolicTaylorState& initial,
    const StepSizeType& time_step, const UpperBoxType& bounding_box, const StepSizeType& initial_time)
    : ValidatedIntegrationRequest(field, symbolic_flow_domain(initial), time_step, bounding_box, initial_time) {
    _symbolic_initial_mapping = std::make_shared<const SymbolicTaylorState>(initial);
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(
    const ValidatedVectorMultivariateFunction& field, const SymbolicTaylorState& initial,
    const StepSizeType& initial_time, const StepSizeType& time_step,
    const ExactBoxType& constant_parameters, const UpperBoxType& bounding_box)
    : ValidatedIntegrationRequest(field, symbolic_flow_domain(initial), initial_time, time_step,
                                  constant_parameters, bounding_box) {
    this->_set_symbolic_initial_mapping(initial);
}

void ValidatedIntegrationRequest::_set_symbolic_initial_mapping(const SymbolicTaylorState& initial) {
    const SizeType n = initial.result_size();
    const SizeType p = _constant_parameter_domain.dimension();
    if (p != 0u && (initial.argument_size() < n + p ||
                    !(initial.domain()[range(n, n + p)] == _constant_parameter_domain))) {
        throw std::invalid_argument("Symbolic continuation must reuse the original trajectory-constant parameter domain");
    }
    _symbolic_initial_mapping = std::make_shared<const SymbolicTaylorState>(initial);
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                                         const ValidatedIntegrationStep& previous,
                                                         const Suggestion<StepSizeType>& maximum_step)
    : ValidatedIntegrationRequest(field, previous, static_cast<const StepSizeType&>(maximum_step), previous.evolve()) {
    _maximum_step = true;
    _bounding_box.reset();
    this->validate();
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                                         const ExactBoxType& initial,
                                                         const StepSizeType& time_step,
                                                         const UpperBoxType& bounding_box,
                                                         const StepSizeType& initial_time) : _field(field), _initial(initial), _time_step(time_step),
                                                                                             _initial_time(initial_time), _bounding_box(bounding_box) {
    this->validate();
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(std::reference_wrapper<const ValidatedBoxMultifunctionInterface> field,
                                                         const ExactBoxType& initial,
                                                         const StepSizeType& time_step,
                                                         const UpperBoxType& bounding_box,
                                                         const StepSizeType& initial_time) : _field(field), _initial(initial), _time_step(time_step),
                                                                                             _initial_time(initial_time), _bounding_box(bounding_box) {
    this->validate();
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& initial_time, const StepSizeType& duration, const ExactBoxType& constant_parameters,
    std::optional<UpperBoxType> bound)
    : _field(timed_equation_field(field, initial.dimension(), constant_parameters.dimension())),
      _initial(initial), _time_step(duration), _initial_time(initial_time), _bounding_box(std::move(bound)),
      _maximum_step(!_bounding_box.has_value()), _has_explicit_time(true), _constant_parameter_domain(constant_parameters) {
    this->validate();
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& initial_time, const StepSizeType& time_step,
    const ExactBoxType& constant_parameters, const UpperBoxType& bounding_box)
    : ValidatedIntegrationRequest(field, initial, initial_time, time_step,
                                  constant_parameters, std::optional(bounding_box)) {}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(
    const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
    const StepSizeType& initial_time, const Suggestion<StepSizeType>& maximum_step,
    const ExactBoxType& constant_parameters)
    : ValidatedIntegrationRequest(field, initial, initial_time, maximum_step.suggestion(),
                                  constant_parameters, std::nullopt) {}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(
    const ValidatedVectorMultivariateFunction& field, const ValidatedVectorMultivariateFunctionPatch& initial,
    const StepSizeType& initial_time, const Suggestion<StepSizeType>& maximum_step,
    const ExactBoxType& constant_parameters)
    : ValidatedIntegrationRequest(timed_equation_field(field, initial.result_size(), constant_parameters.dimension()),
                                  initial, maximum_step, initial_time) {
    _has_explicit_time = true;
    _constant_parameter_domain = constant_parameters;
    this->validate();
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(
    const ValidatedVectorMultivariateFunction& field, const SymbolicTaylorState& initial,
    const StepSizeType& initial_time, const Suggestion<StepSizeType>& maximum_step,
    const ExactBoxType& constant_parameters)
    : ValidatedIntegrationRequest(field, symbolic_flow_domain(initial), initial_time,
                                  maximum_step, constant_parameters) {
    this->_set_symbolic_initial_mapping(initial);
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(std::reference_wrapper<const ValidatedTimedBoxMultifunctionInterface> field,
                                                         const ExactBoxType& initial,
                                                         const StepSizeType& initial_time,
                                                         const StepSizeType& time_step,
                                                         const ExactBoxType& constant_parameters,
                                                         const UpperBoxType& bounding_box) : _field(field), _initial(initial), _time_step(time_step),
                                                                                             _initial_time(initial_time), _bounding_box(bounding_box),
                                                                                             _has_explicit_time(true),
                                                                                             _constant_parameter_domain(constant_parameters) {
    this->validate();
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                                         const ValidatedIntegrationStep& previous,
                                                         const StepSizeType& time_step,
                                                         const UpperBoxType& bounding_box) : _field(previous.has_explicit_time() ? timed_equation_field(field, previous.evolve().dimension(),
                                                                                                                                                        previous.constant_parameter_domain().dimension())
                                                                                                                                 : field),
                                                                                             _initial(continuation_domain(previous)),
                                                                                             _time_step(time_step), _initial_time(previous.final_time()),
                                                                                             _bounding_box(bounding_box),
                                                                                             _initial_mapping(previous.has_evolve_model()
                                                                                                                  ? std::optional<ValidatedVectorMultivariateFunctionPatch>(previous.evolve_model())
                                                                                                                  : std::nullopt),
                                                                                             _affine_continuation(previous._affine_continuation),
                                                                                             _directional_continuations(previous._directional_continuations),
                                                                                             _inherited_parameter_partition(previous._parameter_partition),
                                                                                             _inherited_bounding_partition_history(previous._bounding_partition_history),
                                                                                             _has_explicit_time(previous.has_explicit_time()),
                                                                                             _constant_parameter_domain(previous.constant_parameter_domain()) {
    if (previous._symbolic_continuation) {
        _symbolic_initial_mapping = std::shared_ptr<const SymbolicTaylorState>(
            previous._symbolic_continuation, &previous._symbolic_continuation->evolve_model());
    }
    if (_initial_mapping && _constant_parameter_domain.dimension() == 0u)
        _initial = cast_exact_box(UpperBoxType(_initial_mapping->range()));
    this->validate();
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(std::reference_wrapper<const ValidatedBoxMultifunctionInterface> field,
                                                         const ValidatedIntegrationStep& previous,
                                                         const StepSizeType& time_step,
                                                         const UpperBoxType& bounding_box) : _field(field), _initial(continuation_domain(previous)),
                                                                                             _time_step(time_step), _initial_time(previous.final_time()),
                                                                                             _bounding_box(bounding_box),
                                                                                             _initial_mapping(previous.has_evolve_model()
                                                                                                                  ? std::optional<ValidatedVectorMultivariateFunctionPatch>(previous.evolve_model())
                                                                                                                  : std::nullopt),
                                                                                             _affine_continuation(previous._affine_continuation),
                                                                                             _directional_continuations(previous._directional_continuations),
                                                                                             _inherited_parameter_partition(previous._parameter_partition),
                                                                                             _inherited_bounding_partition_history(previous._bounding_partition_history),
                                                                                             _has_explicit_time(previous.has_explicit_time()),
                                                                                             _constant_parameter_domain(previous.constant_parameter_domain()) {
    if (previous._symbolic_continuation) {
        _symbolic_initial_mapping = std::shared_ptr<const SymbolicTaylorState>(
            previous._symbolic_continuation, &previous._symbolic_continuation->evolve_model());
    }
    if (_initial_mapping && _constant_parameter_domain.dimension() == 0u)
        _initial = cast_exact_box(UpperBoxType(_initial_mapping->range()));
    this->validate();
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(std::reference_wrapper<const ValidatedTimedBoxMultifunctionInterface> field,
                                                         const ValidatedIntegrationStep& previous,
                                                         const StepSizeType& time_step,
                                                         const UpperBoxType& bounding_box) : _field(field), _initial(continuation_domain(previous)),
                                                                                             _time_step(time_step), _initial_time(previous.final_time()),
                                                                                             _bounding_box(bounding_box),
                                                                                             _initial_mapping(previous.has_evolve_model()
                                                                                                                  ? std::optional<ValidatedVectorMultivariateFunctionPatch>(previous.evolve_model())
                                                                                                                  : std::nullopt),
                                                                                             _affine_continuation(previous._affine_continuation),
                                                                                             _directional_continuations(previous._directional_continuations),
                                                                                             _inherited_parameter_partition(previous._parameter_partition),
                                                                                             _inherited_bounding_partition_history(previous._bounding_partition_history),
                                                                                             _has_explicit_time(true),
                                                                                             _constant_parameter_domain(previous.constant_parameter_domain()) {
    if (previous._symbolic_continuation) {
        _symbolic_initial_mapping = std::shared_ptr<const SymbolicTaylorState>(
            previous._symbolic_continuation, &previous._symbolic_continuation->evolve_model());
    }
    if (_initial_mapping && _constant_parameter_domain.dimension() == 0u)
        _initial = cast_exact_box(UpperBoxType(_initial_mapping->range()));
    this->validate();
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(
    Field field, const ValidatedVectorMultivariateFunctionPatch& initial,
    const ValidatedScalarMultivariateFunctionPatch& clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    const StepSizeType& duration, std::optional<UpperBoxType> physical_bound,
    bool maximum_step)
    : _field(std::move(field)), _initial(0u), _time_step(duration),
      _initial_time(0u), _bounding_box(std::move(physical_bound)),
      _initial_mapping(initial), _external_conditioning(ExternalConditioning{clock, parameters}),
      _maximum_step(maximum_step) {
    const SizeType n = initial.result_size();
    if (n == 0u || !(clock.domain() == initial.domain()) || !(parameters.domain() == initial.domain())) {
        throw std::invalid_argument("External conditioning must share the original state-map domain");
    }
    _initial = cast_exact_box(UpperBoxType(initial.range()));
    this->validate();
}

ValidatedIntegrationRequest ValidatedIntegrationRequest::with_conditioning(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& initial,
    const ValidatedScalarMultivariateFunctionPatch& clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    const Suggestion<StepSizeType>& maximum_step) {
    return ValidatedIntegrationRequest(Field(field), initial, clock, parameters,
                                       maximum_step.suggestion(), std::nullopt, true);
}

ValidatedIntegrationRequest ValidatedIntegrationRequest::with_conditioning(
    const ValidatedVectorMultivariateFunction& field,
    const SymbolicTaylorState& initial,
    const ValidatedScalarMultivariateFunctionPatch& clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    const Suggestion<StepSizeType>& maximum_step) {
    auto request = with_conditioning(field, ValidatedVectorMultivariateFunctionPatch(initial.materialize()),
                                     clock, parameters, maximum_step);
    request._initial_mapping.reset();
    request._set_symbolic_initial_mapping(initial);
    return request;
}

ValidatedIntegrationRequest ValidatedIntegrationRequest::with_conditioning(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationStep& previous,
    const ValidatedScalarMultivariateFunctionPatch& clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    const Suggestion<StepSizeType>& maximum_step) {
    auto request = with_conditioning(field, previous.evolve_model(), clock, parameters, maximum_step);
    request._affine_continuation = previous._affine_continuation;
    request._directional_continuations = previous._directional_continuations;
    request._inherited_parameter_partition = previous._parameter_partition;
    request._inherited_bounding_partition_history = previous._bounding_partition_history;
    if (previous._symbolic_continuation) {
        request._symbolic_initial_mapping = std::shared_ptr<const SymbolicTaylorState>(
            previous._symbolic_continuation, &previous._symbolic_continuation->evolve_model());
    }
    return request;
}

ValidatedIntegrationRequest ValidatedIntegrationRequest::with_conditioning(
    std::reference_wrapper<const ValidatedTimedBoxMultifunctionInterface> field,
    const ValidatedVectorMultivariateFunctionPatch& initial,
    const ValidatedScalarMultivariateFunctionPatch& clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    const StepSizeType& duration, const UpperBoxType& physical_bound) {
    return ValidatedIntegrationRequest(Field(field), initial, clock, parameters,
                                       duration, physical_bound, false);
}

ValidatedIntegrationRequest ValidatedIntegrationRequest::with_conditioning(
    std::reference_wrapper<const ValidatedTimedBoxMultifunctionInterface> field,
    const ValidatedIntegrationStep& previous,
    const ValidatedScalarMultivariateFunctionPatch& clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    const StepSizeType& duration, const UpperBoxType& physical_bound) {
    auto request = with_conditioning(field, previous.evolve_model(), clock, parameters, duration, physical_bound);
    request._affine_continuation = previous._affine_continuation;
    request._directional_continuations = previous._directional_continuations;
    request._inherited_parameter_partition = previous._parameter_partition;
    request._inherited_bounding_partition_history = previous._bounding_partition_history;
    if (previous._symbolic_continuation) {
        request._symbolic_initial_mapping = std::shared_ptr<const SymbolicTaylorState>(
            previous._symbolic_continuation, &previous._symbolic_continuation->evolve_model());
    }
    return request;
}

void ValidatedIntegrationRequest::set_affine_local_bound(const UpperBoxType& bound) {
    const auto exact_bound = cast_exact_box(bound);
    if (bound.dimension() != _initial.dimension() || exact_bound.is_empty() || !exact_bound.is_bounded()) {
        throw std::invalid_argument("Invalid affine local bound");
    }
    _affine_local_bound = bound;
}

const ValidatedScalarMultivariateFunctionPatch& ValidatedIntegrationRequest::initial_clock() const {
    if (!_external_conditioning) {
        throw std::logic_error("No external clock in this request");
    }
    return _external_conditioning->clock;
}

const ValidatedVectorMultivariateFunctionPatch& ValidatedIntegrationRequest::parameter_mapping() const {
    if (!_external_conditioning) {
        throw std::logic_error("No external parameter map in this request");
    }
    return _external_conditioning->parameters;
}

ExactBoxType ValidatedIntegrationRequest::continuation_domain(const ValidatedIntegrationStep& previous) {
    if (previous.has_evolve_model()) {
        const SizeType n = previous.evolve().dimension();
        if (previous.evolve_model().argument_size() < n)
            return cast_exact_box(previous.evolve());
        return ExactBoxType(previous.evolve_model().domain()[range(0u, n)]);
    }
    return cast_exact_box(previous.evolve());
}

const ValidatedIntegrationRequest::Field& ValidatedIntegrationRequest::field() const { return _field; }

const ExactBoxType& ValidatedIntegrationRequest::initial() const { return _initial; }

const StepSizeType& ValidatedIntegrationRequest::time_step() const { return _time_step; }

const StepSizeType& ValidatedIntegrationRequest::initial_time() const { return _initial_time; }

bool ValidatedIntegrationRequest::step_size_is_maximum() const { return _maximum_step; }

bool ValidatedIntegrationRequest::has_bounding_box() const { return _bounding_box.has_value(); }

const UpperBoxType& ValidatedIntegrationRequest::bounding_box() const {
    if (!has_bounding_box()) {
        throw std::logic_error("The adaptive request leaves the state bound to the solver");
    }
    return *_bounding_box;
}

bool ValidatedIntegrationRequest::has_explicit_time() const { return _has_explicit_time; }

const ExactBoxType& ValidatedIntegrationRequest::constant_parameter_domain() const {
    return _constant_parameter_domain;
}

bool ValidatedIntegrationRequest::has_initial_mapping() const { return _initial_mapping.has_value(); }

const ValidatedVectorMultivariateFunctionPatch& ValidatedIntegrationRequest::initial_mapping() const {
    if (not _initial_mapping) {
        throw std::logic_error("This integration request has no initial mapping");
    }
    return *_initial_mapping;
}

void ValidatedIntegrationRequest::validate() const {
    if (_maximum_step && !field_as<ValidatedVectorMultivariateFunction>()) {
        throw std::invalid_argument("Adaptive step requests require a single-valued equation field");
    }
    if (not(_time_step > StepSizeType(0u)) ||
        (_bounding_box && _initial.dimension() != _bounding_box->dimension())) {
        throw std::invalid_argument("Validated integration request has incompatible dimensions or duration");
    }
    if (_constant_parameter_domain.dimension() != 0u && not _has_explicit_time) {
        throw std::invalid_argument("Trajectory-constant equation parameters require explicit-time field semantics");
    }
    if (_initial_mapping) {
        if (_initial_mapping->result_size() != _initial.dimension()) {
            throw std::invalid_argument("Validated continuation mapping has an incompatible result size");
        }
    }
    if (_initial_mapping && _constant_parameter_domain.dimension() != 0u) {
        const SizeType n = _initial.dimension();
        const SizeType p = _constant_parameter_domain.dimension();
        if (_initial_mapping->argument_size() < n + p ||
            not(_initial_mapping->domain()[range(n, n + p)] ==
                _constant_parameter_domain)) {
            throw std::invalid_argument("Continuation must reuse the original trajectory-constant parameter domain");
        }
    }
}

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
                        *outer, *inner, *target, branch, suggestions));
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

ValidatedIntegrationStep compose_interval_flow_step(
    const ValidatedIntegrationStep& local,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated = nullptr,
    const PreconditionedState* frame = nullptr,
    const ValidatedIntegrationStep* native_local = nullptr,
    const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr) {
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

} // namespace

ValidatedIntegrationStep compose_validated_flow_step(
    const ValidatedIntegrationStep& local,
    const ValidatedVectorMultivariateFunctionPatch& previous) {
    return compose_interval_flow_step(local, previous);
}

namespace {

// Map only the output. Local time and fixed parameter arguments are unchanged.
ValidatedVectorMultivariateFunctionPatch physical_flow_patch(
    const ValidatedVectorMultivariateFunctionPatch& local,
    const PreconditionedState& previous,
    const ValidatedFunctionPatchFactory& factory) {
    const SizeType n = previous.centre().size();
    if (local.result_size() != n) {
        throw std::invalid_argument("Preconditioned flow has incompatible output dimension");
    }
    auto physical = factory.create_zeros(n, local.domain());
    for (SizeType i = 0u; i != n; ++i) {
        physical[i] = factory.create_constant(local.domain(), previous.centre()[i]);
        for (SizeType j = 0u; j != n; ++j) {
            if (previous.linear_map()[i][j].get_d() != 0.0) {
                physical[i] = physical[i] + local[j] * FloatDPBounds(previous.linear_map()[i][j]);
            }
        }
    }
    return physical;
}

//! \brief Evaluate a physical flow after reconstruction, before carried composition.
//! \details Used both for the historical rectangular flow and for a
//! global numerical point with its separate covering-scoped correction.
ValidatedVectorMultivariateFunctionPatch physical_flow_section(
    const ValidatedVectorMultivariateFunctionPatch& reach, SizeType time_index,
    const StepSizeType& time, const ExactBoxType& endpoint_domain) {
    if (time_index >= reach.argument_size() ||
        time < reach.domain()[time_index].lower_bound() ||
        time > reach.domain()[time_index].upper_bound())
        throw std::invalid_argument("Physical flow section excludes the final time");
    ValidatedVectorMultivariateFunctionPatch section(partial_evaluate(reach, time_index, time));
    if (section.domain() != endpoint_domain)
        throw std::invalid_argument("Physical flow section has incompatible endpoint domain");
    return section;
}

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

void check_preconditioned_arguments(const ValidatedVectorMultivariateFunction& field,
                                    const PreconditionedState& previous,
                                    const ExactBoxType& parameters,
                                    bool timed,
                                    const ExactDouble& tolerance,
                                    bool external_conditioning = false) {
    const SizeType n = previous.centre().size();
    const SizeType np = parameters.dimension();
    const auto& mapping = previous.normalised_mapping();
    if (n == 0u || field.result_size() != n ||
        field.argument_size() != n + (timed ? 1u + np : 0u) ||
        mapping.result_size() != n ||
        (!external_conditioning && np != 0u && mapping.argument_size() < n + np) ||
        previous.local_domain().dimension() != n ||
        previous.linear_map().row_size() != n || previous.linear_map().column_size() != n ||
        !(tolerance > 0.0_x)) {
        throw std::invalid_argument("Incompatible preconditioned equation arguments or tolerance");
    }
    if (!definitely(subset(cast_exact_box(UpperBoxType(mapping.range())), previous.local_domain()))) {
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
Vector<Bool> stationary_physical_components(
    const ValidatedVectorMultivariateFunction& field,
    const UpperBoxType& tube,
    const ValidatedIntegrationStep& step,
    const ExactBoxType* conditioning_domain = nullptr) {
    // A conditioned result exposes elapsed time only, but the clocked
    // equation still consumes elapsed time and the fixed clock/parameter
    // box. Prove stationarity on that entire physical argument enclosure.
    const auto domain = step.has_explicit_time() || conditioning_domain != nullptr
                          ? product(product(cast_exact_box(tube),
                                            ExactIntervalType(step.initial_time(), step.final_time())),
                                    conditioning_domain != nullptr ? *conditioning_domain : step.constant_parameter_domain())
                          : cast_exact_box(tube);
    const auto ranges = apply(field, domain);
    Vector<Bool> stationary(tube.dimension(), false);
    for (SizeType i = 0u; i != tube.dimension(); ++i) {
        stationary[i] = definitely(subset(ranges[i], ExactIntervalType(0, 0)));
    }
    return stationary;
}

// On the complete local initial box a stationary physical coordinate
// equals its INITIAL affine expression, not necessarily a singleton.
void restore_local_stationary_components(
    ValidatedVectorMultivariateFunctionPatch& physical,
    const Vector<Bool>& stationary,
    const PreconditionedState& previous,
    const ValidatedFunctionPatchFactory& factory) {
    const auto domain = physical.domain();
    const SizeType n = previous.centre().size();
    for (SizeType i = 0u; i != n; ++i) {
        if (!stationary[i]) {
            continue;
        }
        auto initial = factory.create_constant(domain, previous.centre()[i]);
        for (SizeType j = 0u; j != n; ++j) {
            if (previous.linear_map()[i][j].get_d() != 0.0) {
                initial = initial + factory.create_coordinate(domain, j) *
                                        FloatDPBounds(previous.linear_map()[i][j]);
            }
        }
        physical[i] = initial;
    }
}

// A singleton in the original physical map may be narrower than the
// local initial box. Specialize ONLY the carried transition, after the
// full local certificate and its error have been checked.
void specialize_carried_constants(
    ValidatedVectorMultivariateFunctionPatch& endpoint,
    const Vector<Bool>& stationary,
    const PreconditionedState& previous,
    const ValidatedFunctionPatchFactory& factory) {
    if (!previous.has_physical_mapping()) {
        return;
    }
    using Native = ValidatedVectorMultivariateTaylorFunctionModelDP;
    const auto* original = dynamic_cast<const Native*>(previous.physical_mapping().raw_pointer());
    if (original == nullptr) {
        return;
    }
    for (SizeType i = 0u; i != original->result_size(); ++i) {
        if (!stationary[i]) {
            continue;
        }
        const auto& model = original->model(i);
        if (model.error().raw().get_d() != 0.0) {
            continue;
        }
        bool constant = true;
        for (auto it = model.expansion().begin(); it != model.expansion().end(); ++it) {
            if (it->index().degree() != 0u && it->coefficient().get_d() != 0.0) {
                constant = false;
                break;
            }
        }
        if (constant) {
            endpoint[i] = factory.create_constant(endpoint.domain(), model.value().raw());
        }
    }
}

// Reach and endpoint can have different appended time/input axes.
// Preserve the original scalar map on each patch's own domain.
void restore_carried_stationary_components(
    ValidatedVectorMultivariateFunctionPatch& patch,
    const Vector<Bool>& stationary,
    const PreconditionedState& previous) {
    if (!previous.has_physical_mapping()) {
        return;
    }
    const auto& original = previous.physical_mapping();
    const auto domain = patch.domain();
    const SizeType m = original.argument_size();
    if (domain.dimension() < m || !(domain[range(0u, m)] == original.domain())) {
        throw std::invalid_argument("Original physical map has incompatible continuation domain");
    }
    const ExactBoxType suffix = domain[range(m, domain.dimension())];
    for (SizeType i = 0u; i != original.result_size(); ++i) {
        if (stationary[i]) {
            patch[i] = suffix.dimension() ? embed(original[i], suffix) : original[i];
        }
    }
}

// A zero physical derivative on the complete certified tube proves that
// the corresponding original physical map is valid at every time.
// Do not infer this property from a local coordinate or a midpoint.
ValidatedIntegrationStep preserve_stationary_components(
    const Vector<Bool>& stationary,
    const ValidatedIntegrationStep& physical,
    const PreconditionedState& previous) {
    if (!previous.has_physical_mapping()) {
        return physical;
    }
    const auto& original = previous.physical_mapping();
    if (!(original.domain() == physical.evolve_model().domain())) {
        throw std::invalid_argument("Original physical map has incompatible continuation domain");
    }
    bool any_stationary = false;
    for (SizeType i = 0u; i != original.result_size(); ++i) {
        any_stationary = any_stationary || stationary[i];
    }
    if (!any_stationary) {
        return physical;
    }
    auto endpoint = physical.evolve_model();
    restore_carried_stationary_components(endpoint, stationary, previous);
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    std::optional<UpperBoxType> tube;
    for (const auto& model: physical.reach_models()) {
        auto reach = model;
        restore_carried_stationary_components(reach, stationary, previous);
        const UpperBoxType box(reach.range());
        tube = tube.has_value() ? hull(*tube, box) : box;
        reaches.append(reach);
    }
    return ValidatedIntegrationStep(physical.time_step(), *tube,
                                    UpperBoxType(endpoint.range()), {}, std::move(reaches), endpoint,
                                    physical.initial_time(), physical.reach_time_index(), physical.has_explicit_time(),
                                    physical.constant_parameter_domain(), physical.reach_time_offset());
}

// In the numerical chart the elapsed time and the initial clock are
// separate coordinates. The original field uses their sum as absolute time.
ValidatedVectorMultivariateFunction conditioned_equation_field(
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

ExactBoxType conditioning_box(const ValidatedVectorMultivariateFunctionPatch& conditioning, bool symbolic) {
    if (!symbolic) {
        return cast_exact_box(UpperBoxType(conditioning.range()));
    }
    const auto* native = dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP*>(conditioning.raw_pointer());
    if (native == nullptr) {
        throw std::invalid_argument("Symbolic conditioning requires native DP Taylor maps");
    }
    return symbolic_flow_domain(SymbolicTaylorState::from_taylor_function(*native, SymbolicRemainderPolicy(0u)));
}

//! \brief The joined carried clock/parameter map and its certified numerical box.
//! \details Retain the joint map for composition; the box only supplies local
//! numerical coordinates. Symbolic and interval range extraction stay distinct.
struct ConditioningChart {
    ValidatedVectorMultivariateFunctionPatch mapping;
    ExactBoxType domain;
};

ConditioningChart prepare_conditioning(
    const ValidatedScalarMultivariateFunctionPatch& initial_clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    bool symbolic) {
    auto mapping = join(initial_clock, parameters);
    auto domain = conditioning_box(mapping, symbolic);
    return {std::move(mapping), std::move(domain)};
}

// Lift the original maps into the local state/time/conditioning order.
ValidatedIntegrationStep compose_conditioned_flow(
    const ValidatedIntegrationStep& local,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    const ValidatedVectorMultivariateFunctionPatch& conditioning,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated = nullptr,
    const PreconditionedState* frame = nullptr,
    const ValidatedIntegrationStep* native_local = nullptr) {
    return compose_interval_flow_step(local, previous, coordinated, frame, native_local, &conditioning);
}

// Transform the complete physical endpoint in a chosen frame. The
// independently certified physical map remains the authoritative result.
PreconditionedState interval_endpoint_in_frame(
    const ValidatedVectorMultivariateFunctionPatch& endpoint,
    const ValidatedFunctionPatchFactory& factory, const PreconditionedState& frame) {
    const SizeType n = endpoint.result_size();
    const auto inverse_map = inverse(frame.linear_map());
    auto normalized = factory.create_zeros(n, endpoint.domain());
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType j = 0u; j != n; ++j) {
            // Avoid arithmetic on structurally zero coefficients.
            if (inverse_map[i][j].lower_raw().get_d() == 0.0 &&
                inverse_map[i][j].upper_raw().get_d() == 0.0) {
                continue;
            }
            normalized[i] = normalized[i] +
                            (endpoint[j] - FloatDPBounds(frame.centre()[j])) * inverse_map[i][j];
        }
    }
    return PreconditionedState(frame.centre(), frame.linear_map(),
                               cast_exact_box(widen(normalized.range())), normalized, endpoint);
}

// The carried map owns the sweeper policy. This is independent of the
// numerical producer and of the factory used to choose the orientation.
PreconditionedState carry_interval_endpoint_in_frame(
    const ValidatedVectorMultivariateFunctionPatch& endpoint,
    const PreconditionedState& previous, const PreconditionedState& transition) {
    using Native = ValidatedVectorMultivariateTaylorFunctionModelDP;
    const auto* carried = dynamic_cast<const Native*>(previous.normalised_mapping().raw_pointer());
    if (carried == nullptr)
        throw std::invalid_argument("Affine continuation requires a native interval frame");
    const ValidatedFunctionPatchFactory carried_factory(
        make_taylor_function_patch_factory(carried->properties()));
    return interval_endpoint_in_frame(endpoint, carried_factory, transition);
}

// Select an orientation from a fixed-parameter slice, but transform the
// ENTIRE endpoint. Slicing is only an orientation heuristic, not a proof.
PreconditionedState factor_conditioned_endpoint(
    const ValidatedVectorMultivariateFunctionPatch& endpoint,
    const ValidatedFunctionPatchFactory& factory,
    AffinePreconditioningStrategy strategy) {
    const SizeType n = endpoint.result_size();
    if (endpoint.argument_size() == n) {
        return precondition_state(endpoint, factory, strategy);
    }
    auto seed = endpoint;
    while (seed.argument_size() > n) {
        const SizeType j = seed.argument_size() - 1u;
        seed = partial_evaluate(seed, j, FloatDPBounds(seed.domain()[j].midpoint()));
    }
    return interval_endpoint_in_frame(endpoint, factory, precondition_state(seed, factory, strategy));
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

//! \brief Lift each inclusion branch on its own independent input chart.
//! \details Only a controlled branch needs native chart normalization.
ValidatedVectorMultivariateFunctionPatch compose_interval_inclusion_branch(
    const ValidatedVectorMultivariateFunctionPatch& physical_outer,
    const ValidatedVectorMultivariateFunctionPatch& native_outer,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    const ExactBoxType& parameters, const std::optional<SizeType>& time,
    const ValidatedVectorMultivariateFunctionPatch* conditioning,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated,
    const PreconditionedState* frame = nullptr) {
    const auto chart = interval_branch_chart(physical_outer, native_outer, previous, parameters, time, conditioning, coordinated);
    return compose_interval_branch(physical_outer, chart.outer, chart.arguments,
                                   time.has_value(), coordinated, frame);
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

// Re-express a timed inclusion as F(x,elapsed+clock,p). The clock
// and p are fixed conditioning coordinates, not new free inputs.
// Delegate the box extension to the original physical multifunction.
class ClockedTimedInclusion final : public ValidatedTimedBoxMultifunctionInterface,
                                    public TimedInclusionIntegratorFieldProvider {
    const ValidatedTimedBoxMultifunctionInterface& _field;
    BoxDomainType _conditioning;
    IntervalDomainType _elapsed;

  public:
    ClockedTimedInclusion(const ValidatedTimedBoxMultifunctionInterface& field,
                          const BoxDomainType& conditioning, const StepSizeType& duration)
        : _field(field), _conditioning(conditioning), _elapsed(0u, duration) {
        const SizeType np = field.parameter_domain().dimension();
        if (conditioning.dimension() != np + 1u || conditioning.is_empty() ||
            !conditioning.is_bounded() || !(duration > StepSizeType(0u)) ||
            !definitely(subset(UpperIntervalType(conditioning[0u]) + UpperIntervalType(_elapsed),
                               field.time_domain())) ||
            !definitely(subset(conditioning[range(1u, np + 1u)], field.parameter_domain()))) {
            throw std::invalid_argument("Correlated inclusion conditioning exceeds field domain");
        }
    }

    SizeType argument_size() const override { return _field.argument_size(); }
    SizeType result_size() const override { return _field.result_size(); }
    BoxDomainType domain() const override { return _field.domain(); }
    IntervalDomainType time_domain() const override { return _elapsed; }
    BoxDomainType parameter_domain() const override { return _conditioning; }

    UpperBoxType evaluate(const UpperBoxType& states, const UpperIntervalType& elapsed,
                          const UpperBoxType& conditioning) const override {
        if (conditioning.dimension() != _conditioning.dimension() ||
            !definitely(subset(elapsed, _elapsed)) ||
            !definitely(subset(conditioning, _conditioning))) {
            throw std::invalid_argument("Elapsed inclusion evaluation outside conditioning domain");
        }
        // The carried clock is always present, but the physical parameter
        // space may be zero-dimensional. The generator constructor of
        // Vector requires a nonzero size.
        UpperBoxType parameters(conditioning.dimension() - 1u);
        for (SizeType j = 0u; j != parameters.dimension(); ++j) {
            parameters[j] = conditioning[j + 1u];
        }
        return _field.evaluate(states, elapsed + conditioning[0u], parameters);
    }

    InclusionIntegratorFieldData timed_inclusion_integrator_field() const override {
        const auto* provider = dynamic_cast<const TimedInclusionIntegratorFieldProvider*>(&_field);
        if (!provider) {
            throw std::invalid_argument("Original timed inclusion lacks structured field data");
        }
        const auto data = provider->timed_inclusion_integrator_field();
        const SizeType n = argument_size();
        const SizeType arity = n + _conditioning.dimension() + data.inputs.dimension();
        if (data.field.argument_size() != arity || data.field.result_size() != result_size()) {
            throw std::invalid_argument("Invalid original timed inclusion field data");
        }
        const Vector<EffectiveFormula> arguments(arity, [&](SizeType i) {
            if (i == n) {
                return EffectiveFormula::coordinate(n) + EffectiveFormula::coordinate(n + 1u);
            }
            return EffectiveFormula::coordinate(i < n ? i : i + 1u);
        });
        return InclusionIntegratorFieldData{
            EffectiveVectorMultivariateFunction(
                EffectiveVectorMultivariateFormulaFunction(arity + 1u, data.field(arguments))),
            data.inputs};
    }
};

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
template<class Attempt>
auto profile_timed_native_attempt(const Attempt& attempt) {
    try {
        return attempt();
    } catch (const FlowTimeStepException&) {
        IntegrationDetail::record_affine_profile_event(IntegrationDetail::AffineProfileEvent::TimedNativeStepRejected);
        throw;
    }
}

// Certify the physical time interval and retry only when the caller supplied a cap.
template<class Attempt>
auto certify_timed_step(const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
                        const ExactBoxType& initial, const StepSizeType& initial_time,
                        const ExactBoxType& parameters, StepSizeType cap, bool adaptive,
                        const MinimumStepSize& minimum_step, const Attempt& attempt) {
    const StepSizeType minimum(minimum_step.value());
    for (unsigned retry = 0u;; ++retry) {
        using IntegrationDetail::AffineProfileEvent;
        using IntegrationDetail::record_affine_profile_event;
        record_affine_profile_event(AffineProfileEvent::TimedBoundCall);
        const auto bounded = [&] {
            IntegrationDetail::AffineProfileTimer bounds(IntegrationDetail::AffineProfileStage::Bounds);
            return bounder.compute(field, initial, initial_time, parameters, suggest(cap));
        }();
        if (!(bounded.first > StepSizeType(0u)) || bounded.first > cap) {
            throw FlowBoundsException("Invalid timed flow bound duration");
        }
        if (bounded.first < cap) {
            record_affine_profile_event(AffineProfileEvent::TimedBoundReduced);
        }
        if (!adaptive && bounded.first < cap) {
            throw FlowTimeStepException("Could not certify a bound for the prescribed timed step");
        }
        // Native timed maps use binary64 on their absolute clock axis.
        // Rounding the end down keeps the local step inside the certified bound.
        const StepSizeType duration = adaptive
                                        ? StepSizeType(FloatDP(initial_time + bounded.first, FloatDP::ROUND_DOWNWARD, dp)) - initial_time
                                        : bounded.first;
        if (duration < bounded.first) {
            record_affine_profile_event(AffineProfileEvent::TimedClockRounded);
        }
        if (!(duration > StepSizeType(0u))) {
            throw FlowTimeStepException("The timed step has no positive representable duration");
        }
        try {
            return attempt(duration, bounded.second);
        } catch (const FlowTimeStepException&) {
            const auto smaller = hlf(duration);
            if (!adaptive || retry >= 64u || smaller < minimum || !(smaller > StepSizeType(0u))) {
                throw;
            }
            record_affine_profile_event(AffineProfileEvent::TimedAttemptHalved);
            cap = smaller;
        }
    }
}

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
    const auto equation = timed_equation_field(field, previous.centre().size(), constant_parameters.dimension());
    if (conditioning == nullptr) {
        check_preconditioned_arguments(equation, previous, constant_parameters, true, physical_maximum_error);
    }
    if (!(duration > StepSizeType(0u))) {
        throw std::invalid_argument("Preconditioned timed duration must be positive");
    }
    const auto transformed = precondition_vector_field(equation, previous.centre(), previous.linear_map());
    return certify_timed_step(bounder, transformed, previous.local_domain(), initial_time, constant_parameters,
                              duration, adaptive, minimum_step, [&](const StepSizeType& accepted, const UpperBoxType& bound) {
                                  const auto local = profile_timed_native_attempt([&] {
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
                                      return integrator.step(ValidatedIntegrationRequest(
                                          transformed, previous.local_domain(), initial_time, accepted, constant_parameters, bound));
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
            const auto local = integrator.step(ValidatedIntegrationRequest(
                transformed, previous.local_domain(), StepSizeType(0u), attempted,
                conditioning_domain, bounded.second));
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

TaylorMultifunctionIntegrator* TaylorMultifunctionIntegrator::clone() const {
    return new TaylorMultifunctionIntegrator(*this);
}

OutputStream& TaylorMultifunctionIntegrator::_write(OutputStream& os) const {
    os << "TaylorMultifunctionIntegrator";
    return os;
}

SelectedParametricMultifunctionIntegrator* SelectedParametricMultifunctionIntegrator::clone() const {
    return new SelectedParametricMultifunctionIntegrator(*this);
}

OutputStream& SelectedParametricMultifunctionIntegrator::_write(OutputStream& os) const {
    os << "SelectedParametricMultifunctionIntegrator(reach_index=" << reach_index()
       << ", evolve_index=" << evolve_index() << ")";
    return os;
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
    return _affine_configuration->physical_maximum_error;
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

std::unique_ptr<IntegrationDetail::NumericalProducer> IntegratorBase::_numerical_producer() const {
    return nullptr;
}

namespace {

//! \brief Complete controlled interval branches on the certified carried chart.
//! \details The operands are those of this candidate, not its materialized
//! carried result or the possibly differently restricted local budget patch.
//! Uncontrolled branches retain their existing assembled maps exactly.
//! No geometry, time, solver or retry policy is owned here.
ValidatedIntegrationStep complete_prepared_interval_composition(
    const ValidatedIntegrationStep& tentative,
    const IntegrationDetail::NativeParameterFreshEvidence& fresh,
    IntegrationDetail::CoordinatedAccuracyCandidate& coordinated,
    const PreconditionedState* frame = nullptr,
    const Vector<Bool>* stationary = nullptr) {
    using namespace IntegrationDetail;
    using Native = ValidatedVectorMultivariateTaylorFunctionModelDP;
    if (!fresh.interval_composition || tentative.symbolic_continuation() != nullptr)
        throw std::invalid_argument("Controlled prepared interval composition requires retained interval operands");
    const auto& operands = *fresh.interval_composition;
    const auto& targets = coordinated.configuration.targets;
    if (operands.reaches.size() != tentative.reach_models().size() ||
        operands.reaches.size() != fresh.correction.reach.size() ||
        !native_additive_error_envelope(fresh.points, fresh.correction) ||
        !tentative.reach_time_index())
        throw std::logic_error("Inconsistent prepared interval branch evidence");
    // A stationary physical row is the original carried map, not an
    // approximation to the native flow. Suppress its fresh charge only
    // when the original map is available for exact restoration below.
    std::optional<PreparedAffineOutput> output;
    if (frame != nullptr) {
        if (stationary == nullptr)
            throw std::logic_error("Missing prepared affine stationarity evidence");
        output.emplace(*frame, *stationary, frame->has_physical_mapping());
    }
    const auto branch = [&](const NativeParameterAdditiveBranch& operand,
                            const ValidatedVectorMultivariateFunctionPatch& original,
                            const std::vector<FloatDP>& radii, bool reach) {
        const auto& target = reach ? targets.reach : targets.endpoint;
        if (!target) return original;
        if (!definitely(operand.arguments.domain() == original.domain()))
            throw std::logic_error("Prepared composition changed the carried branch chart");
        if (frame != nullptr) {
            auto result = coordinated.compose_scoped_affine_branch(reach,
                [&](const auto& budget, auto& record, const auto& suggestions) {
                    return compose_affine_with_scoped_accuracy(output->linear, output->offset,
                        operand.point, operand.arguments, radii, budget, record, suggestions);
                });
            ValidatedVectorMultivariateFunctionPatch physical(result);
            // Restore the exact proved stationary rows before constructing
            // any public bounds. No fresh arithmetic is performed on them.
            restore_carried_stationary_components(physical, *stationary, *frame);
            return physical;
        }
        const auto result = coordinated.compose_scoped_branch(operand.point, operand.arguments,
            radii, reach, [](Native composed, const std::vector<FloatDP>& correction) {
                for (SizeType i = 0u; i != composed.result_size(); ++i)
                    composed.model(i).error() += Native::ErrorType(correction[i]);
                return composed;
            });
        return ValidatedVectorMultivariateFunctionPatch(result);
    };
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    for (SizeType i = 0u; i != operands.reaches.size(); ++i)
        reaches.append(branch(operands.reaches[i], tentative.reach_models()[i], fresh.correction.reach[i], true));
    auto endpoint = branch(operands.endpoint, tentative.evolve_model(), fresh.correction.endpoint, false);
    NativeParameterStepMaps maps{std::move(reaches), std::move(endpoint), tentative.initial_time(),
        *tentative.reach_time_index(), tentative.has_explicit_time(), tentative.constant_parameter_domain(),
        tentative.reach_time_offset()};
    // The old method-specific representation describes the previous
    // assembly, not the new certified maps. Do not retain it.
    return materialize_native_step_maps(tentative.time_step(), maps);
}

} // namespace

ValidatedIntegrationStep IntegratorBase::_accept_numerical_producer(const IntegrationDetail::PreparedNumericalStep& prepared,
    const std::function<bool(ValidatedIntegrationStep&)>& complete,
    const std::function<bool(ValidatedIntegrationStep&, const IntegrationDetail::NativeParameterFreshEvidence&)>& complete_fresh,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated,
    const std::function<std::optional<IntegrationDetail::PreparedFlowBounds>(const StepSizeType&)>& prepare_bound) const {
    using namespace IntegrationDetail;
    const auto& request = prepared.numerical();
    // Native factories created by the solver already satisfy the
    // representation contract. An explicitly configured external factory
    // is checked on the actual numerical chart, once per transaction.
    // Keep an implicit exact projection separate from inherited geometry.
    std::optional<ValidatedVectorMultivariateFunctionPatch> factory_projection;
    if (!_native_taylor_factory && request.field_as<ValidatedVectorMultivariateFunction>() != nullptr) {
        factory_projection = checked_native_factory_projection(function_factory(),
            product(request.initial(), request.constant_parameter_domain()), request.initial().dimension());
    }
    const bool controlled_composition = coordinated != nullptr &&
        coordinated->supports_prepared_composition() && !_affine_configuration &&
        ((std::holds_alternative<IntervalRemainderPolicy>(_remainder_policy) &&
          (request.has_initial_mapping() || prepared.conditioning() != nullptr)) ||
         (std::holds_alternative<SymbolicRemainderPolicy>(_remainder_policy) && prepared.symbolic_state() != nullptr));
    // The affine completion owns the physical reconstruction, so the
    // common driver must not apply the ordinary native-chart composition.
    const bool controlled_affine_completion = coordinated != nullptr &&
        coordinated->supports_prepared_composition() && _affine_configuration &&
        complete_fresh;
    if (coordinated != nullptr && !coordinated->supports_prepared_local_only() &&
        !controlled_composition && !controlled_affine_completion)
        throw std::invalid_argument("Unsupported prepared controller composition configuration");
    if (complete && complete_fresh)
        throw std::invalid_argument("Numerical transaction requires one completion operation");
    // Retune only the numerical producer, never the carried state or frame.
    // The existing controller owns the proposal and the native transaction
    // owns the covering, alternatives and duration. No outer trial loop.
    CoordinatedNativeTrials trials(*this, coordinated, request.step_size_is_maximum(),
                                   StepSizeType(DEFAULT_MINIMUM_STEP_SIZE.value()));
    trials.record_proposal();
    auto tuned = trials.retuned_clone(*this);
    auto producer = tuned ? tuned->_numerical_producer() : _numerical_producer();
    if (!producer) throw std::logic_error("Native numerical producer has not been migrated");
    // Prepare an optional prescribed numerical tube once per duration's
    // proposal sequence. It is an input to the native theorem, not an
    // acceptance certificate or an independent adaptive search.
    std::optional<PreparedFlowBounds> prepared_bound;
    const auto generate = [&](const ValidatedIntegrationRequest& fixed, SizeType proposal_index,
                              const std::optional<NativeProposalFeedback>& previous) -> std::optional<NumericalCandidateHandle> {
        if (prepare_bound && proposal_index == 0u)
            prepared_bound = prepare_bound(fixed.time_step());
        // Only native global proposal bounding may publish the rectangular
        // geometry hint. A physical preparation bound lives in another frame.
        ScopedBoundingSearch::FixedProposal bounding_proposal;
        if (prepare_bound && !prepared_bound) return std::nullopt;
        std::optional<ValidatedIntegrationRequest> bounded;
        if (prepared_bound) {
            bounded.emplace(fixed);
            bounded->_bounding_box = prepared_bound->local;
            bounded->validate();
        }
        auto candidate = producer->generate(
            prepared.fixed(bounded ? *bounded : fixed,
                           prepared_bound ? prepared_bound->physical : std::nullopt,
                           factory_projection ? &*factory_projection : nullptr),
            proposal_index, previous);
        if (!candidate) return std::nullopt;
        auto splitting = prepared.conditioning() != nullptr
            ? std::optional<ValidatedVectorMultivariateFunctionPatch>(join(candidate->splitting_map(), *prepared.conditioning()))
            : std::nullopt;
        return NumericalCandidateHandle{std::move(candidate), std::move(splitting)};
    };
    const auto certify = [&](const NumericalCandidateHandle& candidate, const ExactBoxType& domain) {
        return producer->certify(*candidate.value, domain);
    };
    std::optional<NativeParameterErrorEnvelope> local_errors;
    std::optional<CompositionAccuracyExceeded> completion_failure;
    std::shared_ptr<const NativeParameterFreshEvidence> compression_source;
    const auto assemble = [&](const NumericalCandidateHandle& candidate, const NumericalCovering& covering) {
        if (coordinated != nullptr) {
            // Every covering, including recombination rollback, is a new
            // completion. Do not mix its records or samples with the previous one.
            coordinated->clear_completion_evidence();
            trials.record_proposal();
            completion_failure.reset();
            local_errors.reset();
        }
        auto maps = producer->assemble(*candidate.value, covering);
        compression_source = maps.fresh && maps.fresh->output_compression ? maps.fresh : nullptr;
        if (coordinated != nullptr) {
            local_errors = covering_parameter_errors(covering,
                [](const NumericalCertificate& certificate) { return certificate.errors; });
        }
        return maps;
    };
    // Translate only the controller's typed accuracy rejection at the
    // completion boundary. The native driver can first restore the children
    // or exhaust its remaining proposal slots. Other exceptions propagate.
    const auto complete_trial = [&](ValidatedIntegrationStep& tentative, const auto& operation) {
        try {
            if (!local_errors) throw std::logic_error("Missing coordinated covering evidence");
            coordinated->inspect_local_errors(tentative.time_step(), local_errors->reach, local_errors->endpoint);
            return operation();
        } catch (const CompositionAccuracyExceeded& failure) {
            completion_failure = failure;
            return false;
        }
    };
    auto finish = complete;
    auto finish_fresh = complete_fresh;
    if (coordinated != nullptr) {
        if (controlled_composition) {
            finish = {};
            finish_fresh = [&](ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh) {
                return complete_trial(tentative, [&] {
                    tentative = prepared.symbolic_state() != nullptr
                        ? PreparedSymbolicComposition::complete_controlled(tentative, fresh, *prepared.symbolic_state(),
                            request.constant_parameter_domain(), prepared.conditioning(), *coordinated)
                        : complete_prepared_interval_composition(tentative, fresh, *coordinated);
                    return complete_fresh ? complete_fresh(tentative, fresh) : (!complete || complete(tentative));
                });
            };
        } else if (complete_fresh) {
            finish_fresh = [&](ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh) {
                return complete_trial(tentative, [&] { return complete_fresh(tentative, fresh); });
            };
        } else {
            finish = [&](ValidatedIntegrationStep& tentative) {
                return complete_trial(tentative, [&] { return !complete || complete(tentative); });
            };
        }
    }
    // Optional output compression is a representation trial INSIDE the
    // same covering completion. Run the existing completion on the exact
    // compressed operands; a refusal restores the original evidence before
    // the original completion runs. No new leaf, proposal or retry is used.
    const auto finish_optional = [&](ValidatedIntegrationStep& tentative,
                                     const NativeParameterFreshEvidence* fresh,
                                     const auto& operation) {
        if (compression_source) {
            const auto original_errors = local_errors;
            bool attempted = false;
            try {
                // Preserve the existing opt-in profiler's compression stage
                // for this shared arithmetic operation. It owns no policy.
                auto maps = [&] {
                    ExponentialProfileTimer timer(ExponentialProfileStage::OutputCompression);
                    return compressed_native_output_maps(tentative, *compression_source, request,
                        prepared.symbolic_state(), prepared.conditioning());
                }();
                if (maps) {
                    const auto compressed_fresh = maps->fresh;
                    auto compressed = materialize_native_step_maps(tentative.time_step(), *maps);
                    compressed._parameter_partition = tentative._parameter_partition;
                    attempted = true;
                    if (coordinated != nullptr) {
                        ++coordinated->attempt.output_compression_trials;
                        local_errors = native_additive_error_envelope(compressed_fresh->points,
                            compressed_fresh->correction);
                        if (!local_errors) throw FlowTimeStepException("Nonfinite compressed local evidence");
                    }
                    if (operation(compressed, compressed_fresh.get()) &&
                        cast_exact_box(compressed.reach()).is_bounded() &&
                        cast_exact_box(compressed.evolve()).is_bounded() &&
                        (!request.has_bounding_box() || _affine_configuration ||
                         (definitely(subset(cast_exact_box(compressed.reach()), cast_exact_box(request.bounding_box()))) &&
                          definitely(subset(cast_exact_box(compressed.evolve()), cast_exact_box(request.bounding_box())))))) {
                        tentative = std::move(compressed);
                        return true;
                    }
                }
            } catch (const FlowTimeStepException&) {
                // Optional numerical representation failure, not a solver retry.
            } catch (const DomainException&) {
                // Optional composition domain failure, keep the original maps.
            }
            local_errors = original_errors;
            completion_failure.reset();
            if (attempted && coordinated != nullptr) {
                ++coordinated->attempt.output_compression_fallbacks;
                coordinated->clear_completion_evidence();
                trials.record_proposal();
            }
        }
        return operation(tentative, fresh);
    };
    if (finish_fresh) {
        const auto original_finish = finish_fresh;
        finish_fresh = [&, original_finish](ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh) {
            return finish_optional(tentative, &fresh, [&](auto& value, const NativeParameterFreshEvidence* evidence) {
                return original_finish(value, *evidence);
            });
        };
    } else {
        const auto original_finish = finish;
        finish = [&, original_finish](ValidatedIntegrationStep& tentative) {
            return finish_optional(tentative, nullptr, [&](auto& value, const NativeParameterFreshEvidence*) {
                return !original_finish || original_finish(value);
            });
        };
    }
    // Affine completion is part of the same retry transaction. Its minimum
    // duration cannot be bypassed by the native producer's smaller minimum.
    const auto producer_minimum = producer->minimum_duration();
    const auto temporal_limit = producer->maximum_temporal_retries();
    const auto minimum = _affine_configuration
        ? std::max(producer_minimum, StepSizeType(_affine_configuration->minimum_step.value()))
        : producer_minimum;
    const auto native_limit = [&]() -> std::optional<FloatDP> {
        if (const auto limit = producer->maximum_error()) return limit;
        if (const auto settings = (tuned ? *tuned : *this).local_accuracy_settings()) {
            if (settings->step_maximum_error) return FloatDP(*settings->step_maximum_error, dp);
        }
        return std::nullopt;
    };
    const NativeParameterRestartPolicy restart{
        coordinated != nullptr ? SizeType(coordinated->configuration.local->retry_limit +
                                           coordinated->configuration.retry_limit) : SizeType(0u),
        [&](const StepSizeType& duration, bool temporal_retry_available) -> std::optional<NativeParameterRestartPlan> {
            if (!completion_failure) return std::nullopt;
            auto cap = duration;
            if (!trials.retry_at_boundary(*completion_failure, cap, minimum, temporal_retry_available))
                throw *completion_failure;
            // All old candidates and proofs have already left scope. Rebuild
            // even for a shorter-duration retry so the producer's proposal
            // cursor cannot retain data from the rejected transaction.
            auto replacement = trials.retuned_clone(*this);
            auto next = replacement ? replacement->_numerical_producer() : _numerical_producer();
            if (!next || next->minimum_duration() != producer_minimum ||
                next->maximum_temporal_retries() != temporal_limit)
                throw std::logic_error("Retuning changed the native temporal contract");
            producer = std::move(next); // destroy old producer before its clone
            tuned = std::move(replacement);
            completion_failure.reset();
            local_errors.reset();
            trials.record_proposal();
            return NativeParameterRestartPlan{cap, native_limit(), producer->candidate_count(),
                                              producer->strict_maximum_error()};
        }};
    return _certify_native_function(request, prepared.chart(), minimum,
        generate, certify, assemble, native_limit(), temporal_limit,
        producer->candidate_count(), producer->strict_maximum_error(), finish, &prepared.inherited(),
        prepared.result_request(), finish_fresh, coordinated != nullptr ? &restart : nullptr);
}

namespace {

struct PreparedPhysicalFreshMaps {
    IntegrationDetail::NativeParameterAdditiveMaps points;
    IntegrationDetail::NativeParameterErrorEnvelope correction;
};

//! \brief Transform the actual native point and its scoped correction together.
//! \details A physical endpoint section must use the transformed reach
//! point and its reach correction, never the independent endpoint radius.
std::optional<PreparedPhysicalFreshMaps> prepared_physical_fresh_maps(
    const IntegrationDetail::NativeParameterFreshEvidence& fresh, const PreconditionedState& frame,
    const ValidatedFunctionPatchFactory& factory, const Vector<Bool>* stationary,
    const std::optional<StepSizeType>& section_time = std::nullopt) {
    using namespace IntegrationDetail;
    using Native = ValidatedVectorMultivariateTaylorFunctionModelDP;
    if (!native_additive_error_envelope(fresh.points, fresh.correction))
        return std::nullopt;
    const auto& A = frame.linear_map();
    const SizeType n = A.row_size();
    if (A.column_size() != fresh.correction.endpoint.size() || n != frame.centre().size() ||
        (stationary != nullptr && stationary->size() != n))
        throw std::invalid_argument("Incompatible fresh affine error coordinates");
    const auto transform = [&](const Native& point) {
        auto mapped = physical_flow_patch(ValidatedVectorMultivariateFunctionPatch(point), frame, factory);
        if (stationary != nullptr)
            restore_local_stationary_components(mapped, *stationary, frame, factory);
        const auto* native = dynamic_cast<const Native*>(mapped.raw_pointer());
        if (native == nullptr)
            throw std::invalid_argument("Fresh affine reconstruction requires native DP Taylor patches");
        return *native;
    };
    const auto transport = [&](const std::vector<FloatDP>& radii) {
        std::vector<FloatDP> mapped(n, FloatDP(0u, dp));
        for (SizeType i = 0u; i != n; ++i) {
            // A stationary row is proved on the complete carried physical
            // tube. Its exact initial affine expression replaces the ODE
            // correction on those fibres, not on the native rectangle.
            if (stationary != nullptr && (*stationary)[i]) continue;
            FloatDPBounds sum(0u, dp);
            for (SizeType j = 0u; j != A.column_size(); ++j)
                sum += abs(FloatDPBounds(A[i][j])) * FloatDPBounds(radii[j]);
            mapped[i] = sum.upper_raw();
        }
        return mapped;
    };
    NativeParameterAdditiveMaps points{{}, transform(fresh.points.endpoint)};
    NativeParameterErrorEnvelope correction{{}, transport(fresh.correction.endpoint)};
    for (SizeType slab = 0u; slab != fresh.points.reaches.size(); ++slab) {
        points.reaches.push_back(transform(fresh.points.reaches[slab]));
        correction.reach.push_back(transport(fresh.correction.reach[slab]));
    }
    if (section_time) {
        if (points.reaches.size() != 1u || points.reaches.front().argument_size() != n + 1u ||
            points.endpoint.argument_size() != n)
            throw std::invalid_argument("Physical flow section requires an autonomous single-flow point");
        const auto section = physical_flow_section(
            ValidatedVectorMultivariateFunctionPatch(points.reaches.front()), n, *section_time,
            points.endpoint.domain());
        const auto* native = dynamic_cast<const Native*>(section.raw_pointer());
        if (native == nullptr)
            throw std::invalid_argument("Physical flow section requires a native DP Taylor patch");
        points.endpoint = *native;
        correction.endpoint = correction.reach.front();
    }
    const auto finite = [](const std::vector<FloatDP>& radii) {
        for (const auto& radius : radii)
            if (!is_finite(radius) || radius < FloatDP(0u, dp)) return false;
        return true;
    };
    if (!finite(correction.endpoint)) return std::nullopt;
    for (const auto& radii : correction.reach)
        if (!finite(radii)) return std::nullopt;
    return PreparedPhysicalFreshMaps{std::move(points), std::move(correction)};
}

} // namespace

std::optional<IntegrationDetail::NativeParameterErrorEnvelope> IntegrationDetail::prepared_affine_fresh_errors(
    const NativeParameterFreshEvidence& fresh, const PreconditionedState& frame,
    const ValidatedFunctionPatchFactory& factory, const Vector<Bool>* stationary) {
    const auto physical = prepared_physical_fresh_maps(fresh, frame, factory, stationary);
    return physical ? native_additive_error_envelope(physical->points, physical->correction) : std::nullopt;
}

ValidatedIntegrationStep IntegratorBase::step(const ValidatedIntegrationRequest& request) const {
    return this->_dispatch_step(request, nullptr);
}

ValidatedIntegrationStep IntegratorBase::_dispatch_step(
    const ValidatedIntegrationRequest& source,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated) const {
    // A box-only controlled first step needs an actual carried chart for
    // Horner composition, not the producer's internal trivial observation.
    // Take its policy from the original configured factory, before any
    // numerical retuning. Never replace a caller's explicit map or policy.
    std::optional<ValidatedIntegrationRequest> prepared_initial;
    if (_qualify_numerical_producer && coordinated != nullptr &&
        coordinated->supports_prepared_composition() &&
        source.field_as<ValidatedVectorMultivariateFunction>() != nullptr &&
        !source.has_initial_mapping() && !source._symbolic_initial_mapping &&
        !source.has_external_conditioning() && !source.has_affine_local_bound()) {
        using Native = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const auto chart = product(source.initial(), source.constant_parameter_domain());
        auto mapping = IntegrationDetail::checked_native_factory_projection(
            this->function_factory(), chart, source.initial().dimension());
        const auto* native = dynamic_cast<const Native*>(mapping.raw_pointer());
        const auto properties = native->properties();
        if (!properties.supports_graded_threshold_trials() ||
            !properties.hard_degree_cap() || !properties.absolute_sweep_threshold())
            throw std::invalid_argument("Composition budget requires a carried sweeper supporting graded threshold trials");
        prepared_initial.emplace(source);
        prepared_initial->_initial_mapping = std::move(mapping);
        prepared_initial->validate();
    }
    const auto& request = prepared_initial ? *prepared_initial : source;
    // All internal synchronous local solver calls belong to the same
    // top-level numerical transaction. Only its returned result may
    // publish a bounding hint. No mutable integrator/clone history.
    auto dispatch = [&]() -> ValidatedIntegrationStep {
        if (_directional_directions && _directional_directions->column_size() != request.initial().dimension()) {
            throw std::invalid_argument("Explicit directional rows must have the physical state dimension");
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
             (symbolic_policy == nullptr && request._symbolic_initial_mapping))) {
            throw std::invalid_argument("Numerical producer qualification does not support this dispatch configuration");
        }
        if (symbolic_policy == nullptr && request._symbolic_initial_mapping && !request.has_initial_mapping()) {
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
                numerical._symbolic_initial_mapping.reset();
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
    if (IntegrationDetail::ScopedBoundingSearch::current() != nullptr)
        return dispatch();
    IntegrationDetail::ScopedBoundingSearch search(request._inherited_bounding_partition_history,
        _affine_configuration.has_value() || static_cast<bool>(request._affine_continuation) ||
        request.has_external_conditioning());
    auto result = dispatch();
    result._bounding_partition_history = search.accepted(result.time_step());
    return result;
}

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

ValidatedIntegrationStep IntegratorBase::_affine_step(
    const ValidatedIntegrationRequest& request, const SymbolicRemainderPolicy* symbolic_policy,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated) const {
    this->_validate_affine_request(request);
    if (_qualify_numerical_producer) {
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
    const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
    const auto* autonomous = request.field_as<ValidatedBoxMultifunctionInterface>();
    const auto* timed = request.field_as<ValidatedTimedBoxMultifunctionInterface>();
    const auto& patch_factory = this->function_factory();
    const auto parameters = request.constant_parameter_domain();
    const auto symbolic_initial = symbolic_policy != nullptr
                                    ? std::optional(this->_symbolic_initial_state(
                                          request, *symbolic_policy, field == nullptr && (dynamic_cast<const TaylorMultifunctionIntegrator*>(this) != nullptr || dynamic_cast<const SelectedParametricMultifunctionIntegrator*>(this) != nullptr)))
                                    : std::nullopt;
    const auto mapping = [&]() -> ValidatedVectorMultivariateFunctionPatch {
        if (symbolic_initial) {
            return ValidatedVectorMultivariateFunctionPatch(symbolic_initial->materialize());
        }
        return request.has_initial_mapping() ? request.initial_mapping()
                                             : patch_factory.create_projection(product(request.initial(), parameters),
                                                                               range(0u, request.initial().dimension()));
    }();
    if (request.has_bounding_box()) {
        if (!definitely(subset(cast_exact_box(UpperBoxType(mapping.range())),
                               cast_exact_box(request.bounding_box())))) {
            throw std::invalid_argument("Preconditioned initial map exceeds the supplied physical bound");
        }
    }
    // Carry the frame in the numerical result, not in mutable solver state.
    const auto* frame = request._affine_continuation &&
                                request._affine_continuation->strategy == configuration.strategy
                          ? &request._affine_continuation->state
                          : nullptr;
    const auto state = [&]() {
        const auto* carried = frame != nullptr ? frame->symbolic_mapping() : nullptr;
        if (symbolic_initial) {
            if (carried != nullptr &&
                carried->physical_policy.max_generators == symbolic_policy->max_generators) {
                return *frame;
            }
            if (frame != nullptr) {
                return PreconditionedState(frame->centre(), frame->linear_map(), *symbolic_initial);
            }
            const auto chosen = precondition_state(symbolic_initial->polynomial_part(), patch_factory, configuration.strategy);
            return PreconditionedState(chosen.centre(), chosen.linear_map(), *symbolic_initial);
        }
        if (frame != nullptr && carried == nullptr) {
            return *frame;
        }
        // The carried map and the local numerical solver can intentionally
        // use different sweepers. Preserve the map's own policy when
        // creating its initial normalized representation. The local
        // transition and numerical certification still use patch_factory.
        using NativeMapping = ValidatedVectorMultivariateTaylorFunctionModelDP;
        if (const auto* native_mapping = dynamic_cast<const NativeMapping*>(mapping.raw_pointer())) {
            const ValidatedFunctionPatchFactory carried_factory(
                make_taylor_function_patch_factory(native_mapping->properties()));
            return precondition_state(mapping, carried_factory, configuration.strategy);
        }
        return precondition_state(mapping, patch_factory, configuration.strategy);
    }();

    const auto strategy = configuration.strategy;
    // Record the actual prepared input frame once for either numerical
    // path. The controller alone decides whether the accepted outgoing
    // frame permits native-column or scalar-only history transfer.
    if (coordinated != nullptr &&
        (coordinated->configuration.predict_compatible_affine || coordinated->configuration.predict_affine_scalar)) {
        coordinated->attempt.affine_input_frame.emplace(
            IntegrationDetail::AffinePredictionFrame::from(strategy, state));
    }
    if (_qualify_numerical_producer) {
        using namespace IntegrationDetail;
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
            (!request.step_size_is_maximum() || request.has_bounding_box() ||
             !definitely(conditioning->mapping.domain() == state.parameter_domain()) ||
             conditioning->domain.is_empty() || !conditioning->domain.is_bounded())) {
            throw std::invalid_argument("Qualified correlated affine equation requires an adaptive request on the original chart");
        }
        const auto physical_equation = external
            ? conditioned_equation_field(*field, state.centre().size(), request.parameter_mapping().result_size())
            : (request.has_explicit_time()
                ? timed_equation_field(*field, state.centre().size(), parameters.dimension())
                : *field);
        const auto& native_parameters = conditioning ? conditioning->domain : parameters;
        const bool numerical_timed = external || request.has_explicit_time();
        check_preconditioned_arguments(physical_equation, state, native_parameters,
                                       numerical_timed, configuration.physical_maximum_error, external);
        const auto transformed = precondition_vector_field(physical_equation, state.centre(), state.linear_map());
        const auto start = external ? StepSizeType(0u) : request.initial_time();
        // Completion may need to restore stationary rows using named shared
        // remainder coordinates. Prepare their composition domain now, not
        // after the native point has already been generated and certified.
        const auto stationary_preparation = symbolic_initial
            ? std::optional(PreparedSymbolicComposition::prepare_stationary_physical(state, *symbolic_initial))
            : std::nullopt;
        const auto& numerical_domain = stationary_preparation
            ? stationary_preparation->numerical_domain : state.local_domain();
        ValidatedIntegrationRequest numerical = numerical_timed
            ? ValidatedIntegrationRequest(transformed, numerical_domain, start,
                                          suggest(request.time_step()), native_parameters)
            : ValidatedIntegrationRequest(transformed, numerical_domain, suggest(request.time_step()), start);
        numerical._maximum_step = request.step_size_is_maximum();
        numerical.validate();
        const auto* symbolic_frame = state.symbolic_mapping();
        const auto* graded = dynamic_cast<const GradedTaylorSeriesIntegrator*>(this);
        const auto affine = graded != nullptr &&
            graded->affine_evaluation() == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE
            ? std::make_shared<const AffineNumericalContext>(AffineNumericalContext{
                physical_equation, state.centre(), state.linear_map(), inverse(state.linear_map()), patch_factory})
            : nullptr;
        const PreparedNumericalStep prepared(numerical, state.parameter_domain(),
            request.inherited_parameter_partition(), state.normalised_mapping(),
            conditioning ? &conditioning->mapping : nullptr, external ? &request : nullptr,
            symbolic_frame != nullptr ? &symbolic_frame->local : nullptr, affine);
        // Explicit affine bounding selects the coordinates and the
        // configured bounder before the numerical method is invoked.
        // Certify exactly the current common trial duration, including
        // the whole numerical initial box (not merely the carried image).
        // The producer still performs its own native error/existence proof.
        std::function<std::optional<PreparedFlowBounds>(const StepSizeType&)> prepare_bound;
        if (affine_bounding_coordinates() == AffineBoundingCoordinates::PHYSICAL || _affine_bounder_override) {
            prepare_bound = [&](const StepSizeType& duration) -> std::optional<PreparedFlowBounds> {
                AffineProfileTimer timer(AffineProfileStage::Bounds);
                std::optional<UpperBoxType> local_bound, physical_bound;
                if (affine_bounding_coordinates() == AffineBoundingCoordinates::PHYSICAL) {
                    const auto initial = affine_physical_state_box(numerical_domain,
                        state.centre(), state.linear_map(), patch_factory);
                    physical_bound = affine_bounder().try_compute_fixed(
                        physical_equation, initial, start, ExactBoxType(0u), false, duration);
                    if (physical_bound)
                        local_bound = precondition_state_box(*physical_bound, state.centre(), state.linear_map());
                } else {
                    local_bound = affine_bounder().try_compute_fixed(
                        transformed, numerical_domain, start, native_parameters, numerical_timed, duration);
                }
                if (!local_bound) return std::nullopt;
                const auto exact = cast_exact_box(*local_bound);
                if (exact.is_empty() || !exact.is_bounded() ||
                    !definitely(subset(numerical_domain, exact))) return std::nullopt;
                return PreparedFlowBounds{std::move(*local_bound), std::move(physical_bound)};
            };
        }
        std::string last_completion_rejection;
        const auto complete = [&](ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh) {
            // The maps already live on the original chart. Reconstruct them
            // there; no leaf-certified correction is ever advertised as a
            // validated flow on the full native rectangle.
            auto physical = [&]() -> ValidatedIntegrationStep {
                if (symbolic_frame != nullptr) {
                    const auto* local = tentative.symbolic_continuation();
                    if (local == nullptr)
                        throw std::logic_error("Prepared affine symbolic step lost its native continuation");
                    auto reconstructed = PreparedSymbolicComposition::reconstruct_physical(*local, state);
                    return retain_symbolic_continuation(
                        std::make_shared<const SymbolicTaylorFlowStep>(std::move(reconstructed)));
                }
                auto reconstructed = physical_reach_slabs(tentative, state, patch_factory);
                const auto endpoint = physical_flow_patch(tentative.evolve_model(), state, patch_factory);
                return ValidatedIntegrationStep(tentative.time_step(), reconstructed.tube, UpperBoxType(endpoint.range()), {},
                    std::move(reconstructed.maps), endpoint, tentative.initial_time(), tentative.reach_time_index(),
                    tentative.has_explicit_time(), tentative.constant_parameter_domain(), tentative.reach_time_offset());
            }();
            const auto stationary = stationary_physical_components(physical_equation, physical.reach(), physical,
                conditioning ? &conditioning->domain : nullptr);
            const bool section_endpoint = affine_endpoint_evaluation() == AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION;
            const auto fresh_physical = prepared_physical_fresh_maps(fresh, state, patch_factory, &stationary,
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
                        auto restored = PreparedSymbolicComposition::restore_stationary_physical(
                            *tentative.symbolic_continuation(), state, *symbolic_initial, *stationary_preparation,
                            stationary, fresh, native_parameters, conditioning ? &conditioning->mapping : nullptr,
                            controlled ? coordinated : nullptr,
                            section_endpoint ? &fresh_physical->points.endpoint : nullptr);
                        physical = retain_symbolic_continuation(
                            std::make_shared<const SymbolicTaylorFlowStep>(std::move(restored)));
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
            const auto errors = native_additive_error_envelope(fresh_physical->points, fresh_physical->correction);
            if (!errors || !native_parameter_errors_fit(*errors, FloatDP(configuration.physical_maximum_error, dp))) {
                last_completion_rejection = "fresh physical error budget";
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
                    endpoint.model(i).error() += FloatDPError(fresh_physical->correction.endpoint[i]);
                const ValidatedVectorMultivariateFunctionPatch section(endpoint);
                const auto section_range = UpperBoxType(section.range());
                const auto exact_section_range = cast_exact_box(section_range);
                if (exact_section_range.is_empty() || !exact_section_range.is_bounded()) {
                    last_completion_rejection = "nonfinite physical endpoint section";
                    return false;
                }
                physical = ValidatedIntegrationStep(physical.time_step(), physical.reach(),
                    section_range, {}, physical.reach_models(), section,
                    physical.initial_time(), physical.reach_time_index(), physical.has_explicit_time(),
                    physical.constant_parameter_domain(), physical.reach_time_offset());
            }
            if (symbolic_frame == nullptr) {
                physical = preserve_stationary_components(stationary, physical, state);
                if (coordinated != nullptr && coordinated->supports_prepared_composition())
                    physical = complete_prepared_interval_composition(physical, fresh, *coordinated,
                        &state, &stationary);
            }
            if (request.has_bounding_box()) {
                const auto bound = cast_exact_box(request.bounding_box());
                if (!definitely(subset(cast_exact_box(physical.reach()), bound)) ||
                    !definitely(subset(cast_exact_box(physical.evolve()), bound))) {
                    last_completion_rejection = "supplied physical bound";
                    return false;
                }
            }
            // Fresh native points select an orientation only. Normalize the
            // ENTIRE certified carried endpoint in that frame. In particular
            // do not compose a local flow carrying a fibre-scoped correction.
            auto seed = section_endpoint
                ? ValidatedVectorMultivariateFunctionPatch(fresh_physical->points.endpoint)
                : physical_flow_patch(ValidatedVectorMultivariateFunctionPatch(fresh.points.endpoint),
                                      state, patch_factory);
            if (!section_endpoint)
                restore_local_stationary_components(seed, stationary, state, patch_factory);
            specialize_carried_constants(seed, stationary, state, patch_factory);
            const auto transition = factor_conditioned_endpoint(seed, patch_factory, strategy);
            auto next = [&]() -> PreconditionedState {
                if (symbolic_frame != nullptr) {
                    return PreconditionedState(transition.centre(), transition.linear_map(),
                        physical.symbolic_continuation()->evolve_model());
                }
                return carry_interval_endpoint_in_frame(physical.evolve_model(), state, transition);
            }();
            physical._affine_continuation = std::make_shared<const AffineContinuation>(
                AffineContinuation{strategy, std::move(next)});
            if (coordinated == nullptr && this->directional_continuation_enabled())
                this->_attach_directional_continuation(request, physical,
                    symbolic_initial ? &*symbolic_initial : nullptr);
            tentative = std::move(physical);
            return true;
        };
        try {
            return this->_accept_numerical_producer(prepared, {}, complete, coordinated, prepare_bound);
        } catch (const FlowTimeStepException& failure) {
            if (last_completion_rejection.empty()) throw;
            throw FlowTimeStepException(std::string(failure.what()) +
                " | last affine completion rejection: " + last_completion_rejection);
        }
    }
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
                            configuration.physical_maximum_error, configuration.minimum_step, coordinated);
                    }
                    if (request.has_explicit_time()) {
                        return timed_preconditioned_flow_step(*local, affine_bounder(), *field, state,
                                                              request.initial_time(), duration, parameters, strategy,
                                                              configuration.physical_maximum_error,
                                                              request.step_size_is_maximum(), configuration.minimum_step, coordinated);
                    }
                    if (coordinated != nullptr) {
                        return native_preconditioned_flow_step(*local, *field, state, suggest(duration), strategy,
                                                               configuration.physical_maximum_error, request.initial_time(), configuration.minimum_step,
                                                               coordinated, request.step_size_is_maximum());
                    }
                    return local->_affine_autonomous_step(*field, state, suggest(duration),
                                                          strategy, configuration.physical_maximum_error, request.initial_time(),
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

ValidatedIntegrationStep SingleFlowIntegratorBase::_unconditioned_step(const ValidatedIntegrationRequest& request) const {
    const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
    if (field == nullptr) {
        throw std::invalid_argument("This flow integrator requires a validated single-valued vector field");
    }
    const SizeType n = request.initial().dimension();
    const SizeType np = request.constant_parameter_domain().dimension();
    const bool explicit_time = request.has_explicit_time();
    if (field->result_size() != n ||
        field->argument_size() != n + (explicit_time ? 1u + np : 0u)) {
        throw std::invalid_argument("Equation field does not match state, time and parameter arguments");
    }
    const ExactBoxType current = request.has_initial_mapping()
                                   ? cast_exact_box(UpperBoxType(request.initial_mapping().range()))
                                   : request.initial();
    if (request.has_initial_mapping() && request.has_bounding_box() &&
        not definitely(subset(current, cast_exact_box(request.bounding_box())))) {
        throw std::invalid_argument("Equation continuation endpoint exceeds the state bound");
    }
    StepSizeType duration = request.time_step();
    const auto local = [&]() -> FlowStepModelType {
        IntegrationDetail::AffineProfileTimer local_attempt(IntegrationDetail::AffineProfileStage::LocalAttempt);
        const IntegrationDetail::ScopedSweepingStage sweeping(IntegrationDetail::SweepingStage::LocalFlow);
        if (explicit_time && request.step_size_is_maximum()) {
            return certify_timed_step(this->_default_affine_bounder(), *field, current, request.initial_time(),
                                      request.constant_parameter_domain(), duration, true, DEFAULT_MINIMUM_STEP_SIZE,
                                      [&](const StepSizeType& accepted, const UpperBoxType& bound) {
                                          auto flow = profile_timed_native_attempt([&] {
                                              return this->flow_step(*field, current,
                                                                     Interval<StepSizeType>(request.initial_time(), request.initial_time() + accepted),
                                                                     request.constant_parameter_domain(), bound);
                                          });
                                          duration = accepted;
                                          return flow;
                                      });
        }
        if (request.step_size_is_maximum()) {
            auto flow = this->flow_step(*field, current, suggest(request.time_step()));
            auto domain = flow.domain();
            const StepSizeType h = min(request.time_step(), StepSizeType(domain[n].upper_bound()));
            if (!(h > StepSizeType(0u)) || domain[n].lower_bound() > 0) {
                throw std::invalid_argument("Adaptive solver returned no positive flow interval starting at zero");
            }
            domain[n] = IntervalDomainType(StepSizeType(0u), h);
            return restriction(flow, domain);
        }
        if (explicit_time) {
            return this->flow_step(*field, current,
                                   Interval<StepSizeType>(request.initial_time(), request.initial_time() + request.time_step()),
                                   request.constant_parameter_domain(), request.bounding_box());
        }
        return this->flow_step(*field, current, request.time_step(), request.bounding_box());
    }();
    const StepSizeType first_time = explicit_time ? request.initial_time() : StepSizeType(0u);
    const StepSizeType last_time = request.step_size_is_maximum() && !explicit_time
                                     ? StepSizeType(local.domain()[n].upper_bound())
                                     : first_time + duration;
    const Interval<StepSizeType> time_domain(first_time, last_time);
    if (!request.has_initial_mapping()) {
        IntegrationDetail::AffineProfileTimer assembly(IntegrationDetail::AffineProfileStage::FlowAssembly);
        const IntegrationDetail::ScopedSweepingStage sweeping(IntegrationDetail::SweepingStage::Assembly);
        return validated_integration_step(local, time_domain, request.initial_time(),
                                          std::nullopt, explicit_time, request.constant_parameter_domain());
    }

    // Preserve the previous map and every existing uncertainty coordinate.
    IntegrationDetail::AffineProfileTimer composition(IntegrationDetail::AffineProfileStage::Composition);
    const auto& previous = request.initial_mapping();
    const SizeType time_index = previous.argument_size();
    const auto composed = [&] {
        const IntegrationDetail::ScopedSweepingStage sweeping(IntegrationDetail::SweepingStage::IntervalComposition);
        auto forward_domain = local.domain();
        forward_domain[n] = IntervalDomainType(time_domain);
        const auto arguments = IntegrationDetail::carried_flow_arguments(
            previous, forward_domain, request.constant_parameter_domain(), n);
        return FlowStepModelType(compose(local, arguments));
    }();
    composition.switch_to(IntegrationDetail::AffineProfileStage::FlowAssembly);
    const IntegrationDetail::ScopedSweepingStage sweeping(IntegrationDetail::SweepingStage::Assembly);
    return validated_integration_step(composed, time_domain,
                                      request.initial_time(), time_index,
                                      explicit_time, request.constant_parameter_domain());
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
