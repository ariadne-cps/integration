/***************************************************************************
 *            src/validated_integration_request.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/
/** @file src/validated_integration_request.cpp
 *  @brief Validated integration request construction and validation.
 */

#include "integration/validated_integration_request.hpp"
#include "native_symbolic_flow.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "flow_argument_coordinates.hpp"
#include "function/taylor_function.hpp"

namespace Ariadne {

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
    this->_set_symbolic_initial_mapping(initial);
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(
    const ValidatedVectorMultivariateFunction& field, const SymbolicTaylorState& initial,
    const StepSizeType& time_step, const UpperBoxType& bounding_box, const StepSizeType& initial_time)
    : ValidatedIntegrationRequest(field, symbolic_flow_domain(initial), time_step, bounding_box, initial_time) {
    this->_set_symbolic_initial_mapping(initial);
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(
    const ValidatedVectorMultivariateFunction& field, const SymbolicTaylorState& initial,
    const StepSizeType& initial_time, const StepSizeType& time_step,
    const ExactBoxType& constant_parameters, const UpperBoxType& bounding_box)
    : ValidatedIntegrationRequest(field, symbolic_flow_domain(initial), initial_time, time_step,
                                  constant_parameters, bounding_box) {
    this->_set_symbolic_initial_mapping(initial);
}

ValidatedIntegrationRequest::ValidatedIntegrationRequest(
    const ValidatedVectorMultivariateFunction& field,
    const SymbolicRemainderPolicy::Function<FloatMP>& initial,
    const Suggestion<StepSizeType>& maximum_step, const StepSizeType& initial_time)
    : ValidatedIntegrationRequest(field, IntegrationDetail::native_symbolic_flow_domain(initial),
                                  maximum_step, initial_time) {
    this->_set_symbolic_initial_mapping(initial);
}

void ValidatedIntegrationRequest::_inherit_symbolic_initial_mapping(const ValidatedIntegrationStep& previous) {
    std::visit([&](const auto& retained) {
        using Retained = std::remove_cvref_t<decltype(retained)>;
        if constexpr (!std::is_same_v<Retained, std::monostate>) {
            if (retained) {
                using State = std::remove_cvref_t<decltype(retained->evolve_model())>;
                this->_retain_symbolic_initial_mapping(std::shared_ptr<const State>(
                    retained, &retained->evolve_model()));
            }
        }
    }, previous._symbolic_continuation);
}

template<class State>
void ValidatedIntegrationRequest::_retain_symbolic_initial_mapping(std::shared_ptr<const State> initial) {
    const SizeType n = initial->result_size();
    const SizeType p = _constant_parameter_domain.dimension();
    if (n != _initial.dimension() ||
        (p != 0u && (initial->argument_size() < n + p ||
                     !(initial->domain()[range(n, n + p)] == _constant_parameter_domain)))) {
        throw std::invalid_argument("Symbolic continuation must reuse the original trajectory-constant parameter domain");
    }
    // The MP state needs the whole perturbation segment, not the range of
    // the boxed compatibility map. The fixed DP function chart is outward.
    if constexpr (std::is_same_v<typename State::Raw, FloatMP>) {
        _initial = IntegrationDetail::native_symbolic_flow_domain(*initial);
    }
    _symbolic_initial_mapping = std::move(initial);
}

template<class State>
void ValidatedIntegrationRequest::_set_symbolic_initial_mapping(const State& initial) {
    this->_retain_symbolic_initial_mapping(std::make_shared<const State>(initial));
}

template void ValidatedIntegrationRequest::_set_symbolic_initial_mapping<SymbolicTaylorState>(
    const SymbolicTaylorState&);
template void ValidatedIntegrationRequest::_set_symbolic_initial_mapping<SymbolicRemainderPolicy::Function<FloatMP>>(
    const SymbolicRemainderPolicy::Function<FloatMP>&);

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
    : _field(IntegrationDetail::timed_equation_field(field, initial.dimension(), constant_parameters.dimension())),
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
    : ValidatedIntegrationRequest(IntegrationDetail::timed_equation_field(field, initial.result_size(), constant_parameters.dimension()),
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
                                                         const UpperBoxType& bounding_box) : _field(previous.has_explicit_time() ? IntegrationDetail::timed_equation_field(field, previous.evolve().dimension(),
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
    _inherit_symbolic_initial_mapping(previous);
    if (_initial_mapping && _constant_parameter_domain.dimension() == 0u &&
        native_symbolic_initial_mapping<FloatMP>() == nullptr)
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
    _inherit_symbolic_initial_mapping(previous);
    if (_initial_mapping && _constant_parameter_domain.dimension() == 0u &&
        native_symbolic_initial_mapping<FloatMP>() == nullptr)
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
    _inherit_symbolic_initial_mapping(previous);
    if (_initial_mapping && _constant_parameter_domain.dimension() == 0u &&
        native_symbolic_initial_mapping<FloatMP>() == nullptr)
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
    request._inherit_symbolic_initial_mapping(previous);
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
    request._inherit_symbolic_initial_mapping(previous);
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

ValidatedIntegrationRequest ValidatedIntegrationRequest::with_native_mp_bounding_box(
    const Vector<FloatMPBounds>& bound) const {
    auto result = *this;
    result._native_mp_bounding_box = bound;
    result._bounding_box_is_existence_evidence = false;
    result._maximum_step = false;
    result.validate();
    return result;
}

const Vector<FloatMPBounds>& ValidatedIntegrationRequest::native_mp_bounding_box() const {
    if (!_native_mp_bounding_box)
        throw std::logic_error("The request has no native MP state tube");
    return *_native_mp_bounding_box;
}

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
    if (_native_mp_bounding_box) {
        const auto& bound = *_native_mp_bounding_box;
        if (_bounding_box || _maximum_step || !field_as<ValidatedVectorMultivariateFunction>() ||
            native_symbolic_initial_mapping<FloatDP>() != nullptr ||
            (_affine_continuation && !_affine_continuation->state.uses_native_mp()) || _directional_continuations.has<FloatDP>() ||
            _external_conditioning || _affine_local_bound || bound.size() != _initial.dimension())
            throw std::invalid_argument("Invalid native MP prescribed state tube request");
        for (SizeType i = 0u; i != bound.size(); ++i) {
            const auto lower = bound[i].lower_raw(), upper = bound[i].upper_raw();
            if (lower.precision() != bound[0u].lower_raw().precision() ||
                upper.precision() != lower.precision() ||
                !is_finite(lower) || !is_finite(upper) || !(lower <= upper))
                throw std::invalid_argument("Invalid native MP state tube interval");
        }
        if (const auto* symbolic = native_symbolic_initial_mapping<FloatMP>()) {
            if (bound.size() == 0u || symbolic->precision() != bound[0u].lower_raw().precision())
                throw std::invalid_argument("Native MP state tube and symbolic state precision differ");
        }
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

} // namespace Ariadne
