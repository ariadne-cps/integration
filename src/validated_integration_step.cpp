/***************************************************************************
 *            src/validated_integration_step.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/validated_integration_step.cpp
 *  @brief Implementation of validated integration step results.
 */

#include "integration/validated_integration_step.hpp"
#include "function/taylor_function.hpp"

namespace Ariadne {

IntegrationPrecision ValidatedIntegrationStep::native_precision() const {
    if (!_native_mp_bounds) return dp;
    // The map retains its bit count even for an empty range.
    using Native = ValidatedVectorMultivariateTaylorFunctionModelMP;
    if (_evolve_model) {
        if (const auto* native = dynamic_cast<const Native*>(_evolve_model->raw_pointer()))
            return native->precision();
    }
    throw std::logic_error("Native MP step has no authoritative precision");
}

namespace {

//! \brief Return the suffix of a chart after an exact carried prefix.
//! \details Guard native dimensions before indexing validated quantities;
//! overloaded logical comparisons need not short-circuit.
ExactBoxType added_parameter_domain(const ExactBoxType& domain, const ExactBoxType& carried,
                                    const char* diagnostic) {
    const SizeType m = carried.dimension();
    if (m > domain.dimension()) {
        throw std::invalid_argument(diagnostic);
    }
    for (SizeType i = 0u; i != m; ++i) {
        if (!definitely(domain[i] == carried[i])) {
            throw std::invalid_argument(diagnostic);
        }
    }
    return ExactBoxType(domain[range(m, domain.dimension())]);
}

//! \brief Extend a carried map to the original full reach chart.
//! \pre The caller has checked its non-time domain prefix and the time index.
//! \details Append or prepend independent axes when possible. For an interior
//! time coordinate, use a validated projection, without reordering the state model.
template<class Patch>
Patch lift_to_full_reach_domain(const Patch& map,
                                const ValidatedVectorMultivariateFunctionPatch& model,
                                SizeType time) {
    const auto domain = model.domain();
    const SizeType m = map.argument_size();
    if (time >= m) {
        return embed(map, ExactBoxType(domain[range(m, domain.dimension())]));
    }
    if (time == 0u) {
        return embed(ExactBoxType(domain[range(0u, 1u)]), map,
                     ExactBoxType(domain[range(m + 1u, domain.dimension())]));
    }
    auto creator = factory(model);
    auto arguments = creator.create_zeros(m);
    for (SizeType i = 0u; i != m; ++i) {
        arguments[i] = creator.create(ValidatedScalarMultivariateFunction::coordinate(
            domain.dimension(), i < time ? i : i + 1u));
    }
    return compose(map, arguments);
}

} // namespace

ValidatedIntegrationStep::ValidatedIntegrationStep(const StepSizeType& time_step,
                                                   const UpperBoxType& reach,
                                                   const UpperBoxType& evolve,
                                                   std::any representation,
                                                   List<ValidatedVectorMultivariateFunctionPatch> reach_models,
                                                   std::optional<ValidatedVectorMultivariateFunctionPatch> evolve_model,
                                                   const StepSizeType& initial_time,
                                                   std::optional<SizeType> reach_time_index,
                                                   bool has_explicit_time,
                                                   ExactBoxType constant_parameter_domain,
                                                   const StepSizeType& reach_time_offset) : _time_step(time_step), _initial_time(initial_time), _reach(reach), _evolve(evolve),
                                                                                            _reach_models(std::move(reach_models)),
                                                                                            _evolve_model(std::move(evolve_model)),
                                                                                            _reach_time_index(reach_time_index ? reach_time_index
                                                                                                                               : (_reach_models.empty() ? std::nullopt : std::optional<SizeType>(reach.dimension()))),
                                                                                            _reach_time_offset(reach_time_offset),
                                                                                            _has_explicit_time(has_explicit_time),
                                                                                            _constant_parameter_domain(std::move(constant_parameter_domain)),
                                                                                            _representation(std::move(representation)) {
    if (not(time_step > StepSizeType(0u)) ||
        reach.dimension() != evolve.dimension()) {
        throw std::invalid_argument("Validated integration step has incompatible bounds or duration");
    }
    const SizeType n = reach.dimension();
    const SizeType np = _constant_parameter_domain.dimension();
    // Fixed parameters occupy the prefix after the original state
    // coordinates in endpoint maps and in reach maps AFTER removing time.
    // Input-approximation coordinates may differ between reach and evolve.
    auto validate_parameters = [&](const ValidatedVectorMultivariateFunctionPatch& model,
                                   std::optional<SizeType> time_index) {
        if (np == 0u) {
            return;
        }
        const SizeType nt = time_index ? 1u : 0u;
        if (model.argument_size() < n + np + nt || (time_index && *time_index < n)) {
            throw std::invalid_argument("Structured integration map has too few state or fixed-parameter coordinates");
        }
        const auto domain = model.domain();
        for (SizeType j = 0u; j != np; ++j) {
            const SizeType coordinate = n + j;
            const SizeType index = coordinate + (time_index && *time_index <= coordinate ? 1u : 0u);
            if (not(domain[index] == _constant_parameter_domain[j])) {
                throw std::invalid_argument("Structured integration map does not preserve the fixed-parameter domain");
            }
        }
    };
    if (!_reach_models.empty()) {
        // The initializer supplies the state dimension when no index is given.
        const SizeType time = _reach_time_index.value();
        const IntervalDomainType model_step_time(
            _initial_time - _reach_time_offset,
            _initial_time + _time_step - _reach_time_offset);
        auto previous_start = model_step_time.lower_bound();
        auto covered_until = previous_start;
        for (const auto& model: _reach_models) {
            if (model.result_size() != reach.dimension() || time >= model.argument_size()) {
                throw std::invalid_argument("Validated reach model has incompatible state or time coordinates");
            }
            validate_parameters(model, _reach_time_index);
            const auto domain = model.domain();
            const auto& interval = domain[time];
            if (!definitely(subset(interval, model_step_time))) {
                throw std::invalid_argument("Validated reach patch lies outside the step's time interval");
            }
            if (interval.lower_bound() < previous_start) {
                throw std::invalid_argument("Validated reach patches must be ordered by start time");
            }
            if (interval.lower_bound() > covered_until) {
                throw std::invalid_argument("Validated reach patches do not cover the whole step time interval");
            }
            previous_start = interval.lower_bound();
            covered_until = max(covered_until, interval.upper_bound());

            // The common reach box must enclose every structured patch.
            if (!definitely(subset(cast_exact_box(UpperBoxType(model.range())),
                                   cast_exact_box(_reach)))) {
                throw std::invalid_argument("Validated reach box does not enclose a reach patch");
            }
        }
        if (covered_until < model_step_time.upper_bound()) {
            throw std::invalid_argument("Validated reach patches do not cover the whole step time interval");
        }
    }
    if (_evolve_model && _evolve_model->result_size() != evolve.dimension()) {
        throw std::invalid_argument("Validated endpoint model has an incompatible state dimension");
    }
    if (_evolve_model) {
        validate_parameters(*_evolve_model, std::nullopt);
    }
    // Reach and endpoint may use different approximations and
    // different parameter domains. Validate their boxes separately.
    if (_evolve_model &&
        not definitely(subset(cast_exact_box(UpperBoxType(_evolve_model->range())),
                              cast_exact_box(_evolve)))) {
        throw std::invalid_argument("Validated endpoint box does not enclose the endpoint model");
    }
}

const StepSizeType& ValidatedIntegrationStep::time_step() const { return _time_step; }

const StepSizeType& ValidatedIntegrationStep::initial_time() const { return _initial_time; }

StepSizeType ValidatedIntegrationStep::final_time() const { return _initial_time + _time_step; }

bool ValidatedIntegrationStep::has_explicit_time() const { return _has_explicit_time; }

const ExactBoxType& ValidatedIntegrationStep::constant_parameter_domain() const {
    return _constant_parameter_domain;
}

const UpperBoxType& ValidatedIntegrationStep::reach() const { return _reach; }

const UpperBoxType& ValidatedIntegrationStep::evolve() const { return _evolve; }

const List<ValidatedVectorMultivariateFunctionPatch>& ValidatedIntegrationStep::reach_models() const {
    return _reach_models;
}

bool ValidatedIntegrationStep::has_reach_models() const { return not _reach_models.empty(); }

std::optional<SizeType> ValidatedIntegrationStep::reach_time_index() const { return _reach_time_index; }

const StepSizeType& ValidatedIntegrationStep::reach_time_offset() const { return _reach_time_offset; }

List<ValidatedVectorMultivariateFunctionPatch> ValidatedIntegrationStep::reach_sections(const StepSizeType& absolute_time) const {
    if (_reach_models.empty()) {
        throw std::logic_error("Box-only integration has no structured reach sections");
    }
    if (absolute_time < _initial_time || absolute_time > this->final_time()) {
        throw std::out_of_range("Reach section time lies outside the integration step");
    }
    const StepSizeType model_time = absolute_time - _reach_time_offset;
    const IntervalDomainType point(model_time, model_time);
    List<ValidatedVectorMultivariateFunctionPatch> sections;
    for (const auto& model: _reach_models) {
        if (definitely(subset(point, model.domain()[*_reach_time_index]))) {
            sections.append(partial_evaluate(model, *_reach_time_index, model_time));
        }
    }
    if (sections.empty()) {
        throw std::out_of_range("No certified reach patch contains the requested time");
    }
    return sections;
}

bool ValidatedIntegrationStep::has_evolve_model() const { return _evolve_model.has_value(); }

const ValidatedVectorMultivariateFunctionPatch& ValidatedIntegrationStep::evolve_model() const {
    if (not _evolve_model) {
        throw std::logic_error("This integration step has no structured endpoint model");
    }
    return *_evolve_model;
}

const ValidatedVectorMultivariateFunctionPatch& ValidatedIntegrationStep::checked_reach_model(SizeType slab) const {
    if (_reach_models.empty()) {
        throw std::logic_error("This integration step has no structured reach models");
    }
    if (slab >= _reach_models.size()) {
        throw std::out_of_range("Reach slab index lies outside the integration step");
    }
    return _reach_models[slab];
}

ExactBoxType ValidatedIntegrationStep::reach_parameter_domain(SizeType slab) const {
    const auto domain = checked_reach_model(slab).domain();
    // Construction has checked the common time index for every slab.
    const SizeType time = _reach_time_index.value();
    ExactBoxType parameters(domain.dimension() - 1u);
    for (SizeType i = 0u; i != parameters.dimension(); ++i) {
        parameters[i] = domain[i < time ? i : i + 1u];
    }
    return parameters;
}

ExactBoxType ValidatedIntegrationStep::reach_subdomain(
    SizeType slab, const ExactBoxType& parameter_subbox) const {
    const auto parameter_domain = reach_parameter_domain(slab);
    if (parameter_subbox.dimension() != parameter_domain.dimension()
        || definitely(parameter_subbox.is_empty())
        || !definitely(subset(parameter_subbox, parameter_domain))) {
        throw std::invalid_argument("Invalid reach parameter subdomain");
    }
    auto native_domain = checked_reach_model(slab).domain();
    const SizeType time_index = _reach_time_index.value();
    for (SizeType coordinate_index = 0u; coordinate_index != parameter_subbox.dimension(); ++coordinate_index) {
        native_domain[coordinate_index < time_index ? coordinate_index : coordinate_index + 1u] = parameter_subbox[coordinate_index];
    }
    return native_domain;
}

UpperBoxType ValidatedIntegrationStep::reach_range(
    SizeType slab, const ExactBoxType& parameter_subbox, BoundingMethod method,
    SizeType subdivision_depth) const {
    const auto native_domain = reach_subdomain(slab, parameter_subbox);
    return UpperBoxType(checked_reach_model(slab).range(native_domain, method, subdivision_depth));
}

UpperBoxType ValidatedIntegrationStep::endpoint_range(
    const ExactBoxType& parameter_subbox, BoundingMethod method,
    SizeType subdivision_depth) const {
    const auto& endpoint_mapping = evolve_model();
    const auto parameter_domain = endpoint_mapping.domain();
    if (parameter_subbox.dimension() != parameter_domain.dimension()
        || definitely(parameter_subbox.is_empty())
        || !definitely(subset(parameter_subbox, parameter_domain))) {
        throw std::invalid_argument("Invalid endpoint parameter subdomain");
    }
    return UpperBoxType(endpoint_mapping.range(parameter_subbox, method, subdivision_depth));
}

bool ValidatedIntegrationStep::certify_parameter_partition(
    const std::optional<ParameterPartition>& inherited, SizeType maximum_partition_depth,
    const std::function<bool(const ExactBoxType&)>& certify_domain,
    ParameterPartitionPolicy policy) {
    if (!has_reach_models() || !has_evolve_model()) {
        throw std::invalid_argument("Partition certification requires structured reach and endpoint models");
    }
    const auto parameter_domain = evolve_model().domain();
    for (SizeType slab_index = 0u; slab_index != _reach_models.size(); ++slab_index) {
        if (!definitely(reach_parameter_domain(slab_index) == parameter_domain)) {
            throw std::invalid_argument("Partition certification requires a common reach and endpoint parameter chart");
        }
    }
    const ParameterPartition input_partition = inherited ? *inherited : ParameterPartition(parameter_domain);
    auto certified_partition = input_partition.certify(evolve_model(), maximum_partition_depth, certify_domain, policy);
    if (!certified_partition) {
        return false;
    }
    _parameter_partition = std::move(certified_partition);
    return true;
}

ExactBoxType ValidatedIntegrationStep::reach_added_parameter_domain(
    SizeType slab, const ExactBoxType& carried_domain) const {
    return added_parameter_domain(reach_parameter_domain(slab), carried_domain,
                                  "Reach continuation must retain the carried domain prefix");
}

ValidatedScalarMultivariateFunctionPatch ValidatedIntegrationStep::lift_map_to_reach_parameter_domain(
    SizeType slab, const ValidatedScalarMultivariateFunctionPatch& map) const {
    const auto extra = reach_added_parameter_domain(slab, map.domain());
    return extra.dimension() == 0u ? map : embed(map, extra);
}

ValidatedVectorMultivariateFunctionPatch ValidatedIntegrationStep::lift_map_to_reach_parameter_domain(
    SizeType slab, const ValidatedVectorMultivariateFunctionPatch& map) const {
    const auto extra = reach_added_parameter_domain(slab, map.domain());
    return extra.dimension() == 0u ? map : embed(map, extra);
}

ValidatedScalarMultivariateFunctionPatch ValidatedIntegrationStep::lift_map_to_reach_domain(
    SizeType slab, const ValidatedScalarMultivariateFunctionPatch& map) const {
    (void)reach_added_parameter_domain(slab, map.domain());
    return lift_to_full_reach_domain(map, checked_reach_model(slab), _reach_time_index.value());
}

ValidatedVectorMultivariateFunctionPatch ValidatedIntegrationStep::lift_map_to_reach_domain(
    SizeType slab, const ValidatedVectorMultivariateFunctionPatch& map) const {
    (void)reach_added_parameter_domain(slab, map.domain());
    return lift_to_full_reach_domain(map, checked_reach_model(slab), _reach_time_index.value());
}

ValidatedScalarMultivariateFunctionPatch ValidatedIntegrationStep::reach_elapsed_time_map(SizeType slab) const {
    const auto& model = checked_reach_model(slab);
    auto creator = factory(model);
    const auto coordinate = creator.create(ValidatedScalarMultivariateFunction::coordinate(
        model.argument_size(), _reach_time_index.value()));
    const StepSizeType shift = reach_time_offset() - initial_time();
    return coordinate + shift;
}

ValidatedScalarMultivariateFunctionPatch ValidatedIntegrationStep::reach_clock_map(
    SizeType slab, const ValidatedScalarMultivariateFunctionPatch& initial_clock) const {
    const auto lifted = lift_map_to_reach_domain(slab, initial_clock);
    return lifted + reach_elapsed_time_map(slab);
}

ExactBoxType ValidatedIntegrationStep::endpoint_added_parameter_domain(const ExactBoxType& carried_domain) const {
    return added_parameter_domain(evolve_model().domain(), carried_domain,
                                  "Endpoint continuation must retain the carried domain prefix");
}

ValidatedScalarMultivariateFunctionPatch ValidatedIntegrationStep::lift_map_to_endpoint_domain(
    const ValidatedScalarMultivariateFunctionPatch& map) const {
    const auto extra = endpoint_added_parameter_domain(map.domain());
    return extra.dimension() == 0u ? map : embed(map, extra);
}

ValidatedVectorMultivariateFunctionPatch ValidatedIntegrationStep::lift_map_to_endpoint_domain(
    const ValidatedVectorMultivariateFunctionPatch& map) const {
    const auto extra = endpoint_added_parameter_domain(map.domain());
    return extra.dimension() == 0u ? map : embed(map, extra);
}

ValidatedScalarMultivariateFunctionPatch ValidatedIntegrationStep::endpoint_clock_map(
    const ValidatedScalarMultivariateFunctionPatch& initial_clock) const {
    return lift_map_to_endpoint_domain(initial_clock) + time_step();
}

bool ValidatedIntegrationStep::has_representation() const { return _representation.has_value(); }

} // namespace Ariadne
