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

#include <memory>

#include "integration/integrator_base.hpp"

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
//! only the output-space remainder needs to be padded. A zero row in the
//! embedding matrix means there is no unknown carried error in that coordinate.
SymbolicTaylorState flow_arguments(const SymbolicTaylorState& previous,
                                   const ExactBoxType& parameters,
                                   const std::optional<IntervalDomainType>& time,
                                   SizeType local_time_index) {
    const SizeType n = previous.result_size();
    const SizeType np = parameters.dimension();
    const SizeType m = previous.argument_size();
    const auto domain = previous.domain();
    if (np != 0u && m < n + np) {
        throw std::invalid_argument("Symbolic state has too few fixed-parameter coordinates");
    }
    for (SizeType j = 0u; j != np; ++j) {
        if (not(domain[n + j] == parameters[j])) {
            throw std::invalid_argument("Symbolic state has an incompatible fixed-parameter domain");
        }
    }
    if (!time && np == 0u) {
        return previous;
    }
    P polynomial = time ? embed(previous.polynomial_part(), *time) : previous.polynomial_part();
    const auto argument_domain = polynomial.domain();
    const auto properties = polynomial.properties();
    const SizeType count = n + np + (time.has_value() ? 1u : 0u);
    SizeType parameter = 0u;
    for (SizeType i = n; i != count; ++i) {
        const SizeType coordinate = time.has_value() && i == local_time_index
                                      ? m
                                      : n + parameter++;
        polynomial = join(polynomial, S::coordinate(argument_domain, coordinate, properties));
    }
    Matrix<Raw> lift(n + np + (time ? 1u : 0u), n, Raw(0u, dp));
    for (SizeType i = 0u; i != n; ++i) {
        lift[i][i] = Raw(1u, dp);
    }
    return SymbolicTaylorState(std::move(polynomial),
                               previous.symbolic_remainder().linear_image(lift),
                               previous.remainder_policy());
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

SymbolicTaylorFlowStep::SymbolicTaylorFlowStep(std::vector<SymbolicTaylorState> reaches, SymbolicTaylorState evolve,
                                               const ValidatedIntegrationStep& local)
    : _reach_models(std::move(reaches)), _evolve_model(std::move(evolve)),
      _initial_time(local.initial_time()), _time_step(local.time_step()),
      _reach_time_offset(local.reach_time_offset()), _has_explicit_time(local.has_explicit_time()),
      _constant_parameter_domain(local.constant_parameter_domain()) {}

const SymbolicTaylorState& SymbolicTaylorFlowStep::reach_model() const {
    if (_reach_models.size() != 1u) {
        throw std::logic_error("Symbolic reach_model requires a single reach patch");
    }
    return _reach_models.front();
}

std::vector<SymbolicTaylorState> SymbolicTaylorFlowStep::reach_sections(
    const StepSizeType& absolute_time) const {
    if (absolute_time < initial_time() || absolute_time > final_time()) {
        throw std::out_of_range("Symbolic reach section time lies outside the certified step");
    }
    const StepSizeType model_time = absolute_time - _reach_time_offset;
    const IntervalDomainType point(model_time, model_time);
    std::vector<SymbolicTaylorState> sections;
    for (const auto& model: _reach_models) {
        if (definitely(subset(point, model.domain()[reach_time_index()]))) {
            sections.push_back(partial_evaluate(model, reach_time_index(), X(model_time, dp)));
        }
    }
    if (sections.empty()) {
        throw std::out_of_range("No certified symbolic reach patch contains the requested time");
    }
    return sections;
}

SymbolicTaylorState SymbolicTaylorFlowStep::reach_section(const StepSizeType& absolute_time) const {
    if (absolute_time < initial_time() || absolute_time > final_time()) {
        throw std::out_of_range("Symbolic reach section time lies outside the certified step");
    }
    const StepSizeType model_time = absolute_time - _reach_time_offset;
    const IntervalDomainType point(model_time, model_time);
    for (const auto& model: _reach_models) {
        if (definitely(subset(point, model.domain()[reach_time_index()]))) {
            return partial_evaluate(model, reach_time_index(), X(model_time, dp));
        }
    }
    throw std::out_of_range("No certified symbolic reach patch contains the requested time");
}

ValidatedIntegrationStep SymbolicTaylorFlowStep::materialize() const {
    const ValidatedVectorMultivariateFunctionPatch endpoint(_evolve_model.materialize());
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    const ValidatedVectorMultivariateFunctionPatch first(_reach_models.front().materialize());
    UpperBoxType reach_box(first.range());
    reaches.append(first);
    for (SizeType i = 1u; i != _reach_models.size(); ++i) {
        const ValidatedVectorMultivariateFunctionPatch reach(_reach_models[i].materialize());
        reach_box = hull(reach_box, UpperBoxType(reach.range()));
        reaches.append(reach);
    }
    return ValidatedIntegrationStep(_time_step, reach_box, UpperBoxType(endpoint.range()),
                                    {}, std::move(reaches), endpoint, _initial_time,
                                    reach_time_index(), _has_explicit_time, _constant_parameter_domain,
                                    _reach_time_offset);
}

ExactBoxType symbolic_flow_domain(const SymbolicTaylorState& state) {
    const auto polynomial_range = state.polynomial_part().range();
    const auto remainder = state.symbolic_remainder().bounding_box();
    ExactBoxType result(state.result_size());
    for (SizeType i = 0u; i != state.result_size(); ++i) {
        const X p = cast_singleton(polynomial_range[i]);
        const X perturbed = p + cast_singleton(remainder[i]);
        const Raw lower = p.lower_raw() < perturbed.lower_raw() ? p.lower_raw() : perturbed.lower_raw();
        const Raw upper = p.upper_raw() > perturbed.upper_raw() ? p.upper_raw() : perturbed.upper_raw();
        if (!is_finite(lower) || !is_finite(upper)) {
            throw FlowBoundsException("Nonfinite symbolic flow domain");
        }
        result[i] = IntervalDomainType(lower, upper);
    }
    return result;
}

SymbolicTaylorFlowStep compose_symbolic_flow_step(const ValidatedIntegrationStep& local,
                                                  const SymbolicTaylorState& previous) {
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
    const P& endpoint = taylor_patch(local.evolve_model());
    if (endpoint.result_size() != n || endpoint.argument_size() != n + np) {
        throw std::invalid_argument("Local Taylor endpoint has incompatible state or parameter dimensions");
    }
    const auto parameters = local.constant_parameter_domain();
    std::vector<SymbolicTaylorState> reaches;
    reaches.reserve(local.reach_models().size());
    for (const auto& model: local.reach_models()) {
        const P& reach = taylor_patch(model);
        if (reach.result_size() != n || reach.argument_size() != n + 1u + np) {
            throw std::invalid_argument("Local Taylor reach patch has incompatible state, time or parameter dimensions");
        }
        const auto reach_domain = reach.domain();
        // These are restrictions of one local flow, not successive ODE steps.
        // Each patch starts from the same carried symbolic state.
        const auto reach_arguments = flow_arguments(previous, parameters, reach_domain[local_time_index], local_time_index);
        reaches.push_back(compose(reach, reach_arguments));
    }
    // Keep the tighter endpoint error and linear image instead of reusing
    // any of the necessarily time-uniform propagated tube remainders.
    const auto endpoint_arguments = flow_arguments(previous, parameters, std::nullopt, n);
    return SymbolicTaylorFlowStep(std::move(reaches),
                                  compose(endpoint, endpoint_arguments), local);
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

ValidatedIntegrationStep IntegratorBase::_symbolic_step(const ValidatedIntegrationRequest& request,
                                                        SymbolicRemainderPolicy policy) const {
    if (request.field_as<ValidatedVectorMultivariateFunction>() == nullptr ||
        request.has_external_conditioning() || request.has_affine_local_bound()) {
        throw std::invalid_argument("Symbolic continuation requires a single-valued equation with native conditioning");
    }

    const auto previous = [&]() {
        if (request._symbolic_initial_mapping) {
            auto carried = *request._symbolic_initial_mapping;
            if (carried.remainder_policy().max_generators != policy.max_generators) {
                carried.reduce_remainder(policy.max_generators);
            }
            return carried;
        }
        const auto initial = request.has_initial_mapping() ? request.initial_mapping()
                                                           : this->function_factory().create_projection(
                                                                 product(request.initial(), request.constant_parameter_domain()),
                                                                 range(0u, request.initial().dimension()));
        return make_taylor_function_with_remainder(taylor_patch(initial), policy);
    }();

    // Certify a fresh local flow on all of the carried perturbation segments.
    // The local solver receives the original numerical request and no history.
    auto numerical = request;
    numerical._initial = symbolic_flow_domain(previous);
    if (request.has_bounding_box()) {
        check_symbolic_initial_bound(numerical._initial, request.bounding_box());
    }
    numerical._initial_mapping.reset();
    numerical._affine_continuation.reset();
    numerical._directional_continuation.reset();
    numerical._symbolic_initial_mapping.reset();
    numerical.validate();

    const auto local = this->_unconditioned_step(numerical);
    auto symbolic = std::make_shared<const SymbolicTaylorFlowStep>(compose_symbolic_flow_step(local, previous));
    auto result = symbolic->materialize();
    result._symbolic_continuation = std::move(symbolic);
    if (_directional_continuation_enabled) {
        this->_attach_directional_continuation(request, result, &previous);
    }
    return result;
}

} // namespace Ariadne
