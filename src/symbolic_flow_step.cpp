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
                                   const std::optional<IntervalDomainType>& time) {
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
    if (time) {
        polynomial = join(polynomial, S::coordinate(argument_domain, m, properties));
    }
    for (SizeType j = 0u; j != np; ++j) {
        polynomial = join(polynomial, S::coordinate(argument_domain, n + j, properties));
    }
    Matrix<Raw> lift(n + np + (time ? 1u : 0u), n, Raw(0u, dp));
    for (SizeType i = 0u; i != n; ++i) {
        lift[i][i] = Raw(1u, dp);
    }
    return SymbolicTaylorState(std::move(polynomial),
                              previous.symbolic_remainder().linear_image(lift),
                              previous.remainder_policy());
}

} // namespace

SymbolicTaylorFlowStep::SymbolicTaylorFlowStep(SymbolicTaylorState reach, SymbolicTaylorState evolve,
                                               const ValidatedIntegrationStep& local)
    : _reach_model(std::move(reach)), _evolve_model(std::move(evolve)),
      _initial_time(local.initial_time()), _time_step(local.time_step()),
      _reach_time_offset(local.reach_time_offset()), _has_explicit_time(local.has_explicit_time()),
      _constant_parameter_domain(local.constant_parameter_domain()) {}

SymbolicTaylorState SymbolicTaylorFlowStep::reach_section(const StepSizeType& absolute_time) const {
    if (absolute_time < initial_time() || absolute_time > final_time()) {
        throw std::out_of_range("Symbolic reach section time lies outside the certified step");
    }
    return partial_evaluate(_reach_model, reach_time_index(), X(absolute_time - _reach_time_offset, dp));
}

ValidatedIntegrationStep SymbolicTaylorFlowStep::materialize() const {
    const ValidatedVectorMultivariateFunctionPatch reach(_reach_model.materialize());
    const ValidatedVectorMultivariateFunctionPatch endpoint(_evolve_model.materialize());
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    reaches.append(reach);
    return ValidatedIntegrationStep(_time_step, UpperBoxType(reach.range()), UpperBoxType(endpoint.range()),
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
    if (local.reach_models().size() != 1u || !local.has_evolve_model() ||
        !local.reach_time_index() || *local.reach_time_index() != n) {
        throw std::invalid_argument("Symbolic continuation requires a single local Taylor tube and endpoint");
    }
    const P& reach = taylor_patch(local.reach_models()[0u]);
    const P& endpoint = taylor_patch(local.evolve_model());
    if (reach.result_size() != n || endpoint.result_size() != n ||
        reach.argument_size() != n + 1u + np || endpoint.argument_size() != n + np) {
        throw std::invalid_argument("Local Taylor maps have incompatible state, time or parameter dimensions");
    }
    const auto reach_domain = reach.domain();
    const auto& time = reach_domain[n];
    const auto parameters = local.constant_parameter_domain();
    const auto reach_arguments = flow_arguments(previous, parameters, time);
    // Keep the tighter endpoint error and linear image instead of reusing
    // the (necessarily uniform) propagated tube remainder.
    const auto endpoint_arguments = flow_arguments(previous, parameters, std::nullopt);
    return SymbolicTaylorFlowStep(compose(reach, reach_arguments),
                                  compose(endpoint, endpoint_arguments), local);
}

SymbolicTaylorFlowStep symbolic_flow_step(const IntegratorInterface& integrator,
                                        const ValidatedVectorMultivariateFunction& field,
                                        const SymbolicTaylorState& previous,
                                        const Suggestion<StepSizeType>& maximum_step,
                                        const StepSizeType& initial_time) {
    const FlowStepIntegratorAdapter adapter(integrator);
    const auto local = adapter.step(ValidatedIntegrationRequest(
        field, symbolic_flow_domain(previous), maximum_step, initial_time));
    return compose_symbolic_flow_step(local, previous);
}

SymbolicTaylorFlowStep symbolic_flow_step(const IntegratorInterface& integrator,
                                        const ValidatedVectorMultivariateFunction& field,
                                        const SymbolicTaylorState& previous,
                                        const StepSizeType& time_step,
                                        const UpperBoxType& bounding_box,
                                        const StepSizeType& initial_time) {
    const auto domain = symbolic_flow_domain(previous);
    if (!definitely(subset(domain, cast_exact_box(bounding_box)))) {
        throw FlowBoundsException("Symbolic initial domain exceeds the supplied state bound");
    }
    const auto flow = integrator.flow_step(field, domain, time_step, bounding_box);
    const auto local = validated_integration_step(
        flow, Interval<StepSizeType>(StepSizeType(0u), time_step), initial_time);
    return compose_symbolic_flow_step(local, previous);
}

SymbolicTaylorFlowStep symbolic_flow_step(const IntegratorInterface& integrator,
                                        const ValidatedVectorMultivariateFunction& field,
                                        const SymbolicTaylorState& previous,
                                        const StepSizeType& initial_time,
                                        const StepSizeType& time_step,
                                        const ExactBoxType& constant_parameters,
                                        const UpperBoxType& bounding_box) {
    const auto domain = symbolic_flow_domain(previous);
    if (!definitely(subset(domain, cast_exact_box(bounding_box)))) {
        throw FlowBoundsException("Symbolic initial domain exceeds the supplied state bound");
    }
    const FlowStepIntegratorAdapter adapter(integrator);
    const auto local = adapter.step(ValidatedIntegrationRequest(
        field, domain, initial_time, time_step, constant_parameters, bounding_box));
    return compose_symbolic_flow_step(local, previous);
}

} // namespace Ariadne
