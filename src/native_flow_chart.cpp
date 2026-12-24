/***************************************************************************
 *            native_flow_chart.cpp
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

/** @file src/native_flow_chart.cpp
 *  @brief Shared fixed-duration flow tube and solution bound evidence.
 */

#include "native_flow_chart.hpp"
#include "inclusion_tube_evidence.hpp"

namespace Ariadne {

// Shared fixed-duration tube evidence, independent of the native error
// theorem. SERIES and bounded Picard require different initial regions.
std::optional<UpperBoxType> IntegrationDetail::try_fixed_flow_tube(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const IntegrationDetail::SeriesFlowChart& chart, const ExactBoxType& observation) {
    const SizeType n = chart.initial.dimension(), np = chart.parameters.dimension();
    const StepSizeType start(chart.time.lower_bound());
    const StepSizeType duration = StepSizeType(chart.time.upper_bound()) - start;
    if (chart.supplied_bound) {
        const auto supplied = cast_exact_box(*chart.supplied_bound);
        if (supplied.dimension() != n || supplied.is_empty() || !supplied.is_bounded()) {
            throw std::invalid_argument("Invalid supplied state tube");
        }
        if (!definitely(subset(observation, supplied))) return std::nullopt;
    }
    const auto certified = [&]() {
        if (field.argument_size() == n + 1u + np) {
            return bounder.try_compute_fixed(field, observation, start, chart.parameters, true, duration);
        }

        // Express autonomous and parameter-only equations in the existing
        // timed bounder convention by projection, without changing the ODE.
        const auto coordinates = ValidatedScalarMultivariateFunction::coordinates(n + 1u + np);
        List<ValidatedScalarMultivariateFunction> arguments;
        for (SizeType i = 0u; i != n; ++i) {
            arguments.append(coordinates[i]);
        }
        for (SizeType i = 0u; i != np; ++i) {
            arguments.append(coordinates[n + 1u + i]);
        }
        const auto timed_field = compose(field, ValidatedVectorMultivariateFunction(arguments));
        return bounder.try_compute_fixed(timed_field, observation, start, chart.parameters, true, duration);
    }();
    if (!chart.supplied_bound) return certified;

    const auto& supplied = *chart.supplied_bound;
    const auto exact_supplied = cast_exact_box(supplied);
    if (certified && definitely(subset(*certified, exact_supplied))) return certified;

    // A prescribed tube does not impose an adaptive Euler duration cap.
    // Prove forward self-inclusion over the full native time and parameter
    // domains. The caller supplies the initial region required by its
    // native proof (including the expansion centre for SERIES).
    const auto arguments = field.argument_size() == n + 1u + np
        ? product(exact_supplied, chart.time, chart.parameters)
        : product(exact_supplied, chart.parameters);
    const auto values = field(Vector<FloatDPBounds>(cast_singleton(arguments)));
    const UpperBoxType velocities(values.size(), [&](SizeType i) {
        return UpperIntervalType(values[i].lower(), values[i].upper());
    });
    const auto exact_velocities = cast_exact_box(velocities);
    if (exact_velocities.is_empty() || !exact_velocities.is_bounded()) return std::nullopt;
    if (!IntegrationDetail::first_order_inclusion_holds(observation, duration, supplied, velocities))
        return std::nullopt;
    return supplied;
}

std::optional<UpperBoxType> IntegrationDetail::try_native_solution_bound(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const IntegrationDetail::SeriesFlowChart& chart, const ExactBoxType& observation) {
    if (chart.supplied_bound) return try_fixed_flow_tube(bounder, field, chart, observation);
    const StepSizeType start(chart.time.lower_bound());
    const StepSizeType duration = StepSizeType(chart.time.upper_bound()) - start;
    return bounder.try_compute_fixed(field, observation, start, chart.parameters,
        field.argument_size() == chart.initial.dimension() + 1u + chart.parameters.dimension(), duration);
}

} // namespace Ariadne
