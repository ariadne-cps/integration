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

namespace Ariadne {

// Shared fixed-duration tube evidence, independent of the native error
// theorem. SERIES and bounded Picard require different initial regions.
std::optional<UpperBoxType> IntegrationDetail::try_fixed_flow_tube(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const IntegrationDetail::SeriesFlowChart& chart, const ExactBoxType& observation) {
    if (chart.supplied_mp_bound)
        throw std::invalid_argument("Native MP supplied tube requires MP proof");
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
    if (chart.supplied_mp_bound)
        throw std::invalid_argument("Native MP supplied tube requires MP proof");
    if (chart.supplied_bound) return try_fixed_flow_tube(bounder, field, chart, observation);
    const StepSizeType start(chart.time.lower_bound());
    const StepSizeType duration = StepSizeType(chart.time.upper_bound()) - start;
    return bounder.try_compute_fixed(field, observation, start, chart.parameters,
        field.argument_size() == chart.initial.dimension() + 1u + chart.parameters.dimension(), duration);
}

std::optional<Vector<FloatMPBounds>> IntegrationDetail::native_mp_supplied_flow_tube(
    const SeriesFlowChart& chart, MultiplePrecision precision) {
    using B = FloatMPBounds;
    const auto n = chart.initial.dimension();
    if (chart.supplied_mp_bound) {
        if (chart.supplied_bound || chart.supplied_mp_bound->size() != n)
            throw std::invalid_argument("Ambiguous or incompatible supplied MP state tube");
        for (SizeType i = 0u; i != n; ++i) {
            const auto lower = (*chart.supplied_mp_bound)[i].lower_raw();
            const auto upper = (*chart.supplied_mp_bound)[i].upper_raw();
            if (lower.precision() != precision || upper.precision() != precision ||
                !is_finite(lower) || !is_finite(upper) || !(lower <= upper))
                throw std::invalid_argument("Invalid supplied MP state tube");
        }
        return chart.supplied_mp_bound;
    }
    if (!chart.supplied_bound) return std::nullopt;
    const auto exact = cast_exact_box(*chart.supplied_bound);
    if (exact.dimension() != n || exact.is_empty() || !exact.is_bounded())
        throw std::invalid_argument("Invalid supplied state tube");
    Vector<B> supplied(n, precision);
    for (SizeType i = 0u; i != n; ++i) {
        const auto& interval = (*chart.supplied_bound)[i];
        supplied.set(i, B(Dyadic(interval.lower_bound().raw()),
                          Dyadic(interval.upper_bound().raw()), precision));
    }
    return supplied;
}

bool IntegrationDetail::native_mp_supplied_flow_tube_contains(
    const SeriesFlowChart& chart, const Vector<FloatMPBounds>& rectangle) {
    for (SizeType i = 0u; i != rectangle.size(); ++i) {
        if (chart.supplied_mp_bound) {
            if (!refines(rectangle[i], (*chart.supplied_mp_bound)[i])) return false;
        } else if (chart.supplied_bound) {
            // The compatibility constraint is not the outward embedding.
            if (!(Dyadic((*chart.supplied_bound)[i].lower_bound().raw()) <= Dyadic(rectangle[i].lower_raw()) &&
                  Dyadic(rectangle[i].upper_raw()) <= Dyadic((*chart.supplied_bound)[i].upper_bound().raw())))
                return false;
        }
    }
    return true;
}

std::optional<Vector<FloatMPBounds>> IntegrationDetail::try_native_solution_bound(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const SeriesFlowChart& chart, const Vector<FloatMPBounds>& observation,
    const Vector<FloatMPBounds>& parameters, MultiplePrecision precision) {
    using B = FloatMPBounds;
    const auto n = chart.initial.dimension(), np = chart.parameters.dimension();
    const auto start = StepSizeType(chart.time.lower_bound());
    const auto duration = StepSizeType(chart.time.upper_bound()) - start;
    const bool timed = field.argument_size() == n + 1u + np;
    const auto valid = [&](const Vector<B>& rectangle, SizeType dimension) {
        if (rectangle.size() != dimension) return false;
        for (SizeType i = 0u; i != rectangle.size(); ++i) {
            const auto lower = rectangle[i].lower_raw(), upper = rectangle[i].upper_raw();
            if (lower.precision() != precision || upper.precision() != precision ||
                !is_finite(lower) || !is_finite(upper) || !(lower <= upper)) return false;
        }
        return true;
    };
    if (field.result_size() != n || (!timed && field.argument_size() != n + np) ||
        !valid(observation, n) || !valid(parameters, np) || !(duration > StepSizeType(0u)))
        throw std::invalid_argument("Invalid native MP solution observation");
    const auto supplied = native_mp_supplied_flow_tube(chart, precision);
    if (supplied && !native_mp_supplied_flow_tube_contains(chart, observation))
        return std::nullopt;
    auto certified = bounder.try_compute_fixed_mp(field, observation, start, parameters, timed, duration, precision);
    if (certified) {
        if (!valid(*certified, n))
            throw std::logic_error("Native MP bounder returned an invalid rectangle");
        for (SizeType i = 0u; i != n; ++i)
            if (!refines(observation[i], (*certified)[i]))
                throw std::logic_error("Native MP bounder omitted initial states");
        if (native_mp_supplied_flow_tube_contains(chart, *certified)) return certified;
    }
    if (!supplied) return std::nullopt;

    // As in the existing DP adapter, an independently supplied tube can
    // prove the full duration even if the Euler proposal cap was rejected.
    if (!native_mp_supplied_flow_tube_contains(chart, *supplied)) return std::nullopt;
    const B time(Dyadic(start), Dyadic(start + duration), precision);
    Vector<B> arguments(n + (timed ? 1u : 0u) + np, precision);
    for (SizeType i = 0u; i != n; ++i) arguments.set(i, (*supplied)[i]);
    if (timed) arguments.set(n, time);
    for (SizeType i = 0u; i != np; ++i) arguments.set(n + (timed ? 1u : 0u) + i, parameters[i]);
    const auto values = field(arguments);
    if (!valid(values, n)) return std::nullopt;
    if (!first_order_inclusion_holds(observation, B(Dyadic(0u), Dyadic(duration), precision), *supplied, values))
        return std::nullopt;
    return supplied;
}

} // namespace Ariadne
