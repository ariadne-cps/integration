/***************************************************************************
 *            native_symbolic_flow.hpp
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
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration.  If not, see <https://www.gnu.org/licenses/>.
 */

/** @file src/native_symbolic_flow.hpp
 *  @brief Common symbolic state segment enclosure and certified reach sections.
 */
#ifndef ARIADNE_NATIVE_SYMBOLIC_FLOW_HPP
#define ARIADNE_NATIVE_SYMBOLIC_FLOW_HPP

#include <stdexcept>
#include <vector>

#include "function/taylor_remainder_policy.hpp"
#include "integration/integrator_interface.hpp"
#include "geometry/box.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Enclose the polynomial and its entire perturbation segment.
//! \details The enclosure remains in the state's actual arithmetic until
//! an external function domain is explicitly requested. Do not materialize
//! or compress the symbolic remainder when constructing this enclosure.
template<class State>
auto native_symbolic_segment_bounds(const State& state) {
    using NativeScalar = typename State::Raw;
    using B = Bounds<NativeScalar>;
    const auto precision = state.precision();
    const auto polynomial_range = state.polynomial_part().range();
    const auto remainder = state.symbolic_remainder().bounding_box();
    Vector<B> result(state.result_size(), precision);
    for (SizeType i = 0u; i != state.result_size(); ++i) {
        const B p = cast_singleton(polynomial_range[i]);
        const B r = cast_singleton(remainder[i]);
        if (p.precision() != precision || r.precision() != precision)
            throw std::logic_error("Symbolic segment changed arithmetic precision");
        const B perturbed = p + r;
        const NativeScalar lower = p.lower_raw() < perturbed.lower_raw() ? p.lower_raw() : perturbed.lower_raw();
        const NativeScalar upper = p.upper_raw() > perturbed.upper_raw() ? p.upper_raw() : perturbed.upper_raw();
        if (!is_finite(lower) || !is_finite(upper) || !(lower <= upper))
            throw FlowBoundsException("Nonfinite symbolic flow domain");
        result.set(i, B(lower, upper));
    }
    return result;
}

//! \brief Native upper box of the entire symbolic perturbation segment.
//! \details Use this for hard physical state constraints, not the outward
//! DP chart used for numerical function construction.
template<class State>
auto native_symbolic_segment_box(const State& state) {
    using NativeScalar = typename State::Raw;
    const auto bounds = native_symbolic_segment_bounds(state);
    return Box<Interval<UpperBound<NativeScalar>>>(bounds.size(), [&](SizeType i) {
        return make_interval(bounds[i]);
    });
}

//! \brief Outward embedding of the native segment into the fixed DP function chart.
//! \details Only the geometric chart is projected; the native state and
//! its remainder are unchanged.
template<class State>
ExactBoxType native_symbolic_flow_domain(const State& state) {
    const auto native = native_symbolic_segment_bounds(state);
    ExactBoxType result(state.result_size());
    for (SizeType i = 0u; i != state.result_size(); ++i) {
        const FloatDPBounds outward(Dyadic(native[i].lower_raw()), Dyadic(native[i].upper_raw()), dp);
        if (!is_finite(outward.lower_raw()) || !is_finite(outward.upper_raw()))
            throw FlowBoundsException("Symbolic flow domain exceeds the finite DP chart");
        result[i] = IntervalDomainType(outward.lower_raw(), outward.upper_raw());
    }
    return result;
}

//! \brief Extract the certified sections in chronological slab order.
//! \details Test membership using exact time and the fixed DP domain.
//! The value used for partial evaluation is embedded at the actual model
//! precision, not through an intermediate FloatDP time approximation.
//! Preserve the existing single-section API by stopping at the first slab
//! when requested, without evaluating the other overlapping certificates.
template<class State>
std::vector<State> native_symbolic_reach_sections(
    const std::vector<State>& reaches, SizeType time_index,
    const StepSizeType& initial_time, const StepSizeType& duration,
    const StepSizeType& reach_time_offset, const StepSizeType& absolute_time,
    bool first_only = false) {
    using B = Bounds<typename State::Raw>;
    if (absolute_time < initial_time || absolute_time > initial_time + duration)
        throw std::out_of_range("Symbolic reach section time lies outside the certified step");
    const StepSizeType model_time = absolute_time - reach_time_offset;
    // Compare exact dyadics, without converting the instant to the DP chart.
    const Dyadic instant(model_time);
    std::vector<State> sections;
    for (const auto& model: reaches) {
        if (time_index >= model.argument_size())
            throw std::invalid_argument("Invalid symbolic reach time index");
        const auto domain = model.domain()[time_index];
        if (Dyadic(domain.lower_bound()) <= instant && instant <= Dyadic(domain.upper_bound())) {
            sections.push_back(partial_evaluate(model, time_index, B(model_time, model.precision())));
            if (first_only) break;
        }
    }
    if (sections.empty())
        throw std::out_of_range("No certified symbolic reach patch contains the requested time");
    return sections;
}

} // namespace Ariadne::IntegrationDetail

#endif
