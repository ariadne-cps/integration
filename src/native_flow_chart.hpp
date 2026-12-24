/***************************************************************************
 *            integrator.cpp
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

/** @file src/native_flow_chart.hpp
 *  @brief Shared native flow chart and point representation.
 */

#ifndef ARIADNE_NATIVE_FLOW_CHART_HPP
#define ARIADNE_NATIVE_FLOW_CHART_HPP

#include <memory>
#include <optional>
#include <stdexcept>

#include "function/taylor_function.hpp"
#include "integration/bounder.hpp"
#include "integration/integrator_types.hpp"

namespace Ariadne::IntegrationDetail {

struct AffineNumericalContext;

//! \brief One fixed reference chart and absolute forward time interval.
//! \details The native polynomial chart retains state/time/parameter order.
//! It is NOT necessarily the original carried parameter chart.
struct SeriesFlowChart {
    ExactBoxType initial;
    ExactIntervalType time;
    ExactBoxType parameters;
    // Optional admissible state tube; still obtain a native interpolation proof.
    std::optional<UpperBoxType> supplied_bound = std::nullopt;
    std::shared_ptr<const AffineNumericalContext> affine = nullptr;
    // Direct physical proof, scoped to the complete reference initial box and slab.
    std::optional<UpperBoxType> certified_physical_bound = std::nullopt;
};

//! \brief Certify a supplied or computed fixed-duration flow tube.
std::optional<UpperBoxType> try_fixed_flow_tube(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const SeriesFlowChart& chart, const ExactBoxType& observation);

//! \brief Obtain a fixed-duration native solution enclosure for Picard and Gronwall proofs.
std::optional<UpperBoxType> try_native_solution_bound(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const IntegrationDetail::SeriesFlowChart& chart, const ExactBoxType& observation);

//! \brief Strip only the error of the selected reference polynomial.
//! \details Never return this proposal as a certified flow.
template<class Model>
Model series_point_reference(Model proposal) {
    for (SizeType component_index = 0u; component_index != proposal.result_size(); ++component_index) {
        proposal.model(component_index).set_error(0u);
    }
    return proposal;
}

//! \brief Borrow the concrete representation directly from its owning patch.
//! \details Accept the common patch base, not FlowStepModelType: converting
//! a carried patch to that derived wrapper creates a temporary owner.
template<class Model>
const Model& native_picard_model(const ValidatedVectorMultivariateFunctionPatch& model) {
    const auto* native = dynamic_cast<const Model*>(model.raw_pointer());
    if (native == nullptr)
        throw std::invalid_argument("Taylor Picard proposal requires the selected native Taylor representation");
    return *native;
}

//! \brief Do not return a borrowed model from a temporary patch wrapper.
template<class Model>
const Model& native_picard_model(const ValidatedVectorMultivariateFunctionPatch&&) = delete;

} // namespace Ariadne::IntegrationDetail

namespace Ariadne::IntegrationDetail {

// Numerical continuation proof for the entire observed initial enclosure.
inline bool first_order_inclusion_holds(
    const ExactBoxType& initial, const StepSizeType& h,
    const UpperBoxType& bound, const UpperBoxType& values) {
    const auto exact_values = cast_exact_box(values);
    if (values.dimension() != initial.dimension() || !exact_values.is_bounded() || exact_values.is_empty()) {
        throw std::invalid_argument("Invalid first-order inclusion velocity enclosure");
    }
    const UpperIntervalType duration(0u, h);
    UpperBoxType reach(initial.dimension());
    for (SizeType i = 0u; i != initial.dimension(); ++i) {
        const UpperIntervalType x(initial[i]);
        reach[i] = x + duration * values[i];
    }
    return definitely(inside(reach, cast_exact_box(bound)));
}

} // namespace Ariadne::IntegrationDetail

#endif
