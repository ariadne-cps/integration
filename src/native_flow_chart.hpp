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

template<class Raw> struct TypedAffineNumericalContext;
using AffineNumericalContext = TypedAffineNumericalContext<FloatDP>;
using MPAffineNumericalContext = TypedAffineNumericalContext<FloatMP>;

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
    // Native MP admissible tube; mutually exclusive with the legacy DP tube.
    // This is numerical evidence, not a change to the DP function domain.
    std::optional<Vector<FloatMPBounds>> supplied_mp_bound = std::nullopt;
    // Internal certified existence tubes are not user hard constraints.
    bool supplied_bound_is_existence_evidence = false;
    std::shared_ptr<const MPAffineNumericalContext> mp_affine = nullptr;
    std::optional<Vector<FloatMPBounds>> certified_mp_physical_bound = std::nullopt;
    // Elapsed-last reference polynomials do not use an absolute DP clock
    // coordinate. Keep their exact dyadic absolute origin independently.
    std::optional<StepSizeType> elapsed_origin = std::nullopt;

    template<class Raw>
    const auto& native_affine() const {
        if constexpr (std::is_same_v<Raw, FloatDP>) return affine;
        else return mp_affine;
    }
};

//! \brief Read a supplied MP tube, or embed the legacy DP tube outward.
//! \details Validate dimensions and actual bit count. The legacy DP
//! constraint remains exact even if its outward embedding is wider.
std::optional<Vector<FloatMPBounds>> native_mp_supplied_flow_tube(
    const SeriesFlowChart& chart, MultiplePrecision precision);

//! \brief Test a native rectangle against the exact supplied constraint.
//! \pre The supplied tube and rectangle have already been validated.
bool native_mp_supplied_flow_tube_contains(
    const SeriesFlowChart& chart, const Vector<FloatMPBounds>& rectangle);

//! \brief Certify a supplied or computed fixed-duration flow tube.
std::optional<UpperBoxType> try_fixed_flow_tube(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const SeriesFlowChart& chart, const ExactBoxType& observation);

//! \brief Obtain a fixed-duration native solution enclosure for Picard and Gronwall proofs.
std::optional<UpperBoxType> try_native_solution_bound(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const IntegrationDetail::SeriesFlowChart& chart, const ExactBoxType& observation);

//! \brief Fixed native proof with independently retained state and parameter observations.
//! \details The DP chart describes the function's domain only. The proof and
//! its return value use the supplied native rectangles and explicit bit count.
std::optional<Vector<FloatMPBounds>> try_native_solution_bound(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const SeriesFlowChart& chart, const Vector<FloatMPBounds>& observation,
    const Vector<FloatMPBounds>& parameters, MultiplePrecision precision);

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

// Shared strict forward self-inclusion on represented native rectangles.
template<class Raw>
bool first_order_inclusion_holds(
    const Vector<Bounds<Raw>>& initial, const Bounds<Raw>& elapsed,
    const Vector<Bounds<Raw>>& bound, const Vector<Bounds<Raw>>& values) {
    if (initial.size() != bound.size() || initial.size() != values.size())
        throw std::invalid_argument("Invalid first-order inclusion dimensions");
    const auto precision = elapsed.precision();
    for (SizeType i = 0u; i != initial.size(); ++i) {
        const auto valid = [&](const Bounds<Raw>& interval) {
            return interval.lower_raw().precision() == precision &&
                interval.upper_raw().precision() == precision &&
                is_finite(interval.lower_raw()) && is_finite(interval.upper_raw()) &&
                interval.lower_raw() <= interval.upper_raw();
        };
        if (!valid(initial[i]) || !valid(bound[i]) || !valid(values[i]))
            throw std::invalid_argument("Invalid first-order inclusion rectangle");
        const auto image = initial[i] + elapsed * values[i];
        if (!(bound[i].lower_raw() < image.lower_raw()) ||
            !(image.upper_raw() < bound[i].upper_raw()))
            return false;
    }
    return true;
}

// Numerical continuation proof for the entire observed initial enclosure.
inline bool first_order_inclusion_holds(
    const ExactBoxType& initial, const StepSizeType& h,
    const UpperBoxType& bound, const UpperBoxType& values) {
    const auto exact_values = cast_exact_box(values);
    if (values.dimension() != initial.dimension() || !exact_values.is_bounded() || exact_values.is_empty()) {
        throw std::invalid_argument("Invalid first-order inclusion velocity enclosure");
    }
    const UpperIntervalType duration(0u, h);
    return first_order_inclusion_holds(cast_singleton(UpperBoxType(initial)),
        cast_singleton(duration), cast_singleton(bound), cast_singleton(values));
}

} // namespace Ariadne::IntegrationDetail

#endif
