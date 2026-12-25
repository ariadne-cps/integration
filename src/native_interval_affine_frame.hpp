/***************************************************************************
 *            native_interval_affine_frame.hpp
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

/** @file src/native_interval_affine_frame.hpp
 *  @brief Native interval affine factorisation, with a statically DP chart.
 */

#ifndef ARIADNE_NATIVE_INTERVAL_AFFINE_FRAME_HPP
#define ARIADNE_NATIVE_INTERVAL_AFFINE_FRAME_HPP

#include "integration/preconditioning.hpp"
#include "function/taylor_function.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Factorisation of a carried interval Taylor state in its own arithmetic.
//! \details The centre, orientation and both maps retain the actual precision.
//! Only the function's external local chart has the fixed DP domain type.
//! The original physical map is independent of the normalised enclosure.
template<class Raw>
struct NativeIntervalAffineFrame {
    using Model = VectorScaledFunctionPatch<TaylorModel<ValidatedTag, Raw>>;
    Vector<Raw> centre;
    Matrix<Raw> linear_map;
    ExactBoxType local_domain;
    Model normalised_mapping;
    Model physical_mapping;
};

//! \brief Retain either native frame in the same continuation representation.
template<class Raw>
PreconditionedState retain_native_interval_frame(NativeIntervalAffineFrame<Raw> frame) {
    return PreconditionedState(std::move(frame.centre), std::move(frame.linear_map),
        std::move(frame.local_domain), ValidatedVectorMultivariateFunctionPatch(frame.normalised_mapping),
        ValidatedVectorMultivariateFunctionPatch(frame.physical_mapping));
}

//! \brief Select and apply the shared TRANSLATE or QR affine factorisation.
//! \details The factory must supply Taylor patches at the carried map's
//! precision; it supplies the arithmetic policy, not the orientation.
template<class Raw>
NativeIntervalAffineFrame<Raw> factor_native_interval_state(
    const ValidatedVectorMultivariateFunctionPatch& state,
    const ValidatedFunctionPatchFactory& factory,
    AffinePreconditioningStrategy strategy);

//! \brief Normalize the entire certified physical endpoint in a chosen frame.
//! \details Preserve the original argument chart, native arithmetic and
//! carried map. The widened local DP chart encloses the full normalized map.
template<class Raw>
NativeIntervalAffineFrame<Raw> native_interval_endpoint_in_frame(
    const ValidatedVectorMultivariateFunctionPatch& endpoint,
    const Vector<Raw>& centre, const Matrix<Raw>& linear_map,
    const ValidatedFunctionPatchFactory& factory);

//! \brief Choose a frame using a fixed-parameter slice only as a heuristic.
//! \details Reconstruct the full endpoint in the chosen frame, retaining
//! all independent parameter axes and their uncertainty.
template<class Raw>
NativeIntervalAffineFrame<Raw> factor_native_conditioned_endpoint(
    const ValidatedVectorMultivariateFunctionPatch& endpoint,
    const ValidatedFunctionPatchFactory& factory,
    AffinePreconditioningStrategy strategy);

//! \brief Reframe the certified endpoint using the previous carried sweeper.
template<class Raw>
NativeIntervalAffineFrame<Raw> carry_native_interval_endpoint_in_frame(
    const ValidatedVectorMultivariateFunctionPatch& endpoint,
    const ValidatedVectorMultivariateFunctionPatch& previous_normalised,
    const Vector<Raw>& centre, const Matrix<Raw>& linear_map);

//! \brief Validated inverse of the actual rounded frame matrix.
//! \details Reuse Algebra's native interval LU, without assuming orthogonality.
template<class Raw>
Matrix<Bounds<Raw>> native_affine_inverse(const Matrix<Raw>& linear_map);

//! \brief Map a native physical box through the certified inverse frame.
template<class Raw>
Box<Interval<UpperBound<Raw>>> precondition_native_state_box(
    const Box<Interval<UpperBound<Raw>>>& physical,
    const Vector<Raw>& centre, const Matrix<Raw>& linear_map);

//! \brief Transform the actual validated equation, preserving trailing arguments.
//! \details Constants carry the native bounded coefficients through the
//! precision-independent function interface; no DP surrogate is constructed.
template<class Raw>
ValidatedVectorMultivariateFunction precondition_native_vector_field(
    const ValidatedVectorMultivariateFunction& field,
    const Vector<Raw>& centre, const Matrix<Raw>& linear_map,
    bool insert_unused_time = false);

//! \brief Reconstruct physical outputs c+A*y without changing the argument chart.
//! \details Preserve the legacy DP patch factory contract. Native MP requires
//! matching concrete Taylor patches and factory precision before arithmetic.
template<class Raw>
ValidatedVectorMultivariateFunctionPatch reconstruct_native_affine_patch(
    const ValidatedVectorMultivariateFunctionPatch& local, const Vector<Raw>& centre,
    const Matrix<Raw>& linear_map, const ValidatedFunctionPatchFactory& factory);

//! \brief Physical image of the full local DP chart as a native enclosure.
//! \details This is not a bound of only the carried initial mapping.
template<class Raw>
Box<Interval<UpperBound<Raw>>> native_affine_physical_box(
    const ExactBoxType& local, const Vector<Raw>& centre,
    const Matrix<Raw>& linear_map, const ValidatedFunctionPatchFactory& factory);

//! \brief Certify exact zero derivative on the entire native physical tube.
//! \details The trailing chart contains the exact time and parameter axes,
//! if any. Only these DP chart endpoints are embedded in native arithmetic.
template<class Raw>
Vector<Bool> native_stationary_physical_components(
    const ValidatedVectorMultivariateFunction& field,
    const Box<Interval<UpperBound<Raw>>>& tube, const ExactBoxType& trailing,
    typename Raw::PrecisionType precision);

//! \brief Restore proved stationary rows to their initial affine expressions.
template<class Raw>
void restore_native_local_stationary_components(
    ValidatedVectorMultivariateFunctionPatch& physical, const Vector<Bool>& stationary,
    const Vector<Raw>& centre, const Matrix<Raw>& linear_map,
    const ValidatedFunctionPatchFactory& factory);

//! \brief Restore the original carried scalar maps, including their remainder.
//! \details Append the reach suffix without replacing a correlated map by a box.
template<class Raw>
void restore_native_carried_stationary_components(
    ValidatedVectorMultivariateFunctionPatch& patch, const Vector<Bool>& stationary,
    const ValidatedVectorMultivariateFunctionPatch& original);

//! \brief Specialize only exactly constant certified stationary carried rows.
template<class Raw>
void specialize_native_carried_constants(
    ValidatedVectorMultivariateFunctionPatch& endpoint, const Vector<Bool>& stationary,
    const ValidatedVectorMultivariateFunctionPatch& original,
    const ValidatedFunctionPatchFactory& factory);

//! \brief Test a constant polynomial and an exactly zero arithmetic remainder.
template<class Raw>
Bool exact_constant_taylor_model_component(
    const TaylorModel<ValidatedTag, Raw>& model, const Raw& value) {
    const Raw zero(0u, model.precision());
    if (model.error().raw() != zero || model.value().raw() != value) return false;
    for (auto it = model.expansion().begin(); it != model.expansion().end(); ++it)
        if (it->index().degree() != 0u && it->coefficient() != zero) return false;
    return true;
}

} // namespace Ariadne::IntegrationDetail

#endif
