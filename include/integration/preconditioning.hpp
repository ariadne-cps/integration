/***************************************************************************
 *            integration/preconditioning.hpp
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

/** @file integration/preconditioning.hpp
 *  @brief Solver-independent affine state preconditioning.
 */

#ifndef ARIADNE_PRECONDITIONING_HPP
#define ARIADNE_PRECONDITIONING_HPP

#include <memory>

#include "algebra/matrix.hpp"
#include "function/function_patch.hpp"
#include "geometry/box.hpp"

namespace Ariadne {

//! \brief Orientation selection for affine state preconditioning.
//! \details IDENTITY retains centring without rotating the coordinates.
//! No preconditioning is a separate choice: bypass this operation.
enum class TaylorSeriesPreconditioning { IDENTITY, QR };

//! \brief Coordinates used for an autonomous affine flow bound.
//! \details NATIVE preserves the ordinary solver's adaptive bounder.
//! PHYSICAL first bounds the full physical image of the widened local
//! initial box, then takes a conservative inverse affine image.
enum class AffineBoundingCoordinates { NATIVE, PHYSICAL };

//! \brief Order of physical reconstruction and endpoint section evaluation.
//! \details NATIVE_ENDPOINT preserves the numerical backend's endpoint map.
//! PHYSICAL_FLOW_SECTION first reconstructs the physical single-flow patch,
//! then evaluates its final time before composing the carried initial map.
//! The latter requires a backend explicitly supporting a single-flow endpoint;
//! independently certified endpoint maps are never implicitly discarded.
enum class AffineEndpointEvaluation { NATIVE_ENDPOINT, PHYSICAL_FLOW_SECTION };

//! \brief A factorisation of a parameterised state as x(s)=c+A*y(s).
//!
//! The normalised mapping y(s) retains the Taylor-model dependence on the
//! original enclosure parameters.  Keeping this object separate from the local
//! flow is the first step towards propagating Flow*-style local initial sets
//! without storing mutable state in the integrator itself.
class PreconditionedTaylorSeriesState {
  private:
    Vector<FloatDP> _centre;
    Matrix<FloatDP> _linear_map;
    ExactBoxType _local_domain;
    ValidatedVectorMultivariateFunctionPatch _normalised_mapping;
    // The original physical parameterisation is retained separately from the
    // affine local representation: a stationary coordinate must not acquire
    // rounding drift from repeated changes of preconditioning coordinates.
    std::shared_ptr<const ValidatedVectorMultivariateFunctionPatch> _physical_mapping;

  public:
    PreconditionedTaylorSeriesState(
        Vector<FloatDP> centre,
        Matrix<FloatDP> linear_map,
        ExactBoxType local_domain,
        ValidatedVectorMultivariateFunctionPatch normalised_mapping);

    PreconditionedTaylorSeriesState(
        Vector<FloatDP> centre,
        Matrix<FloatDP> linear_map,
        ExactBoxType local_domain,
        ValidatedVectorMultivariateFunctionPatch normalised_mapping,
        ValidatedVectorMultivariateFunctionPatch physical_mapping);

    Bool has_physical_mapping() const;
    const ValidatedVectorMultivariateFunctionPatch& physical_mapping() const;
    const Vector<FloatDP>& centre() const;
    const Matrix<FloatDP>& linear_map() const;
    const ExactBoxType& local_domain() const;
    const ValidatedVectorMultivariateFunctionPatch& normalised_mapping() const;
    const ExactBoxType parameter_domain() const;
};

//! \brief Immutable continuation data attached to a certified common result.
//! \details Its orientation records the configuration used to create the frame.
//! Changing the orientation requires factoring the physical endpoint anew.
struct AffineContinuation {
    TaylorSeriesPreconditioning strategy;
    PreconditionedTaylorSeriesState state;
};

//! \brief Factor a native DP Taylor state as x(s)=c+A*y(s).
//! \details The QR orientation is selected from the linear coefficients,
//! not from the numerical solver. Preserve the existing rank-deficient
//! and rectangular identity fallbacks. The factory supplies the native
//! patch arithmetic; it does not select or invoke an integrator.
PreconditionedTaylorSeriesState precondition_taylor_state(
    const ValidatedVectorMultivariateFunctionPatch& state,
    const ValidatedFunctionPatchFactory& factory,
    TaylorSeriesPreconditioning strategy);

//! \brief Bound the physical image of a full local state box.
//! \details Use the same patch arithmetic and outward widening as the
//! original carried affine solver, not the narrower accumulated map.
ExactBoxType affine_physical_state_box(
    const ExactBoxType& local,
    const Vector<FloatDP>& centre,
    const Matrix<FloatDP>& linear_map,
    const ValidatedFunctionPatchFactory& factory);

//! \brief Conservative inverse affine image of a physical state box.
//! \details Use a validated inverse, never assume that the computed
//! floating-point QR matrix is exactly orthogonal.
UpperBoxType precondition_state_box(
    const UpperBoxType& physical,
    const Vector<FloatDP>& centre,
    const Matrix<FloatDP>& linear_map);

//! \brief Transform the actual validated equation to y'=A^{-1}f(c+A*y,...).
//! \details All arguments after the n state coordinates are preserved
//! in order and unchanged. No polynomial surrogate or numerical
//! differentiation is introduced by this operation. An optional
//! unused time coordinate is inserted immediately after the state
//! for a legacy parameter-only solver adapter. It is not a new
//! physical state or uncertain parameter.
//! \pre The affine map is invertible, field arity includes its state,
//! and all field operations admit validated composition.
ValidatedVectorMultivariateFunction precondition_vector_field(
    const ValidatedVectorMultivariateFunction& field,
    const Vector<FloatDP>& centre,
    const Matrix<FloatDP>& linear_map,
    bool insert_unused_time = false);

} // namespace Ariadne

#endif // ARIADNE_PRECONDITIONING_HPP
