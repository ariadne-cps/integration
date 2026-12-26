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
#include <stdexcept>
#include <type_traits>
#include <variant>

#include "algebra/matrix.hpp"
#include "function/function_patch.hpp"
#include "geometry/box.hpp"

namespace Ariadne {

namespace TaylorRemainderDetail {
template<class F>
class SymbolicTaylorFunction;
}

using SymbolicTaylorState = TaylorRemainderDetail::SymbolicTaylorFunction<FloatDP>;
template<class Raw> struct TypedSymbolicPreconditionedMapping;
using SymbolicPreconditionedMapping = TypedSymbolicPreconditionedMapping<FloatDP>;

//! \brief Orientation selection for affine state preconditioning.
//! \details TRANSLATE retains centring without rotating the coordinates.
//! No preconditioning is a separate choice: bypass this operation.
enum class AffinePreconditioningStrategy { TRANSLATE,
                                           QR };
// Source-compatible name for the previously exposed strategy type.
using AffinePreconditioning = AffinePreconditioningStrategy;

//! \brief Coordinates used for an autonomous affine flow bound.
//! \details NATIVE preserves the ordinary solver's adaptive bounder.
//! PHYSICAL first bounds the full physical image of the widened local
//! initial box, then takes a conservative inverse affine image.
enum class AffineBoundingCoordinates { NATIVE,
                                       PHYSICAL };

//! \brief Order of physical reconstruction and endpoint section evaluation.
//! \details NATIVE_ENDPOINT preserves the numerical backend's endpoint map.
//! PHYSICAL_FLOW_SECTION first reconstructs the physical single-flow patch,
//! then evaluates its final time before composing the carried initial map.
//! The latter requires a backend explicitly supporting a single-flow endpoint;
//! independently certified endpoint maps are never implicitly discarded.
enum class AffineEndpointEvaluation { NATIVE_ENDPOINT,
                                      PHYSICAL_FLOW_SECTION };

//! \brief A factorisation of a parameterised state as x(s)=c+A*y(s).
//!
//! The normalised mapping y(s) retains validated dependence on the original
//! enclosure parameters. The factorisation is independent of the numerical
//! integrator and does not prescribe a polynomial basis or expansion.
//! Keeping it separate from the local flow avoids mutable integrator state.
class PreconditionedState {
  private:
    template<class Raw>
    struct Geometry {
        Vector<Raw> centre;
        Matrix<Raw> linear_map;
    };
    std::variant<Geometry<FloatDP>, Geometry<FloatMP>> _geometry;
    std::variant<std::monostate,
        std::shared_ptr<const TypedSymbolicPreconditionedMapping<FloatDP>>,
        std::shared_ptr<const TypedSymbolicPreconditionedMapping<FloatMP>>> _symbolic_mapping;
    ExactBoxType _local_domain;
    ValidatedVectorMultivariateFunctionPatch _normalised_mapping;
    // The original physical parameterisation is retained separately from the
    // affine local representation: a stationary coordinate must not acquire
    // rounding drift from repeated changes of preconditioning coordinates.
    std::shared_ptr<const ValidatedVectorMultivariateFunctionPatch> _physical_mapping;

  public:
    PreconditionedState(
        Vector<FloatDP> centre,
        Matrix<FloatDP> linear_map,
        ExactBoxType local_domain,
        ValidatedVectorMultivariateFunctionPatch normalised_mapping);

    PreconditionedState(
        Vector<FloatDP> centre,
        Matrix<FloatDP> linear_map,
        ExactBoxType local_domain,
        ValidatedVectorMultivariateFunctionPatch normalised_mapping,
        ValidatedVectorMultivariateFunctionPatch physical_mapping);

    //! \brief Retain an interval affine frame at its actual MP precision.
    //! \details The function domains are still DP. The original physical
    //! map, normalized map and geometry share the selected MP precision.
    PreconditionedState(Vector<FloatMP> centre, Matrix<FloatMP> linear_map,
        ExactBoxType local_domain,
        ValidatedVectorMultivariateFunctionPatch normalised_mapping,
        ValidatedVectorMultivariateFunctionPatch physical_mapping);

    //! \brief Transform a native symbolic state into this affine frame.
    template<class Raw>
    PreconditionedState(Vector<Raw> centre, Matrix<Raw> linear_map,
                        const TaylorRemainderDetail::SymbolicTaylorFunction<Raw>& physical_mapping);

    //! \brief Native local map when the frame carries a symbolic remainder.
    template<class Raw>
    const TypedSymbolicPreconditionedMapping<Raw>* native_symbolic_mapping() const {
        static_assert(std::is_same_v<Raw, FloatDP> || std::is_same_v<Raw, FloatMP>);
        const auto* retained = std::get_if<std::shared_ptr<const TypedSymbolicPreconditionedMapping<Raw>>>(
            &_symbolic_mapping);
        return retained == nullptr ? nullptr : retained->get();
    }

    bool has_symbolic_mapping() const {
        return !std::holds_alternative<std::monostate>(_symbolic_mapping);
    }

    //! \brief Historical DP symbolic view; an MP symbolic frame must be accessed natively.
    const SymbolicPreconditionedMapping* symbolic_mapping() const {
        if (native_symbolic_mapping<FloatMP>() != nullptr)
            throw std::invalid_argument("Symbolic affine mapping uses native MP arithmetic");
        return native_symbolic_mapping<FloatDP>();
    }

    Bool has_physical_mapping() const;
    const ValidatedVectorMultivariateFunctionPatch& physical_mapping() const;
    //! \brief Whether the frame has native multiprecision geometry.
    bool uses_native_mp() const { return std::holds_alternative<Geometry<FloatMP>>(_geometry); }

    //! \brief Checked access without changing the stored arithmetic.
    template<class Raw>
    const Vector<Raw>& native_centre() const {
        static_assert(std::is_same_v<Raw, FloatDP> || std::is_same_v<Raw, FloatMP>);
        const auto* geometry = std::get_if<Geometry<Raw>>(&_geometry);
        if (geometry == nullptr)
            throw std::invalid_argument("Affine centre uses a different native precision");
        return geometry->centre;
    }
    template<class Raw>
    const Matrix<Raw>& native_linear_map() const {
        static_assert(std::is_same_v<Raw, FloatDP> || std::is_same_v<Raw, FloatMP>);
        const auto* geometry = std::get_if<Geometry<Raw>>(&_geometry);
        if (geometry == nullptr)
            throw std::invalid_argument("Affine matrix uses a different native precision");
        return geometry->linear_map;
    }

    //! \brief Legacy DP accessors; reject rather than narrow MP geometry.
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
    AffinePreconditioningStrategy strategy;
    PreconditionedState state;
};

//! \brief Factor a parameterised state as x(s)=c+A*y(s).
//! \details The current implementation requires native DP Taylor patches
//! and extracts their linear coefficients to choose the QR orientation.
//! This is an implementation restriction, not part of the mathematical
//! factorisation. Rank-deficient and rectangular cases retain the identity
//! fallback. The factory supplies patch arithmetic, not a numerical solver.
PreconditionedState precondition_state(
    const ValidatedVectorMultivariateFunctionPatch& state,
    const ValidatedFunctionPatchFactory& factory,
    AffinePreconditioningStrategy strategy);

namespace IntegrationDetail {

//! \brief Retain the common affine factorisation at the carried map's precision.
//! \details Used by physical reconditioning; the DP compatibility entry
//! point delegates here. The factory must agree with the selected arithmetic.
template<class Raw>
PreconditionedState precondition_state_native(
    const ValidatedVectorMultivariateFunctionPatch& state,
    const ValidatedFunctionPatchFactory& factory,
    AffinePreconditioningStrategy strategy);

} // namespace IntegrationDetail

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
