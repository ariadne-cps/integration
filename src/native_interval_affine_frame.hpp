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

//! \brief Select and apply the shared TRANSLATE or QR affine factorisation.
//! \details The factory must supply Taylor patches at the carried map's
//! precision; it supplies the arithmetic policy, not the orientation.
template<class Raw>
NativeIntervalAffineFrame<Raw> factor_native_interval_state(
    const ValidatedVectorMultivariateFunctionPatch& state,
    const ValidatedFunctionPatchFactory& factory,
    AffinePreconditioningStrategy strategy);

} // namespace Ariadne::IntegrationDetail

#endif
