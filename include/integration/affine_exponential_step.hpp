/***************************************************************************
 *            integration/affine_exponential_step.hpp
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

/** @file integration/affine_exponential_step.hpp
 *  @brief Certified affine flow via matrix exponential and phi functions.
 */
#ifndef ARIADNE_AFFINE_EXPONENTIAL_STEP_HPP
#define ARIADNE_AFFINE_EXPONENTIAL_STEP_HPP

#include "integration/integrator.hpp"
#include "integration/validated_integration_step.hpp"

namespace Ariadne {

//! \brief Compute only the independently certified endpoint of an affine flow.
//! \details Uses the same matrix-function backend, native Taylor identity
//! and error test as affine_exponential_step. No temporal slabs are built.
//! The returned patch has the original initial-state domain.
//! \param linear Constant square matrix A.
//! \param offset Constant vector b.
//! \param initial Compact finite box of initial states.
//! \param duration Positive, exactly DP-representable dyadic step size.
//! \param tolerance Positive maximum component Taylor-model error.
//! \throws std::invalid_argument for invalid arguments.
//! \throws FlowTimeStepException if an accurate finite endpoint cannot be established.
ValidatedVectorMultivariateFunctionPatch affine_exponential_endpoint(
    const Matrix<FloatDPBounds>& linear,
    const Vector<FloatDPBounds>& offset,
    const ExactBoxType& initial,
    const StepSizeType& duration,
    StepMaximumError tolerance = StepMaximumError(1e-8));

//! \brief Integrate an autonomous affine equation x'=A*x+b on a prescribed positive time interval.
//! \details A and b are constant over the step; interval entries may enclose
//! a family of fixed coefficients. The exact solution is
//! \f$e^{tA}x_0+t\varphi_1(tA)b\f$. Use validated matrix phi functions
//! for the endpoint and for the starting map of each time slab. Represent
//! the whole tube by native DP Taylor patches on the original initial-state
//! domain, with a physical step-local time coordinate. Bisect only the
//! temporal representation until each patch meets the requested uniform
//! error, not the integration step or the initial-state domain. The endpoint
//! is computed independently and does not inherit the tube error.
//! This is an affine numerical kernel for future exponential solvers, not
//! a nonlinear field classifier or an Euler-bounder adapter.
//!
//! \param linear Square, nonempty matrix A, with finite validated entries.
//! \param offset Constant vector b, with finite validated entries.
//! \param initial Compact finite box of initial states.
//! \param duration Positive, exactly DP-representable dyadic step size.
//! \param tolerance Positive maximum component Taylor-model error.
//! \param temporal_degree Degree of the time approximation, between 1 and 64.
//! \param maximum_patches Positive resource limit on accepted time slabs.
//! \param initial_time Absolute time label of the step.
//! \throws std::invalid_argument for invalid arguments.
//! \throws FlowTimeStepException if a finite accurate certificate cannot be established
//! within the representation budget, including an inconclusive matrix function.
//! \see ValidatedIntegrationStep
ValidatedIntegrationStep affine_exponential_step(
    const Matrix<FloatDPBounds>& linear,
    const Vector<FloatDPBounds>& offset,
    const ExactBoxType& initial,
    const StepSizeType& duration,
    StepMaximumError tolerance = StepMaximumError(1e-8),
    TemporalOrder temporal_degree = TemporalOrder(8u),
    SizeType maximum_patches = 4096u,
    const StepSizeType& initial_time = StepSizeType(0u));

} // namespace Ariadne

#endif // ARIADNE_AFFINE_EXPONENTIAL_STEP_HPP
