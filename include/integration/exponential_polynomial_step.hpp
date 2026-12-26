/***************************************************************************
 *            integration/exponential_polynomial_step.hpp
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

/** @file integration/exponential_polynomial_step.hpp
 *  @brief Certified polynomial-forced exponential flow maps.
 */
#ifndef ARIADNE_EXPONENTIAL_POLYNOMIAL_STEP_HPP
#define ARIADNE_EXPONENTIAL_POLYNOMIAL_STEP_HPP

#include <vector>

#include "function/taylor_function.hpp"
#include "integration/affine_exponential_step.hpp"

namespace Ariadne {

//! \brief Construct the reference flow y'=L*y+r(x0,t), y(0)=x0.
//! \details The forcing coefficients are exact point-coefficient DP Taylor
//! polynomials on the original state and fixed-parameter domain [x0,a],
//! with zero uniform error. Only the leading state coordinates evolve.
//! For h=duration, r(x0,t)=sum_j r_j(x0)*(t/h)^j/j!. The coefficient
//! polynomials depend only on x0 and fixed a, not on the evolving state. L is a
//! finite point matrix. Compute independent time sections by matrix phi
//! convolution, and certify native temporal slabs with a homogeneous
//! derivative tail (slab_degree >= forcing degree). Slab subdivision
//! changes only the representation, not the underlying reference path.
//! Reach arguments are [x0,a,local time]; endpoint arguments are [x0,a].
//! The optional parameter box must exactly match the coefficient-domain suffix.
//! The returned step certifies this forced linear equation, NOT the
//! nonlinear equation from which coefficients may have been proposed.
//! \par References
//! M. Hochbruck and A. Ostermann, Exponential integrators, Acta Numerica
//! 19 (2010), 209-286, doi:10.1017/S0962492910000048, for variation of
//! constants and phi functions. The independent slab representation
//! and its certified Taylor tail are the implementation's construction.
//! \throws std::invalid_argument for incompatible or inexact coefficients.
//! \throws FlowTimeStepException if the reference representation is inconclusive.
ValidatedIntegrationStep exponential_polynomial_step(
    const Matrix<FloatDPBounds>& linear,
    const std::vector<ValidatedVectorMultivariateTaylorFunctionModelDP>& forcing,
    const StepSizeType& duration,
    StepMaximumError tolerance = StepMaximumError(1e-8),
    TemporalOrder temporal_degree = TemporalOrder(8u),
    SizeType maximum_patches = 4096u,
    const StepSizeType& initial_time = StepSizeType(0u),
    const ExactBoxType& constant_parameters = ExactBoxType(0u));

//! \brief The same forced-reference kernel with a native MP error budget.
//! \details Matrix, coefficients, correction and all native range arithmetic
//! use the actual precision of tolerance. Function domains remain DP.
ValidatedIntegrationStep exponential_polynomial_step(
    const Matrix<FloatMPBounds>& linear,
    const std::vector<ValidatedVectorMultivariateTaylorFunctionModelMP>& forcing,
    const StepSizeType& duration, const FloatMP& tolerance,
    TemporalOrder temporal_degree = TemporalOrder(8u),
    SizeType maximum_patches = 4096u,
    const StepSizeType& initial_time = StepSizeType(0u),
    const ExactBoxType& constant_parameters = ExactBoxType(0u));

} // namespace Ariadne

#endif // ARIADNE_EXPONENTIAL_POLYNOMIAL_STEP_HPP
