/***************************************************************************
 *            integration/exponential_bounder.hpp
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

/** @file integration/exponential_bounder.hpp
 *  @brief A priori flow bounds using a frozen linear part and a nonlinear residual.
 */

#ifndef ARIADNE_EXPONENTIAL_BOUNDER_HPP
#define ARIADNE_EXPONENTIAL_BOUNDER_HPP

#include "integration/bounder.hpp"

namespace Ariadne {

//! \brief Choose a finite point-valued state Jacobian for exponential integration.
//! \details Evaluate the Jacobian at the midpoint of the complete argument
//! box and choose a DP point from each state-column entry. The first
//! f.result_size() argument coordinates are the physical state. Time and
//! fixed parameters, when present, follow them. The returned matrix is
//! stored in validated arithmetic but every entry is a singleton. It
//! defines a numerical splitting, not an enclosure of all Jacobians.
//! Any discrepancy from the actual field must be retained in the residual.
//! \throws BoundingNotFoundException if the midpoint Jacobian is nonfinite.
//! \throws std::invalid_argument for incompatible or nonfinite input domains.
Matrix<FloatDPBounds> exponential_linear_part(
    const ValidatedVectorMultivariateFunction& f,
    const BoxDomainType& arguments);

//! \brief Select the same frozen point Jacobian from native MP arguments.
//! \details All arguments, including absolute time, have the supplied bit count.
Matrix<FloatMPBounds> exponential_linear_part(
    const ValidatedVectorMultivariateFunction& f,
    const Vector<FloatMPBounds>& arguments, MultiplePrecision precision);

//! \brief Certify flow bounds with a linear semigroup and a residual contraction.
//! \details Supports autonomous, parametric, explicitly timed and timed
//! parametric equations. Choose a frozen state Jacobian at the midpoint
//! of the initial argument box (time fixed at the initial instant).
//! For a candidate box about c, bound g(x,t,a)=f(x,t,a)-L(x-c)
//! by ||f(c,t,a)|| + sup ||D_x f-L|| * ||x-c||.
//! Use the infinity logarithmic norm of L to bound the homogeneous
//! evolution and the integral of the semigroup norm, without requiring
//! h*||L|| < 1. Accept only a strict self-inclusion of the variation
//! of constants operator and a residual contraction within tolerance.
//! The returned box is valid for all times in the returned step.
//! Halve the suggested step if a finite certificate cannot be found;
//! the minimum step is a lower limit on retries, not an accuracy claim.
//! This first implementation uses a uniform infinity-norm ball; it can
//! be conservative for translated, anisotropic or nonnormal stiff flows.
//! It does not choose eigenvectors, discard residuals, or change the ODE.
//!
//! \par References
//! - M. Hochbruck and A. Ostermann, Exponential integrators,
//!   Acta Numerica 19 (2010), 209-286, doi:10.1017/S0962492910000048.
//! - G. Dahlquist, Stability and Error Bounds in the Numerical Integration
//!   of Ordinary Differential Equations, 1959 (logarithmic norm).
class ExponentialBounder final : public BounderBase {
  public:
    //! \brief Configure the residual contraction tolerance and minimum retry step.
    //! \pre The tolerance is finite and strictly between zero and one;
    //! the minimum step is finite and positive.
    explicit ExponentialBounder(LipschitzTolerance lipschitz = DEFAULT_LIPSCHITZ_TOLERANCE,
                                MinimumStepSize minimum_step = DEFAULT_MINIMUM_STEP_SIZE);

    using BounderBase::compute;

    //! \brief Bound an autonomous equation with optional trajectory-constant parameters.
    Pair<StepSizeType, UpperBoxType> compute(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
        const BoxDomainType& parameter_domain,
        const Suggestion<StepSizeType>& suggested_time_step) const override;

    //! \brief Bound an explicitly timed equation with optional trajectory-constant parameters.
    Pair<StepSizeType, UpperBoxType> compute(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
        const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
        const Suggestion<StepSizeType>& suggested_time_step) const override;

    //! \brief Fixed-duration residual/semigroup bounding proof without temporal retry.
    std::optional<UpperBoxType> try_compute_fixed(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
        const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
        bool has_explicit_time, const StepSizeType& duration) const override;

    //! \brief Copy the configured bounder.
    ExponentialBounder* clone() const override;

    //! \brief Print the bounder name.
    Void _write(OutputStream& os) const override;

  private:
    //! \brief Shared implementation with explicit-time metadata.
    Pair<StepSizeType, UpperBoxType> _compute(
        const ValidatedVectorMultivariateFunction& f, const BoxDomainType& state_domain,
        const StepSizeType& initial_time, const BoxDomainType& parameter_domain,
        bool has_explicit_time, const Suggestion<StepSizeType>& suggested_time_step) const;
};

} // namespace Ariadne

#endif // ARIADNE_EXPONENTIAL_BOUNDER_HPP
