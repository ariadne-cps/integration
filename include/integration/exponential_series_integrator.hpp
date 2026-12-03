/***************************************************************************
 *            integration/exponential_series_integrator.hpp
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

/** @file integration/exponential_series_integrator.hpp
 *  @brief A posteriori validated exponential integration of nonlinear equations.
 */
#ifndef ARIADNE_EXPONENTIAL_SERIES_INTEGRATOR_HPP
#define ARIADNE_EXPONENTIAL_SERIES_INTEGRATOR_HPP

#include "integration/exponential_polynomial_step.hpp"
#include "integration/exponential_bounder.hpp"
#include "integration/validated_step_integrator.hpp"

namespace Ariadne {

//! \brief First exponential series solver with an independently certified residual.
//! \details This initial implementation supports fresh autonomous single-valued
//! equations. Freeze the state Jacobian at the initial midpoint and take the
//! point polynomial part of f(x0)-L*x0 at the configured spatial order.
//! Use it as the degree-zero temporal forcing of the exponential reference.
//! Certify the residual by a posteriori self-inclusion on a ball of continuous
//! corrections around that reference, using the validated integral semigroup
//! norm and the state-Jacobian discrepancy. No Euler or ExponentialBounder
//! state bound is required. The temporal order controls the reference's
//! piecewise representation, independently of the spatial order. Higher-order
//! residual forcing and refinement are future work; failure is inconclusive.
//! The common step interface accepts fresh autonomous fixed or maximum steps;
//! other field types, explicit time, parameters and prior mappings are rejected.
class ExponentialSeriesIntegrator final : public ValidatedStepIntegratorInterface {
  public:
    explicit ExponentialSeriesIntegrator(
        StepMaximumError tolerance = StepMaximumError(1e-8),
        SpacialOrder spatial_degree = SpacialOrder(4u),
        TemporalOrder slab_degree = TemporalOrder(8u),
        SizeType maximum_patches = 4096u,
        MinimumStepSize minimum_step = DEFAULT_MINIMUM_STEP_SIZE);

    //! \brief Independently certify the requested full autonomous step or throw.
    ValidatedIntegrationStep step(
        const ValidatedVectorMultivariateFunction& field,
        const ExactBoxType& initial,
        const StepSizeType& duration,
        const StepSizeType& initial_time = StepSizeType(0u)) const;

    //! \brief Common step contract; adaptive requests retry smaller dyadic steps.
    ValidatedIntegrationStep step(const ValidatedIntegrationRequest& request) const override;

  private:
    StepMaximumError _tolerance;
    SpacialOrder _spatial_degree;
    TemporalOrder _slab_degree;
    SizeType _maximum_patches;
    MinimumStepSize _minimum_step;
};

} // namespace Ariadne

#endif // ARIADNE_EXPONENTIAL_SERIES_INTEGRATOR_HPP
