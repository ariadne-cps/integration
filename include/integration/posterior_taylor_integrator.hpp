/***************************************************************************
 *            integration/posterior_taylor_integrator.hpp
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

/** @file integration/posterior_taylor_integrator.hpp
 *  @brief A posteriori Taylor integration using the classical Picard operator.
 */
#ifndef ARIADNE_POSTERIOR_TAYLOR_INTEGRATOR_HPP
#define ARIADNE_POSTERIOR_TAYLOR_INTEGRATOR_HPP

#include "integration/integrator.hpp"
#include "integration/validated_integration_request.hpp"

namespace Ariadne {

//! \brief Validate a classical graded Taylor flow candidate a posteriori.
//! \details The local graded recurrence proposes a point-coefficient
//! polynomial p on [x0,a,s], where a is trajectory-constant and s is
//! elapsed time. The ordinary Picard correction operator is
//! T(e)(s)=x0-p(x0,a,0)+integral_0^s(f(p+e,t0+v,a)-p'(v))dv.
//! Bound the initial discrepancy and differential defect independently
//! with validated arithmetic. A state-Jacobian bound on the expanded
//! candidate tube yields a scalar contraction certificate using
//! certify_contractive_correction(). No prior bounder, matrix exponential
//! or symbolic remainder policy is required. Differentiate only the
//! chosen exact polynomial, never an unknown Taylor remainder.
//! A fixed step is accepted only if certified; an adaptive autonomous
//! request halves the step on numerical failure. Local error tolerance
//! applies before any ordinary or symbolic cross-step composition.
//! Timed fields use [state,absolute time,a]; reach patches append local
//! time to [x0,a]. Multifunction fields are rejected.
//!
//! \par References
//! X. Chen and S. Sankaranarayanan, Decomposed Reachability Analysis
//! for Nonlinear Systems, RTSS 2016, pp. 13-24, Section II-A;
//! X. Chen, Reachability Analysis of Non-Linear Hybrid Systems Using
//! Taylor Models, PhD thesis, RWTH Aachen University, 2015,
//! Sections 3.3.1 and 3.3.3. The candidate/remainder validation is
//! motivated by these works; the scalar differential-defect contraction
//! is a sufficient specialization, not their complete functional Taylor
//! model inclusion algorithm. Symbolic remainder propagation (Section
//! III of the paper) is independently available through the common step
//! interface.
class PosteriorTaylorIntegrator final : public IntegratorBase {
  public:
    //! \brief Fixed spatial and temporal orders; initial temporal range 1..9.
    explicit PosteriorTaylorIntegrator(
        StepMaximumError tolerance = StepMaximumError(1e-8),
        SpacialOrder spatial_degree = SpacialOrder(6u),
        TemporalOrder temporal_degree = TemporalOrder(6u),
        MinimumStepSize minimum_step = DEFAULT_MINIMUM_STEP_SIZE);

    //! \brief Certify a prescribed autonomous step or throw.
    ValidatedIntegrationStep step(
        const ValidatedVectorMultivariateFunction& field,
        const ExactBoxType& initial,
        const StepSizeType& duration,
        const StepSizeType& initial_time = StepSizeType(0u)) const;

    //! \brief Certify a prescribed timed step with trajectory-constant parameters.
    ValidatedIntegrationStep step(
        const ValidatedVectorMultivariateFunction& field,
        const ExactBoxType& initial,
        const StepSizeType& initial_time,
        const StepSizeType& duration,
        const ExactBoxType& constant_parameters) const;

    //! \brief Implement the common step and ordinary continuation contract.
    using IntegratorBase::step;

    //! \brief Copy the configured solver for polymorphic ownership.
    PosteriorTaylorIntegrator* clone() const override;
    //! \brief Write the numerical configuration.
    OutputStream& _write(OutputStream& os) const override;

  private:
    std::optional<LocalAccuracySettings> _local_accuracy_settings() const override;
    Void _apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                               const std::optional<Sweeper<FloatDP>>& sweeper) override;
    std::unique_ptr<IntegrationDetail::NumericalProducer> _numerical_producer() const override;
    std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
        _mp_numerical_producer(const FloatMP& native_limit) const override;
    ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override;
    //! \brief Shared local step, independent of carried-map propagation.
    ValidatedIntegrationStep _step(
        const ValidatedVectorMultivariateFunction& field,
        const ExactBoxType& initial, const StepSizeType& duration,
        const StepSizeType& initial_time, const ExactBoxType& parameters,
        bool timed) const;

    StepMaximumError _tolerance;
    SpacialOrder _spatial_degree;
    TemporalOrder _temporal_degree;
    MinimumStepSize _minimum_step;
};

} // namespace Ariadne

#endif // ARIADNE_POSTERIOR_TAYLOR_INTEGRATOR_HPP
