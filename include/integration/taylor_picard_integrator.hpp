/***************************************************************************
 *            integration/taylor_picard_integrator.hpp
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

/** @file integration/taylor_picard_integrator.hpp
 *  @brief Validated Taylor Picard integration.
 */

#ifndef ARIADNE_TAYLOR_PICARD_INTEGRATOR_HPP
#define ARIADNE_TAYLOR_PICARD_INTEGRATOR_HPP

#include "integration/single_flow_integrator.hpp"

namespace Ariadne {

//! \ingroup DifferentialEquationSubModule
//! \brief An integrator which uses a validated Picard iteration on Taylor models.
class TaylorPicardIntegrator
    : public BoundedIntegratorBase {
    ExactDouble _step_maximum_error;
    Sweeper<FloatDP> _sweeper;
    DegreeType _minimum_temporal_order;
    DegreeType _maximum_temporal_order;

  protected:
    std::unique_ptr<IntegrationDetail::NumericalProducer> _numerical_producer() const override;
    std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
        _mp_numerical_producer(const FloatMP& native_limit) const override;
    std::optional<LocalAccuracySettings> _local_accuracy_settings() const override;
    Void _apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                               const std::optional<Sweeper<FloatDP>>& sweeper) override;

  public:
    //! \brief Default constructor.
    TaylorPicardIntegrator(StepMaximumError err);

    //! \brief Constructor.
    TaylorPicardIntegrator(StepMaximumError lerr, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip,
                           MinimumTemporalOrder minto, MaximumTemporalOrder maxto);

    //! \brief The order of the method in time.
    DegreeType minimum_temporal_order() const;
    Void set_minimum_temporal_order(Nat m);
    DegreeType maximum_temporal_order() const;
    Void set_maximum_temporal_order(Nat m);
    //! \brief  Set the sweep threshold of the Taylor model.
    const Sweeper<FloatDP>& sweeper() const;
    //! \brief  Set the maximum error of a single step.
    ExactDouble step_maximum_error() const;
    Void set_step_maximum_error(ApproximateDouble e);

    TaylorPicardIntegrator* clone() const override;
    /** @brief Perform the integration operation. */
    OutputStream& _write(OutputStream& os) const override;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const StepSizeType& time_step,
                  const UpperBoxType& bounding_box) const override;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& differential_equation,
                  const ExactBoxType& state_domain,
                  const Interval<StepSizeType>& time_domain,
                  const ExactBoxType& parameter_domain,
                  const UpperBoxType& bounding_box) const override;

    using SingleFlowIntegratorBase::flow_step;

  private:
    FlowStepModelType
        _flow_step(const ValidatedVectorMultivariateFunction& vector_field_or_differential_equation,
                   const ExactBoxType& state_domain,
                   const ExactIntervalType& time_domain,
                   const ExactBoxType& parameter_domain,
                   const UpperBoxType& bounding_box) const;
};

} // namespace Ariadne

#endif /* ARIADNE_TAYLOR_PICARD_INTEGRATOR_HPP */
