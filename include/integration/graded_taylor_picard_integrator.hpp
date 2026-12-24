/***************************************************************************
 *            integration/graded_taylor_picard_integrator.hpp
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

/** @file integration/graded_taylor_picard_integrator.hpp
 *  @brief Validated graded Taylor Picard integration.
 */

#ifndef ARIADNE_GRADED_TAYLOR_PICARD_INTEGRATOR_HPP
#define ARIADNE_GRADED_TAYLOR_PICARD_INTEGRATOR_HPP

#include "integration/single_flow_integrator.hpp"

namespace Ariadne {

//! \ingroup DifferentialEquationSubModule
class GradedTaylorPicardIntegrator
    : public SingleFlowIntegratorBase {
    ExactDouble _step_maximum_error;
    Sweeper<FloatDP> _sweeper;
    ExactDouble _error_refinement_minimum_improvement_percentage;
    Nat _maximum_error_refinement_iterations;
    DegreeType _order;
    Bool _diagnostics;

  protected:
    std::unique_ptr<IntegrationDetail::NumericalProducer> _numerical_producer() const override;
    std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
        _mp_numerical_producer(const FloatMP& native_limit) const override;
    std::optional<LocalAccuracySettings> _local_accuracy_settings() const override;
    Void _apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                               const std::optional<Sweeper<FloatDP>>& sweeper) override;

  public:
    //! \brief Construct with degree truncation only.
    GradedTaylorPicardIntegrator(StepMaximumError err, Order order);
    //! \brief Construct with degree and coefficient-magnitude truncation.
    GradedTaylorPicardIntegrator(StepMaximumError err, Order order, StepSweepThreshold sweep_threshold);

    //! \brief The order of the method.
    DegreeType order() const;
    /** @brief Configure or reset the integration state. */
    Void set_order(Nat m);
    //! \brief  Set the maximum error of a single step.
    ExactDouble step_maximum_error() const;
    Void set_step_maximum_error(ApproximateDouble e);
    ExactDouble error_refinement_minimum_improvement_percentage() const;
    Void set_error_refinement_minimum_improvement_percentage(ApproximateDouble e);
    //! \brief Limit error-refinement iterations; zero preserves the historical unlimited behaviour.
    Void set_maximum_error_refinement_iterations(Nat n);
    Nat maximum_error_refinement_iterations() const;
    Void set_diagnostics(Bool diagnostics);

    GradedTaylorPicardIntegrator* clone() const override;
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

#endif /* ARIADNE_GRADED_TAYLOR_PICARD_INTEGRATOR_HPP */
