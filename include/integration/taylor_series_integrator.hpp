/***************************************************************************
 *            integration/taylor_series_integrator.hpp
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

/** @file integration/taylor_series_integrator.hpp
 *  @brief Validated Taylor series integration.
 */

#ifndef ARIADNE_TAYLOR_SERIES_INTEGRATOR_HPP
#define ARIADNE_TAYLOR_SERIES_INTEGRATOR_HPP

#include "integration/single_flow_integrator.hpp"

namespace Ariadne {

//! \ingroup DifferentialEquationSubModule
//! \brief An integrator which computes the Taylor series of the flow function with remainder term.
class TaylorSeriesIntegrator
    : public BoundedIntegratorBase {
    ExactDouble _step_maximum_error;
    Bool _has_step_maximum_error;
    Sweeper<FloatDP> _sweeper;
    DegreeType _order;

  protected:
    std::unique_ptr<IntegrationDetail::NumericalProducer> _numerical_producer() const override;
    std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
        _mp_numerical_producer(const FloatMP& native_limit) const override;
    std::optional<LocalAccuracySettings> _local_accuracy_settings() const override;
    Void _apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                               const std::optional<Sweeper<FloatDP>>& sweeper) override;

  public:
    //! \brief Constructor with a maximum permissible single-step error.
    TaylorSeriesIntegrator(StepMaximumError err, Order order);
    //! \brief Constructor with explicit accuracy-control components.
    TaylorSeriesIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip, Order order);
    //! \brief Constructor without a maximum single-step error.
    TaylorSeriesIntegrator(const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip, Order order);

    //! \brief The order of the method in space and time.
    DegreeType order() const;
    Void set_order(DegreeType n);
    //! \brief Whether a maximum single-step error is configured.
    Bool has_step_maximum_error() const;
    //! \brief The maximum permissible error of a single step.
    ExactDouble step_maximum_error() const;
    //! \brief Set the maximum permissible error of a single step.
    Void set_step_maximum_error(ApproximateDouble e);
    //! \brief  Set the sweep threshold of the Taylor model.
    const Sweeper<FloatDP>& sweeper() const;
    /** @brief Configure or reset the integration state. */
    Void set_sweeper(const Sweeper<FloatDP>& sweeper);

    TaylorSeriesIntegrator* clone() const override;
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

    using BoundedIntegratorBase::flow_step;

  private:
};

template<class P>
class Sweeper;

ValidatedVectorMultivariateFunctionPatch
    series_flow_step(const ValidatedVectorMultivariateFunction& f,
                     const ExactBoxType& domx,
                     const Interval<StepSizeType>& domt,
                     const ExactBoxType& doma,
                     const UpperBoxType& bndbx,
                     DegreeType deg,
                     Sweeper<FloatDP> swp);

} // namespace Ariadne

#endif /* ARIADNE_TAYLOR_SERIES_INTEGRATOR_HPP */
