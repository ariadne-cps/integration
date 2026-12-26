/***************************************************************************
 *            integration/taylor_series_bounder_integrator.hpp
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

/** @file integration/taylor_series_bounder_integrator.hpp
 *  @brief Validated self-bounding Taylor series integration.
 */

#ifndef ARIADNE_TAYLOR_SERIES_BOUNDER_INTEGRATOR_HPP
#define ARIADNE_TAYLOR_SERIES_BOUNDER_INTEGRATOR_HPP

#include "integration/taylor_series_integrator.hpp"

namespace Ariadne {

//! \ingroup DifferentialEquationSubModule
//! \brief An integrator which computes the Taylor series of the flow function with remainder term.
class TaylorSeriesBounderIntegrator
    : public TaylorSeriesIntegrator {
  protected:
    //! \brief Expose the native centre-series proposal and self-inclusion proof.
    std::unique_ptr<IntegrationDetail::NumericalProducer> _numerical_producer() const override;
    std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
        _mp_numerical_producer(const FloatMP& native_limit) const override;

  public:
    //! \brief Constructor.
    TaylorSeriesBounderIntegrator(StepMaximumError err, Order order);

    //! \brief Constructor.
    TaylorSeriesBounderIntegrator(StepMaximumError err, const Sweeper<FloatDP>& sweeper, LipschitzTolerance lip,
                                  Order order);

    TaylorSeriesBounderIntegrator* clone() const override;
    /** @brief Perform the integration operation. */
    OutputStream& _write(OutputStream& os) const override;

    FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const Suggestion<StepSizeType>& suggested_time_step) const override;

    using TaylorSeriesIntegrator::flow_step;
};

} // namespace Ariadne

#endif /* ARIADNE_TAYLOR_SERIES_BOUNDER_INTEGRATOR_HPP */
