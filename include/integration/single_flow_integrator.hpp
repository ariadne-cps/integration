/***************************************************************************
 *            integration/single_flow_integrator.hpp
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

/** @file integration/single_flow_integrator.hpp
 *  @brief Base classes for single-flow and bounded integrators.
 */

#ifndef ARIADNE_SINGLE_FLOW_INTEGRATOR_HPP
#define ARIADNE_SINGLE_FLOW_INTEGRATOR_HPP

#include "integration/integrator_types.hpp"

namespace Ariadne {

/** @brief Base for algorithms that certify one ordinary flow patch. */
class SingleFlowIntegratorBase
    : public IntegratorBase {
  protected:
    //! \brief Construct with a sweeper for the function factory
    SingleFlowIntegratorBase(Sweeper<FloatDP> sweeper);
    ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override;
    bool _supports_affine_flow_section_endpoint() const override { return true; }

  public:
    SingleFlowIntegratorBase* clone() const override = 0;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const Suggestion<StepSizeType>& suggested_time_step) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const StepSizeType& time_step) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const StepSizeType& time_step,
                  const UpperBoxType& bounding_box) const = 0;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& differential_equation,
                  const ExactBoxType& state_domain,
                  const Interval<StepSizeType>& time_domain,
                  const ExactBoxType& parameter_domain,
                  const UpperBoxType& bounding_box) const = 0;
};

/** @brief Type representing bounded integrator base in integration algorithms. */
class BoundedIntegratorBase : public SingleFlowIntegratorBase {
  protected:
    /** @brief Construct the integration object. */
    BoundedIntegratorBase(Sweeper<FloatDP> sweeper, LipschitzTolerance lipschitz_tolerance);
    const BounderInterface& _default_affine_bounder() const override { return this->bounder(); }

  public:
    //! \brief The class that computes bounds.
    const BounderInterface& bounder() const;
    //! \brief Set the class that computes bounds.
    Void set_bounder(const BounderInterface& bounder);

    //! \brief Enable covering subdivision for the configured native bounder.
    //! \details Zero (default) retains the original bounding operation.
    //! Positive depth tries the requested duration on the entire native
    //! rectangular state domain, refining failed regions before allowing
    //! ordinary adaptive bounding. All constant parameters and the complete
    //! time interval are retained. The bounder must support try_compute_fixed.
    //! No change to native integration, error tolerances or carried charts.
    Void set_bounding_partition_depth(SizeType depth);
    SizeType bounding_partition_depth() const { return _bounding_partition_depth; }

    virtual Pair<StepSizeType, UpperBoxType>
        flow_bounds(const ValidatedVectorMultivariateFunction& vector_field,
                    const ExactBoxType& state_domain,
                    const Suggestion<StepSizeType>& maximum_time_step) const;

    virtual Pair<StepSizeType, UpperBoxType>
        flow_bounds(const ValidatedVectorMultivariateFunction& vector_field,
                    const ExactBoxType& state_domain,
                    const ExactBoxType& parameter_domain,
                    const Suggestion<StepSizeType>& maximum_time_step) const;

    virtual Pair<StepSizeType, UpperBoxType>
        flow_bounds(const ValidatedVectorMultivariateFunction& differential_equation,
                    const ExactBoxType& state_domain,
                    const StepSizeType& starting_time,
                    const ExactBoxType& parameter_domain,
                    const Suggestion<StepSizeType>& maximum_time_step) const;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const StepSizeType& time_step) const override;

    virtual FlowStepModelType
        flow_step(const ValidatedVectorMultivariateFunction& vector_field,
                  const ExactBoxType& state_domain,
                  const Suggestion<StepSizeType>& suggested_time_step) const override;

    using SingleFlowIntegratorBase::flow_step;

  private:
    BounderPointer _bounder_ptr;
    SizeType _bounding_partition_depth = 0u;
    std::shared_ptr<const BounderInterface> _partitioned_bounder;
};

} // namespace Ariadne

#endif /* ARIADNE_SINGLE_FLOW_INTEGRATOR_HPP */
