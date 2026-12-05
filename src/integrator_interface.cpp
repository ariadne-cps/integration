/***************************************************************************
 *            src/integrator_interface.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/integrator_interface.cpp
 *  @brief Non-template integration interface and error operations.
 */

#include <stdexcept>

#include "integration/integrator.hpp"

namespace Ariadne {

FlowBoundsException::FlowBoundsException(const StringType& what) : std::runtime_error(what) {}

FlowTimeStepException::FlowTimeStepException(const StringType& what) : std::runtime_error(what) {}

const FlowStepModelType& IncompleteFlowException::computed_model() const { return *this->_computed_model; }

// Transitional single-flow methods. No inverse adapter is sound for an
// arbitrary multi-patch result or an independently certified endpoint.
FlowStepModelType IntegratorInterface::flow_step(
    const ValidatedVectorMultivariateFunction&, const ExactBoxType&) const {
    throw std::logic_error("Solver does not implement the legacy single-flow interface; use step(request)");
}

FlowStepModelType IntegratorInterface::flow_step(
    const ValidatedVectorMultivariateFunction&, const ExactBoxType&,
    const Suggestion<StepSizeType>&) const {
    throw std::logic_error("Solver does not implement the legacy single-flow interface; use step(request)");
}

FlowStepModelType IntegratorInterface::flow_step(
    const ValidatedVectorMultivariateFunction&, const ExactBoxType&,
    const StepSizeType&) const {
    throw std::logic_error("Solver does not implement the legacy single-flow interface; use step(request)");
}

FlowStepModelType IntegratorInterface::flow_step(
    const ValidatedVectorMultivariateFunction&, const ExactBoxType&,
    const StepSizeType&, const UpperBoxType&) const {
    throw std::logic_error("Solver does not implement the legacy single-flow interface; use step(request)");
}

FlowStepModelType IntegratorInterface::flow_step(
    const ValidatedVectorMultivariateFunction&, const ExactBoxType&,
    const Interval<StepSizeType>&, const ExactBoxType&, const UpperBoxType&) const {
    throw std::logic_error("Solver does not implement the legacy single-flow interface; use step(request)");
}

OutputStream& operator<<(OutputStream& os, const IntegratorInterface& integrator) {
    integrator._write(os);
    return os;
}

} // namespace Ariadne
