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
#include "integration/validated_integration_step.hpp"

namespace Ariadne {

FlowBoundsException::FlowBoundsException(const StringType& what) : std::runtime_error(what) {}

FlowTimeStepException::FlowTimeStepException(const StringType& what) : std::runtime_error(what) {}

const FlowStepModelType& IncompleteFlowException::computed_model() const { return *this->_computed_model; }

ValidatedIntegrationStep IntegratorInterface::step_at_precision(
    const ValidatedIntegrationRequest& request, const IntegrationStepSelection& selection) const {
    if (selection.native_mp_limit() != nullptr)
        throw std::invalid_argument("Native MP arithmetic is not available for this integrator");
    return step(request);
}

OutputStream& operator<<(OutputStream& os, const IntegratorInterface& integrator) {
    return integrator._write(os);
}

} // namespace Ariadne
