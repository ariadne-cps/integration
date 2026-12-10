/***************************************************************************
 *            src/local_step_metadata.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/local_step_metadata.hpp
 *  @brief Validate numerical result metadata against the dispatched chart.
 */
#ifndef ARIADNE_LOCAL_STEP_METADATA_HPP
#define ARIADNE_LOCAL_STEP_METADATA_HPP

#include <stdexcept>

#include "integration/validated_integration_step.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Whether the backend must certify the exact duration or may shorten it.
enum class LocalDurationContract { Exact,
                                   AtMost };

//! \brief Match a numerical result to the chart and duration sent to its backend.
//! \details ValidatedIntegrationStep already guarantees positive duration and
//! consistency of its own structured patches and time partition. This check
//! compares metadata to the caller's numerical chart, not the physical request
//! after external clock/parameter composition. No restriction is imposed on the
//! reach time index or offset, nor on the number of reach or fresh input axes.
//! AtMost permits a shorter positive step. A caller that handles insufficient
//! prescribed duration as FlowTimeStepException must retain that separate check.
//! Metadata mismatch is not a retryable numerical accuracy failure.
inline void validate_local_step_metadata(
    const ValidatedIntegrationStep& local, const StepSizeType& initial_time,
    const StepSizeType& duration, LocalDurationContract contract, bool explicit_time,
    const ExactBoxType& parameters, const char* message) {
    if (local.initial_time() != initial_time ||
        local.has_explicit_time() != explicit_time ||
        !(local.constant_parameter_domain() == parameters) ||
        local.time_step() > duration ||
        (contract == LocalDurationContract::Exact && local.time_step() != duration)) {
        throw std::invalid_argument(message);
    }
}

} // namespace Ariadne::IntegrationDetail

#endif
