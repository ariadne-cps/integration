/***************************************************************************
 *            src/coordinated_integration_controller.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/coordinated_integration_controller.cpp
 *  @brief Public numerical controller and physical certificate summaries.
 */

#include "integration/coordinated_integration_controller.hpp"

#include <utility>

#include "coordinated_accuracy_controller.hpp"

namespace Ariadne {

namespace {

//! \brief Export only complete physical charges, not native trial evidence.
template<class Raw, class Record>
TypedCoordinatedBranchCertificate<Raw> summarize_branch(const Record& record,
                                              const std::optional<std::vector<Raw>>& targets) {
    const auto evidence = IntegrationDetail::composition_certificate(record);
    const bool complete = evidence.complete();
    // Ordinary allocation may fail before its record receives the targets.
    return {targets.value_or(evidence.physical_targets),
            complete ? evidence.physical_total_errors : std::vector<Raw>{},
            complete};
}

//! \brief Preserve the order of controlled reach records and independent endpoint.
template<class Raw, class Record>
void summarize_branches(TypedCoordinatedAccuracyAttemptSummary<Raw>& summary,
                        const Record& record, const TypedCoordinatedAccuracyTargets<Raw>& targets) {
    summary.reaches.reserve(record.reaches.size());
    for (const auto& reach: record.reaches) {
        summary.reaches.push_back(summarize_branch<Raw>(reach, targets.reach));
    }
    if (record.endpoint) {
        summary.endpoint = summarize_branch<Raw>(*record.endpoint, targets.endpoint);
    }
}

template<class Raw, class Controller>
TypedCoordinatedAccuracyAttemptSummary<Raw> summarize_controller(const Controller& controller) {
    const auto& attempt = controller.last_attempt();
    TypedCoordinatedAccuracyAttemptSummary<Raw> summary{
        attempt.requested_duration, attempt.dispatched_duration, attempt.local_duration, attempt.accepted, attempt.rejected_steps.size(), {}, std::nullopt, attempt.reach_input_approximation_errors, attempt.endpoint_input_approximation_errors};
    if (attempt.affine_record) {
        summarize_branches(summary, *attempt.affine_record, controller.configuration().targets);
    } else {
        summarize_branches(summary, attempt.record, controller.configuration().targets);
    }
    return summary;
}

} // namespace

CoordinatedIntegrationController::CoordinatedIntegrationController(CoordinatedAccuracyConfiguration configuration)
    : _implementation(std::make_unique<IntegrationDetail::CoordinatedAccuracyController>(std::move(configuration))) {}

CoordinatedIntegrationController::CoordinatedIntegrationController(const CoordinatedIntegrationController& other)
    : _implementation(std::make_unique<IntegrationDetail::CoordinatedAccuracyController>(*other._implementation)) {}

CoordinatedIntegrationController& CoordinatedIntegrationController::operator=(const CoordinatedIntegrationController& other) {
    if (this != &other) {
        _implementation = std::make_unique<IntegrationDetail::CoordinatedAccuracyController>(*other._implementation);
    }
    return *this;
}

CoordinatedIntegrationController::~CoordinatedIntegrationController() = default;

const CoordinatedAccuracyConfiguration& CoordinatedIntegrationController::configuration() const {
    return _implementation->configuration();
}

CoordinatedAccuracyAttemptSummary CoordinatedIntegrationController::last_attempt_summary() const {
    return summarize_controller<FloatDP>(*_implementation);
}

StepSizeType CoordinatedIntegrationController::propose_maximum_duration(const StepSizeType& remaining) const {
    return _implementation->propose_maximum_duration(remaining);
}

void CoordinatedIntegrationController::reset_history() {
    _implementation->reset_history();
}

ValidatedIntegrationStep CoordinatedIntegrationController::step(
    const IntegratorBase& integrator, const ValidatedIntegrationRequest& request) {
    return _implementation->step(integrator, request);
}

ReconditionedAccuracyStep CoordinatedIntegrationController::step_reconditioned(
    const IntegratorBase& integrator, const ValidatedIntegrationRequest& request,
    const AdaptiveReconditioningPolicy& reconditioning,
    const std::vector<bool>& protected_axes,
    const std::vector<ReconditioningAuxiliaryMap>& auxiliary) {
    return _implementation->step_reconditioned(integrator, request, reconditioning, protected_axes, auxiliary);
}

CoordinatedIntegrationControllerMP::CoordinatedIntegrationControllerMP(
    TypedCoordinatedAccuracyConfiguration<FloatMP> configuration, FloatMP native_limit)
    : _implementation(std::make_unique<IntegrationDetail::NativeMPCoordinatedAccuracyController>(
          std::move(configuration), std::move(native_limit))) {}

CoordinatedIntegrationControllerMP::CoordinatedIntegrationControllerMP(const CoordinatedIntegrationControllerMP& other)
    : _implementation(std::make_unique<IntegrationDetail::NativeMPCoordinatedAccuracyController>(*other._implementation)) {}

CoordinatedIntegrationControllerMP& CoordinatedIntegrationControllerMP::operator=(const CoordinatedIntegrationControllerMP& other) {
    if (this != &other)
        _implementation = std::make_unique<IntegrationDetail::NativeMPCoordinatedAccuracyController>(*other._implementation);
    return *this;
}

CoordinatedIntegrationControllerMP::~CoordinatedIntegrationControllerMP() = default;

const TypedCoordinatedAccuracyConfiguration<FloatMP>& CoordinatedIntegrationControllerMP::configuration() const {
    return _implementation->configuration();
}

const FloatMP& CoordinatedIntegrationControllerMP::native_limit() const {
    return _implementation->native_limit();
}

CoordinatedAccuracyAttemptSummaryMP CoordinatedIntegrationControllerMP::last_attempt_summary() const {
    return summarize_controller<FloatMP>(*_implementation);
}

StepSizeType CoordinatedIntegrationControllerMP::propose_maximum_duration(const StepSizeType& remaining) const {
    return _implementation->propose_maximum_duration(remaining);
}

void CoordinatedIntegrationControllerMP::reset_history() {
    _implementation->reset_history();
}

ValidatedIntegrationStep CoordinatedIntegrationControllerMP::step(
    const IntegratorBase& integrator, const ValidatedIntegrationRequest& request) {
    return _implementation->step(integrator, request);
}

TypedReconditionedIntegrationStep<FloatMP> CoordinatedIntegrationControllerMP::step_reconditioned(
    const IntegratorBase& integrator, const ValidatedIntegrationRequest& request,
    const TypedAdaptiveReconditioningPolicy<FloatMP>& reconditioning,
    const std::vector<bool>& protected_axes,
    const std::vector<TypedReconditioningAuxiliaryMap<FloatMP>>& auxiliary) {
    return _implementation->step_reconditioned(integrator, request, reconditioning, protected_axes, auxiliary);
}

} // namespace Ariadne
