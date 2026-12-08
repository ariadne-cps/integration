/***************************************************************************
 *            src/coordinated_accuracy_controller.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/coordinated_accuracy_controller.hpp
 *  @brief Explicit bounded retry for ordinary physical symbolic steps.
 */
#ifndef ARIADNE_COORDINATED_ACCURACY_CONTROLLER_HPP
#define ARIADNE_COORDINATED_ACCURACY_CONTROLLER_HPP

#include <utility>

#include "coordinated_threshold_prediction.hpp"

namespace Ariadne {
class IntegratorBase;
}

namespace Ariadne::IntegrationDetail {

//! \brief Evidence from a candidate rejected specifically for its scalar accuracy.
struct RejectedCoordinatedAccuracyStep {
    StepSizeType duration;
    StepSizeType next_cap;
    CompositionAccuracyFailure reason;
    std::size_t output;
    CoordinatedAccuracyStepRecord record;
};

//! \brief Trajectory-owned experimental controller, not mutable integrator configuration.
//! \details Accepts ordinary autonomous symbolic equations in physical coordinates.
//! A maximum-duration request can be retried at half the actual certified local
//! duration. A prescribed-duration request is never shortened. The integrator,
//! request and carried state remain immutable. Prediction is optional;
//! use one controller per uninterrupted trajectory, resetting history after
//! any change in field, coordinate ordering, carried policy or parameterization.
class CoordinatedAccuracyController {
    CoordinatedAccuracyTargets _targets;
    unsigned _retry_limit;
    bool _predict;
    CoordinatedThresholdSuggestions _suggestions;

    friend class Ariadne::IntegratorBase;

  public:
    CoordinatedAccuracyStepRecord record;
    std::vector<RejectedCoordinatedAccuracyStep> rejected_steps;
    std::optional<StepSizeType> local_duration;

    explicit CoordinatedAccuracyController(CoordinatedAccuracyTargets targets, unsigned retry_limit = 0u,
                                           bool predict = false)
        : _targets(std::move(targets)), _retry_limit(retry_limit), _predict(predict) {
        if (_retry_limit > 16u || (_retry_limit != 0u && !_targets.reach && !_targets.endpoint)) {
            throw std::invalid_argument("Coordinated accuracy retries require a target and a limit of 0..16");
        }
        if (_predict && !_targets.reach && !_targets.endpoint) {
            throw std::invalid_argument("Coordinated prediction requires an accuracy target");
        }
    }

    //! \brief Last accepted threshold proposals; candidate attempts do not change them.
    const CoordinatedThresholdSuggestions& suggestions() const { return _suggestions; }

    //! \brief Discard prediction history when the caller changes continuation context.
    void reset_history() { _suggestions = CoordinatedThresholdSuggestions{}; }

    //! \brief Perform one requested step; retain rejected records separately.
    ValidatedIntegrationStep step(const IntegratorBase& integrator, const ValidatedIntegrationRequest& request);

  private:
    void reject_step(const StepSizeType& duration, const StepSizeType& next_cap,
                     const CompositionAccuracyExceeded& failure) {
        rejected_steps.push_back({duration, next_cap, failure.reason(), failure.output(), std::move(record)});
        record = CoordinatedAccuracyStepRecord{};
    }
};

} // namespace Ariadne::IntegrationDetail

#endif
