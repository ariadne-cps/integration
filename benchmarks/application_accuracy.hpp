/***************************************************************************
 *            application_accuracy.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

//! @file application_accuracy.hpp
//! @brief Shared local accuracy contract for complete carried application comparisons.

#ifndef ARIADNE_BENCHMARK_APPLICATION_ACCURACY_HPP
#define ARIADNE_BENCHMARK_APPLICATION_ACCURACY_HPP

#include <optional>
#include <stdexcept>

#include "../src/coordinated_accuracy_controller.hpp"

namespace Ariadne::ApplicationBenchmark {

//! \brief Require the application limit on each fresh native reach and endpoint radius.
//! \details Retain the solver's baseline sweep policy, disable local retuning and
//! prediction, and permit bounded temporal retries in the shared controller.
//! The historical external composition loop is a different retry policy.
inline CoordinatedAccuracyConfiguration carried_local_accuracy(
    double tolerance, std::optional<CoordinatedDurationConfiguration> duration = std::nullopt) {
    const FloatDP limit(cast_exact(StepMaximumError(tolerance).value()), dp);
    return CoordinatedAccuracyConfiguration{
        CoordinatedAccuracyTargets{}, 16u, false, duration,
        CoordinatedLocalAccuracyConfiguration{limit, 0u, false, std::nullopt, false}};
}

//! \brief Check the actual accepted native error evidence, not the carried remainder.
//! \details Report the largest certified scalar radius over all native slabs and
//! the independent endpoint. Reject missing or malformed evidence.
inline FloatDP certified_carried_local_error(
    const IntegrationDetail::CoordinatedAccuracyController& controller, SizeType outputs) {
    const auto& configuration = controller.configuration();
    const auto& attempt = controller.last_attempt();
    if (!configuration.local || !attempt.accepted || !attempt.local ||
        attempt.local->reaches.empty() || outputs == 0u)
        throw std::logic_error("Missing accepted application local accuracy evidence");
    const auto& limit = configuration.local->maximum_error;
    FloatDP maximum(0u, dp);
    const auto inspect = [&](const std::vector<FloatDP>& radii) {
        if (radii.size() != outputs)
            throw std::logic_error("Invalid application local accuracy evidence dimension");
        for (const auto& radius : radii) {
            if (!is_finite(radius) || radius < FloatDP(0u, dp) || radius > limit)
                throw std::logic_error("Application native local accuracy limit violated");
            maximum = max(maximum, radius);
        }
    };
    for (const auto& reach : attempt.local->reaches) inspect(reach);
    inspect(attempt.local->endpoint);
    return maximum;
}

} // namespace Ariadne::ApplicationBenchmark

#endif
