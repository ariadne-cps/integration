/***************************************************************************
 *            src/timed_step.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/
/** @file src/timed_step.hpp
 *  @brief Common legacy timed bounding and retry transaction.
 */
#ifndef ARIADNE_TIMED_STEP_HPP
#define ARIADNE_TIMED_STEP_HPP

#include "affine_step_profile.hpp"
#include "integration/bounder.hpp"
#include "integration/integrator_interface.hpp"

namespace Ariadne::IntegrationDetail {

template<class Attempt>
auto profile_timed_native_attempt(const Attempt& attempt) {
    try {
        return attempt();
    } catch (const FlowTimeStepException&) {
        IntegrationDetail::record_affine_profile_event(IntegrationDetail::AffineProfileEvent::TimedNativeStepRejected);
        throw;
    }
}

// Certify the physical time interval and retry only when the caller supplied a cap.
template<class Attempt>
auto certify_timed_step(const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
                        const ExactBoxType& initial, const StepSizeType& initial_time,
                        const ExactBoxType& parameters, StepSizeType cap, bool adaptive,
                        const MinimumStepSize& minimum_step, const Attempt& attempt) {
    const StepSizeType minimum(minimum_step.value());
    for (unsigned retry = 0u;; ++retry) {
        using IntegrationDetail::AffineProfileEvent;
        using IntegrationDetail::record_affine_profile_event;
        record_affine_profile_event(AffineProfileEvent::TimedBoundCall);
        const auto bounded = [&] {
            IntegrationDetail::AffineProfileTimer bounds(IntegrationDetail::AffineProfileStage::Bounds);
            return bounder.compute(field, initial, initial_time, parameters, suggest(cap));
        }();
        if (!(bounded.first > StepSizeType(0u)) || bounded.first > cap) {
            throw FlowBoundsException("Invalid timed flow bound duration");
        }
        if (bounded.first < cap) {
            record_affine_profile_event(AffineProfileEvent::TimedBoundReduced);
        }
        if (!adaptive && bounded.first < cap) {
            throw FlowTimeStepException("Could not certify a bound for the prescribed timed step");
        }
        // Native timed maps use binary64 on their absolute clock axis.
        // Rounding the end down keeps the local step inside the certified bound.
        const StepSizeType duration = adaptive
                                        ? StepSizeType(FloatDP(initial_time + bounded.first, FloatDP::ROUND_DOWNWARD, dp)) - initial_time
                                        : bounded.first;
        if (duration < bounded.first) {
            record_affine_profile_event(AffineProfileEvent::TimedClockRounded);
        }
        if (!(duration > StepSizeType(0u))) {
            throw FlowTimeStepException("The timed step has no positive representable duration");
        }
        try {
            return attempt(duration, bounded.second);
        } catch (const FlowTimeStepException&) {
            const auto smaller = hlf(duration);
            if (!adaptive || retry >= 64u || smaller < minimum || !(smaller > StepSizeType(0u))) {
                throw;
            }
            record_affine_profile_event(AffineProfileEvent::TimedAttemptHalved);
            cap = smaller;
        }
    }
}

} // namespace Ariadne::IntegrationDetail

#endif
