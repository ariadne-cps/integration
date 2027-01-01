/***************************************************************************
 *            src/affine_step_profile.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/affine_step_profile.hpp
 *  @brief Opt-in timing of carried affine equation steps.
 */
#ifndef ARIADNE_AFFINE_STEP_PROFILE_HPP
#define ARIADNE_AFFINE_STEP_PROFILE_HPP

#include <array>
#include <chrono>
#include <cstddef>

namespace Ariadne::IntegrationDetail {

//! \brief Inclusive stages; numerical sub-stages are nested in local attempts.
enum class AffineProfileStage : std::size_t {
    Bounds,
    FieldPreparation,
    LocalAttempt,
    ProcedurePreparation,
    SeriesRecurrence,
    CentreProposal,
    GronwallCertificate,
    FlowAssembly,
    Reconstruction,
    Composition,
    Transition,
    ProposalPreparation,
    Step,
    ProducerGeneration,
    ProducerCertification,
    ProducerAssembly,
    ProducerCompletion,
    ProducerLocalGeneration,
    ProducerLocalMapPreparation,
    ProducerArgumentPreparation,
    ProducerCarriedMapAssembly,
    ProducerLocalCertification,
    CompositionKernel,
    PicardAuxiliary,
    PicardPointRange,
    PicardJacobian,
    PicardDefectRange,
    PicardDefectConstruction,
    ProducerLocalForwardRestriction,
    ProducerLocalEndpointSection,
    ProducerInitialDefaultRange,
    ProducerInitialBernsteinObservation,
    Count
};

//! \brief Counts of numerical outcomes, independent of timing stages.
enum class AffineProfileEvent : std::size_t {
    GronwallUncertified,
    GronwallLocalRejected,
    GronwallLocalAccepted,
    PhysicalReachRejected,
    PhysicalEndpointRejected,
    TimedBoundCall,
    TimedBoundReduced,
    TimedClockRounded,
    TimedNativeStepRejected,
    TimedAttemptHalved,
    EulerAdaptiveCalls,
    EulerAdaptiveRootAccepted,
    EulerAdaptiveLipschitzReduced,
    EulerAdaptiveContractionRejected,
    EulerFixedCalls,
    EulerFixedLipschitzRejected,
    EulerFixedContractionRejected,
    CoveringRootAccepted,
    CoveringRootRejected,
    CoveringRegionCalls,
    CoveringRegionRejected,
    CoveringAccepted,
    CoveringRejected,
    CoveringFallback, // Retained for historical CSV compatibility; no longer emitted.
    BoundedBoundCalls,
    BoundedBoundReduced,
    BoundedFlowAttempts,
    BoundedFlowRejected,
    AffineAutonomousRetry,
    CoveringTemporalRetry, // Historical descending-search event; no longer emitted.
    CoveringBaselineAccepted,
    CoveringAscentAttempt,
    CoveringAscentAccepted,
    CoveringBudgetReached,
    CoveringWarmStart,
    CoveringBacktrack,
    CoveringGeometryReused,
    CoveringGeometryReplayed,
    EulerFieldEvaluations, // Direct field calls, excluding Jacobians.
    EulerExpansionAttempts,
    EulerRefinementAttempts,
    Count
};

//! \brief Caller-owned cumulative wall-clock measurements and outcome counts.
struct AffineStepProfile {
    struct Measurement {
        std::size_t calls = 0u;
        double seconds = 0.0;
    };
    static constexpr std::size_t stage_count = static_cast<std::size_t>(AffineProfileStage::Count);
    std::array<Measurement, stage_count> measurements{};
    std::array<std::size_t, stage_count> active_depth{};
    static constexpr std::size_t event_count = static_cast<std::size_t>(AffineProfileEvent::Count);
    std::array<std::size_t, event_count> events{};
};

//! \brief Install a collection on this thread, restoring any enclosing scope.
class ScopedAffineStepProfile {
    inline static thread_local AffineStepProfile* _active = nullptr;
    AffineStepProfile* _previous;

  public:
    explicit ScopedAffineStepProfile(AffineStepProfile* profile) noexcept
        : _previous(_active) { _active = profile; }
    ~ScopedAffineStepProfile() { _active = _previous; }
    ScopedAffineStepProfile(const ScopedAffineStepProfile&) = delete;
    ScopedAffineStepProfile& operator=(const ScopedAffineStepProfile&) = delete;
    static AffineStepProfile* current() noexcept { return _active; }
};

//! \brief Record a numerical outcome only when profiling is active.
inline void record_affine_profile_event(AffineProfileEvent event) noexcept {
    if (auto* profile = ScopedAffineStepProfile::current()) {
        ++profile->events[static_cast<std::size_t>(event)];
    }
}

//! \brief Exception-safe inclusive timer; nested instances of the same stage count once.
//! \details Different stages remain inclusive; no clock reads with diagnostics disabled.
class AffineProfileTimer {
    using Clock = std::chrono::steady_clock;
    AffineStepProfile* _profile;
    AffineProfileStage _stage;
    Clock::time_point _start{};
    bool _running = false;
    bool _outermost = false;

    void start() noexcept {
        _running = _profile != nullptr;
        if (_running) {
            auto& depth = _profile->active_depth[static_cast<std::size_t>(_stage)];
            _outermost = depth++ == 0u;
            if (_outermost) {
                _start = Clock::now();
            }
        }
    }

  public:
    explicit AffineProfileTimer(AffineProfileStage stage) noexcept
        : _profile(ScopedAffineStepProfile::current()), _stage(stage) {
        start();
    }
    ~AffineProfileTimer() { stop(); }
    AffineProfileTimer(const AffineProfileTimer&) = delete;
    AffineProfileTimer& operator=(const AffineProfileTimer&) = delete;
    void stop() noexcept {
        if (_running) {
            const auto index = static_cast<std::size_t>(_stage);
            --_profile->active_depth[index];
            if (_outermost) {
                auto& record = _profile->measurements[index];
                ++record.calls;
                record.seconds += std::chrono::duration<double>(Clock::now() - _start).count();
            }
            _running = false;
        }
    }
    void switch_to(AffineProfileStage stage) noexcept {
        stop();
        _stage = stage;
        start();
    }
};

//! \brief Diagnostic labels shared by the affine benchmark reports.
inline const char* affine_profile_stage_name(AffineProfileStage stage) noexcept {
    switch (stage) {
        case AffineProfileStage::Bounds:
            return "bounds";
        case AffineProfileStage::FieldPreparation:
            return "field-preparation";
        case AffineProfileStage::LocalAttempt:
            return "local-attempt";
        case AffineProfileStage::ProcedurePreparation:
            return "procedure-preparation";
        case AffineProfileStage::SeriesRecurrence:
            return "series-recurrence";
        case AffineProfileStage::CentreProposal:
            return "centre-proposal";
        case AffineProfileStage::GronwallCertificate:
            return "gronwall-certificate";
        case AffineProfileStage::FlowAssembly:
            return "flow-assembly";
        case AffineProfileStage::Reconstruction:
            return "reconstruction";
        case AffineProfileStage::Composition:
            return "composition";
        case AffineProfileStage::Transition:
            return "transition";
        case AffineProfileStage::ProposalPreparation:
            return "proposal-preparation";
        case AffineProfileStage::Step:
            return "step";
        case AffineProfileStage::ProducerGeneration:
            return "producer-generation";
        case AffineProfileStage::ProducerCertification:
            return "producer-certification";
        case AffineProfileStage::ProducerAssembly:
            return "producer-assembly";
        case AffineProfileStage::ProducerCompletion:
            return "producer-completion";
        case AffineProfileStage::ProducerLocalGeneration:
            return "producer-local-generation";
        case AffineProfileStage::ProducerLocalMapPreparation:
            return "producer-local-map-preparation";
        case AffineProfileStage::ProducerArgumentPreparation:
            return "producer-argument-preparation";
        case AffineProfileStage::ProducerCarriedMapAssembly:
            return "producer-carried-map-assembly";
        case AffineProfileStage::ProducerLocalCertification:
            return "producer-local-certification";
        case AffineProfileStage::CompositionKernel:
            return "composition-kernel";
        case AffineProfileStage::PicardAuxiliary:
            return "picard-auxiliary-integral";
        case AffineProfileStage::PicardPointRange:
            return "picard-point-range";
        case AffineProfileStage::PicardJacobian:
            return "picard-jacobian";
        case AffineProfileStage::PicardDefectRange:
            return "picard-defect-range";
        case AffineProfileStage::PicardDefectConstruction:
            return "picard-defect-construction";
        case AffineProfileStage::ProducerLocalForwardRestriction:
            return "producer-local-forward-restriction";
        case AffineProfileStage::ProducerLocalEndpointSection:
            return "producer-local-endpoint-section";
        case AffineProfileStage::ProducerInitialDefaultRange:
            return "producer-initial-default-range";
        case AffineProfileStage::ProducerInitialBernsteinObservation:
            return "producer-initial-bernstein-observation";
        case AffineProfileStage::Count:
            break;
        default:
            break;
    }
    return "unknown";
}

//! \brief Diagnostic outcome labels, with no associated duration.
inline const char* affine_profile_event_name(AffineProfileEvent event) noexcept {
    switch (event) {
        case AffineProfileEvent::GronwallUncertified:
            return "gronwall-uncertified";
        case AffineProfileEvent::GronwallLocalRejected:
            return "gronwall-local-rejected";
        case AffineProfileEvent::GronwallLocalAccepted:
            return "gronwall-local-accepted";
        case AffineProfileEvent::PhysicalReachRejected:
            return "physical-reach-rejected";
        case AffineProfileEvent::PhysicalEndpointRejected:
            return "physical-endpoint-rejected";
        case AffineProfileEvent::TimedBoundCall:
            return "timed-bound-call";
        case AffineProfileEvent::TimedBoundReduced:
            return "timed-bound-reduced";
        case AffineProfileEvent::TimedClockRounded:
            return "timed-clock-rounded";
        case AffineProfileEvent::TimedNativeStepRejected:
            return "timed-native-step-rejected";
        case AffineProfileEvent::TimedAttemptHalved:
            return "timed-attempt-halved";
        case AffineProfileEvent::EulerAdaptiveCalls:
            return "euler-adaptive-calls";
        case AffineProfileEvent::EulerAdaptiveRootAccepted:
            return "euler-adaptive-root-accepted";
        case AffineProfileEvent::EulerAdaptiveLipschitzReduced:
            return "euler-adaptive-lipschitz-reduced";
        case AffineProfileEvent::EulerAdaptiveContractionRejected:
            return "euler-adaptive-contraction-rejected";
        case AffineProfileEvent::EulerFixedCalls:
            return "euler-fixed-calls";
        case AffineProfileEvent::EulerFixedLipschitzRejected:
            return "euler-fixed-lipschitz-rejected";
        case AffineProfileEvent::EulerFixedContractionRejected:
            return "euler-fixed-contraction-rejected";
        case AffineProfileEvent::CoveringRootAccepted:
            return "covering-root-accepted";
        case AffineProfileEvent::CoveringRootRejected:
            return "covering-root-rejected";
        case AffineProfileEvent::CoveringRegionCalls:
            return "covering-region-calls";
        case AffineProfileEvent::CoveringRegionRejected:
            return "covering-region-rejected";
        case AffineProfileEvent::CoveringAccepted:
            return "covering-accepted";
        case AffineProfileEvent::CoveringRejected:
            return "covering-rejected";
        case AffineProfileEvent::CoveringFallback:
            return "covering-fallback";
        case AffineProfileEvent::BoundedBoundCalls:
            return "bounded-bound-calls";
        case AffineProfileEvent::BoundedBoundReduced:
            return "bounded-bound-reduced";
        case AffineProfileEvent::BoundedFlowAttempts:
            return "bounded-flow-attempts";
        case AffineProfileEvent::BoundedFlowRejected:
            return "bounded-flow-rejected";
        case AffineProfileEvent::AffineAutonomousRetry:
            return "affine-autonomous-retry";
        case AffineProfileEvent::CoveringTemporalRetry:
            return "covering-temporal-retry";
        case AffineProfileEvent::CoveringBaselineAccepted:
            return "covering-baseline-accepted";
        case AffineProfileEvent::CoveringAscentAttempt:
            return "covering-ascent-attempt";
        case AffineProfileEvent::CoveringAscentAccepted:
            return "covering-ascent-accepted";
        case AffineProfileEvent::CoveringBudgetReached:
            return "covering-budget-reached";
        case AffineProfileEvent::CoveringWarmStart:
            return "covering-warm-start";
        case AffineProfileEvent::CoveringBacktrack:
            return "covering-backtrack";
        case AffineProfileEvent::CoveringGeometryReused:
            return "covering-geometry-reused";
        case AffineProfileEvent::CoveringGeometryReplayed:
            return "covering-geometry-replayed";
        case AffineProfileEvent::EulerFieldEvaluations:
            return "euler-field-evaluations";
        case AffineProfileEvent::EulerExpansionAttempts:
            return "euler-expansion-attempts";
        case AffineProfileEvent::EulerRefinementAttempts:
            return "euler-refinement-attempts";
        case AffineProfileEvent::Count:
            break;
        default:
            break;
    }
    return "unknown";
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_AFFINE_STEP_PROFILE_HPP
