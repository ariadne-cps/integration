/***************************************************************************
 *            src/affine_step_profile.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/affine_step_profile.hpp
 *  @brief Temporary opt-in timing of carried affine equation steps.
 */
#ifndef ARIADNE_AFFINE_STEP_PROFILE_HPP
#define ARIADNE_AFFINE_STEP_PROFILE_HPP

#include <array>
#include <chrono>
#include <cstddef>
#include <vector>

namespace Ariadne::IntegrationDetail {

//! \brief Inclusive stages; numerical sub-stages are nested in local attempts.
enum class AffineProfileStage : std::size_t {
    Bounds, FieldPreparation, LocalAttempt, ProcedurePreparation,
    SeriesRecurrence, CentreProposal, GronwallCertificate, FlowAssembly,
    Reconstruction, Composition, Transition, ProposalPreparation,
    RejectedCandidatePhysicalProbe, RejectedCandidateResidualProbe, Count
};

//! \brief Counts of numerical outcomes, independent of timing stages.
enum class AffineProfileEvent : std::size_t {
    GronwallUncertified, GronwallLocalRejected, GronwallLocalAccepted,
    RejectedCandidateRawPhysicalReachPass, RejectedCandidateRawPhysicalReachFail,
    PhysicalReachRejected, PhysicalEndpointRejected, Count
};

//! \brief Caller-owned cumulative wall-clock measurements and outcome counts.
struct AffineStepProfile {
    struct Measurement {
        std::size_t calls = 0u;
        double seconds = 0.0;
    };
    static constexpr std::size_t stage_count = static_cast<std::size_t>(AffineProfileStage::Count);
    std::array<Measurement, stage_count> measurements{};
    static constexpr std::size_t event_count = static_cast<std::size_t>(AffineProfileEvent::Count);
    std::array<std::size_t, event_count> events{};
    //! Diagnostic only: sample actual locally rejected Gronwall polynomials.
    struct ResidualObservation {
        const char* evaluation = "";
        const char* status = "";
        double local_error = 0.0;
        double physical_error = 0.0;
        double seconds = 0.0;
        bool local_ok = false;
        bool physical_ok = false;
    };
    struct ResidualSample {
        std::size_t rejection = 0u;
        double initial_time = 0.0;
        double duration = 0.0;
        std::array<ResidualObservation, 4u> observations{};
    };
    bool compare_rejected_residuals = false;
    std::vector<ResidualSample> residual_samples;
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

//! \brief Exception-safe timer; no clock reads with diagnostics disabled.
class AffineProfileTimer {
    using Clock = std::chrono::steady_clock;
    AffineStepProfile* _profile;
    AffineProfileStage _stage;
    Clock::time_point _start{};
    bool _running;
  public:
    explicit AffineProfileTimer(AffineProfileStage stage) noexcept
        : _profile(ScopedAffineStepProfile::current()), _stage(stage),
          _running(_profile != nullptr) {
        if (_running) { _start = Clock::now(); }
    }
    ~AffineProfileTimer() { stop(); }
    AffineProfileTimer(const AffineProfileTimer&) = delete;
    AffineProfileTimer& operator=(const AffineProfileTimer&) = delete;
    void stop() noexcept {
        if (_running) {
            auto& record = _profile->measurements[static_cast<std::size_t>(_stage)];
            ++record.calls;
            record.seconds += std::chrono::duration<double>(Clock::now()-_start).count();
            _running = false;
        }
    }
    void switch_to(AffineProfileStage stage) noexcept {
        stop();
        _stage = stage;
        _running = _profile != nullptr;
        if (_running) { _start = Clock::now(); }
    }
};

//! \brief Diagnostic labels shared by the affine benchmark reports.
inline const char* affine_profile_stage_name(AffineProfileStage stage) noexcept {
    switch (stage) {
        case AffineProfileStage::Bounds: return "bounds";
        case AffineProfileStage::FieldPreparation: return "field-preparation";
        case AffineProfileStage::LocalAttempt: return "local-attempt";
        case AffineProfileStage::ProcedurePreparation: return "procedure-preparation";
        case AffineProfileStage::SeriesRecurrence: return "series-recurrence";
        case AffineProfileStage::CentreProposal: return "centre-proposal";
        case AffineProfileStage::GronwallCertificate: return "gronwall-certificate";
        case AffineProfileStage::FlowAssembly: return "flow-assembly";
        case AffineProfileStage::Reconstruction: return "reconstruction";
        case AffineProfileStage::Composition: return "composition";
        case AffineProfileStage::Transition: return "transition";
        case AffineProfileStage::ProposalPreparation: return "proposal-preparation";
        case AffineProfileStage::RejectedCandidatePhysicalProbe: return "rejected-candidate-physical-probe";
        case AffineProfileStage::RejectedCandidateResidualProbe: return "rejected-candidate-residual-probe";
        case AffineProfileStage::Count: break;
        default: break;
    }
    return "unknown";
}

//! \brief Diagnostic outcome labels, with no associated duration.
inline const char* affine_profile_event_name(AffineProfileEvent event) noexcept {
    switch (event) {
        case AffineProfileEvent::GronwallUncertified: return "gronwall-uncertified";
        case AffineProfileEvent::GronwallLocalRejected: return "gronwall-local-rejected";
        case AffineProfileEvent::GronwallLocalAccepted: return "gronwall-local-accepted";
        case AffineProfileEvent::RejectedCandidateRawPhysicalReachPass: return "rejected-candidate-raw-physical-reach-pass";
        case AffineProfileEvent::RejectedCandidateRawPhysicalReachFail: return "rejected-candidate-raw-physical-reach-fail";
        case AffineProfileEvent::PhysicalReachRejected: return "physical-reach-rejected";
        case AffineProfileEvent::PhysicalEndpointRejected: return "physical-endpoint-rejected";
        case AffineProfileEvent::Count: break;
        default: break;
    }
    return "unknown";
}

} // namespace Ariadne::IntegrationDetail

#endif // ARIADNE_AFFINE_STEP_PROFILE_HPP
