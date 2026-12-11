/***************************************************************************
 *            src/sweeping_step_profile.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/sweeping_step_profile.hpp
 *  @brief Disjoint, opt-in sweeping workload telemetry for DP integration.
 */
#ifndef ARIADNE_SWEEPING_STEP_PROFILE_HPP
#define ARIADNE_SWEEPING_STEP_PROFILE_HPP

#include <array>
#include <cstddef>

#include "algebra/sweeping_diagnostics.hpp"
#include "function/taylor_composition_diagnostics.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Separate independent symbolic branches; ordinary interval flow is composed once.
enum class SweepingStage : std::size_t { Other,
                                         LocalFlow,
                                         Reach,
                                         Endpoint,
                                         IntervalComposition,
                                         Assembly,
                                         Count };

//! \brief Charges of intermediate operations, not a propagated endpoint error bound.
struct SweepingStepProfile {
    using PR = FloatDP::PrecisionType;
    using Diagnostics = SweepingDetail::Diagnostics<PR>;
    using CompositionDiagnostics = TaylorCompositionDetail::Diagnostics<PR>;
    static constexpr std::size_t stage_count = static_cast<std::size_t>(SweepingStage::Count);
    std::array<Diagnostics, stage_count> stages{
        {Diagnostics(dp), Diagnostics(dp), Diagnostics(dp),
         Diagnostics(dp), Diagnostics(dp), Diagnostics(dp)}
    };
    std::array<CompositionDiagnostics, stage_count> compositions{
        {CompositionDiagnostics(dp), CompositionDiagnostics(dp), CompositionDiagnostics(dp),
         CompositionDiagnostics(dp), CompositionDiagnostics(dp), CompositionDiagnostics(dp)}
    };
    std::array<std::size_t, stage_count> entries{};

    //! \brief Opt in to physical-coordinate samples for ordinary symbolic reach/endpoint.
    void enable_symbolic_samples() {
        composition(SweepingStage::Reach).capture_symbolic = true;
        composition(SweepingStage::Endpoint).capture_symbolic = true;
    }

    //! \brief Access one disjoint stage.
    Diagnostics& stage(SweepingStage s) { return stages[static_cast<std::size_t>(s)]; }
    //! \brief Access composition diagnostics for the same disjoint stage.
    CompositionDiagnostics& composition(SweepingStage s) { return compositions[static_cast<std::size_t>(s)]; }
};

//! \brief Install a profile for a trajectory, with unclassified operations in Other.
class ScopedSweepingStepProfile {
    inline static thread_local SweepingStepProfile* _active = nullptr;
    SweepingStepProfile* _previous;
    SweepingDetail::Scope<SweepingStepProfile::PR> _scope;
    TaylorCompositionDetail::Scope<SweepingStepProfile::PR> _composition_scope;

  public:
    explicit ScopedSweepingStepProfile(SweepingStepProfile* profile)
        : _previous(_active),
          _scope(profile != nullptr ? &profile->stage(SweepingStage::Other)
                                    : SweepingDetail::active<SweepingStepProfile::PR>),
          _composition_scope(profile != nullptr ? &profile->composition(SweepingStage::Other)
                                                : TaylorCompositionDetail::active<SweepingStepProfile::PR>) {
        _active = profile;
    }
    ~ScopedSweepingStepProfile() { _active = _previous; }
    ScopedSweepingStepProfile(const ScopedSweepingStepProfile&) = delete;
    ScopedSweepingStepProfile& operator=(const ScopedSweepingStepProfile&) = delete;
    static SweepingStepProfile* current() { return _active; }
};

//! \brief Attribute charges to the innermost active stage; restore it on every exit.
class ScopedSweepingStage {
    SweepingDetail::Scope<SweepingStepProfile::PR> _scope;
    TaylorCompositionDetail::Scope<SweepingStepProfile::PR> _composition_scope;

  public:
    explicit ScopedSweepingStage(SweepingStage stage)
        : _scope(ScopedSweepingStepProfile::current() != nullptr
                     ? &ScopedSweepingStepProfile::current()->stage(stage)
                     : SweepingDetail::active<SweepingStepProfile::PR>),
          _composition_scope(ScopedSweepingStepProfile::current() != nullptr
                                 ? &ScopedSweepingStepProfile::current()->composition(stage)
                                 : TaylorCompositionDetail::active<SweepingStepProfile::PR>) {
        if (auto* profile = ScopedSweepingStepProfile::current()) {
            ++profile->entries[static_cast<std::size_t>(stage)];
        }
    }
    ScopedSweepingStage(const ScopedSweepingStage&) = delete;
    ScopedSweepingStage& operator=(const ScopedSweepingStage&) = delete;
};

//! \brief Stable log names for the disjoint stages.
inline const char* sweeping_stage_name(SweepingStage stage) {
    switch (stage) {
        case SweepingStage::Other:
            return "other";
        case SweepingStage::LocalFlow:
            return "local-flow";
        case SweepingStage::Reach:
            return "reach";
        case SweepingStage::Endpoint:
            return "endpoint";
        case SweepingStage::IntervalComposition:
            return "interval-composition";
        case SweepingStage::Assembly:
            return "assembly";
        default:
            return "unknown";
    }
}

} // namespace Ariadne::IntegrationDetail

#endif
