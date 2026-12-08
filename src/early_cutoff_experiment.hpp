/***************************************************************************
 *            src/early_cutoff_experiment.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/early_cutoff_experiment.hpp
 *  @brief Internal benchmark-only control of the early degree cutoff.
 */
#ifndef ARIADNE_EARLY_CUTOFF_EXPERIMENT_HPP
#define ARIADNE_EARLY_CUTOFF_EXPERIMENT_HPP

#include "function/taylor_multiplication_control.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Experimental choice; production default is unchanged.
enum class EarlyCutoffExperiment { On,
                                   LocalOff,
                                   Off };

//! \brief Install the experimental policy for a trajectory, independently of profiling.
class ScopedEarlyCutoffExperiment {
    inline static thread_local EarlyCutoffExperiment _active = EarlyCutoffExperiment::On;
    EarlyCutoffExperiment _previous;
    TaylorModelDetail::ScopedEarlyDegreeCutoff _cutoff;

  public:
    explicit ScopedEarlyCutoffExperiment(EarlyCutoffExperiment mode) noexcept
        : _previous(_active), _cutoff(mode != EarlyCutoffExperiment::Off) { _active = mode; }
    ~ScopedEarlyCutoffExperiment() { _active = _previous; }
    ScopedEarlyCutoffExperiment(const ScopedEarlyCutoffExperiment&) = delete;
    ScopedEarlyCutoffExperiment& operator=(const ScopedEarlyCutoffExperiment&) = delete;
    static EarlyCutoffExperiment current() noexcept { return _active; }
};

//! \brief Disable cutoff only while constructing the independent local flow.
class ScopedLocalEarlyCutoff {
    TaylorModelDetail::ScopedEarlyDegreeCutoff _cutoff;

  public:
    ScopedLocalEarlyCutoff() noexcept
        : _cutoff(TaylorModelDetail::early_degree_cutoff_enabled &&
                  ScopedEarlyCutoffExperiment::current() != EarlyCutoffExperiment::LocalOff) {}
    ScopedLocalEarlyCutoff(const ScopedLocalEarlyCutoff&) = delete;
    ScopedLocalEarlyCutoff& operator=(const ScopedLocalEarlyCutoff&) = delete;
};

//! \brief Stable command-line and log labels.
inline const char* early_cutoff_experiment_name(EarlyCutoffExperiment mode) {
    switch (mode) {
        case EarlyCutoffExperiment::On:
            return "on";
        case EarlyCutoffExperiment::LocalOff:
            return "local-off";
        case EarlyCutoffExperiment::Off:
            return "off";
        default:
            return "unknown";
    }
}

} // namespace Ariadne::IntegrationDetail

#endif
