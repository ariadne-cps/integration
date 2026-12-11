/***************************************************************************
 *            integration/flow_composition_profile.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file integration/flow_composition_profile.hpp
 *  @brief Temporary opt-in diagnostics of ordinary validated continuation.
 */
#ifndef ARIADNE_FLOW_COMPOSITION_PROFILE_HPP
#define ARIADNE_FLOW_COMPOSITION_PROFILE_HPP

#include <cstddef>
#include <map>
#include <string>
#include <utility>

namespace Ariadne {

//! \brief Nonoverlapping timed stages of one reach or endpoint composition.
struct FlowCompositionMeasurement {
    std::size_t calls = 0u;
    double arguments_seconds = 0.0;
    double composition_seconds = 0.0;
    double range_seconds = 0.0;
};

//! \brief Observed scalar model shapes, grouped by role and actual sweeper.
struct FlowCompositionShape {
    std::size_t components = 0u;
    std::size_t minimum_arguments = 0u;
    std::size_t maximum_arguments = 0u;
    std::size_t minimum_degree = 0u;
    std::size_t maximum_degree = 0u;
    std::size_t minimum_terms = 0u;
    std::size_t maximum_terms = 0u;
    std::size_t total_terms = 0u;
};

//! \brief Caller-owned, thread-local collection for ordinary continuation only.
struct FlowCompositionProfile {
    FlowCompositionMeasurement reach;
    FlowCompositionMeasurement endpoint;
    std::map<std::pair<std::string, std::string>, FlowCompositionShape> shapes;
    std::size_t nonnative_patches = 0u;
};

//! \brief Install a collection on this thread; a null scope disables diagnostics.
class ScopedFlowCompositionProfile {
    inline static thread_local FlowCompositionProfile* _active = nullptr;
    FlowCompositionProfile* _previous;

  public:
    explicit ScopedFlowCompositionProfile(FlowCompositionProfile* collection) noexcept
        : _previous(_active) { _active = collection; }
    ~ScopedFlowCompositionProfile() { _active = _previous; }
    ScopedFlowCompositionProfile(const ScopedFlowCompositionProfile&) = delete;
    ScopedFlowCompositionProfile& operator=(const ScopedFlowCompositionProfile&) = delete;
    static FlowCompositionProfile* current() noexcept { return _active; }
};

} // namespace Ariadne

#endif // ARIADNE_FLOW_COMPOSITION_PROFILE_HPP
