/***************************************************************************
 *            src/bounding_search_context.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/bounding_search_context.hpp
 *  @brief Per-dispatch native bounding search hints.
 */
#ifndef ARIADNE_BOUNDING_SEARCH_CONTEXT_HPP
#define ARIADNE_BOUNDING_SEARCH_CONTEXT_HPP

#include <optional>
#include <utility>
#include "integration/validated_integration_step.hpp"
#include "numeric/numeric.hpp"

namespace Ariadne::IntegrationDetail {

inline StepSizeType next_bounding_duration(const StepSizeType& current, const StepSizeType& cap) {
    const StepSizeType expanded = min(cap, StepSizeType(current * 1.5_dy));
    return expanded == cap ? cap : StepSizeType(FloatDP(expanded, FloatDP::ROUND_DOWNWARD, dp));
}

// Scope belongs to one synchronous top-level numerical dispatch. Nested
// local solver calls borrow it; no state is installed on a solver object.
class ScopedBoundingSearch {
    inline static thread_local ScopedBoundingSearch* _active = nullptr;
    ScopedBoundingSearch* _previous;
    const std::optional<BoundingPartitionHistory>& _inherited;
    std::optional<BoundingPartitionHistory> _candidate;
    bool _replay;
    bool _fixed_proposal = false;

  public:
    //! \brief Retain only the global bounding hint of the current proposal.
    //! \details Leaf certification and completion cannot overwrite it.
    //! Starting another proposal discards the previous tentative hint,
    //! even when the new proposal has no global bound. The enclosing
    //! dispatch publishes a hint only after the whole step succeeds.
    class FixedProposal {
        ScopedBoundingSearch* _context;
        bool _previous = false;
      public:
        FixedProposal() : _context(ScopedBoundingSearch::current()) {
            if (_context != nullptr) {
                _previous = _context->_fixed_proposal;
                _context->_candidate.reset();
                _context->_fixed_proposal = true;
            }
        }
        ~FixedProposal() {
            if (_context != nullptr) _context->_fixed_proposal = _previous;
        }
        FixedProposal(const FixedProposal&) = delete;
        FixedProposal& operator=(const FixedProposal&) = delete;
    };
    bool fixed_proposal_active() const { return _fixed_proposal; }

    ScopedBoundingSearch(const std::optional<BoundingPartitionHistory>& inherited, bool replay)
        : _previous(_active), _inherited(inherited), _replay(replay) { _active = this; }
    ~ScopedBoundingSearch() { _active = _previous; }
    ScopedBoundingSearch(const ScopedBoundingSearch&) = delete;
    ScopedBoundingSearch& operator=(const ScopedBoundingSearch&) = delete;
    static ScopedBoundingSearch* current() { return _active; }
    const std::optional<BoundingPartitionHistory>& inherited() const { return _inherited; }
    bool replay_geometry() const { return _replay; }
    void record(BoundingPartitionHistory hint) { _candidate = std::move(hint); }

    std::optional<BoundingPartitionHistory> accepted(const StepSizeType& actual) const {
        // Dyadic comparisons return Ariadne::Boolean, whose overloaded
        // logical operators do not short-circuit. Check engagement before
        // accessing any member of the optional candidate.
        if (!_candidate.has_value()) return std::nullopt;
        if (actual > _candidate->bounded_duration) return std::nullopt;
        auto result = *_candidate;
        if (actual < result.bounded_duration) {
            SizeType level = 0u;
            auto duration = result.baseline_duration;
            while (level < result.ascent_level && duration < actual) {
                const auto next = next_bounding_duration(duration, result.bounded_duration);
                if (!(next > duration) || next > actual) break;
                duration = next;
                ++level;
            }
            result.ascent_level = level;
        }
        return result;
    }
};

} // namespace Ariadne::IntegrationDetail
#endif
