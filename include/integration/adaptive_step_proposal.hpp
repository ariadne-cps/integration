/***************************************************************************
 *            integration/adaptive_step_proposal.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/*
 *  This file is part of Ariadne Integration.
 *
 *  Ariadne Integration is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  Ariadne Integration is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 *  General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file integration/adaptive_step_proposal.hpp
 *  @brief Caller-owned history of certified step durations.
 */

#ifndef ARIADNE_ADAPTIVE_STEP_PROPOSAL_HPP
#define ARIADNE_ADAPTIVE_STEP_PROPOSAL_HPP

#include <stdexcept>

#include "integration/integrator_interface.hpp"
#include "numeric/dyadic.hpp"

namespace Ariadne {

//! \brief Propose an upper step duration using previous certified durations.
//! \details This is a trajectory-level heuristic, not an error estimator or
//! certificate. Each new trajectory owns a fresh instance. Start at the cap,
//! reuse a shortened accepted duration, and double after a configurable
//! number of consecutive full proposals. The local integrator must still
//! independently certify every step. Exact elapsed time is caller-owned.
class AdaptiveStepProposal {
    StepSizeType _cap;
    StepSizeType _next;
    unsigned _growth_interval;
    unsigned _full_steps = 0u;

  public:
    //! \brief Require a positive hard cap and growth interval.
    explicit AdaptiveStepProposal(const StepSizeType& cap, unsigned growth_interval = 4u)
        : _cap(cap), _next(cap), _growth_interval(growth_interval) {
        if (!(cap > StepSizeType(0u)) || growth_interval == 0u) {
            throw std::invalid_argument("Invalid adaptive step proposal configuration");
        }
    }

    //! \brief Bound the next trial by the hard cap and exact remaining time.
    //! \details The caller may round the proposal down for its backend.
    StepSizeType propose(const StepSizeType& remaining) const {
        if (!(remaining > StepSizeType(0u))) {
            throw std::invalid_argument("Adaptive step proposal needs positive remaining time");
        }
        return remaining < _next ? remaining : _next;
    }

    //! \brief Observe the original dispatched proposal and certified duration.
    //! \pre Both durations are positive and accepted <= dispatched <= next cap.
    //! \details A shorter result resets the growth counter. Never call this
    //! for an unsuccessful local step or unsuccessful continuation.
    void accept(const StepSizeType& dispatched, const StepSizeType& accepted) {
        if (!(accepted > StepSizeType(0u)) || accepted > dispatched ||
            dispatched > _next) {
            throw std::invalid_argument("Invalid accepted adaptive step duration");
        }
        _next = accepted;
        if (accepted < dispatched) {
            _full_steps = 0u;
            return;
        }
        ++_full_steps;
        if (_full_steps == _growth_interval) {
            const StepSizeType doubled = accepted + accepted;
            _next = doubled < _cap ? doubled : _cap;
            _full_steps = 0u;
        }
    }
};

} // namespace Ariadne

#endif // ARIADNE_ADAPTIVE_STEP_PROPOSAL_HPP
