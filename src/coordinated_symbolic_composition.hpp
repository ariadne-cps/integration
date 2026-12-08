/***************************************************************************
 *            src/coordinated_symbolic_composition.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/coordinated_symbolic_composition.hpp
 *  @brief Explicit opt-in physical symbolic step accuracy control.
 */
#ifndef ARIADNE_COORDINATED_SYMBOLIC_COMPOSITION_HPP
#define ARIADNE_COORDINATED_SYMBOLIC_COMPOSITION_HPP

#include <optional>

#include "coordinated_accuracy_allocation.hpp"
#include "integration/symbolic_flow_step.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Independent total scalar allowances for the two parallel branches.
//! \details Every reach slab receives the same reach target vector, but
//! allocates its own certified local radii. Neither branch spends the
//! other branch's allowance.
struct CoordinatedAccuracyTargets {
    std::vector<FloatDP> reach;
    std::vector<FloatDP> endpoint;
};

//! \brief Candidate-local evidence, ordered exactly as the local reach slabs.
//! \details A failed reach record may be partial; an endpoint record is
//! present only once that branch is entered. No accepted history lives here.
struct CoordinatedAccuracyStepRecord {
    std::vector<CompositionAccuracyRecord> reaches;
    std::optional<CompositionAccuracyRecord> endpoint;
};

//! \brief Compose an ordinary physical symbolic candidate with explicit targets.
//! \details Reuse the common symbolic argument lifting, domain checks, and
//! independent endpoint construction. No affine frame or external conditioning
//! support is claimed, and no retry, history, or global error bound is implied.
//! On failure the record retains attempted branches, but no step is returned.
struct CoordinatedSymbolicComposition {
    static SymbolicTaylorFlowStep compose(
        const ValidatedIntegrationStep& local, const SymbolicTaylorState& previous,
        const CoordinatedAccuracyTargets& targets, CoordinatedAccuracyStepRecord& record);
};

} // namespace Ariadne::IntegrationDetail

#endif
