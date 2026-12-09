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
//! \details An absent vector disables the additional scalar accuracy
//! constraint for that branch, not its validated enclosure. Every controlled
//! reach slab receives the same reach target vector, but allocates its own
//! certified local radii. Neither branch spends the other's allowance.
struct CoordinatedAccuracyTargets {
    std::optional<std::vector<FloatDP>> reach;
    std::optional<std::vector<FloatDP>> endpoint;
};

//! \brief Candidate-local evidence for controlled branches only.
//! \details Controlled reach records are ordered exactly as the local slabs;
//! a failed record may be partial. A controlled endpoint record is present
//! only once that branch is entered. Uncontrolled branches add no records.
//! No accepted history lives here.
struct CoordinatedAccuracyStepRecord {
    std::vector<CompositionAccuracyRecord> reaches;
    std::optional<CompositionAccuracyRecord> endpoint;
};

//! \brief Separate affine branch evidence; native proposals and physical totals
//! must not be interpreted as ordinary physical scalar records.
struct CoordinatedAffineAccuracyStepRecord {
    std::vector<AffineCompositionAccuracyRecord> reaches;
    std::optional<AffineCompositionAccuracyRecord> endpoint;
};

//! \brief Read-only starting threshold proposals for each controlled branch.
//! \details Empty means no history, zero requests the carried baseline.
struct CoordinatedThresholdSuggestions {
    std::vector<FloatDP> reach;
    std::vector<FloatDP> endpoint;
};

//! \brief Compose an ordinary physical symbolic candidate with explicit targets.
//! \details Reuse the common symbolic argument lifting, domain checks, and
//! independent endpoint construction. The affine overload certifies native
//! endpoint composition in physical coordinates. Both overloads can
//! append supplied correlated clock/parameter maps as inherited arguments.
//! No retry, history, or global error bound is implied.
//! On failure the record retains attempted branches, but no step is returned.
struct CoordinatedSymbolicComposition {
    static SymbolicTaylorFlowStep compose(
        const ValidatedIntegrationStep& local, const SymbolicTaylorState& previous,
        const CoordinatedAccuracyTargets& targets, CoordinatedAccuracyStepRecord& record,
        const CoordinatedThresholdSuggestions& suggestions = {},
        const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr,
        bool first_order_inclusion = false);

    static SymbolicTaylorFlowStep compose_affine(
        const ValidatedIntegrationStep& local, const PreconditionedState& previous,
        const CoordinatedAccuracyTargets& targets, CoordinatedAffineAccuracyStepRecord& record,
        const CoordinatedThresholdSuggestions& suggestions = {},
        const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr,
        bool first_order_inclusion = false);
};

} // namespace Ariadne::IntegrationDetail

#endif
