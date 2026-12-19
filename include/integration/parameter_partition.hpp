/***************************************************************************
 *            integration/parameter_partition.hpp
 *
 *  Copyright  2026  Luca Geretti
 *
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
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file integration/parameter_partition.hpp
 *  @brief Adaptive binary partition of one shared numerical chart.
 */

#ifndef ARIADNE_PARAMETER_PARTITION_HPP
#define ARIADNE_PARAMETER_PARTITION_HPP

#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "function/function_patch.hpp"

namespace Ariadne {

/** @brief Select how a certified numerical partition adapts between steps.
 *  @details All strategies refine only failed leaves when refinement is
 *  allowed, and use the same splitting axis criterion, depth limit and
 *  transactional certificate. STATIC permits refinement only until the
 *  first successful certification on the chart.
 *  Neither may prune a node without certifying the entire parent domain.
 */
enum class ParameterPartitionPolicy {
    REACTIVE_ONE_LEVEL_RECOMBINATION, //!< Recombine one level when all inherited leaves certify.
    REACTIVE_REFINEMENT_ONLY,        //!< Retain all certified inherited leaves without recombination.
    STATIC                           //!< Refine initially; thereafter certify exactly the accepted partition.
};

inline constexpr ParameterPartitionPolicy DEFAULT_PARAMETER_PARTITION_POLICY =
    ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION;

/** @brief Immutable partition of one exact parameter box.
 *  @details The leaves cover the root, with disjoint interiors. The tree
 *  stores only domains and split metadata, never local function models.
 *  Copies share immutable storage. A failed trial cannot change either
 *  the input partition or any other copy. Chart provenance is established
 *  by the caller; equal boxes alone do not establish equal coordinates.
 */
class ParameterPartition {
    struct Storage;
    std::shared_ptr<const Storage> _storage;
    // A successfully certified root is distinct from a fresh root.
    bool _has_certified_candidate = false;
    //! \brief Construct a successfully certified partition sharing immutable geometry.
    explicit ParameterPartition(std::shared_ptr<const Storage> storage);

  public:
    //! \brief Start with the entire parameter box, without any bisection.
    //! \throws std::invalid_argument for an empty domain.
    explicit ParameterPartition(const ExactBoxType& parameter_box);

    //! \brief Original parameter box, unchanged by refinement.
    const ExactBoxType& domain() const;

    //! \brief Current leaf boxes in deterministic left-before-right order.
    std::vector<ExactBoxType> subdomains() const;

    //! \brief Largest current leaf depth, with root depth zero.
    SizeType maximum_depth() const;

    //! \brief Lift immutable geometry to an explicitly independent appended domain.
    //! \details Extend every node by the full suffix, retaining split axes,
    //! depth, and the static-freezing state. No previous numerical proof is
    //! transferred. The caller establishes the provenance and independence
    //! of the new axes; a chart replacement is not a suffix lift.
    ParameterPartition lift_independent_suffix(const ExactBoxType& suffix) const;

    //! \brief Replay the stored binary split axes on a new root rectangle.
    //! \details This is a geometry-only proposal, not a coordinate transform
    //! or a certificate. Recompute every child by bisecting its new parent
    //! along the recorded axis. Prune a subtree if its axis is degenerate.
    //! Reset the certified-candidate marker; all numerical proofs are fresh.
    ParameterPartition replay_splits(const ExactBoxType& new_domain) const;

    /** @brief Try to certify one fixed candidate on a partition of the chart.
     *  @param candidate_map Shared state map used for the original
     *         radius-weighted Jacobian column-norm splitting criterion.
     *  @param maximum_partition_depth Maximum permitted leaf depth.
     *  @param certify_domain Sound predicate for this fixed candidate:
     *         true only when all required local certificates hold on the box.
     *  @param policy Select the adaptation strategy for this trial.
     *  @return New partition, or nullopt if no allowed refinement suffices.
     *  @details First certify inherited leaves. If all succeed, the
     *  one-level recombination policy tries each original sibling leaf
     *  pair's parent independently; the refinement-only policy retains
     *  the inherited partition. Otherwise both split only failed leaves,
     *  retaining successful leaves without recertification. STATIC initially
     *  behaves as refinement-only; after the first successful certification
     *  (even if it needed no split), it checks the inherited leaves without
     *  changing their geometry. Any failed leaf then rejects the candidate,
     *  even below the maximum depth. Selecting STATIC on an already
     *  certified partition freezes that partition, regardless of which
     *  policy produced it. An unsuccessful initial trial does not freeze
     *  the input. All certificates must be obtained anew for every candidate.
     *  No coarsening is attempted following refinement in the same trial.
     *  Depth exhaustion or an unsplittable failed leaf rejects the trial.
     *  A false predicate does not assert mathematical invalidity.
     *  Other exceptions propagate. No duration or integration history is
     *  updated here. A new duration requires a new predicate and trial.
     *  The caller must not change the candidate during certification.
     *  @throws std::invalid_argument for mismatching chart domains, missing
     *         predicate, unknown policy or a depth limit below the inherited depth.
     */
    std::optional<ParameterPartition> certify(
        const ValidatedVectorMultivariateFunctionPatch& candidate_map,
        SizeType maximum_partition_depth,
        const std::function<bool(const ExactBoxType&)>& certify_domain,
        ParameterPartitionPolicy policy = DEFAULT_PARAMETER_PARTITION_POLICY) const;
};

} // namespace Ariadne

#endif
