/***************************************************************************
 *            parameter_partition.cpp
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

/** @file parameter_partition.cpp
 *  @brief Implement transactional refinement and one-level coarsening.
 */

#include <stdexcept>
#include <utility>

#include "algebra/matrix.hpp"
#include "function/function.hpp"
#include "function/taylor_function.hpp"
#include "geometry/box.hpp"
#include "integration/parameter_partition.hpp"
#include "numeric/numeric.hpp"
#include "tree/derivation_tree.hpp"

namespace Ariadne {

namespace {

struct PartitionMetadata {
    SizeType node_depth;
    std::optional<SizeType> split_axis;
};

using PartitionTree = DerivationTree<ExactBoxType, PartitionMetadata>;
using PartitionNodeId = PartitionTree::NodeId;

// Copy only geometry and metadata; DerivationTree IDs are owner-specific.
void copy_partition(const PartitionTree& original_tree, PartitionTree& trial_tree,
                    const ExactBoxType* suffix = nullptr) {
    const auto box = [&](PartitionNodeId node) {
        return suffix == nullptr ? original_tree.object(node) : product(original_tree.object(node), *suffix);
    };
    const auto old_root = original_tree.root().value();
    const auto new_root = trial_tree.create_root(box(old_root), original_tree.metadata(old_root));
    std::vector<std::pair<PartitionNodeId, PartitionNodeId>> pending{{old_root, new_root}};
    for (std::size_t next_node = 0u; next_node != pending.size(); ++next_node) {
        const auto [old_node, new_node] = pending[next_node];
        for (const auto old_child : original_tree.children(old_node)) {
            const auto new_child = trial_tree.add_child(new_node, box(old_child), original_tree.metadata(old_child));
            pending.emplace_back(old_child, new_child);
        }
    }
}

std::vector<PartitionNodeId> partition_nodes(const PartitionTree& partition_tree) {
    const auto root_node = partition_tree.root().value();
    std::vector<PartitionNodeId> nodes{root_node};
    const auto descendants = partition_tree.descendants(root_node);
    nodes.insert(nodes.end(), descendants.begin(), descendants.end());
    return nodes;
}

// Same criterion as Enclosure::splitting_index_zeroth_order. A zero score
// in every direction provides no axis; do not fall back to geometric splits.
// The Jacobian and its radius weights must use the same native arithmetic.
template<class Error, class Jacobian, class Weight>
std::optional<SizeType> weighted_partition_split_axis(
    const Jacobian& jacobian, const ExactBoxType& parameter_box,
    const Error& zero, const Weight& weight) {
    std::optional<SizeType> selected_axis;
    auto max_column_norm = zero;
    for (SizeType axis_index = 0u; axis_index != parameter_box.dimension(); ++axis_index) {
        if (parameter_box[axis_index].lower_bound() == parameter_box[axis_index].upper_bound())
            continue;
        auto column_norm = zero;
        for (SizeType component_index = 0u; component_index != jacobian.row_size(); ++component_index) {
            column_norm += mag(jacobian[component_index][axis_index]);
        }
        column_norm *= weight(axis_index);
        if (column_norm.raw() > max_column_norm.raw()) {
            max_column_norm = column_norm;
            selected_axis = axis_index;
        }
    }
    return selected_axis;
}

// For a concrete MP Taylor map, differentiate its stored polynomial in
// normalized coordinates. This is a splitting heuristic, not a derivative
// certificate for its uniform remainder. The physical radius-weighted
// column score equals the normalized column score times leaf radius /
// original radius. Using that exact dyadic ratio avoids division by zero
// on singleton coordinates and any conversion of numerical scores to DP.
template<class Model>
std::optional<SizeType> native_polynomial_split_axis(
    const Model& mapping, const ExactBoxType& parameter_box) {
    using Bounds = typename Model::ValidatedNumericType;
    using RangeBox = typename Model::RangeType;
    const auto precision = mapping.precision();
    const auto point = cast_singleton(RangeBox(UpperBoxType(parameter_box), precision));
    const auto normalized = Ariadne::unscale(point, mapping.domain());
    Matrix<Bounds> jacobian(mapping.result_size(), parameter_box.dimension(), Bounds(0u, precision));
    for (SizeType i = 0u; i != mapping.result_size(); ++i)
        jacobian[i] = mapping.model(i).unchecked_polynomial_gradient(normalized);
    return weighted_partition_split_axis(jacobian, parameter_box, typename Model::ErrorType(0u, precision),
        [&](SizeType axis) {
            return mag(Bounds(rad(parameter_box[axis]) / rad(mapping.domain()[axis]), precision));
        });
}

std::optional<SizeType> partition_split_axis(
    const ValidatedVectorMultivariateFunctionPatch& candidate_map,
    const ExactBoxType& parameter_box) {
    if (const auto* native = dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelMP*>(candidate_map.raw_pointer()))
        return native_polynomial_split_axis(*native, parameter_box);
    // Keep the general DP function derivative interface for existing maps.
    const ValidatedVectorMultivariateFunction state_mapping(candidate_map);
    const Matrix<UpperIntervalType> jacobian = Ariadne::jacobian_range(state_mapping, cast_vector(parameter_box));
    return weighted_partition_split_axis(jacobian, parameter_box, FloatDPError(0u, dp),
        [&](SizeType axis) { return parameter_box[axis].radius(); });
}

} // namespace

struct ParameterPartition::Storage {
    PartitionTree partition_tree;
};

ParameterPartition::ParameterPartition(std::shared_ptr<const Storage> storage)
    : _storage(std::move(storage)), _has_certified_candidate(true) {}

ParameterPartition::ParameterPartition(const ExactBoxType& parameter_box) {
    if (definitely(parameter_box.is_empty())) {
        throw std::invalid_argument("ParameterPartition requires a nonempty domain");
    }
    auto initial_storage = std::make_shared<Storage>();
    initial_storage->partition_tree.create_root(parameter_box, PartitionMetadata{0u, std::nullopt});
    _storage = std::move(initial_storage);
}

const ExactBoxType& ParameterPartition::domain() const {
    const auto& partition_tree = _storage->partition_tree;
    return partition_tree.object(partition_tree.root().value());
}

std::vector<ExactBoxType> ParameterPartition::subdomains() const {
    const auto& partition_tree = _storage->partition_tree;
    std::vector<ExactBoxType> boxes;
    for (const auto node_id : partition_nodes(partition_tree)) {
        if (partition_tree.children(node_id).empty()) {
            boxes.push_back(partition_tree.object(node_id));
        }
    }
    return boxes;
}

SizeType ParameterPartition::maximum_depth() const {
    const auto& partition_tree = _storage->partition_tree;
    SizeType deepest_node = 0u;
    for (const auto node_id : partition_nodes(partition_tree)) {
        if (partition_tree.metadata(node_id).node_depth > deepest_node) {
            deepest_node = partition_tree.metadata(node_id).node_depth;
        }
    }
    return deepest_node;
}

ParameterPartition ParameterPartition::lift_independent_suffix(const ExactBoxType& suffix) const {
    if (suffix.dimension() == 0u) return *this;
    if (definitely(suffix.is_empty()) || !definitely(suffix.is_bounded())) {
        throw std::invalid_argument("Parameter partition requires a nonempty finite independent suffix");
    }
    auto storage = std::make_shared<Storage>();
    copy_partition(_storage->partition_tree, storage->partition_tree, &suffix);
    ParameterPartition lifted(std::move(storage));
    lifted._has_certified_candidate = _has_certified_candidate;
    return lifted;
}

ParameterPartition ParameterPartition::replay_splits(const ExactBoxType& new_domain) const {
    if (new_domain.dimension() != domain().dimension() ||
        !definitely(new_domain.is_bounded()) || !definitely(!new_domain.is_empty())) {
        throw std::invalid_argument("Invalid root for replaying partition splits");
    }
    const auto& original = _storage->partition_tree;
    auto storage = std::make_shared<Storage>();
    auto& tree = storage->partition_tree;
    const auto old_root = original.root().value();
    const auto new_root = tree.create_root(new_domain, PartitionMetadata{0u, std::nullopt});
    std::vector<std::pair<PartitionNodeId, PartitionNodeId>> pending{{old_root, new_root}};
    for (std::size_t i = 0u; i != pending.size(); ++i) {
        const auto [old_node, new_node] = pending[i];
        const auto children = original.children(old_node);
        if (children.empty()) continue;
        const auto axis = original.metadata(old_node).split_axis;
        if (!axis || children.size() != 2u || *axis >= new_domain.dimension())
            throw std::logic_error("Invalid stored binary partition topology");
        const auto parent = tree.object(new_node);
        const auto halves = parent.split(*axis);
        if (definitely(halves.first == parent) || definitely(halves.second == parent))
            continue;
        const auto depth = tree.metadata(new_node).node_depth + 1u;
        const auto left = tree.add_child(new_node, halves.first, PartitionMetadata{depth, std::nullopt});
        const auto right = tree.add_child(new_node, halves.second, PartitionMetadata{depth, std::nullopt});
        tree.metadata(new_node).split_axis = axis;
        pending.emplace_back(children[0u], left);
        pending.emplace_back(children[1u], right);
    }
    ParameterPartition result(std::move(storage));
    result._has_certified_candidate = false;
    return result;
}

std::optional<ParameterPartition> ParameterPartition::certify(
    const ValidatedVectorMultivariateFunctionPatch& candidate_map,
    SizeType maximum_partition_depth,
    const std::function<bool(const ExactBoxType&)>& certify_domain,
    ParameterPartitionPolicy policy) const {
    // Policy selects only the adaptation decisions; all certification,
    // tree invariants and transactional publication remain shared.
    bool try_recombination = false;
    switch (policy) {
        case ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION:
            try_recombination = true;
            break;
        case ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY:
        case ParameterPartitionPolicy::STATIC:
            break;
        default:
            throw std::invalid_argument("Unknown parameter partition policy");
    }
    if (!definitely(candidate_map.domain() == domain()) || !certify_domain
        || maximum_depth() > maximum_partition_depth) {
        throw std::invalid_argument("Invalid parameter partition certification request");
    }

    // Once a static partition has certified a candidate, no tree mutation
    // or axis selection is necessary. A failed leaf rejects the duration,
    // even when a finer partition would be within the depth limit.
    if (policy == ParameterPartitionPolicy::STATIC && _has_certified_candidate) {
        const auto& accepted_tree = _storage->partition_tree;
        for (const auto node_id : partition_nodes(accepted_tree)) {
            if (accepted_tree.children(node_id).empty() && !certify_domain(accepted_tree.object(node_id))) {
                return std::nullopt;
            }
        }
        return *this;
    }

    auto trial_storage = std::make_shared<Storage>();
    auto& trial_tree = trial_storage->partition_tree;
    copy_partition(_storage->partition_tree, trial_tree);

    std::vector<PartitionNodeId> failed;
    std::vector<PartitionNodeId> coarsening_candidates;
    for (const auto node_id : partition_nodes(trial_tree)) {
        const auto children = trial_tree.children(node_id);
        if (children.empty()) {
            if (!certify_domain(trial_tree.object(node_id))) {
                if (trial_tree.metadata(node_id).node_depth == maximum_partition_depth) {
                    return std::nullopt;
                }
                failed.push_back(node_id);
            }
        } else if (try_recombination && trial_tree.children(children[0u]).empty()
                   && trial_tree.children(children[1u]).empty()) {
            coarsening_candidates.push_back(node_id);
        }
    }

    if (failed.empty()) {
        if (!try_recombination) {
            return ParameterPartition(_storage);
        }
        // Snapshot candidates before pruning: newly formed sibling pairs
        // are not reconsidered during this trial.
        bool changed = false;
        for (const auto parent_id : coarsening_candidates) {
            if (certify_domain(trial_tree.object(parent_id))) {
                trial_tree.prune(parent_id);
                trial_tree.metadata(parent_id).split_axis.reset();
                changed = true;
            }
        }
        if (!changed) {
            return ParameterPartition(_storage);
        }
    } else {
        // No restricted or autonomous local function models are constructed.
        // Select the derivative arithmetic of the original shared map.
        for (std::size_t next_failure = 0u; next_failure != failed.size(); ++next_failure) {
            const auto failed_id = failed[next_failure];
            const auto& parameter_box = trial_tree.object(failed_id);
            const auto axis_index = partition_split_axis(candidate_map, parameter_box);
            if (!axis_index) {
                return std::nullopt;
            }
            const auto halves = parameter_box.split(*axis_index);
            if (definitely(halves.first == parameter_box) || definitely(halves.second == parameter_box)) {
                return std::nullopt;
            }
            const auto child_depth = trial_tree.metadata(failed_id).node_depth + 1u;
            const auto left_id = trial_tree.add_child(failed_id, halves.first, PartitionMetadata{child_depth, std::nullopt});
            const auto right_id = trial_tree.add_child(failed_id, halves.second, PartitionMetadata{child_depth, std::nullopt});
            trial_tree.metadata(failed_id).split_axis = axis_index;
            for (const auto child_id : {left_id, right_id}) {
                if (!certify_domain(trial_tree.object(child_id))) {
                    if (child_depth == maximum_partition_depth) {
                        return std::nullopt;
                    }
                    failed.push_back(child_id);
                }
            }
        }
    }
    return ParameterPartition(std::move(trial_storage));
}

} // namespace Ariadne
