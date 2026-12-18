/***************************************************************************
 *            src/native_parameter_step.hpp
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

/** @file src/native_parameter_step.hpp
 *  @brief Common fixed-duration numerical candidate certification.
 */
#ifndef ARIADNE_NATIVE_PARAMETER_STEP_HPP
#define ARIADNE_NATIVE_PARAMETER_STEP_HPP

#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "integration/bounder.hpp"
#include "integration/parameter_partition.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief One numerical request; the partition policy is independent of the method.
//! \details The duration is the requested duration, not a shorter step returned
//! by an adaptive backend. The minimum applies to retries only, so a caller
//! may still request a shorter final step. A prescribed step is never shortened.
struct NativeParameterStepTrial {
    StepSizeType requested_duration;
    StepSizeType minimum_duration;
    bool adaptive;
    SizeType maximum_partition_depth;
    ParameterPartitionPolicy policy = DEFAULT_PARAMETER_PARTITION_POLICY;
};

//! \brief Proof of the fixed candidate on exactly one parameter subdomain.
//! \details Evidence is method-specific numerical data, not a local flow map.
template<class Evidence>
struct NativeParameterLeafCertificate {
    ExactBoxType domain;
    Evidence evidence;
};

//! \brief A complete covering certificate, not yet a published integration result.
//! \details There is one shared candidate for the entire accepted duration.
//! Certificates correspond exactly to the final partition's leaves, in its
//! deterministic order. No proof from a rejected duration or a pruned child
//! is retained. The caller must assemble a single sound global result from
//! these certificates before publishing the partition or numerical history.
template<class Candidate, class Evidence>
struct CertifiedNativeParameterStep {
    StepSizeType duration;
    Candidate candidate;
    ParameterPartition partition;
    std::vector<NativeParameterLeafCertificate<Evidence>> certificates;
    SizeType temporal_retries;
};

namespace NativeParameterStepDetail {

//! \brief Order exact finite boxes by their endpoints, without changing their chart.
//! \details Used only to associate already computed proofs with final leaves;
//! this is neither a partition representation nor a choice of splitting axis.
struct BoxLess {
    bool operator()(const ExactBoxType& lhs, const ExactBoxType& rhs) const {
        if (lhs.dimension() != rhs.dimension()) return lhs.dimension() < rhs.dimension();
        for (SizeType axis_index = 0u; axis_index != lhs.dimension(); ++axis_index) {
            if (definitely(lhs[axis_index].lower_bound() < rhs[axis_index].lower_bound())) return true;
            if (definitely(rhs[axis_index].lower_bound() < lhs[axis_index].lower_bound())) return false;
            if (definitely(lhs[axis_index].upper_bound() < rhs[axis_index].upper_bound())) return true;
            if (definitely(rhs[axis_index].upper_bound() < lhs[axis_index].upper_bound())) return false;
        }
        return false;
    }
};

} // namespace NativeParameterStepDetail

/** @brief Certify the requested numerical duration before attempting a shorter one.
 *  @param chart Exact original parameter chart, excluding the numerical time axis.
 *  @param inherited Last published partition, or absent for the fresh root.
 *  @param trial Fixed-duration request and common adaptation policy.
 *  @param prepare Construct one immutable global numerical candidate at the given h.
 *  @param certify_domain Establish the method's actual numerical proof on a leaf.
 *  @details The preparation result is a value with time_step() and splitting_map()
 *  (a shared state patch on chart). Preparation must not silently shorten h,
 *  assign an unproved remainder, or independently integrate each leaf. A
 *  point polynomial is a function patch, not yet a certified solution. All
 *  domain-dependent numerical rejection conditions (including any required
 *  flow bounding) must be exposed to the leaf proof rather than hidden in a
 *  preceding adaptive solve.
 *
 *  The proof callable takes (const Candidate&, const ExactBoxType&) and returns
 *  std::optional<Evidence>. A value establishes the required fixed-duration
 *  numerical proof on the complete leaf and full time slab(s); nullopt means
 *  inconclusive. The evidence must suffice for a common global assembly on a
 *  covering partition, including the independent endpoint and all applicable
 *  numerical tolerances. An observation/guard condition on an already
 *  validated flow, or an already uniform error radius, is not that proof.
 *  Preparation and proof exceptions propagate; only inconclusive numerical
 *  proofs cause refinement or temporal retry. Neither callable owns tree
 *  geometry, temporal adaptation, or accepted history.
 *
 *  For each h the existing ParameterPartition performs the entire agreed
 *  refinement/recombination policy on the same candidate. Only a failed
 *  partition permits h/2. Every retry starts with the last published
 *  partition, not a failed refinement or stale certificate. No local
 *  numerical substeps or local model materialization.
 *
 *  This is an internal orchestration contract. It does not assume that
 *  existing backend step() methods already implement the preparation/proof
 *  split. A caller must supply genuine pre-acceptance numerical evidence.
 */
template<class Prepare, class Certify>
auto certify_native_parameter_step(
    const ExactBoxType& chart, const std::optional<ParameterPartition>& inherited,
    const NativeParameterStepTrial& trial, Prepare&& prepare, Certify&& certify_domain) {
    using Candidate = std::invoke_result_t<Prepare&, const StepSizeType&>;
    static_assert(!std::is_reference_v<Candidate>);
    using Proof = std::invoke_result_t<Certify&, const Candidate&, const ExactBoxType&>;
    using Evidence = typename Proof::value_type;
    using Result = CertifiedNativeParameterStep<Candidate, Evidence>;
    const StepSizeType zero_duration(0u);
    if (!(trial.requested_duration > zero_duration) || !(trial.minimum_duration > zero_duration)) {
        throw std::invalid_argument("Native parameter trial requires positive durations");
    }
    const ParameterPartition input = inherited ? *inherited : ParameterPartition(chart);
    if (!definitely(input.domain() == chart) || input.maximum_depth() > trial.maximum_partition_depth) {
        throw std::invalid_argument("Native parameter trial has an incompatible inherited partition");
    }
    switch (trial.policy) {
        case ParameterPartitionPolicy::STATIC:
        case ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY:
        case ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION:
            break;
        default:
            throw std::invalid_argument("Unknown native parameter partition policy");
    }

    auto duration = trial.requested_duration;
    SizeType temporal_retries = 0u;
    for (;;) {
        auto candidate = std::invoke(prepare, std::as_const(duration));
        if (candidate.time_step() != duration) {
            throw std::logic_error("Native candidate changed its requested duration before partition certification");
        }
        // Keep only successful proof data, without cloning/restricting the
        // global candidate. Lookup of final leaves is logarithmic in the
        // number of successful proofs, including possible pruned children.
        std::map<ExactBoxType, Evidence, NativeParameterStepDetail::BoxLess> proven;
        auto partition = input.certify(candidate.splitting_map(), trial.maximum_partition_depth,
            [&](const ExactBoxType& leaf_domain) {
                if (proven.find(leaf_domain) != proven.end()) return true;
                auto evidence = std::invoke(certify_domain, std::as_const(candidate), leaf_domain);
                if (!evidence) return false;
                proven.emplace(leaf_domain, std::move(*evidence));
                return true;
            }, trial.policy);
        if (partition) {
            const auto leaves = partition->subdomains();
            std::vector<NativeParameterLeafCertificate<Evidence>> certificates;
            certificates.reserve(leaves.size());
            for (const auto& leaf_domain: leaves) {
                const auto proof = proven.find(leaf_domain);
                if (proof == proven.end()) {
                    throw std::logic_error("Final native partition leaf has no current certificate");
                }
                certificates.push_back({leaf_domain, std::move(proof->second)});
            }
            return Result{duration, std::move(candidate), std::move(*partition),
                          std::move(certificates), temporal_retries};
        }
        if (!trial.adaptive) {
            throw FlowTimeStepException("Parameter partition cannot certify the prescribed numerical duration");
        }
        const StepSizeType smaller(hlf(duration));
        if (!(smaller > zero_duration) || !(smaller < duration) || smaller < trial.minimum_duration) {
            throw FlowTimeStepException("Parameter partition exhausted the minimum numerical duration");
        }
        duration = smaller;
        ++temporal_retries;
    }
}

} // namespace Ariadne::IntegrationDetail

#endif
