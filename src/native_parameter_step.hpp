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

#include <any>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "integration/bounder.hpp"
#include "integration/parameter_partition.hpp"
#include "integration/validated_integration_step.hpp"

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

//! \brief Optional assembly primitive for proofs expressed as additive errors.
//! \details Radii refer to the SAME global map per slab and component;
//! the endpoint is an independent branch, not necessarily a slab section.
//! Set-valued proofs and other native evidence need not use this representation.
struct NativeParameterErrorEnvelope {
    std::vector<std::vector<FloatDP>> reach;
    std::vector<FloatDP> endpoint;
};

//! \brief Cover all final leaves by componentwise maxima, separately per branch.
//! \details The projection belongs to the method, the reduction does not.
//! Only current final-leaf certificates may be passed. No radii from pruned
//! children or rejected candidates may enter this reduction. The caller
//! must have established the numerical budget including assembly roundoff
//! wherever the native contract requires it.
template<class Evidence, class Project>
NativeParameterErrorEnvelope covering_parameter_errors(
    const std::vector<NativeParameterLeafCertificate<Evidence>>& certificates,
    Project&& project) {
    if (certificates.empty()) throw std::logic_error("Missing native covering certificates");
    const auto validate = [](const NativeParameterErrorEnvelope& value) {
        if (value.reach.empty() || value.endpoint.empty()) {
            throw std::logic_error("Missing native reach or endpoint radii");
        }
        const auto check = [&](const std::vector<FloatDP>& radii) {
            if (radii.size() != value.endpoint.size()) {
                throw std::logic_error("Incompatible native component radii");
            }
            for (const auto& radius : radii) {
                if (!is_finite(radius) || radius < FloatDP(0u, dp)) {
                    throw std::logic_error("Invalid certified native radius");
                }
            }
        };
        check(value.endpoint);
        for (const auto& slab : value.reach) check(slab);
    };
    auto result = std::invoke(project, certificates.front().evidence);
    validate(result);
    for (SizeType i = 1u; i != certificates.size(); ++i) {
        const auto local = std::invoke(project, certificates[i].evidence);
        validate(local);
        if (local.reach.size() != result.reach.size() || local.endpoint.size() != result.endpoint.size()) {
            throw std::logic_error("Incompatible native covering error shapes");
        }
        for (SizeType j = 0u; j != result.endpoint.size(); ++j) {
            result.endpoint[j] = max(result.endpoint[j], local.endpoint[j]);
            for (SizeType slab = 0u; slab != result.reach.size(); ++slab) {
                result.reach[slab][j] = max(result.reach[slab][j], local.reach[slab][j]);
            }
        }
    }
    return result;
}

//! \brief Global certified maps supplied by the method's assembly primitive.
//! \details Each branch preserves the original carried chart as a prefix
//! after removing numerical time. Independent newly introduced coordinates
//! may differ across reach slabs and endpoint (e.g. inclusions). Their
//! entire ranges must be covered by the native proof on every leaf.
//! The provider attaches its own certified evidence, not a local map;
//! no common assumption about SERIES, posterior errors or input surrogates.
struct NativeParameterStepMaps {
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    ValidatedVectorMultivariateFunctionPatch endpoint;
    StepSizeType initial_time;
    SizeType time_index;
    bool has_explicit_time;
    ExactBoxType constant_parameters;
    StepSizeType time_offset;
    std::any representation = {};
};

//! \brief Complete numerical result and its associated accepted geometry.
//! \details Still private trial data, not accepted continuation history.
//! Keeping these together prevents a failed assembly from publishing a
//! partition. Production dispatch must commit both along with its other
//! continuation metadata only after all numerical checks succeed.
struct CompletedNativeParameterStep {
    ValidatedIntegrationStep step;
    ParameterPartition partition;
    SizeType temporal_retries;
};

//! \brief Assemble the covering proof through one method-independent boundary.
//! \param assemble Construct global reach/endpoint maps from the immutable
//! candidate and its final certificates, without choosing another duration
//! or refining the partition. All required domain-sensitive rejection
//! conditions must already have been evaluated by the proof stage.
//! \details The common layer checks certificate association, constructs
//! physical bounds and validates time coverage and carried chart provenance.
//! Native algebra/representation work remains in the supplied primitive.
//! An exception aborts the transaction, not a partial step publication.
template<class Candidate, class Evidence, class Assemble>
CompletedNativeParameterStep assemble_certified_native_step(
    const CertifiedNativeParameterStep<Candidate, Evidence>& certified,
    Assemble&& assemble) {
    const auto leaves = certified.partition.subdomains();
    if (leaves.empty() || leaves.size() != certified.certificates.size() ||
        certified.candidate.time_step() != certified.duration ||
        !definitely(certified.candidate.splitting_map().domain() == certified.partition.domain())) {
        throw std::logic_error("Incompatible native covering certificate");
    }
    for (SizeType i = 0u; i != leaves.size(); ++i) {
        if (!definitely(leaves[i] == certified.certificates[i].domain)) {
            throw std::logic_error("Native certificate does not match final leaf");
        }
    }
    auto maps = std::invoke(assemble, certified.candidate, certified.certificates);
    if (maps.reaches.empty()) throw std::logic_error("Missing native reach maps");
    std::optional<UpperBoxType> tube;
    for (const auto& reach : maps.reaches) {
        const UpperBoxType box(reach.range());
        tube = tube ? hull(*tube, box) : box;
    }
    const UpperBoxType endpoint_box(maps.endpoint.range());
    ValidatedIntegrationStep step(certified.duration, *tube, endpoint_box,
        std::move(maps.representation), std::move(maps.reaches), std::move(maps.endpoint),
        maps.initial_time, maps.time_index, maps.has_explicit_time,
        std::move(maps.constant_parameters), maps.time_offset);
    const auto& chart = certified.partition.domain();
    (void)step.endpoint_added_parameter_domain(chart);
    for (SizeType i = 0u; i != step.reach_models().size(); ++i) {
        (void)step.reach_added_parameter_domain(i, chart);
    }
    return {std::move(step), certified.partition, certified.temporal_retries};
}

//! \brief Uniform three-stage transaction: prepare, prove, assemble.
//! \details No method tag, concrete integrator type or common error theorem.
//! Only the existing driver controls duration and geometry; assembly is
//! invoked once, after a complete covering proof. No public dispatch yet.
template<class Prepare, class Certify, class Assemble>
CompletedNativeParameterStep certify_and_assemble_native_step(
    const ExactBoxType& chart, const std::optional<ParameterPartition>& inherited,
    const NativeParameterStepTrial& trial, Prepare&& prepare, Certify&& certify_domain,
    Assemble&& assemble) {
    const auto certified = certify_native_parameter_step(chart, inherited, trial,
        std::forward<Prepare>(prepare), std::forward<Certify>(certify_domain));
    return assemble_certified_native_step(certified, std::forward<Assemble>(assemble));
}

} // namespace Ariadne::IntegrationDetail

#endif
