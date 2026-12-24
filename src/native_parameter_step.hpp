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

#include "flow_argument_coordinates.hpp"
#include "function/taylor_function.hpp"
#include "integration/bounder.hpp"
#include "integration/integrator_base.hpp"
#include "integration/parameter_partition.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "integration/validated_integration_step.hpp"
#include "integration/validated_integration_request.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Whether the backend must certify the exact duration or may shorten it.
enum class LocalDurationContract { Exact,
                                   AtMost };

//! \brief Match a numerical result to the chart and duration sent to its backend.
//! \details ValidatedIntegrationStep already guarantees positive duration and
//! consistency of its own structured patches and time partition. This check
//! compares metadata to the caller's numerical chart, not the physical request
//! after external clock/parameter composition. No restriction is imposed on the
//! reach time index or offset, nor on the number of reach or fresh input axes.
//! AtMost permits a shorter positive step. A caller that handles insufficient
//! prescribed duration as FlowTimeStepException must retain that separate check.
//! Metadata mismatch is not a retryable numerical accuracy failure.
inline void validate_local_step_metadata(
    const ValidatedIntegrationStep& local, const StepSizeType& initial_time,
    const StepSizeType& duration, LocalDurationContract contract, bool explicit_time,
    const ExactBoxType& parameters, const char* message) {
    if (local.initial_time() != initial_time ||
        local.has_explicit_time() != explicit_time ||
        !(local.constant_parameter_domain() == parameters) ||
        local.time_step() > duration ||
        (contract == LocalDurationContract::Exact && local.time_step() != duration)) {
        throw std::invalid_argument(message);
    }
}

//! \brief Try a validated coefficient sweep while reserving a separate correction.
//! \details The point's remainder receives only the removed coefficient mass.
//! A covering-scoped correction must not be added to the globally defined
//! point. Test the outward sum against the local budget, but leave the
//! correction separate for subsequent composition and attachment.
//! The default zero correction also serves ordinary rectangular outputs.
inline bool compress_output_model(ValidatedTaylorModelDP& model,
                                  const FloatDP& threshold,
                                  const FloatDP& limit,
                                  const FloatDP& correction = FloatDP(0u, dp)) {
    const FloatDP zero(0u, dp);
    if (!is_finite(correction) || correction < zero)
        throw std::invalid_argument("Invalid scoped output compression correction");
    if (!(threshold > zero)) {
        return false;
    }
    auto trial = model;
    const Sweeper<FloatDP> sweeper = ThresholdSweeper<FloatDP>(dp, threshold);
    trial.sweep(sweeper);
    if (trial.number_of_terms() >= model.number_of_terms() || !is_finite(trial.error().raw())) {
        return false;
    }
    const auto augmented = trial.error() + FloatDPError(correction);
    if (!is_finite(augmented.raw()) || augmented.raw() > limit) {
        return false;
    }
    model = std::move(trial);
    return true;
}

//! \brief Numerical settings for restarting an exhausted completion trial.
//! \details Same-duration restart permits retuning even for a prescribed
//! step. A shorter restart consumes the common temporal retry budget.
template<class Raw>
struct TypedNativeParameterRestartPlan {
    StepSizeType duration;
    std::optional<Raw> maximum_error;
    SizeType candidate_count;
    bool strict_maximum_error;
};

//! \brief Optional, bounded policy at the exhausted completion boundary.
//! \details Called only after a certified covering failed completion and
//! all current proposal slots were exhausted. The old candidates and
//! tentative results are already destroyed. A caller may replace its
//! private producer here and supply its new numerical settings. No plan
//! preserves the existing native temporal retry. A typed terminal failure
//! may propagate. The second argument reports whether the common temporal
//! retry counter permits a shorter restart (the policy still checks the
//! minimum duration). The driver validates every requested restart.
template<class Raw>
struct TypedNativeParameterRestartPolicy {
    SizeType maximum_restarts;
    std::function<std::optional<TypedNativeParameterRestartPlan<Raw>>(const StepSizeType&, bool)> restart;
};

using NativeParameterRestartPlan = TypedNativeParameterRestartPlan<FloatDP>;

//! \brief One numerical request; the partition policy is independent of the method.
//! \details The duration is the requested duration, not a shorter step returned
//! by an adaptive backend. The minimum applies to retries only, so a caller
//! may still request a shorter final step. A prescribed step is never shortened.
template<class Raw>
struct TypedNativeParameterStepTrial {
    StepSizeType requested_duration;
    StepSizeType minimum_duration;
    bool adaptive;
    SizeType maximum_partition_depth;
    ParameterPartitionPolicy policy = DEFAULT_PARAMETER_PARTITION_POLICY;
    // Existing native accuracy limit, in the coordinates and norm of the
    // producer's local certificate. Not an additional splitting tolerance.
    std::optional<Raw> maximum_error = std::nullopt;
    std::optional<SizeType> maximum_temporal_retries = std::nullopt;
    SizeType candidate_count = 1u; //!< Finite ordered native proposal slots per duration.
    bool strict_maximum_error = false; //!< Preserve the native strict error inequality when required.
    const TypedNativeParameterRestartPolicy<Raw>* restart_policy = nullptr; //!< Borrowed for this transaction only.
};

using NativeParameterStepTrial = TypedNativeParameterStepTrial<FloatDP>;

//! \brief Optional assembly primitive for proofs expressed as additive errors.
//! \details Radii refer to the SAME global map per slab and component;
//! the endpoint is an independent branch, not necessarily a slab section.
//! Set-valued proofs and other native evidence need not use this representation.
template<class Raw>
struct TypedNativeParameterErrorEnvelope {
    std::vector<std::vector<Raw>> reach;
    std::vector<Raw> endpoint;
};

// DP alias for the existing erased transaction and legacy callers.
// Concrete numerical evidence and its complete errors remain native.
using NativeParameterErrorEnvelope = TypedNativeParameterErrorEnvelope<FloatDP>;

//! \brief A finite numerical certificate, irrespective of the accuracy target.
//! \details The errors bound the complete local numerical error of the SAME
//! candidate, including all applicable arithmetic and independent branches.
//! The native evidence is retained for assembly, not interpreted by the driver.
//! A value above the budget is still a valid error upper bound. An empty
//! optional instead means the numerical theorem could not establish a bound.
template<class Evidence, class Raw = FloatDP>
struct NativeParameterErrorProof {
    using NativeErrorRaw = Raw;
    Evidence native;
    TypedNativeParameterErrorEnvelope<Raw> errors;
    // Optional arithmetic enclosure of the carried numerical maps, not an
    // acceptance budget. Composite producers may need to certify subsequent
    // native error attachment without charging inherited uncertainty.
    std::optional<TypedNativeParameterErrorEnvelope<Raw>> carried_errors = std::nullopt;
};

enum class NativeParameterProofStatus { Certified, AboveTolerance, Inconclusive };

//! \brief Read-only numerical feedback from the immediately preceding rejected slot.
//! \details A missing feedback value denotes the start of a new duration.
//! An unavailable candidate has generated=false. A root not visited by the
//! covering has no status; an inconclusive root has a status but no errors.
//! The envelope is diagnostic numerical data, never a reusable certificate.
//! No geometry, partition budget or temporal retry policy is exposed.
template<class Raw>
struct TypedNativeProposalFeedback {
    bool generated = false;
    std::optional<NativeParameterProofStatus> root_status;
    std::optional<TypedNativeParameterErrorEnvelope<Raw>> root_errors;
};

using NativeProposalFeedback = TypedNativeProposalFeedback<FloatDP>;

//! \brief Diagnostics for actual leaf proof calls, including rejected trials.
struct NativeParameterProofCounts {
    SizeType above_tolerance = 0u;
    SizeType inconclusive = 0u;
};

//! \brief Validate and compare the reported complete local error radii.
//! \details Invalid evidence is a programming error, not a refinement trigger.
template<class Raw>
bool check_native_parameter_errors(const TypedNativeParameterErrorEnvelope<Raw>& errors,
    const std::type_identity_t<Raw>* limit, bool strict) {
    // FloatDP comparisons return Ariadne::Boolean, whose overloaded
    // logical operators evaluate both operands. A built-in pointer guard
    // must not share a logical expression with a numerical predicate.
    if (limit != nullptr) {
        if (!is_finite(*limit))
            throw std::invalid_argument("Invalid native local error budget");
        if (*limit < Raw(0u, limit->precision()))
            throw std::invalid_argument("Invalid native local error budget");
    }
    if (errors.reach.empty() || errors.endpoint.empty())
        throw std::logic_error("Missing native reach or endpoint radii");
    const auto precision = errors.endpoint.front().precision();
    const Raw zero(0u, precision);
    if (limit != nullptr) {
        if (limit->precision() != precision)
            throw std::invalid_argument("Incompatible native local error budget precision");
    }
    bool accepted = true;
    const auto check = [&](const std::vector<Raw>& radii) {
        if (radii.size() != errors.endpoint.size())
            throw std::logic_error("Incompatible native component radii");
        for (const auto& radius : radii) {
            if (radius.precision() != precision || !is_finite(radius) || radius < zero)
                throw std::logic_error("Invalid certified native radius");
            if (limit != nullptr) {
                if (strict ? radius >= *limit : radius > *limit) accepted = false;
            }
        }
    };
    check(errors.endpoint);
    for (const auto& slab : errors.reach) check(slab);
    return accepted;
}

//! \brief Apply an optional native tolerance using the common validation kernel.
template<class Raw>
bool typed_native_parameter_errors_fit(const TypedNativeParameterErrorEnvelope<Raw>& errors,
    const std::type_identity_t<std::optional<Raw>>& limit, bool strict = false) {
    return check_native_parameter_errors(errors, limit ? &*limit : nullptr, strict);
}

//! \brief Validate evidence without an accuracy limit.
//! \details Do not materialize an empty optional numerical object on this
//! path. The common kernel uses separate control-flow guards because
//! Ariadne logical conjunction does not guarantee short-circuit evaluation.
template<class Raw>
bool typed_native_parameter_errors_fit(const TypedNativeParameterErrorEnvelope<Raw>& errors,
    std::nullopt_t, bool strict = false) {
    return check_native_parameter_errors(errors, nullptr, strict);
}

//! \brief Transitional DP transaction boundary; use the shared typed check.
inline bool native_parameter_errors_fit(const NativeParameterErrorEnvelope& errors,
                                        const std::optional<FloatDP>& limit, bool strict = false) {
    return typed_native_parameter_errors_fit(errors, limit, strict);
}

inline bool native_parameter_errors_fit(const NativeParameterErrorEnvelope& errors,
                                        std::nullopt_t, bool strict = false) {
    return typed_native_parameter_errors_fit(errors, std::nullopt, strict);
}

//! \brief Legacy proof values have already discharged all native tolerances.
//! \details Retain the old contract for numerical evidence that cannot yet
//! expose a complete error envelope. Never infer zero error from its type.
template<class Evidence>
    requires (!requires { typename Evidence::NativeErrorRaw; })
NativeParameterProofStatus native_parameter_proof_status(
    const std::optional<Evidence>& proof, const std::optional<FloatDP>&, bool = false) {
    return proof.has_value() ? NativeParameterProofStatus::Certified : NativeParameterProofStatus::Inconclusive;
}

//! \brief The common driver, not the proof producer, applies the accuracy limit.
template<class Evidence, class Raw>
NativeParameterProofStatus native_parameter_proof_status(
    const std::optional<NativeParameterErrorProof<Evidence, Raw>>& proof,
    const std::type_identity_t<std::optional<Raw>>& limit, bool strict = false) {
    if (!proof.has_value()) return NativeParameterProofStatus::Inconclusive;
    return typed_native_parameter_errors_fit(proof->errors, limit, strict)
        ? NativeParameterProofStatus::Certified : NativeParameterProofStatus::AboveTolerance;
}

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
    NativeParameterProofCounts proof_counts;
};

namespace NativeParameterStepDetail {

//! \brief Whether a native callable can select subsequent proposal slots.
template<class Prepare, class Request, class Raw = FloatDP>
constexpr bool indexed_preparation =
    std::is_invocable_v<Prepare&, const Request&, SizeType, const std::optional<TypedNativeProposalFeedback<Raw>>&> ||
    std::is_invocable_v<Prepare&, const Request&, SizeType>;

//! \brief Invoke a proposal with optional feedback, retaining older contracts.
template<class Prepare, class Request, class Raw = FloatDP>
decltype(auto) prepare_candidate(Prepare& prepare, const Request& request, SizeType proposal_index,
                                 const std::optional<TypedNativeProposalFeedback<Raw>>& previous = std::nullopt) {
    if constexpr (std::is_invocable_v<Prepare&, const Request&, SizeType, const std::optional<TypedNativeProposalFeedback<Raw>>&>) {
        return std::invoke(prepare, request, proposal_index, previous);
    } else if constexpr (std::is_invocable_v<Prepare&, const Request&, SizeType>) {
        return std::invoke(prepare, request, proposal_index);
    } else {
        if (proposal_index != 0u) throw std::logic_error("Single-candidate preparation has no alternative");
        return std::invoke(prepare, request);
    }
}

//! \brief Legacy proofs do not expose a complete numerical envelope.
template<class Evidence>
std::optional<NativeParameterErrorEnvelope> proposal_errors(const std::optional<Evidence>&) {
    return std::nullopt;
}

template<class Evidence, class Raw>
std::optional<TypedNativeParameterErrorEnvelope<Raw>> proposal_errors(
    const std::optional<NativeParameterErrorProof<Evidence, Raw>>& proof) {
    if (!proof) return std::nullopt;
    return proof->errors;
}

//! \brief Accept a definite candidate or explicit numerical inconclusiveness.
template<class Preparation>
struct PreparedCandidate { using Type = Preparation; };

template<class Candidate>
struct PreparedCandidate<std::optional<Candidate>> { using Type = Candidate; };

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
 *  @details Preparation returns a Candidate value with time_step() and
 *  splitting_map() (a shared state patch on chart), or optional<Candidate>.
 *  An indexed preparation callable may expose a finite ordered sequence of
 *  candidate_count proposal slots via (h, proposal_index). An empty optional
 *  means that slot cannot construct a usable global candidate at this h.
 *  For a single-slot preparation it is a duration-wide failure. An
 *  optional third argument supplies numerical feedback from the rejected
 *  preceding slot, or nullopt at the beginning of each duration. No
 *  additional root proof is performed solely to populate feedback.
 *  It must NEVER encode a failed root bound or any leaf-dependent proof
 *  that splitting might discharge. Preparation must not silently shorten h,
 *  assign an unproved remainder, or independently integrate each leaf. A
 *  point polynomial is a function patch, not yet a certified solution. All
 *  domain-dependent numerical rejection conditions (including any required
 *  flow bounding) must be exposed to the leaf proof rather than hidden in a
 *  preceding adaptive solve.
 *
 *  The proof callable takes (const Candidate&, const ExactBoxType&) and returns
 *  std::optional<NativeParameterErrorProof<Evidence>> when a complete local
 *  error envelope can be reported, or the legacy std::optional<Evidence>.
 *  In the first case a value establishes the numerical error bound on the
 *  complete leaf and full time slab(s), regardless of the accuracy target;
 *  the driver applies trial.maximum_error. In the legacy case a value has
 *  already discharged all native numerical tolerances. In both cases
 *  nullopt means inconclusive. Evidence must suffice for global assembly,
 *  including the independent endpoint and all other native obligations. An observation/guard condition on an already
 *  validated flow, or an already uniform error radius, is not that proof.
 *  Preparation and proof exceptions propagate; only explicit inconclusive
 *  numerical results cause refinement or temporal retry. Neither callable owns tree
 *  geometry, temporal adaptation, or accepted history.
 *
 *  For each h the common driver tries the native proposals in order.
 *  For each available candidate the existing ParameterPartition performs
 *  the entire agreed refinement/recombination policy before another proposal.
 *  Only exhaustion of all slots permits h/2. The requested cap is the first
 *  trial, even below the retry floor; the floor constrains subsequent retries.
 *  Do not round the cap to a separate bounder's adaptive duration ladder or
 *  clamp the last halving to the floor. No leaf can be tested without
 *  a candidate. Every candidate starts with the last published partition,
 *  not a failed refinement or stale certificate. No local
 *  numerical substeps or local model materialization.
 *
 *  This is an internal orchestration contract. It does not assume that
 *  existing backend step() methods already implement the preparation/proof
 *  split. A caller must supply genuine pre-acceptance numerical evidence.
 */
template<class Raw, class Prepare, class Certify, class Complete = std::nullptr_t>
auto certify_native_parameter_step(
    const ExactBoxType& chart, const std::optional<ParameterPartition>& inherited,
    const TypedNativeParameterStepTrial<Raw>& trial, Prepare&& prepare, Certify&& certify_domain,
    Complete&& complete = nullptr) {
    using Feedback = TypedNativeProposalFeedback<Raw>;
    using Preparation = decltype(NativeParameterStepDetail::prepare_candidate(
        prepare, std::declval<const StepSizeType&>(), SizeType(0u), std::declval<const std::optional<Feedback>&>()));
    static_assert(!std::is_reference_v<Preparation>);
    using Candidate = typename NativeParameterStepDetail::PreparedCandidate<Preparation>::Type;
    using Proof = std::invoke_result_t<Certify&, const Candidate&, const ExactBoxType&>;
    using Evidence = typename Proof::value_type;
    if constexpr (requires { typename Evidence::NativeErrorRaw; }) {
        static_assert(std::is_same_v<typename Evidence::NativeErrorRaw, Raw>,
            "Numerical proof and trial must have the same native error type");
    } else {
        static_assert(std::is_same_v<Raw, FloatDP>,
            "Non-DP trials require native typed numerical error evidence");
    }
    using Result = CertifiedNativeParameterStep<Candidate, Evidence>;
    const StepSizeType zero_duration(0u);
    if (!(trial.requested_duration > zero_duration) || !(trial.minimum_duration > zero_duration)) {
        throw std::invalid_argument("Native parameter trial requires positive durations");
    }
    if (trial.candidate_count == 0u)
        throw std::invalid_argument("Native numerical trial requires at least one proposal slot");
    if constexpr (!NativeParameterStepDetail::indexed_preparation<Prepare, StepSizeType, Raw>) {
        if (trial.candidate_count != 1u)
            throw std::invalid_argument("Alternative proposals require indexed preparation");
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
    SizeType completion_restarts = 0u;
    NativeParameterProofCounts proof_counts;
    auto maximum_error = trial.maximum_error;
    auto candidate_count = trial.candidate_count;
    auto strict_maximum_error = trial.strict_maximum_error;
    const auto validate_budget = [](const std::optional<Raw>& limit) {
        if (limit.has_value()) {
            if (!is_finite(*limit) || *limit < Raw(0u, limit->precision()))
                throw std::invalid_argument("Invalid native local error budget");
        }
    };
    validate_budget(maximum_error);
    if (trial.restart_policy != nullptr && !trial.restart_policy->restart)
        throw std::invalid_argument("Missing native completion restart operation");
    const auto advance_duration = [&](const StepSizeType& smaller) {
        if (!trial.adaptive || !(smaller > zero_duration) ||
            !(smaller < duration) || smaller < trial.minimum_duration)
            throw std::invalid_argument("Invalid native retry duration");
        if (trial.maximum_temporal_retries && temporal_retries >= *trial.maximum_temporal_retries)
            throw FlowTimeStepException("Native parameter trial exhausted its temporal retry limit");
        duration = smaller;
        ++temporal_retries;
    };
    for (;;) {
        bool prepared_any = false;
        bool completion_rejected = false;
        std::optional<Feedback> previous;
        for (SizeType proposal_index = 0u; proposal_index != candidate_count; ++proposal_index) {
            std::optional<Candidate> prepared(NativeParameterStepDetail::prepare_candidate(
                prepare, std::as_const(duration), proposal_index, previous));
            previous.emplace();
            if (!prepared) continue;
            prepared_any = true;
            previous->generated = true;
            auto& candidate = *prepared;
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
                    const auto status = native_parameter_proof_status(evidence, maximum_error, strict_maximum_error);
                    if (proposal_index + 1u < candidate_count && definitely(leaf_domain == chart)) {
                        previous->root_status = status;
                        previous->root_errors = NativeParameterStepDetail::proposal_errors(evidence);
                    }
                    switch (status) {
                        case NativeParameterProofStatus::Inconclusive:
                            ++proof_counts.inconclusive;
                            return false;
                        case NativeParameterProofStatus::AboveTolerance:
                            ++proof_counts.above_tolerance;
                            return false;
                        case NativeParameterProofStatus::Certified:
                            break;
                        default:
                            throw std::logic_error("Unknown native parameter proof status");
                    }
                    proven.emplace(leaf_domain, std::move(*evidence));
                    return true;
                }, trial.policy);
            if (partition) {
                // Move certificates for the selected covering into the
                // tentative result, leaving all other current proofs in
                // the cache. Evidence need not be copyable.
                const auto collect = [&](const ParameterPartition& covering) {
                    const auto leaves = covering.subdomains();
                    std::vector<NativeParameterLeafCertificate<Evidence>> certificates;
                    certificates.reserve(leaves.size());
                    for (const auto& leaf_domain: leaves) {
                        const auto proof = proven.find(leaf_domain);
                        if (proof == proven.end()) {
                            throw std::logic_error("Final native partition leaf has no current certificate");
                        }
                        certificates.push_back({leaf_domain, std::move(proof->second)});
                        proven.erase(proof);
                    }
                    return certificates;
                };
                auto certificates = collect(*partition);
                Result certified{duration, std::move(candidate), std::move(*partition),
                                 std::move(certificates), temporal_retries, proof_counts};
                if constexpr (!std::is_same_v<std::decay_t<Complete>, std::nullptr_t>) {
                    // Completion may depend on the uniform numerical
                    // radii of the selected covering. Recombination can
                    // increase those radii even though every parent fits
                    // the native tolerance. Only explicit rejection,
                    // never an exception, permits a second completion.
                    if (!std::invoke(complete, std::as_const(certified))) {
                        if (trial.policy == ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION &&
                            certified.certificates.size() < input.subdomains().size()) {
                            // A smaller leaf count can only come from the
                            // all-inherited-leaves-certified coarsening
                            // branch. Restore moved proofs, including
                            // unchanged leaves, and recover the original
                            // geometry with its current certification
                            // marker. No numerical proof is recomputed.
                            for (auto& leaf : certified.certificates) {
                                if (!proven.emplace(leaf.domain, std::move(leaf.evidence)).second)
                                    throw std::logic_error("Duplicate native proof during recombination rollback");
                            }
                            auto original = input.certify(certified.candidate.splitting_map(),
                                trial.maximum_partition_depth,
                                [&](const ExactBoxType& leaf_domain) {
                                    if (proven.find(leaf_domain) == proven.end())
                                        throw std::logic_error("Recombination lost a certified inherited leaf");
                                    return true;
                                }, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY);
                            if (!original)
                                throw std::logic_error("Cannot recover certified inherited geometry");
                            certified.certificates = collect(*original);
                            certified.partition = std::move(*original);
                            // Assemble again from the same immutable
                            // candidate, not from the rejected result.
                            if (std::invoke(complete, std::as_const(certified)))
                                return certified;
                        }
                        completion_rejected = true;
                        continue;
                    }
                }
                return certified;
            }
        }
        // A completion restart is neither another proposal of the old
        // producer nor a refinement of a previously proved leaf. All
        // proposal slots above have left scope; reconstruct from input.
        if (completion_rejected && trial.restart_policy != nullptr) {
            const bool temporal_retry_available = trial.adaptive &&
                (!trial.maximum_temporal_retries || temporal_retries < *trial.maximum_temporal_retries);
            if (const auto plan = trial.restart_policy->restart(duration, temporal_retry_available)) {
                if (completion_restarts >= trial.restart_policy->maximum_restarts)
                    throw FlowTimeStepException("Native parameter trial exhausted its completion restart limit");
                if (!(plan->duration > zero_duration) || plan->duration > duration ||
                    plan->candidate_count == 0u)
                    throw std::invalid_argument("Invalid native completion restart plan");
                if constexpr (!NativeParameterStepDetail::indexed_preparation<Prepare, StepSizeType, Raw>) {
                    if (plan->candidate_count != 1u)
                        throw std::invalid_argument("Alternative proposals require indexed preparation");
                }
                validate_budget(plan->maximum_error);
                if (plan->duration != duration)
                    advance_duration(plan->duration);
                maximum_error = plan->maximum_error;
                candidate_count = plan->candidate_count;
                strict_maximum_error = plan->strict_maximum_error;
                ++completion_restarts;
                continue;
            }
        }
        if (!trial.adaptive) {
            if (!prepared_any) {
                throw FlowTimeStepException("Cannot prepare a global candidate at the prescribed numerical duration");
            }
            if (completion_rejected)
                throw FlowTimeStepException("Certified numerical covering failed prescribed step completion");
            throw FlowTimeStepException("Parameter partition cannot certify the prescribed numerical duration");
        }
        if (trial.maximum_temporal_retries && temporal_retries >= *trial.maximum_temporal_retries) {
            throw FlowTimeStepException("Native parameter trial exhausted its temporal retry limit");
        }
        const StepSizeType smaller(hlf(duration));
        if (!(smaller > zero_duration) || !(smaller < duration) || smaller < trial.minimum_duration) {
            if (!prepared_any) {
                throw FlowTimeStepException("Global candidate preparation exhausted the minimum numerical duration");
            }
            if (completion_rejected)
                throw FlowTimeStepException("Certified numerical covering failed completion at the minimum duration");
            throw FlowTimeStepException("Parameter partition exhausted the minimum numerical duration");
        }
        advance_duration(smaller);
    }
}

//! \brief Cover all final leaves by componentwise maxima, separately per branch.
//! \details The projection belongs to the method, the reduction does not.
//! Only current final-leaf certificates may be passed. No radii from pruned
//! children or rejected candidates may enter this reduction. The caller
//! must have established the numerical budget including assembly roundoff
//! wherever the native contract requires it.
template<class Evidence, class Project>
auto covering_parameter_errors(
    const std::vector<NativeParameterLeafCertificate<Evidence>>& certificates,
    Project&& project) {
    if (certificates.empty()) throw std::logic_error("Missing native covering certificates");
    auto result = std::invoke(project, certificates.front().evidence);
    (void)typed_native_parameter_errors_fit(result, std::nullopt);
    const auto precision = result.endpoint.front().precision();
    for (SizeType i = 1u; i != certificates.size(); ++i) {
        const auto local = std::invoke(project, certificates[i].evidence);
        (void)typed_native_parameter_errors_fit(local, std::nullopt);
        if (local.reach.size() != result.reach.size() || local.endpoint.size() != result.endpoint.size()) {
            throw std::logic_error("Incompatible native covering error shapes");
        }
        if (local.endpoint.front().precision() != precision)
            throw std::logic_error("Incompatible native covering error precision");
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
template<class Raw>
struct TypedNativeParameterStepMaps {
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    ValidatedVectorMultivariateFunctionPatch endpoint;
    StepSizeType initial_time;
    SizeType time_index;
    bool has_explicit_time;
    ExactBoxType constant_parameters;
    StepSizeType time_offset;
    std::any representation = {};
    std::shared_ptr<const SymbolicTaylorFlowStep> symbolic = nullptr;
    std::shared_ptr<const TypedNativeParameterFreshEvidence<Raw>> fresh = nullptr;

    //! \brief Retain the authoritative MP enclosures after common materialization.
    void retain_native_bounds(ValidatedIntegrationStep& step,
        std::pair<FloatMPUpperBox, FloatMPUpperBox> bounds) const
        requires std::is_same_v<Raw, FloatMP> {
        step._native_mp_bounds.emplace(std::move(bounds));
    }

    //! \brief Attach the symbolic source of these materialized maps, if present.
    //! \details Only the common assembly calls this after validating the
    //! ordinary bounds and structured maps. No second materialization.
    void retain_symbolic(ValidatedIntegrationStep& step) const {
        if (symbolic != nullptr) {
            if (symbolic->time_step() != step.time_step() ||
                symbolic->initial_time() != step.initial_time() ||
                symbolic->reach_time_offset() != step.reach_time_offset() ||
                symbolic->has_explicit_time() != step.has_explicit_time() ||
                !definitely(symbolic->constant_parameter_domain() == step.constant_parameter_domain()) ||
                !definitely(symbolic->evolve_model().domain() == step.evolve_model().domain()) ||
                symbolic->reach_models().size() != step.reach_models().size()) {
                throw std::logic_error("Inconsistent assembled symbolic continuation");
            }
            step._symbolic_continuation = symbolic;
        }
    }
};

//! \brief Optional native output sparsification using the existing local allowance.
//! \details This is an offer, never a new acceptance tolerance or retry policy.
template<class Raw>
struct TypedNativeParameterOutputCompression {
    Raw threshold;
    Raw limit;
};

using NativeParameterOutputCompression = TypedNativeParameterOutputCompression<FloatDP>;

//! \brief Compose the shared numerical points on the retained symbolic state.
//! \details The radii are proved only on the carried covering. Compose the
//! globally defined polynomial maps (including their arithmetic errors)
//! first, then attach those radii on the original symbolic chart. Never
//! advertise the fibre-scoped correction as a global rectangular flow.
template<class Model>
struct TypedNativeParameterAdditiveMaps;
using NativeParameterAdditiveMaps =
    TypedNativeParameterAdditiveMaps<ValidatedVectorMultivariateTaylorFunctionModelDP>;

struct PreparedSymbolicComposition {
    static NativeParameterStepMaps assemble(
        const NativeParameterAdditiveMaps& points,
        const NativeParameterErrorEnvelope& correction,
        const SymbolicTaylorState& previous,
        const ValidatedVectorMultivariateFunctionPatch* conditioning,
        const StepSizeType& initial_time, const StepSizeType& duration,
        SizeType native_time_index, bool native_explicit_time,
        const ExactBoxType& native_parameters, const StepSizeType& time_offset,
        std::optional<NativeParameterOutputCompression> output_compression = std::nullopt);

    //! \brief Replace targeted symbolic branches after covering certification.
    //! \details Reuse the original symbolic state, native branch points and
    //! scoped corrections; retain untargeted branches without recomposition.
    static ValidatedIntegrationStep complete_controlled(
        const ValidatedIntegrationStep& tentative,
        const NativeParameterFreshEvidence& fresh,
        const SymbolicTaylorState& previous,
        const ExactBoxType& native_parameters,
        const ValidatedVectorMultivariateFunctionPatch* conditioning,
        CoordinatedAccuracyCandidate& coordinated);

    //! \brief Publish first-order inclusion maps built from the carried polynomial.
    //! \details The global mean-velocity enclosure is already certified on
    //! the accepted leaves. Add inherited uncertainty exactly once and abstract
    //! the fresh velocity axes jointly, keeping time last in each reach branch.
    static NativeParameterStepMaps assemble_first_order(
        const NativeParameterStepMaps& polynomial_maps, const SymbolicTaylorState& previous,
        const StepSizeType& duration);

    //! \brief Select certified symbolic surrogate branches and attach input error once.
    //! \details The surrogate numerical corrections and inherited remainder
    //! are already included. Input approximation error is independent of the
    //! native numerical accuracy budget.
    static NativeParameterStepMaps assemble_selected(
        const SymbolicTaylorFlowStep& reach, const SymbolicTaylorFlowStep& endpoint,
        const Vector<FloatDPError>& reach_intrinsic, const Vector<FloatDPError>& endpoint_intrinsic);

    //! \brief Reconstruct an already certified carried symbolic flow in physical coordinates.
    //! \details Apply the physical generator policy only after the output-space
    //! transformation, retaining the original chart and independent endpoint.
    static SymbolicTaylorFlowStep reconstruct_physical(
        const SymbolicTaylorFlowStep& local, const PreconditionedState& frame);

    //! \brief Temporary joint physical and numerical charts for stationary restoration.
    struct StationaryPreparation {
        SymbolicTaylorState exposed;
        SymbolicTaylorState normalized;
        ExactBoxType numerical_domain;
    };

    //! \brief Prepare the actual composition segments before native generation.
    static StationaryPreparation prepare_stationary_physical(
        const PreconditionedState& frame, const SymbolicTaylorState& original);

    //! \brief Reassemble a joint physical flow with exactly stationary rows.
    //! \details Use shared temporary remainder coordinates for moving and
    //! stationary rows, then abstract them before publishing the carried chart.
    //! An optional physical section replaces the endpoint point before composition.
    //! Its correction is the reach correction in the original numerical frame.
    static SymbolicTaylorFlowStep restore_stationary_physical(
        const SymbolicTaylorFlowStep& local, const PreconditionedState& frame,
        const SymbolicTaylorState& original, const StationaryPreparation& preparation,
        const Vector<Bool>& stationary, const NativeParameterFreshEvidence& fresh,
        const ExactBoxType& native_parameters,
        const ValidatedVectorMultivariateFunctionPatch* conditioning,
        CoordinatedAccuracyCandidate* coordinated = nullptr,
        const ValidatedVectorMultivariateTaylorFunctionModelDP* physical_section_point = nullptr);
};

//! \brief Native Taylor branch with its explicit global argument mapping.
//! \details The provider selects the point and the exact meaning/order of
//! arguments. Its proof must cover every argument value of these maps on
//! the final carried leaves. The point may already include independently
//! validated evaluation/roundoff error, but not the new path correction.
template<class Model>
struct TypedNativeParameterAdditiveBranch {
    Model point;
    Model arguments;
};

using NativeParameterAdditiveBranch =
    TypedNativeParameterAdditiveBranch<ValidatedVectorMultivariateTaylorFunctionModelDP>;

//! \brief Exact interval composition operands of one immutable numerical candidate.
//! \details The point's native chart can differ from the locally restricted
//! budget patch. The argument map retains the actual forward slab and
//! carried chart. Never reconstruct these operands from the composed result.
template<class Model>
struct TypedNativeParameterAdditiveComposition {
    std::vector<TypedNativeParameterAdditiveBranch<Model>> reaches;
    TypedNativeParameterAdditiveBranch<Model> endpoint;
};

using NativeParameterAdditiveComposition =
    TypedNativeParameterAdditiveComposition<ValidatedVectorMultivariateTaylorFunctionModelDP>;

//! \brief Use the production carried-coordinate construction for a native point.
//! \details No new coordinate convention is defined by the additive adapter.
//! The native point may live on a larger auxiliary time chart than the
//! slab actually being certified. Require the precise forward slab for
//! every reach branch, in the point's own time coordinates, and no time
//! interval for the independent endpoint. The original scaling is retained
//! except for exact structural normalization of matching independent axes.
//! A proper forward subinterval never reinterprets the native coefficients.
//! The proof must cover all these physical arguments on the carried leaves.
//! Retain the normalized point and arguments together, with unchanged
//! coefficients and native error; do not normalize the separate local proof.
template<class Native>
TypedNativeParameterAdditiveBranch<Native> native_additive_branch(
    const Native& point,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    const ExactBoxType& parameters, const std::optional<SizeType>& time_index,
    const std::optional<IntervalDomainType>& forward_time,
    const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr) {
    // Validate the precision before joining or evaluating any carried map.
    // These are the concrete native operands of the additive producer.
    const auto check_precision = [&](const ValidatedVectorMultivariateFunctionPatch& patch) {
        const auto* model = dynamic_cast<const Native*>(patch.raw_pointer());
        if (model == nullptr || model->precision() != point.precision())
            throw std::invalid_argument("Incompatible native additive argument precision");
    };
    check_precision(previous);
    if (conditioning != nullptr) check_precision(*conditioning);
    auto argument_domain = point.domain();
    if (time_index.has_value() != forward_time.has_value()) {
        throw std::invalid_argument("Native reach requires an explicit certified time slab");
    }
    if (time_index) {
        if (*time_index >= argument_domain.dimension() ||
            !definitely(subset(*forward_time, argument_domain[*time_index])) ||
            !definitely(forward_time->lower_bound() < forward_time->upper_bound())) {
            throw std::invalid_argument("Invalid native certified time slab");
        }
        argument_domain[*time_index] = *forward_time;
    }
    // Start from the point's FULL chart, not the appended forward slab.
    // structural_flow_coordinate can only reinterpret matching independent
    // axes, so a symmetric-time point is never rescaled to a proper slab.
    auto composition_chart = point.domain();
    const auto arguments = carried_flow_arguments<Native>(
        previous, argument_domain, parameters, time_index, conditioning, &composition_chart);
    check_precision(arguments);
    const auto* native = dynamic_cast<const Native*>(arguments.raw_pointer());
    if (composition_chart == point.domain())
        return {point, *native};
    return {Native(composition_chart, point.models()), *native};
}

//! \brief Global composed branches before attaching any new proof radii.
//! \details All existing arithmetic and carried-map errors are retained.
//! This is an optional adapter for additive Taylor proofs, not a required
//! representation for every numerical method or remainder policy.
template<class Model>
struct TypedNativeParameterAdditiveMaps {
    std::vector<Model> reaches;
    Model endpoint;
};

//! \brief Fresh native point maps and their covering-scoped correction.
//! \details The point maps have ordinary validated arithmetic on their
//! full numerical domain. The correction covers only the carried fibres
//! of the accepted partition; it is NOT a rectangular flow certificate.
//! This private evidence is available to downstream completion, not
//! published as the representation of the accepted step.
template<class Raw>
struct TypedNativeParameterFreshEvidence {
    using Model = VectorScaledFunctionPatch<TaylorModel<ValidatedTag, Raw>>;
    TypedNativeParameterAdditiveMaps<Model> points;
    TypedNativeParameterErrorEnvelope<Raw> correction;
    // The carried symbolic tube always appends time last, which need
    // not be the native point's time argument. Retain the native index
    // when symbolic assembly has the information.
    std::optional<SizeType> symbolic_native_time_index = std::nullopt;
    // Present only when the interval result is assembled from these exact
    // operands. It belongs to this candidate and accepted covering only.
    std::shared_ptr<const TypedNativeParameterAdditiveComposition<Model>> interval_composition = nullptr;
    // Opt in only when the carried operands use these very same native
    // points, possibly on a structurally normalized interval domain.
    std::optional<TypedNativeParameterOutputCompression<Raw>> output_compression = std::nullopt;
};

//! \brief Retain the same fresh proof alongside the assembled carried maps.
//! \details Optional output representations that modify these maps must
//! explicitly establish their own evidence before offering this boundary.
template<class Raw>
TypedNativeParameterStepMaps<Raw> retain_native_fresh_evidence(
    TypedNativeParameterStepMaps<Raw> maps,
    const TypedNativeParameterAdditiveMaps<typename TypedNativeParameterFreshEvidence<Raw>::Model>& points,
    const std::type_identity_t<TypedNativeParameterErrorEnvelope<Raw>>& correction,
    std::optional<SizeType> symbolic_native_time_index = std::nullopt,
    std::type_identity_t<std::shared_ptr<const TypedNativeParameterAdditiveComposition<typename TypedNativeParameterFreshEvidence<Raw>::Model>>> interval_composition = nullptr,
    std::type_identity_t<std::optional<TypedNativeParameterOutputCompression<Raw>>> output_compression = std::nullopt) {
    if (interval_composition && interval_composition->reaches.size() != points.reaches.size())
        throw std::logic_error("Inconsistent native interval composition evidence");
    maps.fresh = std::make_shared<const TypedNativeParameterFreshEvidence<Raw>>(
        TypedNativeParameterFreshEvidence<Raw>{points, correction, symbolic_native_time_index,
            std::move(interval_composition), std::move(output_compression)});
    return maps;
}

//! \brief Compose one global native branch, retaining validated arithmetic.
//! \pre The explicit argument map lies in the native point's domain.
template<class Model>
Model compose_native_parameter_branch(const TypedNativeParameterAdditiveBranch<Model>& branch) {
    if (branch.point.precision() != branch.arguments.precision())
        throw std::invalid_argument("Incompatible native composition operand precision");
    return compose(branch.point, branch.arguments);
}

//! \brief Traverse the exact independent reach and endpoint operands.
//! \details The supplied operation may compose a global point or perform
//! budgeted composition after the covering has been certified. It receives
//! the chronological reach index, or no index for the independent endpoint.
template<class Model, class Compose>
TypedNativeParameterAdditiveMaps<Model> compose_native_additive_branches(
    const std::vector<TypedNativeParameterAdditiveBranch<Model>>& reaches,
    const TypedNativeParameterAdditiveBranch<Model>& endpoint, const Compose& operation) {
    if (reaches.empty()) throw std::invalid_argument("Missing native additive reach branches");
    std::vector<Model> composed;
    composed.reserve(reaches.size());
    for (SizeType i = 0u; i != reaches.size(); ++i)
        composed.push_back(operation(reaches[i], std::optional<SizeType>(i)));
    return {std::move(composed), operation(endpoint, std::optional<SizeType>{})};
}

//! \brief Compose each branch ONCE per candidate, before the leaf proofs.
//! \details No leaf chart is used and no path correction is assumed.
template<class Model>
TypedNativeParameterAdditiveMaps<Model> prepare_native_additive_maps(
    const std::vector<TypedNativeParameterAdditiveBranch<Model>>& reaches,
    const TypedNativeParameterAdditiveBranch<Model>& endpoint) {
    return compose_native_additive_branches(reaches, endpoint,
        [](const TypedNativeParameterAdditiveBranch<Model>& branch, std::optional<SizeType>) {
            return compose_native_parameter_branch(branch);
        });
}

//! \brief Compose the candidate's retained interval operands.
template<class Model>
TypedNativeParameterAdditiveMaps<Model> prepare_native_additive_maps(
    const TypedNativeParameterAdditiveComposition<Model>& composition) {
    return prepare_native_additive_maps(composition.reaches, composition.endpoint);
}

namespace NativeParameterStepDetail {

//! \brief The same outward error addition is used for testing and attachment.
template<class Model, class Raw>
auto augmented_native_error(const Model& model, SizeType component, const Raw& radius) {
    using Error = typename Model::ErrorType;
    const auto& original = model.model(component).error();
    // Reject mixed precision before arithmetic: a radius must be expressed
    // in the actual model's native arithmetic, not implicitly narrowed.
    if (radius.precision() != original.precision() ||
        !is_finite(radius) || radius < Raw(0u, radius.precision())) {
        throw std::logic_error("Invalid native additive radius");
    }
    return original + Error(radius);
}

//! \brief Check every component of every reach slab and independent endpoint.
template<class Model, class Raw, class Visit>
void visit_native_additive_errors(const TypedNativeParameterAdditiveMaps<Model>& maps,
                                  const TypedNativeParameterErrorEnvelope<Raw>& errors, Visit&& visit) {
    if (maps.reaches.empty() || maps.reaches.size() != errors.reach.size() ||
        maps.endpoint.result_size() != errors.endpoint.size() || errors.endpoint.empty()) {
        throw std::logic_error("Incompatible native additive branches");
    }
    for (SizeType slab = 0u; slab != maps.reaches.size(); ++slab) {
        const auto& model = maps.reaches[slab];
        if (model.result_size() != errors.endpoint.size() || model.result_size() != errors.reach[slab].size()) {
            throw std::logic_error("Incompatible native additive reach components");
        }
        for (SizeType j = 0u; j != model.result_size(); ++j) {
            std::invoke(visit, std::optional<SizeType>(slab), j, augmented_native_error(model, j, errors.reach[slab][j]));
        }
    }
    for (SizeType j = 0u; j != maps.endpoint.result_size(); ++j) {
        std::invoke(visit, std::optional<SizeType>{}, j, augmented_native_error(maps.endpoint, j, errors.endpoint[j]));
    }
}

} // namespace NativeParameterStepDetail

//! \brief Report complete augmented local errors without testing a tolerance.
//! \details A nonfinite arithmetic radius is inconclusive; all shape and
//! sign checks are shared with the existing attachment operation. The
//! producer must select the maps corresponding to the actual local budget,
//! not charge inherited uncertainty as newly introduced numerical error.
template<class Model, class Raw>
std::optional<TypedNativeParameterErrorEnvelope<Raw>> typed_native_additive_error_envelope(
    const TypedNativeParameterAdditiveMaps<Model>& maps,
    const TypedNativeParameterErrorEnvelope<Raw>& errors) {
    const auto precision = maps.endpoint.precision();
    const Raw zero(0u, precision);
    TypedNativeParameterErrorEnvelope<Raw> result;
    result.reach.resize(errors.reach.size());
    for (SizeType i = 0u; i != errors.reach.size(); ++i)
        result.reach[i].resize(errors.reach[i].size(), zero);
    result.endpoint.resize(errors.endpoint.size(), zero);
    bool finite = true;
    NativeParameterStepDetail::visit_native_additive_errors(maps, errors,
        [&](std::optional<SizeType> slab, SizeType j, const auto& error) {
            const auto upper = error.raw();
            if (upper.precision() != precision)
                throw std::logic_error("Incompatible native additive branch precision");
            if (!is_finite(upper)) {
                finite = false;
                return;
            }
            // This is the actual decision envelope, not a DP report.
            if (slab) result.reach[*slab][j] = upper;
            else result.endpoint[j] = upper;
        });
    if (!finite) return std::nullopt;
    return result;
}

inline std::optional<NativeParameterErrorEnvelope> native_additive_error_envelope(
    const NativeParameterAdditiveMaps& maps, const NativeParameterErrorEnvelope& errors) {
    return typed_native_additive_error_envelope(maps, errors);
}

//! \brief Check finite augmented errors against a caller-supplied budget.
//! \details The caller chooses whether this budget applies in these
//! coordinates; it is not a new universal tolerance or a replacement for
//! the native numerical theorem. Call before accepting each leaf. Because
//! the same global maps and monotone componentwise addition are used,
//! maxima of accepted radii also satisfy the same budget.
inline bool native_additive_errors_fit(const NativeParameterAdditiveMaps& maps,
                                       const NativeParameterErrorEnvelope& errors,
                                       const FloatDP& limit) {
    if (!is_finite(limit) || limit < FloatDP(0u, dp)) {
        throw std::invalid_argument("Invalid native additive error budget");
    }
    bool accepted = true;
    NativeParameterStepDetail::visit_native_additive_errors(maps, errors,
        [&](std::optional<SizeType>, SizeType, const FloatDPError& error) {
            if (!is_finite(error.raw()) || error.raw() > limit) accepted = false;
        });
    return accepted;
}

//! \brief Optional common compression of global points after covering certification.
//! \details No new numerical proof or budget policy. Reserve the existing
//! covering radii, sweep only the global point copies, and never incorporate
//! inherited carried uncertainty. A no-op or insufficient local allowance
//! is not a numerical rejection and leaves the original candidate unchanged.
//! The caller must compose and attach from these exact new points, check
//! the final bounds and controlled budgets, and retain the original result
//! if optional compression cannot be accepted.
inline std::optional<NativeParameterAdditiveMaps> compress_native_additive_points(
    const NativeParameterAdditiveMaps& points, const NativeParameterErrorEnvelope& correction,
    const FloatDP& threshold, const FloatDP& limit) {
    if (!native_additive_errors_fit(points, correction, limit))
        return std::nullopt;
    auto compressed = points;
    bool changed = false;
    NativeParameterStepDetail::visit_native_additive_errors(points, correction,
        [&](std::optional<SizeType> slab, SizeType j, const FloatDPError&) {
            auto& point = slab ? compressed.reaches[*slab] : compressed.endpoint;
            const auto radius = slab ? correction.reach[*slab][j] : correction.endpoint[j];
            changed = compress_output_model(point.model(j), threshold, limit, radius) || changed;
        });
    if (!changed) return std::nullopt;
    return compressed;
}

//! \brief Attach already proved covering radii to copies of the shared maps.
//! \details No proof, duration selection or partition manipulation occurs
//! here. The exact same arithmetic used by native_additive_errors_fit is
//! used to attach errors; independent endpoint arithmetic is not lost.
template<class Model, class Raw>
TypedNativeParameterStepMaps<Raw> assemble_typed_native_additive_maps(
    const TypedNativeParameterAdditiveMaps<Model>& maps,
    const TypedNativeParameterErrorEnvelope<Raw>& errors,
    const StepSizeType& initial_time, SizeType time_index, bool has_explicit_time,
    const ExactBoxType& constant_parameters, const StepSizeType& time_offset) {
    auto corrected = maps;
    NativeParameterStepDetail::visit_native_additive_errors(maps, errors,
        [&](std::optional<SizeType> slab, SizeType j, const auto& error) {
            if (!is_finite(error.raw())) throw std::logic_error("Nonfinite certified native additive error");
            auto& model = slab ? corrected.reaches[*slab] : corrected.endpoint;
            model.model(j).set_error(error);
        });
    List<ValidatedVectorMultivariateFunctionPatch> reaches;
    for (auto& reach : corrected.reaches) reaches.append(ValidatedVectorMultivariateFunctionPatch(reach));
    return {std::move(reaches), ValidatedVectorMultivariateFunctionPatch(corrected.endpoint),
            initial_time, time_index, has_explicit_time, constant_parameters, time_offset};
}

inline NativeParameterStepMaps assemble_native_additive_maps(
    const NativeParameterAdditiveMaps& maps, const NativeParameterErrorEnvelope& errors,
    const StepSizeType& initial_time, SizeType time_index, bool has_explicit_time,
    const ExactBoxType& constant_parameters, const StepSizeType& time_offset) {
    return assemble_typed_native_additive_maps(maps, errors, initial_time, time_index,
        has_explicit_time, constant_parameters, time_offset);
}

//! \brief Build an optional representation from the exact accepted point proof.
//! \details Sweep the same native points for either remainder policy. Interval
//! operands retain their argument maps; symbolic operands are recomposed
//! with the original symbolic state, never with a materialized interval hull.
//! The covering correction remains separate and scoped to the certified fibres.
inline std::optional<NativeParameterStepMaps> compressed_native_output_maps(
    const ValidatedIntegrationStep& original, const NativeParameterFreshEvidence& fresh,
    const ValidatedIntegrationRequest& numerical, const SymbolicTaylorState* symbolic,
    const ValidatedVectorMultivariateFunctionPatch* conditioning) {
    if (!fresh.output_compression) return std::nullopt;
    if ((original.symbolic_continuation() != nullptr) != (symbolic != nullptr) ||
        fresh.symbolic_native_time_index.has_value() != (symbolic != nullptr) ||
        (symbolic != nullptr && fresh.interval_composition))
        throw std::logic_error("Inconsistent native compression representation");
    const auto& policy = *fresh.output_compression;
    auto points = compress_native_additive_points(fresh.points, fresh.correction, policy.threshold, policy.limit);
    if (!points) return std::nullopt;
    const auto finite_and_bounded = [&](const auto& patch) {
        const auto box = cast_exact_box(UpperBoxType(patch.range()));
        return box.is_bounded() && (!numerical.has_bounding_box() ||
            definitely(subset(box, cast_exact_box(numerical.bounding_box()))));
    };
    // These are only conservative range checks on arithmetic maps with
    // attached radii, not a certificate beyond the accepted carried fibres.
    auto local = assemble_native_additive_maps(*points, fresh.correction,
        original.initial_time(), original.reach_time_index().value(), original.has_explicit_time(),
        original.constant_parameter_domain(), original.reach_time_offset());
    for (const auto& reach : local.reaches)
        if (!finite_and_bounded(reach)) return std::nullopt;
    if (!finite_and_bounded(local.endpoint)) return std::nullopt;
    if (symbolic != nullptr) {
        auto maps = PreparedSymbolicComposition::assemble(*points, fresh.correction, *symbolic,
            conditioning, original.initial_time(), original.time_step(), *fresh.symbolic_native_time_index,
            numerical.has_explicit_time(), numerical.constant_parameter_domain(), original.reach_time_offset());
        for (const auto& reach : maps.reaches)
            if (!finite_and_bounded(reach)) return std::nullopt;
        if (!finite_and_bounded(maps.endpoint)) return std::nullopt;
        return maps;
    }
    std::shared_ptr<const NativeParameterAdditiveComposition> operands;
    if (fresh.interval_composition) {
        using Native = ValidatedVectorMultivariateTaylorFunctionModelDP;
        const auto rebind = [](const NativeParameterAdditiveBranch& branch, const Native& point) {
            if (branch.point.argument_size() != point.argument_size() ||
                branch.point.result_size() != point.result_size())
                throw std::logic_error("Incompatible compressed native operand");
            return NativeParameterAdditiveBranch{Native(branch.point.domain(), point.models()), branch.arguments};
        };
        const auto& source = *fresh.interval_composition;
        if (source.reaches.size() != points->reaches.size())
            throw std::logic_error("Inconsistent compressed native reach operands");
        std::vector<NativeParameterAdditiveBranch> reaches;
        reaches.reserve(source.reaches.size());
        for (SizeType i = 0u; i != source.reaches.size(); ++i)
            reaches.push_back(rebind(source.reaches[i], points->reaches[i]));
        operands = std::make_shared<const NativeParameterAdditiveComposition>(
            NativeParameterAdditiveComposition{std::move(reaches), rebind(source.endpoint, points->endpoint)});
    }
    auto maps = operands
        ? assemble_native_additive_maps(prepare_native_additive_maps(*operands), fresh.correction,
            original.initial_time(), original.reach_time_index().value(), original.has_explicit_time(),
            original.constant_parameter_domain(), original.reach_time_offset())
        : std::move(local);
    for (const auto& reach : maps.reaches)
        if (!finite_and_bounded(reach)) return std::nullopt;
    if (!finite_and_bounded(maps.endpoint)) return std::nullopt;
    return retain_native_fresh_evidence(std::move(maps), *points, fresh.correction,
        std::nullopt, std::move(operands));
}

//! \brief Complete numerical result and its associated accepted geometry.
//! \details Still private trial data, not accepted continuation history.
//! Keeping these together prevents a failed assembly from publishing a
//! partition. Production dispatch must commit both along with its other
//! continuation metadata only after all numerical checks succeed.
template<class Raw>
struct TypedCompletedNativeParameterStep {
    ValidatedIntegrationStep step;
    ParameterPartition partition;
    SizeType temporal_retries;
    NativeParameterProofCounts proof_counts;
    std::shared_ptr<const TypedNativeParameterFreshEvidence<Raw>> fresh = nullptr;
};

using CompletedNativeParameterStep = TypedCompletedNativeParameterStep<FloatDP>;

//! \brief Read a map range without narrowing its numerical precision.
//! \details The legacy DP interface supports arbitrary validated patches;
//! the native MP path currently requires its concrete Taylor representation.
template<class Raw>
auto native_step_map_range(const ValidatedVectorMultivariateFunctionPatch& map) {
    if constexpr (std::is_same_v<Raw, FloatDP>) {
        return std::pair{UpperBoxType(map.range()), dp};
    } else {
        static_assert(std::is_same_v<Raw, FloatMP>);
        using NativeStepRangeModel = typename TypedNativeParameterFreshEvidence<Raw>::Model;
        const auto* native = dynamic_cast<const NativeStepRangeModel*>(map.raw_pointer());
        if (native == nullptr)
            throw std::invalid_argument("Native MP step requires its concrete map representation");
        const auto precision = native->precision();
        auto enclosure = native->range();
        for (SizeType i = 0u; i != enclosure.dimension(); ++i) {
            const auto lower = enclosure[i].lower_bound().raw();
            const auto upper = enclosure[i].upper_bound().raw();
            if (lower.precision() != precision || upper.precision() != precision || !(lower <= upper))
                throw std::logic_error("Invalid native step range enclosure");
        }
        return std::pair{std::move(enclosure), precision};
    }
}

//! \brief Aggregate the tube and endpoint independently in native arithmetic.
//! \details Start with an already allocated native box and use scalar hulls:
//! the generic box hull can otherwise introduce default MP characteristics.
template<class Raw>
auto native_step_map_bounds(const TypedNativeParameterStepMaps<Raw>& maps) {
    if (maps.reaches.empty()) throw std::logic_error("Missing native reach maps");
    auto [endpoint, precision] = native_step_map_range<Raw>(maps.endpoint);
    auto [tube, first_precision] = native_step_map_range<Raw>(maps.reaches[0u]);
    if (first_precision != precision || tube.dimension() != endpoint.dimension())
        throw std::invalid_argument("Incompatible native reach and endpoint characteristics");
    for (SizeType slab = 1u; slab != maps.reaches.size(); ++slab) {
        const auto [box, slab_precision] = native_step_map_range<Raw>(maps.reaches[slab]);
        if (slab_precision != precision || box.dimension() != tube.dimension())
            throw std::invalid_argument("Incompatible native reach slab characteristics");
        for (SizeType i = 0u; i != tube.dimension(); ++i)
            tube[i] = hull(tube[i], box[i]);
    }
    return std::pair{std::move(tube), std::move(endpoint)};
}

//! \brief Build validated structured bounds from completed native maps.
//! \details Aggregate first at native precision. Construct the existing DP
//! box API only as an explicit outward compatibility view, not a budget.
template<class Raw>
ValidatedIntegrationStep materialize_native_step_maps(
    const StepSizeType& duration, TypedNativeParameterStepMaps<Raw>& maps) {
    auto bounds = native_step_map_bounds(maps);
    const UpperBoxType tube_view(bounds.first), endpoint_view(bounds.second);
    ValidatedIntegrationStep step(duration, tube_view, endpoint_view,
        std::move(maps.representation), std::move(maps.reaches), std::move(maps.endpoint),
        maps.initial_time, maps.time_index, maps.has_explicit_time,
        std::move(maps.constant_parameters), maps.time_offset);
    if constexpr (std::is_same_v<Raw, FloatMP>) {
        maps.retain_native_bounds(step, std::move(bounds));
    }
    maps.retain_symbolic(step);
    return step;
}

//! \brief Assemble the covering proof through one method-independent boundary.
//! \param assemble Construct global reach/endpoint maps from the immutable
//! candidate and its final certificates, without choosing another duration
//! or refining the partition. All required domain-sensitive rejection
//! conditions must already have been evaluated by the proof stage.
//! \details The common layer checks certificate association, constructs
//! physical bounds and validates time coverage and carried chart provenance.
//! Native algebra/representation work remains in the supplied primitive.
//! An exception aborts the transaction, not a partial step publication.
template<class Raw = FloatDP, class Candidate, class Evidence, class Assemble>
TypedCompletedNativeParameterStep<Raw> assemble_certified_native_step(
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
    auto step = materialize_native_step_maps(certified.duration, maps);
    const auto& chart = certified.partition.domain();
    (void)step.endpoint_added_parameter_domain(chart);
    for (SizeType i = 0u; i != step.reach_models().size(); ++i) {
        (void)step.reach_added_parameter_domain(i, chart);
    }
    return {std::move(step), certified.partition, certified.temporal_retries, certified.proof_counts,
        std::move(maps.fresh)};
}

//! \brief Uniform numerical transaction with optional downstream completion.
//! \details Assembly runs once per complete covering. Completion may
//! inspect or finish the tentative step, returning false for a downstream
//! numerical rejection. A rejected coarsened covering may be followed by
//! one assembly of the original certified leaves of the SAME candidate.
//! Completion must rebuild attempt-local evidence for each invocation;
//! neither invocation may publish accepted history. Exceptions remain
//! errors, never splitting triggers. Only the existing driver owns
//! alternatives, duration and geometry.
template<class Raw, class Prepare, class Certify, class Assemble, class Complete = std::nullptr_t>
TypedCompletedNativeParameterStep<Raw> certify_and_assemble_native_step(
    const ExactBoxType& chart, const std::optional<ParameterPartition>& inherited,
    const TypedNativeParameterStepTrial<Raw>& trial, Prepare&& prepare, Certify&& certify_domain,
    Assemble&& assemble, Complete&& complete = nullptr) {
    std::optional<TypedCompletedNativeParameterStep<Raw>> completed;
    const auto finish = [&](const auto& certified) {
        auto tentative = assemble_certified_native_step<Raw>(certified, assemble);
        if constexpr (!std::is_same_v<std::decay_t<Complete>, std::nullptr_t>) {
            if (!std::invoke(complete, tentative)) return false;
        }
        completed.emplace(std::move(tentative));
        return true;
    };
    (void)certify_native_parameter_step(chart, inherited, trial,
        std::forward<Prepare>(prepare), std::forward<Certify>(certify_domain), finish);
    if (!completed) throw std::logic_error("Missing completed numerical step");
    return std::move(*completed);
}

} // namespace Ariadne::IntegrationDetail

namespace Ariadne {

template<class Raw, class Prepare, class Certify, class Assemble>
ValidatedIntegrationStep IntegratorBase::_certify_native_function(
    const ValidatedIntegrationRequest& request, const ExactBoxType& chart,
    const StepSizeType& minimum_duration, Prepare&& prepare, Certify&& certify,
    Assemble&& assemble, std::type_identity_t<std::optional<Raw>> native_limit,
    std::optional<SizeType> maximum_temporal_retries, SizeType candidate_count, bool strict_maximum_error,
    const std::function<bool(ValidatedIntegrationStep&)>& complete,
    const std::optional<ParameterPartition>* inherited_geometry,
    const ValidatedIntegrationRequest* result_request,
    const std::type_identity_t<std::function<bool(ValidatedIntegrationStep&, const IntegrationDetail::TypedNativeParameterFreshEvidence<Raw>&)>>& complete_fresh,
    const std::type_identity_t<IntegrationDetail::TypedNativeParameterRestartPolicy<Raw>>* restart_policy) const {
    if (complete && complete_fresh)
        throw std::invalid_argument("Numerical transaction requires one completion operation");
    // All ordinary numerical configuration remains in the producer's
    // request and candidate construction. This layer knows only the
    // requested duration, chart, proof operation and covering assembly.
    const auto prepare_fixed = [&](const StepSizeType& duration, SizeType proposal_index,
                                   const std::optional<IntegrationDetail::TypedNativeProposalFeedback<Raw>>& previous) {
        auto fixed = request;
        fixed._time_step = duration;
        fixed._maximum_step = false;
        fixed._inherited_parameter_partition.reset();
        fixed.validate();
        return IntegrationDetail::NativeParameterStepDetail::prepare_candidate(
            prepare, std::as_const(fixed), proposal_index, previous);
    };
    auto maximum_error = native_limit;
    if (!maximum_error.has_value()) {
        if (const auto settings = local_accuracy_settings()) {
            if (settings->step_maximum_error.has_value()) {
                if constexpr (std::is_same_v<Raw, FloatDP>) {
                    maximum_error = FloatDP(*settings->step_maximum_error, dp);
                } else {
                    throw std::invalid_argument("Native MP transaction requires its configured native tolerance");
                }
            }
        }
    }
    const IntegrationDetail::TypedNativeParameterStepTrial<Raw> trial{
        request.time_step(), minimum_duration, request.step_size_is_maximum(),
        _numerical_partition_depth, _numerical_partition_policy, maximum_error, maximum_temporal_retries,
        candidate_count, strict_maximum_error, restart_policy};
    const auto& output = result_request != nullptr ? *result_request : request;
    const auto finish = [&](IntegrationDetail::TypedCompletedNativeParameterStep<Raw>& tentative) {
        IntegrationDetail::validate_local_step_metadata(
            tentative.step, output.initial_time(), request.time_step(),
            request.step_size_is_maximum() ? IntegrationDetail::LocalDurationContract::AtMost
                                         : IntegrationDetail::LocalDurationContract::Exact,
            output.has_explicit_time(), output.constant_parameter_domain(),
            "Native numerical proof returned incompatible request metadata");
        if (tentative.step.template native_evolve<Raw>().dimension() != request.initial().dimension() ||
            !definitely(tentative.partition.domain() == chart)) {
            throw std::logic_error("Native numerical proof returned an incompatible carried result");
        }
        const auto suffix = tentative.step.endpoint_added_parameter_domain(chart);
        tentative.step._parameter_partition = tentative.partition.lift_independent_suffix(suffix);
        if (complete || complete_fresh) {
            const auto duration = tentative.step.time_step();
            // Completion may replace the representation, not its native
            // arithmetic. Preserve the selected MP bit count as well as Raw.
            const auto original_precision = [&]() {
                if constexpr (std::is_same_v<Raw, FloatMP>) {
                    const auto& endpoint = tentative.step.template native_evolve<Raw>();
                    return endpoint.dimension() != 0u
                        ? std::optional<MultiplePrecision>(endpoint[0u].lower_bound().raw().precision())
                        : std::nullopt;
                } else {
                    return std::optional<MultiplePrecision>{};
                }
            }();
            if (complete_fresh) {
                if (!tentative.fresh)
                    throw std::invalid_argument("Numerical output does not provide scoped fresh evidence");
                if (!complete_fresh(tentative.step, *tentative.fresh)) return false;
            } else if (!complete(tentative.step)) return false;
            if constexpr (std::is_same_v<Raw, FloatMP>) {
                const auto& endpoint = tentative.step.template native_evolve<Raw>();
                const auto& tube = tentative.step.template native_reach<Raw>();
                if (endpoint.dimension() != request.initial().dimension() ||
                    tube.dimension() != endpoint.dimension())
                    throw std::logic_error("Completion changed the native state dimension");
                if (original_precision.has_value()) {
                    for (SizeType i = 0u; i != endpoint.dimension(); ++i) {
                        if (endpoint[i].lower_bound().raw().precision() != *original_precision ||
                            endpoint[i].upper_bound().raw().precision() != *original_precision ||
                            tube[i].lower_bound().raw().precision() != *original_precision ||
                            tube[i].upper_bound().raw().precision() != *original_precision)
                            throw std::logic_error("Completion changed the native precision");
                    }
                }
            }
            // Completion can replace the result representation (e.g. after
            // changing physical coordinates), but cannot silently replace
            // the original chart, duration or independent endpoint suffix.
            if (tentative.step.time_step() != duration ||
                !definitely(tentative.step.endpoint_added_parameter_domain(chart) == suffix)) {
                throw std::logic_error("Completion changed the certified duration or endpoint chart");
            }
            for (SizeType i = 0u; i != tentative.step.reach_models().size(); ++i)
                (void)tentative.step.reach_added_parameter_domain(i, chart);
            tentative.step._parameter_partition = tentative.partition.lift_independent_suffix(suffix);
        }
        return true;
    };
    const auto& inherited = inherited_geometry != nullptr ? *inherited_geometry : request.inherited_parameter_partition();
    auto completed = IntegrationDetail::certify_and_assemble_native_step(
        chart, inherited, trial, prepare_fixed,
        std::forward<Certify>(certify), std::forward<Assemble>(assemble), finish);
    return std::move(completed.step);
}

} // namespace Ariadne

#endif
