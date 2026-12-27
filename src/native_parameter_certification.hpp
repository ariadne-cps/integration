/***************************************************************************
 *            src/native_parameter_certification.hpp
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

/** @file src/native_parameter_certification.hpp
 *  @brief Common numerical proof, covering, proposal and retry transaction.
 */
#ifndef ARIADNE_NATIVE_PARAMETER_CERTIFICATION_HPP
#define ARIADNE_NATIVE_PARAMETER_CERTIFICATION_HPP

#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "function/taylor_function.hpp"
#include "integration/integrator_interface.hpp"
#include "integration/parameter_partition.hpp"

namespace Ariadne::IntegrationDetail {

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
//! may propagate. The second argument reports whether any strictly shorter
//! restart is allowed by the common retry budget and exact minimum duration.
//! The policy chooses its duration (not necessarily half); the driver
//! validates every requested restart. Same-duration retuning remains legal.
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
    std::optional<typename Raw::PrecisionType> selected_precision = std::nullopt; //!< Independent of the optional accuracy budget.
    bool dp_relative_time_axis = false; //!< Numerical maps use an exact binary64 elapsed-time chart.
};

using NativeParameterStepTrial = TypedNativeParameterStepTrial<FloatDP>;

//! \brief Greatest binary64-representable elapsed duration not exceeding an exact cap.
//! \details The function domain is DP even for an MP numerical model.
//! This is an explicit choice of proposal duration before generation,
//! never a rounding of a certified step, physical clock or MP evidence.
inline StepSizeType dp_relative_duration_cap(const StepSizeType& cap) {
    return StepSizeType(FloatDP(cap, FloatDP::ROUND_DOWNWARD, dp));
}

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

//! \brief Try a cheaper sufficient certificate before a stronger certificate
//! on the same candidate and observation, using the complete local budget.
//! \details An above-budget preferred proof is still valid evidence. Do not
//! split, reduce time, or discard that evidence merely because the stronger
//! certificate was inconclusive. The transaction still owns final acceptance.
template<class Proof, class Raw, class Fallback>
std::optional<Proof> prefer_native_parameter_proof(std::optional<Proof> preferred,
    Fallback&& fallback, const std::optional<Raw>& limit, bool strict) {
    if (native_parameter_proof_status(preferred, limit, strict) == NativeParameterProofStatus::Certified)
        return preferred;
    auto alternative = std::invoke(std::forward<Fallback>(fallback));
    if (alternative) return alternative;
    return preferred;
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

//! \brief Forward the active transaction budget to certificate selection
//! when supported, retaining the existing two-argument proof contract.
template<class Certify, class Candidate, class Raw>
decltype(auto) certify_candidate(Certify& certify, const Candidate& candidate,
    const ExactBoxType& domain, const std::optional<Raw>& limit, bool strict) {
    if constexpr (std::is_invocable_v<Certify&, const Candidate&, const ExactBoxType&,
                                       const std::optional<Raw>&, bool>)
        return std::invoke(certify, candidate, domain, limit, strict);
    else
        return std::invoke(certify, candidate, domain);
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
    using Proof = decltype(NativeParameterStepDetail::certify_candidate(
        certify_domain, std::declval<const Candidate&>(), std::declval<const ExactBoxType&>(),
        std::declval<const std::optional<Raw>&>(), false));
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
    if (!is_finite(trial.requested_duration) || !is_finite(trial.minimum_duration) ||
        !(trial.requested_duration > zero_duration) || !(trial.minimum_duration > zero_duration)) {
        throw std::invalid_argument("Native parameter trial requires finite positive durations");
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

    const auto chart_duration = [&](const StepSizeType& cap) -> StepSizeType {
        return trial.dp_relative_time_axis ? dp_relative_duration_cap(cap) : cap;
    };
    auto duration = chart_duration(trial.requested_duration);
    if (!(duration > zero_duration) || (!trial.adaptive && duration != trial.requested_duration))
        throw FlowTimeStepException("Requested duration has no exact DP relative-time chart");
    SizeType temporal_retries = 0u;
    SizeType completion_restarts = 0u;
    NativeParameterProofCounts proof_counts;
    auto maximum_error = trial.maximum_error;
    auto candidate_count = trial.candidate_count;
    auto strict_maximum_error = trial.strict_maximum_error;
    // Select the actual arithmetic before any candidate is generated.
    // The local budget may be absent, changed or removed; the selected
    // precision is not a retuning parameter.
    auto transaction_precision = trial.selected_precision;
    const auto validate_budget = [&](const std::optional<Raw>& limit) {
        if (limit.has_value()) {
            if (!is_finite(*limit) || *limit < Raw(0u, limit->precision()))
                throw std::invalid_argument("Invalid native local error budget");
            if (transaction_precision && *transaction_precision != limit->precision())
                throw std::invalid_argument("Native budget disagrees with transaction precision");
            transaction_precision = limit->precision();
        }
    };
    validate_budget(maximum_error);
    if constexpr (std::is_same_v<Raw, FloatMP>) {
        if (!transaction_precision)
            throw std::invalid_argument("Native MP trial requires selected precision before generation");
    }
    if (trial.restart_policy != nullptr && !trial.restart_policy->restart)
        throw std::invalid_argument("Missing native completion restart operation");
    const auto temporal_budget_available = [&] {
        return !trial.maximum_temporal_retries || temporal_retries < *trial.maximum_temporal_retries;
    };
    const auto valid_shorter_duration = [&](const StepSizeType& smaller) {
        return trial.adaptive && is_finite(smaller) && smaller > zero_duration &&
            smaller < duration && smaller >= trial.minimum_duration;
    };
    const auto chart_retry_available = [&] {
        if (!trial.adaptive || !temporal_budget_available() || !(duration > trial.minimum_duration))
            return false;
        if (!trial.dp_relative_time_axis) return true;
        const FloatDP first(FloatDP(trial.minimum_duration, FloatDP::ROUND_UPWARD, dp));
        if (!is_finite(first)) return false;
        return static_cast<bool>(StepSizeType(first) < duration);
    };
    const auto advance_duration = [&](const StepSizeType& smaller) {
        if (!valid_shorter_duration(smaller))
            throw std::invalid_argument("Invalid native retry duration");
        if (!temporal_budget_available())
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
            if constexpr (std::is_same_v<Raw, FloatMP>) {
                // Splitting scores and carried-state observations also use
                // the selected precision, before any leaf proof or feedback.
                using Native = ValidatedVectorMultivariateTaylorFunctionModelMP;
                const auto* mapping = dynamic_cast<const Native*>(candidate.splitting_map().raw_pointer());
                if (mapping == nullptr || mapping->precision() != *transaction_precision)
                    throw std::logic_error("Native candidate changed transaction precision");
            }
            // Keep only successful proof data, without cloning/restricting the
            // global candidate. Lookup of final leaves is logarithmic in the
            // number of successful proofs, including possible pruned children.
            std::map<ExactBoxType, Evidence, NativeParameterStepDetail::BoxLess> proven;
            auto partition = input.certify(candidate.splitting_map(), trial.maximum_partition_depth,
                [&](const ExactBoxType& leaf_domain) {
                    if (proven.find(leaf_domain) != proven.end()) return true;
                    auto evidence = NativeParameterStepDetail::certify_candidate(
                        certify_domain, std::as_const(candidate), leaf_domain, maximum_error, strict_maximum_error);
                    const auto status = native_parameter_proof_status(evidence, maximum_error, strict_maximum_error);
                    if constexpr (requires { typename Evidence::NativeErrorRaw; }) {
                        if (evidence) {
                            // The status check has already validated the complete
                            // local envelope, including its nonempty endpoint.
                            const auto precision = evidence->errors.endpoint.front().precision();
                            if (transaction_precision && *transaction_precision != precision)
                                throw std::logic_error("Native proof changed transaction precision");
                            transaction_precision = precision;
                            if (evidence->carried_errors) {
                                (void)typed_native_parameter_errors_fit(*evidence->carried_errors, std::nullopt);
                                if (evidence->carried_errors->endpoint.front().precision() != precision)
                                    throw std::logic_error("Incompatible native carried error precision");
                            }
                        }
                    }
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
            // A policy may choose any shorter exact duration, so availability
            // is not restricted to the default halving ladder.
            const bool temporal_retry_available = chart_retry_available();
            if (const auto plan = trial.restart_policy->restart(duration, temporal_retry_available)) {
                if (completion_restarts >= trial.restart_policy->maximum_restarts)
                    throw FlowTimeStepException("Native parameter trial exhausted its completion restart limit");
                if (!is_finite(plan->duration) || !(plan->duration > zero_duration) || plan->duration > duration ||
                    plan->candidate_count == 0u)
                    throw std::invalid_argument("Invalid native completion restart plan");
                if constexpr (!NativeParameterStepDetail::indexed_preparation<Prepare, StepSizeType, Raw>) {
                    if (plan->candidate_count != 1u)
                        throw std::invalid_argument("Alternative proposals require indexed preparation");
                }
                validate_budget(plan->maximum_error);
                if (plan->duration != duration) {
                    if (!valid_shorter_duration(plan->duration))
                        throw std::invalid_argument("Invalid native retry duration");
                    const auto represented = chart_duration(plan->duration);
                    if (!valid_shorter_duration(represented))
                        throw FlowTimeStepException("Completion restart has no admissible DP relative-time duration");
                    advance_duration(represented);
                }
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
        if (!temporal_budget_available()) {
            throw FlowTimeStepException("Native parameter trial exhausted its temporal retry limit");
        }
        const StepSizeType smaller = chart_duration(hlf(duration));
        if (!valid_shorter_duration(smaller)) {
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


} // namespace Ariadne::IntegrationDetail

#endif
