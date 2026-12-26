/***************************************************************************
 *            src/coordinated_accuracy_controller.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/coordinated_accuracy_controller.hpp
 *  @brief Explicit configuration, candidate evidence and continuation history.
 */
#ifndef ARIADNE_COORDINATED_ACCURACY_CONTROLLER_HPP
#define ARIADNE_COORDINATED_ACCURACY_CONTROLLER_HPP

#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "coordinated_composition.hpp"
#include "native_parameter_certification.hpp"
#include "integration/adaptive_step_proposal.hpp"
#include "integration/coordinated_integration_controller.hpp"
#include "integration/integrator_base.hpp"
#include "integration/reconditioning.hpp"

namespace Ariadne {
class IntegratorBase;
}

namespace Ariadne::IntegrationDetail {

using ::Ariadne::CoordinatedAccuracyConfiguration;
using ::Ariadne::CoordinatedDurationConfiguration;
using ::Ariadne::CoordinatedLocalAccuracyConfiguration;
using ::Ariadne::ReconditionedAccuracyStep;

//! \brief Shared configuration policy, independent of arithmetic and producer.
//! \details Validate structural options as before. Branch dimensions remain
//! request-dependent and are checked at allocation, not at construction.
template<class Raw>
void validate_coordinated_accuracy_configuration(
    const TypedCoordinatedAccuracyConfiguration<Raw>& configuration) {
    const auto& targets = configuration.targets;
    if (configuration.retry_limit > 16u ||
        (configuration.retry_limit != 0u && !targets.reach && !targets.endpoint && !configuration.local)) {
        throw std::invalid_argument("Coordinated accuracy retries require a target and a limit of 0..16");
    }
    if (configuration.predict_thresholds && !targets.reach && !targets.endpoint) {
        throw std::invalid_argument("Coordinated prediction requires an accuracy target");
    }
    if (configuration.local) {
        const auto& local = *configuration.local;
        if (!is_finite(local.maximum_error) || !(local.maximum_error > Raw(0u, local.maximum_error.precision())) ||
            local.retry_limit > 16u || (local.recover && !local.predict) ||
            (local.initial_sweep_divisor && *local.initial_sweep_divisor == 0u)) {
            throw std::invalid_argument("Invalid coordinated local accuracy configuration");
        }
    }
    if (configuration.predict_affine_scalar &&
        (!configuration.local || !configuration.local->predict)) {
        throw std::invalid_argument("Affine scalar prediction requires local accuracy prediction");
    }
}

//! \brief Check all numerical allowances against the actual selected precision.
//! \details This check precedes native proposal or certificate arithmetic.
//! Zero composition targets are valid; local solver tolerance is positive.
template<class Raw>
void validate_coordinated_accuracy_precision(
    const TypedCoordinatedAccuracyConfiguration<Raw>& configuration,
    typename Raw::PrecisionType precision) {
    validate_coordinated_accuracy_configuration(configuration);
    for (const auto* branch : {&configuration.targets.reach, &configuration.targets.endpoint}) {
        if (!*branch) continue;
        validate_composition_accuracy_targets((*branch)->size(), **branch);
        for (const auto& target : **branch) {
            if (target.precision() != precision)
                throw std::invalid_argument("Coordinated target and selected precision differ");
        }
    }
    if (configuration.local && configuration.local->maximum_error.precision() != precision)
        throw std::invalid_argument("Coordinated local allowance and selected precision differ");
}

//! \brief Native trial settings; absent entries preserve the baseline.
//! \details The tolerance and both sweep parameters use the actual arithmetic.
//! This is a proposal, not a local flow certificate.
template<class Raw>
struct TypedNativeLocalAccuracyProposal {
    std::optional<Raw> step_maximum_error;
    std::optional<Raw> absolute_sweep_threshold;
    std::optional<Raw> ordinary_sweep_budget;
};

//! \brief Validate proposal or baseline values before using them in arithmetic.
template<class Raw>
void validate_native_local_accuracy_proposal(const TypedNativeLocalAccuracyProposal<Raw>& proposal,
    typename Raw::PrecisionType precision) {
    const Raw zero(0u, precision);
    for (const auto* value : {&proposal.step_maximum_error, &proposal.absolute_sweep_threshold,
                             &proposal.ordinary_sweep_budget}) {
        if (!*value) continue;
        if ((*value)->precision() != precision || !is_finite(**value) || **value < zero)
            throw std::invalid_argument("Invalid native local accuracy proposal");
    }
    if (proposal.step_maximum_error) {
        if (!(*proposal.step_maximum_error > zero))
            throw std::invalid_argument("Native local accuracy tolerance must be positive");
    }
    if (proposal.absolute_sweep_threshold && proposal.ordinary_sweep_budget)
        throw std::invalid_argument("Conflicting native sweep parameters");
}

//! \brief Change only a supported parameter of the same native sweeper family.
template<class Raw>
std::optional<Sweeper<Raw>> retuned_native_sweeper(const Sweeper<Raw>& sweeper,
    const std::optional<Raw>& threshold, const std::optional<Raw>& budget) {
    if (threshold && budget)
        throw std::invalid_argument("Specify only one local sweeping parameter");
    if (threshold) return sweeper.with_absolute_sweep_threshold(*threshold);
    if (budget) return sweeper.with_ordinary_sweep_budget(*budget);
    return std::nullopt;
}

//! \brief Read actual MP factory settings, not legacy DP solver defaults.
TypedNativeLocalAccuracyProposal<FloatMP> native_mp_local_accuracy_baseline(
    const IntegratorBase& solver, const FloatMP& limit);

//! \brief Own the producer-only clone and effective native acceptance tolerance.
struct NativeMPProducerTrial {
    std::unique_ptr<IntegratorBase> solver;
    FloatMP limit;
};

//! \brief Preserve the original solver and all prepared carried operands.
//! \details Reject unrecognized factories rather than replacing their semantics.
NativeMPProducerTrial retune_native_mp_producer(const IntegratorBase& solver,
    const FloatMP& limit, const TypedNativeLocalAccuracyProposal<FloatMP>& proposal);

//! \brief Reserve positive branch allowances and choose the next native trial.
//! \details Share the historical half-budget rule, baseline cap, accepted
//! history, bounded 5/4 relaxation and downward sweep division. Zero target
//! rows still require independent exact certification, not a zero tolerance.
template<class Raw>
TypedNativeLocalAccuracyProposal<Raw> initial_native_local_accuracy(
    const TypedCoordinatedAccuracyConfiguration<Raw>& configuration,
    const TypedNativeLocalAccuracyProposal<Raw>& baseline,
    const std::optional<TypedNativeLocalAccuracyProposal<Raw>>& history,
    bool recovery_margin, typename Raw::PrecisionType precision) {
    validate_coordinated_accuracy_precision(configuration, precision);
    if (!configuration.local)
        throw std::invalid_argument("Missing coordinated local accuracy configuration");
    validate_native_local_accuracy_proposal(baseline, precision);
    if (history) validate_native_local_accuracy_proposal(*history, precision);
    const Raw zero(0u, precision), half(0.5_x, precision);
    Raw goal = configuration.local->maximum_error;
    for (const auto* targets : {&configuration.targets.reach, &configuration.targets.endpoint}) {
        if (!*targets) continue;
        for (const auto& budget : **targets) {
            const auto reserved = (Bounds<Raw>(budget) * Bounds<Raw>(half)).lower_raw();
            if (reserved > zero && reserved < goal) goal = reserved;
        }
    }
    if (baseline.step_maximum_error) {
        if (*baseline.step_maximum_error < goal) goal = *baseline.step_maximum_error;
    }
    const auto relax_prior = [&](const Raw& value) {
        if (configuration.local->recover && recovery_margin)
            return (Bounds<Raw>(value) * Bounds<Raw>(1.25_x, precision)).lower_raw();
        return value;
    };
    if (history && history->step_maximum_error) {
        const Raw prior = relax_prior(*history->step_maximum_error);
        if (prior > zero && prior < goal) goal = prior;
    }
    TypedNativeLocalAccuracyProposal<Raw> proposal;
    proposal.step_maximum_error = goal;
    std::optional<Raw> sweep_goal;
    if (const auto divisor = configuration.local->initial_sweep_divisor)
        sweep_goal = (Bounds<Raw>(goal) / Bounds<Raw>(*divisor, precision)).lower_raw();
    const auto sweep_proposal = [&](const Raw& cap, const std::optional<Raw>& prior) {
        Raw next = cap;
        if (sweep_goal) {
            if (*sweep_goal < next) next = *sweep_goal;
        }
        if (prior) {
            const Raw recovered = relax_prior(*prior);
            if (recovered < next) next = recovered;
        }
        return next;
    };
    if (baseline.absolute_sweep_threshold)
        proposal.absolute_sweep_threshold = sweep_proposal(*baseline.absolute_sweep_threshold,
            history ? history->absolute_sweep_threshold : std::nullopt);
    else if (baseline.ordinary_sweep_budget)
        proposal.ordinary_sweep_budget = sweep_proposal(*baseline.ordinary_sweep_budget,
            history ? history->ordinary_sweep_budget : std::nullopt);
    return proposal;
}

//! \brief Strictly tighten a native trial, preserving positive tolerance.
//! \details A sweep parameter may reach zero; no change means no retuning.
template<class Raw>
std::optional<TypedNativeLocalAccuracyProposal<Raw>> tighten_native_local_accuracy(
    const TypedNativeLocalAccuracyProposal<Raw>& current, typename Raw::PrecisionType precision) {
    validate_native_local_accuracy_proposal(current, precision);
    auto next = current;
    const Raw zero(0u, precision), half(0.5_x, precision);
    const auto halve = [&](const Raw& value) {
        return (Bounds<Raw>(value) * Bounds<Raw>(half)).lower_raw();
    };
    bool changed = false;
    if (current.step_maximum_error) {
        const auto smaller = halve(*current.step_maximum_error);
        if (smaller > zero && smaller < *current.step_maximum_error) {
            next.step_maximum_error = smaller;
            changed = true;
        }
    }
    for (auto* parameter : {&next.absolute_sweep_threshold, &next.ordinary_sweep_budget}) {
        if (!*parameter) continue;
        const auto smaller = halve(**parameter);
        if (smaller < **parameter) {
            *parameter = smaller;
            changed = true;
        }
    }
    return changed ? std::optional<TypedNativeLocalAccuracyProposal<Raw>>(next) : std::nullopt;
}

//! \brief Local trial settings and independently inspected patch radii.
template<class Raw, class Proposal = TypedNativeLocalAccuracyProposal<Raw>>
struct TypedCoordinatedLocalAccuracyEvidence {
    Proposal proposal;
    std::vector<std::vector<Raw>> reaches;
    std::vector<Raw> endpoint;
};

//! \brief Preserve the historical DP proposal API at its explicit boundary.
using CoordinatedLocalAccuracyEvidence = TypedCoordinatedLocalAccuracyEvidence<FloatDP, LocalAccuracyProposal>;

//! \brief Certify the independent local limit with a typed failing output.
template<class Raw, class Proposal>
void certify_native_local_accuracy(const Raw& limit,
    const TypedCoordinatedLocalAccuracyEvidence<Raw, Proposal>& evidence) {
    const TypedNativeParameterErrorEnvelope<Raw> errors{evidence.reaches, evidence.endpoint};
    if (typed_native_parameter_errors_fit(errors, std::optional<Raw>(limit))) return;
    const auto check = [&](const std::vector<Raw>& radii) {
        for (SizeType i = 0u; i != radii.size(); ++i)
            if (radii[i] > limit)
                throw CompositionAccuracyExceeded(CompositionAccuracyFailure::LocalError, i);
    };
    for (const auto& reach : evidence.reaches) check(reach);
    check(evidence.endpoint);
}

//! \brief Require complete accepted local and physical certificates with headroom.
//! \details Every radius must fit three quarters of its own allowance.
//! A previous rejection suppresses relaxation even after eventual success.
template<class Raw, class Proposal>
bool native_local_recovery_margin(
    const std::optional<TypedCoordinatedLocalAccuracyEvidence<Raw, Proposal>>& local,
    const TypedCoordinatedAccuracyStepRecord<Raw>& record,
    const std::optional<TypedCoordinatedAffineAccuracyStepRecord<Raw>>& affine_record,
    bool rejected, const Raw& limit) {
    if (!local || rejected) return false;
    const auto precision = limit.precision();
    const Raw zero(0u, precision);
    if (!is_finite(limit) || !(limit > zero))
        throw std::invalid_argument("Invalid local recovery limit");
    const auto margin = [&](const Raw& bound) {
        return (Bounds<Raw>(bound) * Bounds<Raw>(0.75_x, precision)).lower_raw();
    };
    const TypedNativeParameterErrorEnvelope<Raw> errors{local->reaches, local->endpoint};
    if (!typed_native_parameter_errors_fit(errors, std::optional<Raw>(margin(limit)))) return false;
    const auto branch_fits = [&](const auto& entry) {
        const auto evidence = composition_certificate(entry);
        if (!evidence.complete())
            throw std::logic_error("Cannot recover from incomplete composition certificates");
        for (SizeType i = 0u; i != evidence.physical_targets.size(); ++i) {
            const auto& target = evidence.physical_targets[i];
            const auto& error = evidence.physical_total_errors[i];
            if (target.precision() != precision || error.precision() != precision ||
                !is_finite(target) || !is_finite(error) || target < zero || error < zero)
                throw std::logic_error("Invalid native physical recovery evidence");
            if (error > margin(target)) return false;
        }
        return true;
    };
    const auto step_fits = [&](const auto& entry) {
        for (const auto& reach : entry.reaches)
            if (!branch_fits(reach)) return false;
        return !entry.endpoint || branch_fits(*entry.endpoint);
    };
    if (!step_fits(record)) return false;
    if (affine_record && !step_fits(*affine_record)) return false;
    return true;
}

//! \brief Distinguish same-cap local retuning from reducing the time cap.
enum class CoordinatedAccuracyRetry { LocalRetuning,
                                      ShorterDuration };

//! \brief Evidence from a candidate rejected specifically for its scalar accuracy.
template<class Raw, class Proposal = TypedNativeLocalAccuracyProposal<Raw>>
struct TypedRejectedCoordinatedAccuracyStep {
    StepSizeType duration;
    StepSizeType next_cap;
    CompositionAccuracyFailure reason;
    std::size_t output;
    TypedCoordinatedAccuracyStepRecord<Raw> record;
    CoordinatedAccuracyRetry retry;
    std::optional<TypedCoordinatedLocalAccuracyEvidence<Raw, Proposal>> local;
    CompositionAccuracyCoordinates coordinates = CompositionAccuracyCoordinates::Native;
    std::optional<TypedCoordinatedAffineAccuracyStepRecord<Raw>> affine_record = std::nullopt;
    //! \brief Physical input radii of completed high-order branches, outside numerical budgets.
    std::vector<Raw> reach_input_approximation_errors;
    std::vector<Raw> endpoint_input_approximation_errors;
};

using RejectedCoordinatedAccuracyStep = TypedRejectedCoordinatedAccuracyStep<FloatDP, LocalAccuracyProposal>;

//! \brief Native coordinate identity for heuristic transfer, not a certificate.
//! \details Translation and local state bounds can change between steps.
//! No tolerance-based matrix comparison or permutation is used.
template<class Raw>
struct TypedAffinePredictionFrame {
    AffinePreconditioningStrategy strategy;
    Matrix<Raw> linear;
    ExactBoxType domain;
    SizeType max_generators;
    std::optional<Raw> carried_threshold;
    bool graded_trials;
    bool symbolic_remainder = true;

    static TypedAffinePredictionFrame from(AffinePreconditioningStrategy strategy, const PreconditionedState& state) {
        if (state.uses_native_mp() != std::is_same_v<Raw, FloatMP>)
            throw std::invalid_argument("Affine prediction frame arithmetic mismatch");
        const auto* symbolic = state.native_symbolic_mapping<Raw>();
        if (symbolic != nullptr) {
            const auto properties = symbolic->local.properties();
            return {strategy, state.native_linear_map<Raw>(), state.parameter_domain(), symbolic->physical_policy.max_generators,
                    properties.absolute_sweep_threshold(), properties.supports_graded_threshold_trials(), true};
        }
        const auto* native = dynamic_cast<const VectorScaledFunctionPatch<TaylorModel<ValidatedTag, Raw>>*>(
            state.normalised_mapping().raw_pointer());
        if (native == nullptr)
            throw std::invalid_argument("Affine prediction requires a native Taylor frame");
        const auto properties = native->properties();
        return {strategy, state.native_linear_map<Raw>(), state.parameter_domain(), 0u,
                properties.absolute_sweep_threshold(), properties.supports_graded_threshold_trials(), false};
    }

    //! \brief Same continuation context, independent of orientation.
    bool same_context(const TypedAffinePredictionFrame& other) const {
        if (strategy != other.strategy || !(domain == other.domain) ||
            symbolic_remainder != other.symbolic_remainder ||
            max_generators != other.max_generators || graded_trials != other.graded_trials ||
            carried_threshold.has_value() != other.carried_threshold.has_value() ||
            linear.row_size() != other.linear.row_size() || linear.column_size() != other.linear.column_size()) {
            return false;
        }
        if (carried_threshold) {
            if (carried_threshold->precision() != other.carried_threshold->precision() ||
                *carried_threshold != *other.carried_threshold) return false;
        }
        for (SizeType i = 0u; i != linear.row_size(); ++i)
            for (SizeType j = 0u; j != linear.column_size(); ++j)
                if (linear[i][j].precision() != other.linear[i][j].precision()) return false;
        return true;
    }

    bool compatible(const TypedAffinePredictionFrame& other) const {
        if (!same_context(other)) {
            return false;
        }
        for (SizeType i = 0u; i != linear.row_size(); ++i) {
            for (SizeType j = 0u; j != linear.column_size(); ++j) {
                if (!is_finite(linear[i][j]) || linear[i][j] != other.linear[i][j]) {
                    return false;
                }
            }
        }
        return true;
    }
};

using AffinePredictionFrame = TypedAffinePredictionFrame<FloatDP>;

//! \brief Evidence for the most recent attempted step, successful or not.
//! \details The dispatched duration is the initial candidate cap, before
//! retries. local_duration is the duration of the last completed local
//! solve. record may be partial on failure. Only accepted=true certifies
//! that the complete result was assembled and the history was published.
template<class Raw, class Proposal = TypedNativeLocalAccuracyProposal<Raw>>
struct TypedCoordinatedAccuracyAttemptReport {
    std::optional<StepSizeType> requested_duration;
    std::optional<StepSizeType> dispatched_duration;
    std::optional<StepSizeType> local_duration;
    TypedCoordinatedAccuracyStepRecord<Raw> record;
    std::vector<TypedRejectedCoordinatedAccuracyStep<Raw, Proposal>> rejected_steps;
    bool accepted = false;
    std::optional<TypedCoordinatedLocalAccuracyEvidence<Raw, Proposal>> local;
    std::optional<TypedCoordinatedAffineAccuracyStepRecord<Raw>> affine_record = std::nullopt;
    std::optional<TypedAffinePredictionFrame<Raw>> affine_input_frame = std::nullopt;
    bool reused_affine_prediction = false;
    bool published_affine_prediction = false;
    bool reused_affine_scalar = false;
    bool published_affine_scalar = false;
    //! \brief Physical input radii of the completed high-order reach branch.
    //! \details Empty until that branch is assembled, including when a numerical
    //! target is absent. A full zero vector is different from absent evidence.
    //! Neither input vector is a fresh numerical error or an acceptance flag.
    std::vector<Raw> reach_input_approximation_errors;
    //! \brief Independent endpoint input radii, published only after assembly.
    std::vector<Raw> endpoint_input_approximation_errors;
    //! \brief Optional representation trials, not numerical retries.
    SizeType output_compression_trials = 0u;
    SizeType output_compression_fallbacks = 0u;

    //! \brief Archive evidence before resetting the rejected candidate.
    void archive_rejection(const StepSizeType& duration, const StepSizeType& next_cap,
                           const CompositionAccuracyExceeded& failure, CoordinatedAccuracyRetry retry) {
        rejected_steps.push_back({duration, next_cap, failure.reason(), failure.output(), std::move(record),
            retry, std::move(local), failure.coordinates(), std::move(affine_record),
            std::move(reach_input_approximation_errors), std::move(endpoint_input_approximation_errors)});
    }

    //! \brief Reset trial evidence without changing accepted history or archived attempts.
    void clear_completion_evidence() {
        record = TypedCoordinatedAccuracyStepRecord<Raw>{};
        affine_record.reset();
        local.reset();
        local_duration.reset();
        reach_input_approximation_errors.clear();
        endpoint_input_approximation_errors.clear();
    }
};

//! \brief Accepted proposals only; copied transactionally before publication.
template<class Raw, class Proposal = TypedNativeLocalAccuracyProposal<Raw>>
struct TypedCoordinatedAccuracyHistory {
    TypedCoordinatedThresholdSuggestions<Raw> suggestions;
    std::optional<AdaptiveStepProposal> duration;
    std::optional<Proposal> local;
    bool local_recovery_margin = false;
    std::optional<TypedAffinePredictionFrame<Raw>> affine_frame = std::nullopt;
    std::optional<StepSizeType> affine_final_time = std::nullopt;
    bool scalar_only = false;

    void clear_native_predictions() {
        suggestions = TypedCoordinatedThresholdSuggestions<Raw>{};
        local.reset();
        local_recovery_margin = false;
        affine_frame.reset();
        affine_final_time.reset();
        scalar_only = false;
    }
};

using CoordinatedAccuracyAttemptReport = TypedCoordinatedAccuracyAttemptReport<FloatDP, LocalAccuracyProposal>;
using CoordinatedAccuracyHistory = TypedCoordinatedAccuracyHistory<FloatDP, LocalAccuracyProposal>;

//! \brief Retune only if a positive local radius could release the failing allowance.
//! \details Physical rows and native columns have different meanings in affine evidence.
template<class Raw, class Proposal>
bool can_release_native_local_error(const TypedCoordinatedAccuracyAttemptReport<Raw, Proposal>& attempt,
                                    const CompositionAccuracyExceeded& failure,
                                    typename Raw::PrecisionType precision) {
    if (!attempt.local) return false;
    const auto output = failure.output();
    const Raw zero(0u, precision);
    const auto positive_radius = [&](const Raw& radius) -> bool {
        if (radius.precision() != precision || !is_finite(radius) || radius < zero)
            throw std::logic_error("Invalid native retry radius");
        return radius > zero;
    };
    const auto positive = [&](const std::vector<Raw>& radii) {
        return output < radii.size() && positive_radius(radii[output]);
    };
    if (attempt.affine_record) {
        const auto& affine = *attempt.affine_record;
        const auto* branch = affine.endpoint ? &*affine.endpoint :
            affine.reaches.empty() ? nullptr : &affine.reaches.back();
        if (branch != nullptr) {
            if (failure.coordinates() == CompositionAccuracyCoordinates::Physical)
                return positive(branch->mapped_local_errors);
            for (const auto& radius : branch->native_local_errors)
                if (positive_radius(radius)) return true;
            return false;
        }
    }
    if (attempt.record.endpoint) return positive(attempt.local->endpoint);
    if (!attempt.record.reaches.empty())
        return positive(attempt.local->reaches.at(attempt.record.reaches.size() - 1u));
    if (positive(attempt.local->endpoint)) return true;
    for (const auto& reach : attempt.local->reaches)
        if (positive(reach)) return true;
    return false;
}

//! \brief Shared local-first, bounded retry decision.
//! \details The proposal adapter is only needed by the historical DP API.
//! Duration retains its existing exact/DP-chart semantics independently of Raw.
template<class Raw, class Proposal, class Tighten, class Reject>
bool retry_coordinated_accuracy(const TypedCoordinatedAccuracyConfiguration<Raw>& configuration,
    const TypedCoordinatedAccuracyAttemptReport<Raw, Proposal>& attempt,
    const CompositionAccuracyExceeded& failure, StepSizeType& cap, const StepSizeType& minimum,
    unsigned retry_limit, unsigned& retries, unsigned& local_retries,
    std::optional<Proposal>& proposal, const Tighten& tighten, const Reject& reject) {
    const auto duration = attempt.local_duration.value();
    if (proposal && configuration.local && local_retries < configuration.local->retry_limit &&
        can_release_native_local_error(attempt, failure, configuration.local->maximum_error.precision())) {
        if (const auto tighter = tighten(*proposal)) {
            reject(duration, cap, failure, CoordinatedAccuracyRetry::LocalRetuning);
            proposal = *tighter;
            ++local_retries;
            return true;
        }
    }
    if (retries < retry_limit) {
        const StepSizeType smaller(FloatDP(hlf(duration), FloatDP::ROUND_DOWNWARD, dp));
        if (smaller > StepSizeType(0u) && smaller < duration && smaller < cap && smaller >= minimum) {
            reject(duration, smaller, failure, CoordinatedAccuracyRetry::ShorterDuration);
            cap = smaller;
            ++retries;
            return true;
        }
    }
    return false;
}

//! \brief Physical output map for a fresh composition.
//! \details Only rows that the caller will exactly restore from the carried
//! state may be masked. Their inherited uncertainty is not a fresh charge.
template<class Raw>
struct TypedPreparedAffineOutput {
    Matrix<Bounds<Raw>> linear;
    Vector<Raw> offset;

    TypedPreparedAffineOutput(const PreconditionedState& frame, const Vector<Bool>& stationary,
                              bool restore_stationary)
        : linear(frame.native_linear_map<Raw>()), offset(frame.native_centre<Raw>()) {
        if (stationary.size() != offset.size())
            throw std::logic_error("Missing prepared affine stationarity evidence");
        if (restore_stationary) {
            for (SizeType i = 0u; i != linear.row_size(); ++i) {
                if (!stationary[i]) continue;
                offset[i] = Raw(0u, offset[i].precision());
                for (SizeType j = 0u; j != linear.column_size(); ++j)
                    linear[i][j] = Bounds<Raw>(0u, offset[i].precision());
            }
        }
    }
};

using PreparedAffineOutput = TypedPreparedAffineOutput<FloatDP>;

//! \brief Common branch selection and scoped allocation for either arithmetic.
//! \details The borrowed references never outlive a candidate transaction.
template<class Raw, class Proposal>
struct PreparedCoordinatedBranches {
    const TypedCoordinatedAccuracyConfiguration<Raw>& configuration;
    const TypedCoordinatedAccuracyHistory<Raw, Proposal>& history;
    TypedCoordinatedAccuracyAttemptReport<Raw, Proposal>& attempt;

    PreparedCoordinatedBranches(const TypedCoordinatedAccuracyConfiguration<Raw>& configuration_,
        const TypedCoordinatedAccuracyHistory<Raw, Proposal>& history_,
        TypedCoordinatedAccuracyAttemptReport<Raw, Proposal>& attempt_)
        : configuration(configuration_), history(history_), attempt(attempt_) {}

    //! \brief Qualification of the common local-only controller.
    //! \details Native and coordinated retries share Accept; the same
    //! accepted affine frame history applies without composition targets.
    bool supports_prepared_local_only() const {
        return configuration.local.has_value() &&
               !configuration.targets.reach && !configuration.targets.endpoint;
    }

    //! \brief Transitional qualification of prepared mapped composition.
    //! \details The caller must additionally establish an ordinary mapped
    //! equation in a qualified representation with its actual carried operands.
    //! Ordinary and affine prediction and local recovery use the existing
    //! accepted history; affine compatibility is determined by the controller.
    bool supports_prepared_composition() const {
        return configuration.local.has_value() &&
               (configuration.targets.reach || configuration.targets.endpoint);
    }

    //! \brief One controlled prepared branch, independent of remainder representation.
    //! \pre The caller has selected a targeted branch and supplied the exact
    //! native point and carried arguments of the accepted covering.
    template<class Patch, class State, class Attach>
    State compose_scoped_branch(const Patch& point, const State& inner,
                                const std::vector<Raw>& correction, bool reach,
                                const Attach& attach) {
        const auto& target = reach ? configuration.targets.reach : configuration.targets.endpoint;
        if (!target) throw std::logic_error("Missing prepared composition target");
        auto& record = reach ? attempt.record.reaches.emplace_back() : attempt.record.endpoint.emplace();
        const auto& suggestions = reach ? history.suggestions.reach : history.suggestions.endpoint;
        return compose_with_scoped_accuracy(point, inner, correction, *target, record, attach, suggestions);
    }

    //! \brief Select a physical target and its native-column/physical-row record.
    //! \details Both remainder representations use this policy; the caller
    //! supplies only the representation-specific affine composition operation.
    template<class Compose>
    auto compose_scoped_affine_branch(bool reach, const Compose& operation) {
        const auto& target = reach ? configuration.targets.reach : configuration.targets.endpoint;
        if (!target) throw std::logic_error("Missing prepared affine composition target");
        if (!attempt.affine_record) attempt.affine_record.emplace();
        auto& step = *attempt.affine_record;
        auto& record = reach ? step.reaches.emplace_back() : step.endpoint.emplace();
        const auto& suggestions = reach ? history.suggestions.reach : history.suggestions.endpoint;
        return operation(*target, record, suggestions);
    }

};

//! \brief Borrowed context for a single candidate loop (legacy DP adapter).
struct CoordinatedAccuracyCandidate : PreparedCoordinatedBranches<FloatDP, LocalAccuracyProposal> {
    using PreparedCoordinatedBranches<FloatDP, LocalAccuracyProposal>::PreparedCoordinatedBranches;

    //! \brief Archive the rejected candidate and clear its current evidence.
    void reject_step(const StepSizeType& duration, const StepSizeType& next_cap,
                     const CompositionAccuracyExceeded& failure,
                     CoordinatedAccuracyRetry retry = CoordinatedAccuracyRetry::ShorterDuration) {
        attempt.archive_rejection(duration, next_cap, failure, retry);
        clear_completion_evidence();
    }

    //! \brief Discard current covering evidence and samples, not accepted history.
    void clear_completion_evidence();

    //! \brief Shared native trial proposal (absent without a local configuration).
    std::optional<LocalAccuracyProposal> initial_proposal(const IntegratorBase& integrator) const;

    //! \brief Record one completed native solve and certify its actual local radii.
    void inspect_local(const ValidatedIntegrationStep& local);

    //! \brief Consume complete local numerical radii, not carried output errors.
    void inspect_local_errors(const StepSizeType& duration,
                              const std::vector<std::vector<FloatDP>>& reaches,
                              const std::vector<FloatDP>& endpoint);

    //! \brief Shared bounded accuracy retry decision for ordinary and affine paths.
    bool retry_accuracy(const CompositionAccuracyExceeded& failure, StepSizeType& cap,
                        const StepSizeType& minimum, unsigned retry_limit,
                        unsigned& retries, unsigned& local_retries,
                        std::optional<LocalAccuracyProposal>& proposal);
};

//! \brief Borrowed native configuration, accepted history and mutable attempt.
//! \details The owner alone may publish history after a complete result.
template<class Raw>
struct TypedNativeCoordinatedAccuracyCandidate
    : PreparedCoordinatedBranches<Raw, TypedNativeLocalAccuracyProposal<Raw>> {
    using Proposal = TypedNativeLocalAccuracyProposal<Raw>;
    using Base = PreparedCoordinatedBranches<Raw, Proposal>;
    using Base::Base;
    using Base::configuration;
    using Base::history;
    using Base::attempt;

    void clear_completion_evidence() { attempt.clear_completion_evidence(); }

    // Composition-only MP control retains the original native tolerance;
    // without a local policy it can spend temporal, not local, retries.
    bool supports_prepared_composition() const {
        return configuration.targets.reach || configuration.targets.endpoint;
    }

    std::optional<Proposal> initial_proposal(const Proposal& baseline,
                                             typename Raw::PrecisionType precision) const {
        if (!configuration.local) return std::nullopt;
        return initial_native_local_accuracy(configuration, baseline, history.local,
            history.local_recovery_margin, precision);
    }

    void inspect_local_errors(const StepSizeType& duration,
                              const std::vector<std::vector<Raw>>& reaches,
                              const std::vector<Raw>& endpoint) {
        attempt.local_duration = duration;
        if (!configuration.local) return;
        if (!attempt.local)
            throw std::logic_error("Missing native coordinated local proposal");
        attempt.local->reaches = reaches;
        attempt.local->endpoint = endpoint;
        certify_native_local_accuracy(configuration.local->maximum_error, *attempt.local);
    }

    bool retry_accuracy(const CompositionAccuracyExceeded& failure, StepSizeType& cap,
                        const StepSizeType& minimum, unsigned retry_limit,
                        unsigned& retries, unsigned& local_retries,
                        std::optional<Proposal>& proposal) {
        return retry_coordinated_accuracy(configuration, attempt, failure, cap, minimum,
            retry_limit, retries, local_retries, proposal,
            [&](const Proposal& prior) {
                return tighten_native_local_accuracy(prior, configuration.local->maximum_error.precision());
            },
            [&](const StepSizeType& duration, const StepSizeType& next_cap,
                const CompositionAccuracyExceeded& reason, CoordinatedAccuracyRetry retry) {
                attempt.archive_rejection(duration, next_cap, reason, retry);
                clear_completion_evidence();
            });
    }
};

//! \brief Own the outer native trial settings for one requested step.
//! \details Ordinary and affine orchestration share proposal initialization,
//! retry limits and counters. The caller owns the numerical request/cap,
//! backend-specific preparation, native solve and final composition.
//! This is not the backend's own bounder/solver retry loop. A prescribed
//! step can retune but cannot spend a temporal retry. An uncontrolled
//! step has no proposal and cannot retry a coordinated accuracy failure.
template<class Candidate, class Proposal, class Evidence>
class TypedCoordinatedNativeTrials {
    Candidate* _candidate;
    StepSizeType _minimum;
    unsigned _retry_limit;
    unsigned _retries = 0u;
    unsigned _local_retries = 0u;
    std::optional<Proposal> _proposal;

  public:
    TypedCoordinatedNativeTrials(Candidate* candidate, bool adaptive,
                                const StepSizeType& minimum, std::optional<Proposal> proposal)
        : _candidate(candidate), _minimum(minimum),
          _retry_limit(candidate != nullptr && adaptive ? candidate->configuration.retry_limit : 0u),
          _proposal(std::move(proposal)) {}

    const std::optional<Proposal>& proposal() const { return _proposal; }

    //! \brief Record trial settings before the native solve, not as a certificate.
    //! \details Preserve the caller's existing preparation and diagnostic order.
    void record_proposal() const {
        if (_proposal) {
            _candidate->attempt.local.emplace(
                Evidence{*_proposal, {}, {}});
        }
    }

    //! \brief Retry only a typed accuracy failure, preserving both counters.
    bool retry(const CompositionAccuracyExceeded& failure, StepSizeType& cap) {
        return retry_at_boundary(failure, cap, _minimum, true);
    }

    //! \brief Use the common transaction's actual minimum and remaining temporal budget.
    bool retry_at_boundary(const CompositionAccuracyExceeded& failure, StepSizeType& cap,
                           const StepSizeType& minimum, bool temporal_retry_available) {
        return _candidate != nullptr &&
               _candidate->retry_accuracy(failure, cap, minimum, temporal_retry_available ? _retry_limit : 0u,
                                          _retries, _local_retries, _proposal);
    }
};

//! \brief DP compatibility adapter; all trial state and retry counters are shared.
class CoordinatedNativeTrials
    : public TypedCoordinatedNativeTrials<CoordinatedAccuracyCandidate, LocalAccuracyProposal,
                                         CoordinatedLocalAccuracyEvidence> {
    using Base = TypedCoordinatedNativeTrials<CoordinatedAccuracyCandidate, LocalAccuracyProposal,
                                              CoordinatedLocalAccuracyEvidence>;
  public:
    CoordinatedNativeTrials(const IntegratorBase& integrator, CoordinatedAccuracyCandidate* candidate,
                            bool adaptive, const StepSizeType& minimum)
        : Base(candidate, adaptive, minimum,
               candidate ? candidate->initial_proposal(integrator) : std::nullopt) {}

    std::unique_ptr<IntegratorBase> retuned_clone(const IntegratorBase& integrator) const {
        return proposal() ? integrator.with_local_accuracy(*proposal()) : nullptr;
    }
};

template<class Raw>
using NativeCoordinatedTrials = TypedCoordinatedNativeTrials<TypedNativeCoordinatedAccuracyCandidate<Raw>,
    TypedNativeLocalAccuracyProposal<Raw>, TypedCoordinatedLocalAccuracyEvidence<Raw>>;

//! \brief Explicit controller owned by one uninterrupted continuation.
//! \details The original integrator, request and carried state remain
//! immutable. Ordinary physical symbolic equations include timed fields
//! and trajectory-constant parameters on the original domain. Ordinary and
//! native affine adaptive equations may carry correlated clock and parameter
//! maps; their supplied radii are inherited uncertainty. For correlated
//! affine clocks, native prediction transfer is disabled. Reconditioning
//! transforms the request's correlated maps with the common state plan.
//! First-order multifunction steps use prescribed durations. Temporary
//! velocity axes are abstracted into the symbolic remainder before publication;
//! only the preceding Taylor representation and composition are budgeted.
//! Correlated clock/parameter maps are supported without new carried input axes.
//! High-order inclusions retain independent reach and endpoint input axes,
//! including backend-composed multi-stage certificates. Timed, correlated
//! and native affine paths keep physical input-approximation radii separate
//! from numerical budgets. Both inclusion backends use common physical
//! reconditioning before prescribed steps; any fresh high-order axes are
//! appended after that plan. Native retuning of inclusions remains unsupported.
//! The native affine equation path checks physical row budgets using the same retry
//! policy. Native predictions are reset on affine transitions by default;
//! opt-in native-column transfer requires exact frame compatibility.
//! A separate scalar tolerance proposal can cross an orientation change
//! in the same continuation context. Duration history remains physical.
//! Optional duration adaptation reuses
//! AdaptiveStepProposal; retries remain bounded and prescribed durations
//! are never shortened. History is an immutable snapshot, replaced only
//! after full assembly and successful proposal construction. Copying a
//! controller forks its history by value (snapshots may be shared until
//! one copy publishes a new one). Reset after changes of field, chart,
//! carried policy or parameterization (including fixed parameter domains).
//! Advancing the same absolute clock does not require reset. Failed
//! attempts leave history intact.
template<class Raw, class Proposal>
class TypedCoordinatedControllerState {
  protected:
    using Configuration = TypedCoordinatedAccuracyConfiguration<Raw>;
    using History = TypedCoordinatedAccuracyHistory<Raw, Proposal>;
    using Attempt = TypedCoordinatedAccuracyAttemptReport<Raw, Proposal>;
    Configuration _configuration;
    std::shared_ptr<const History> _history;
    Attempt _attempt;

    //! \brief Complete a prepared chart change without publishing failed proposal history.
    template<class Controller, class Prepared>
    auto complete_reconditioned(Controller& controller, const IntegratorBase& integrator, Prepared prepared) {
        if (!prepared.request)
            return std::move(prepared.result);
        auto trial = controller;
        if (prepared.result.decision.status == ReconditioningDecisionStatus::Ready)
            trial.reset_history();
        try {
            prepared.result.step.emplace(trial.step(integrator, *prepared.request));
        } catch (...) {
            _attempt = std::move(trial._attempt);
            _attempt.accepted = false;
            throw;
        }
        _attempt = std::move(trial._attempt);
        _history = std::move(trial._history);
        return std::move(prepared.result);
    }

    //! \brief Whether either branch requests fresh composition accuracy.
    bool has_composition_targets() const {
        return _configuration.targets.reach.has_value() ||
               _configuration.targets.endpoint.has_value();
    }

  public:
    //! \brief Configure one independent controller, initially without history.
    explicit TypedCoordinatedControllerState(Configuration configuration)
        : _configuration(std::move(configuration)) {
        validate_coordinated_accuracy_configuration(_configuration);
        reset_history();
    }

    //! \brief Immutable numerical configuration.
    const Configuration& configuration() const { return _configuration; }

    //! \brief Last accepted threshold proposals.
    const TypedCoordinatedThresholdSuggestions<Raw>& suggestions() const { return _history->suggestions; }

    //! \brief Last accepted native trial proposal (if prediction is enabled).
    const std::optional<Proposal>& local_suggestion() const { return _history->local; }

    //! \brief Candidate evidence, not the accepted proposal history.
    const Attempt& last_attempt() const { return _attempt; }

    //! \brief Propose an upper duration without changing the accepted history.
    StepSizeType propose_maximum_duration(const StepSizeType& remaining) const {
        if (!(remaining > StepSizeType(0u))) {
            throw std::invalid_argument("Coordinated accuracy requires a positive maximum duration");
        }
        return _history->duration ? _history->duration->propose(remaining) : remaining;
    }

    //! \brief Reset all accepted proposals, retaining the last attempt for diagnosis.
    void reset_history() {
        History initial;
        if (_configuration.duration) {
            initial.duration.emplace(_configuration.duration->cap, _configuration.duration->growth_interval);
        }
        _history = std::make_shared<const History>(std::move(initial));
    }

};

//! \brief DP owner, with its established legacy API and reconditioning adapter.
class CoordinatedAccuracyController
    : public TypedCoordinatedControllerState<FloatDP, LocalAccuracyProposal> {
    using Base = TypedCoordinatedControllerState<FloatDP, LocalAccuracyProposal>;
  public:
    using Base::Base;
    explicit CoordinatedAccuracyController(CoordinatedAccuracyTargets targets, unsigned retry_limit = 0u,
                                           bool predict = false)
        : Base(CoordinatedAccuracyConfiguration{std::move(targets), retry_limit, predict, std::nullopt}) {}

    //! \brief Perform one requested step; retain rejected records separately.
    ValidatedIntegrationStep step(const IntegratorBase& integrator, const ValidatedIntegrationRequest& request);

    //! \brief Recondition the physical input before a step, transactionally.
    //! \details The supplied request and maps remain immutable. A Ready
    //! decision restarts all proposals on the new chart, including duration.
    //! Publish the new history only if the subsequent step succeeds.
    //! Disabled/NotRequired use the existing continuation and history.
    //! ParameterLimitBlocked returns no step and leaves history unchanged.
    //! For fixed parameters protect the entire legacy state/parameter prefix.
    //! For correlated requests, automatically protect clock/parameter dependencies,
    //! append their independent error slots after caller auxiliary slots on a Ready
    //! plan, and return the transformed start clock and constant parameter maps.
    //! Their errors do not independently trigger reconditioning. The caller advances
    //! the returned clock by the accepted duration. Carry directional endpoint
    //! maps through the same plan, keeping their errors uniform.
    ReconditionedAccuracyStep step_reconditioned(
        const IntegratorBase& integrator, const ValidatedIntegrationRequest& request,
        const AdaptiveReconditioningPolicy& reconditioning,
        const std::vector<bool>& protected_axes = {},
        const std::vector<ReconditioningAuxiliaryMap>& auxiliary = {});
};

//! \brief Explicit MP owner of the same immutable proposal history and diagnostics.
class NativeMPCoordinatedAccuracyController
    : public TypedCoordinatedControllerState<FloatMP, TypedNativeLocalAccuracyProposal<FloatMP>> {
    using Base = TypedCoordinatedControllerState<FloatMP, TypedNativeLocalAccuracyProposal<FloatMP>>;
    FloatMP _native_limit;
  public:
    NativeMPCoordinatedAccuracyController(TypedCoordinatedAccuracyConfiguration<FloatMP> configuration,
                                          FloatMP native_limit)
        : Base(std::move(configuration)), _native_limit(std::move(native_limit)) {
        if (!is_finite(_native_limit) || !(_native_limit > FloatMP(0u, _native_limit.precision())))
            throw std::invalid_argument("Native MP controller requires a finite positive tolerance");
        validate_coordinated_accuracy_precision(_configuration, _native_limit.precision());
    }

    const FloatMP& native_limit() const { return _native_limit; }
    ValidatedIntegrationStep step(const IntegratorBase& integrator, const ValidatedIntegrationRequest& request);
    TypedReconditionedIntegrationStep<FloatMP> step_reconditioned(
        const IntegratorBase& integrator, const ValidatedIntegrationRequest& request,
        const TypedAdaptiveReconditioningPolicy<FloatMP>& reconditioning,
        const std::vector<bool>& protected_axes,
        const std::vector<TypedReconditioningAuxiliaryMap<FloatMP>>& auxiliary);
};

} // namespace Ariadne::IntegrationDetail

#endif
