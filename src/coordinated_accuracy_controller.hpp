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
#include <utility>

#include "coordinated_threshold_prediction.hpp"
#include "integration/adaptive_step_proposal.hpp"
#include "integration/integrator_base.hpp"
#include "integration/reconditioning.hpp"

namespace Ariadne {
class IntegratorBase;
}

namespace Ariadne::IntegrationDetail {

//! \brief Independent native local error allowance and bounded retuning.
//! \details The maximum error is a uniform bound on each actual native
//! reach/endpoint scalar radius, not merely a requested solver tolerance.
//! The positive tolerance proposal may reserve part of a controlled
//! branch's total budget for composition. Zero branch targets remain
//! valid constraints but are not passed as zero native tolerances.
struct CoordinatedLocalAccuracyConfiguration {
    FloatDP maximum_error;
    unsigned retry_limit = 2u;
    bool predict = true;
    //! \brief Absent divisor retains the native initial sweep parameter (subject to accepted history).
    std::optional<unsigned> initial_sweep_divisor = 1024u;
    //! \brief Permit bounded relaxation after an accepted step with adequate margin.
    bool recover = false;
};

//! \brief Local trial settings and independently inspected patch radii.
struct CoordinatedLocalAccuracyEvidence {
    LocalAccuracyProposal proposal;
    std::vector<std::vector<FloatDP>> reaches;
    std::vector<FloatDP> endpoint;
};

//! \brief Distinguish same-cap local retuning from reducing the time cap.
enum class CoordinatedAccuracyRetry { LocalRetuning, ShorterDuration };

//! \brief Evidence from a candidate rejected specifically for its scalar accuracy.
struct RejectedCoordinatedAccuracyStep {
    StepSizeType duration;
    StepSizeType next_cap;
    CompositionAccuracyFailure reason;
    std::size_t output;
    CoordinatedAccuracyStepRecord record;
    CoordinatedAccuracyRetry retry;
    std::optional<CoordinatedLocalAccuracyEvidence> local;
    CompositionAccuracyCoordinates coordinates = CompositionAccuracyCoordinates::Native;
    std::optional<CoordinatedAffineAccuracyStepRecord> affine_record = std::nullopt;
    //! \brief Physical input radii of completed high-order branches, outside numerical budgets.
    std::vector<FloatDP> reach_input_approximation_errors;
    std::vector<FloatDP> endpoint_input_approximation_errors;
};

//! \brief Optional duration proposal configuration for one continuation.
//! \details The hard cap and growth interval have the same meaning as
//! AdaptiveStepProposal. A prescribed-duration request bypasses this
//! heuristic and does not update its history.
struct CoordinatedDurationConfiguration {
    StepSizeType cap;
    unsigned growth_interval = 4u;
};

//! \brief Numerical configuration, independent of any trajectory history.
//! \details An absent target leaves that branch's native validated
//! composition unchanged, including the legacy affine physical-local
//! radius guard if affine. For a branch with a physical target, the
//! coordinated fresh-error certificate replaces that intermediate guard;
//! the independent native local allowance still applies if configured.
//! An absent duration configuration preserves the original dispatched
//! maximum. No configuration is an error certificate.
struct CoordinatedAccuracyConfiguration {
    CoordinatedAccuracyTargets targets;
    unsigned retry_limit = 0u;
    bool predict_thresholds = false;
    std::optional<CoordinatedDurationConfiguration> duration;
    std::optional<CoordinatedLocalAccuracyConfiguration> local = std::nullopt;
    //! \brief Opt in to native prediction on exactly compatible affine frames.
    bool predict_compatible_affine = false;
    //! \brief Reuse only a uniform solver tolerance across affine orientations.
    //! \details Never transfer native Horner columns or sweep proposals on
    //! this basis. Every candidate must pass the same independent certificates.
    bool predict_affine_scalar = false;
};

//! \brief Native coordinate identity for heuristic transfer, not a certificate.
//! \details Translation and local state bounds can change between steps.
//! No tolerance-based matrix comparison or permutation is used.
struct AffinePredictionFrame {
    AffinePreconditioningStrategy strategy;
    Matrix<FloatDP> linear;
    ExactBoxType domain;
    SizeType max_generators;
    std::optional<FloatDP> carried_threshold;
    bool graded_trials;

    static AffinePredictionFrame from(AffinePreconditioningStrategy strategy, const PreconditionedState& state) {
        const auto* symbolic = state.symbolic_mapping();
        if (symbolic == nullptr) {
            throw std::invalid_argument("Affine prediction requires a symbolic frame");
        }
        const auto properties = symbolic->local.properties();
        return {strategy, state.linear_map(), state.parameter_domain(), symbolic->physical_policy.max_generators,
                properties.absolute_sweep_threshold(), properties.supports_graded_threshold_trials()};
    }

    //! \brief Same continuation context, independent of orientation.
    bool same_context(const AffinePredictionFrame& other) const {
        if (strategy != other.strategy || !(domain == other.domain) ||
            max_generators != other.max_generators || graded_trials != other.graded_trials ||
            carried_threshold.has_value() != other.carried_threshold.has_value() ||
            linear.row_size() != other.linear.row_size() || linear.column_size() != other.linear.column_size()) {
            return false;
        }
        if (carried_threshold && *carried_threshold != *other.carried_threshold) {
            return false;
        }
        return true;
    }

    bool compatible(const AffinePredictionFrame& other) const {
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

//! \brief Evidence for the most recent attempted step, successful or not.
//! \details The dispatched duration is the initial candidate cap, before
//! retries. local_duration is the duration of the last completed local
//! solve. record may be partial on failure. Only accepted=true certifies
//! that the complete result was assembled and the history was published.
struct CoordinatedAccuracyAttemptReport {
    std::optional<StepSizeType> requested_duration;
    std::optional<StepSizeType> dispatched_duration;
    std::optional<StepSizeType> local_duration;
    CoordinatedAccuracyStepRecord record;
    std::vector<RejectedCoordinatedAccuracyStep> rejected_steps;
    bool accepted = false;
    std::optional<CoordinatedLocalAccuracyEvidence> local;
    std::optional<CoordinatedAffineAccuracyStepRecord> affine_record = std::nullopt;
    std::optional<AffinePredictionFrame> affine_input_frame = std::nullopt;
    bool reused_affine_prediction = false;
    bool published_affine_prediction = false;
    bool reused_affine_scalar = false;
    bool published_affine_scalar = false;
    //! \brief Physical input radii of the completed high-order reach branch.
    //! \details Empty until that branch is assembled, including when a numerical
    //! target is absent. A full zero vector is different from absent evidence.
    //! Neither input vector is a fresh numerical error or an acceptance flag.
    std::vector<FloatDP> reach_input_approximation_errors;
    //! \brief Independent endpoint input radii, published only after assembly.
    std::vector<FloatDP> endpoint_input_approximation_errors;
};

//! \brief Accepted proposals only; copied transactionally before publication.
struct CoordinatedAccuracyHistory {
    CoordinatedThresholdSuggestions suggestions;
    std::optional<AdaptiveStepProposal> duration;
    std::optional<LocalAccuracyProposal> local;
    bool local_recovery_margin = false;
    std::optional<AffinePredictionFrame> affine_frame = std::nullopt;
    std::optional<StepSizeType> affine_final_time = std::nullopt;
    bool scalar_only = false;

    void clear_native_predictions() {
        suggestions = CoordinatedThresholdSuggestions{};
        local.reset();
        local_recovery_margin = false;
        affine_frame.reset();
        affine_final_time.reset();
        scalar_only = false;
    }
};

//! \brief Borrowed context for a single candidate loop.
//! \details The integrator can write attempt evidence, but cannot mutate
//! configuration or accepted history. This object never survives a step.
struct CoordinatedAccuracyCandidate {
    const CoordinatedAccuracyConfiguration& configuration;
    const CoordinatedAccuracyHistory& history;
    CoordinatedAccuracyAttemptReport& attempt;

    //! \brief Archive the rejected candidate and clear its current evidence.
    void reject_step(const StepSizeType& duration, const StepSizeType& next_cap,
                     const CompositionAccuracyExceeded& failure,
                     CoordinatedAccuracyRetry retry = CoordinatedAccuracyRetry::ShorterDuration) {
        attempt.rejected_steps.push_back(
            {duration, next_cap, failure.reason(), failure.output(), std::move(attempt.record),
             retry, std::move(attempt.local), failure.coordinates(), std::move(attempt.affine_record),
             std::move(attempt.reach_input_approximation_errors),
             std::move(attempt.endpoint_input_approximation_errors)});
        attempt.record = CoordinatedAccuracyStepRecord{};
        attempt.affine_record.reset();
        attempt.local.reset();
        attempt.local_duration.reset();
        attempt.reach_input_approximation_errors.clear();
        attempt.endpoint_input_approximation_errors.clear();
    }

    //! \brief Shared native trial proposal (absent without a local configuration).
    std::optional<LocalAccuracyProposal> initial_proposal(const IntegratorBase& integrator) const;

    //! \brief Record one completed native solve and certify its actual local radii.
    void inspect_local(const ValidatedIntegrationStep& local);

    //! \brief Shared bounded accuracy retry decision for ordinary and affine paths.
    bool retry_accuracy(const CompositionAccuracyExceeded& failure, StepSizeType& cap,
                        const StepSizeType& minimum, unsigned retry_limit,
                        unsigned& retries, unsigned& local_retries,
                        std::optional<LocalAccuracyProposal>& proposal);
};

//! \brief Own the outer native trial settings for one requested step.
//! \details Ordinary and affine orchestration share proposal initialization,
//! retry limits and counters. The caller owns the numerical request/cap,
//! backend-specific preparation, native solve and final composition.
//! This is not the backend's own bounder/solver retry loop. A prescribed
//! step can retune but cannot spend a temporal retry. An uncontrolled
//! step has no proposal and cannot retry a coordinated accuracy failure.
class CoordinatedNativeTrials {
    CoordinatedAccuracyCandidate* _candidate;
    StepSizeType _minimum;
    unsigned _retry_limit;
    unsigned _retries = 0u;
    unsigned _local_retries = 0u;
    std::optional<LocalAccuracyProposal> _proposal;

  public:
    CoordinatedNativeTrials(const IntegratorBase& integrator,
                            CoordinatedAccuracyCandidate* candidate,
                            bool adaptive, const StepSizeType& minimum)
        : _candidate(candidate), _minimum(minimum),
          _retry_limit(candidate != nullptr && adaptive ? candidate->configuration.retry_limit : 0u),
          _proposal(candidate != nullptr ? candidate->initial_proposal(integrator) : std::nullopt) {}

    //! \brief Retune a private clone, or return no clone for the original settings.
    std::unique_ptr<IntegratorBase> retuned_clone(const IntegratorBase& integrator) const {
        return _proposal ? integrator.with_local_accuracy(*_proposal) : nullptr;
    }

    //! \brief Record trial settings before the native solve, not as a certificate.
    //! \details Preserve the caller's existing preparation and diagnostic order.
    void record_proposal() const {
        if (_proposal) {
            _candidate->attempt.local.emplace(
                CoordinatedLocalAccuracyEvidence{*_proposal, {}, {}});
        }
    }

    //! \brief Retry only a typed accuracy failure, preserving both counters.
    bool retry(const CompositionAccuracyExceeded& failure, StepSizeType& cap) {
        return _candidate != nullptr &&
            _candidate->retry_accuracy(failure, cap, _minimum, _retry_limit,
                                       _retries, _local_retries, _proposal);
    }
};

//! \brief A reconditioning decision and, when permitted, the next certified step.
//! \details Auxiliary maps are transformed to the step's initial parameter
//! domain, not advanced in time by the controller. For a high-order inclusion
//! append any fresh endpoint input axes to these maps before continuing.
//! A blocked decision has
//! no step or auxiliary replacement. Inactive decisions retain the maps.
struct ReconditionedAccuracyStep {
    ReconditioningDecision decision;
    std::optional<ValidatedIntegrationStep> step;
    std::vector<ReconditioningPlan::ScalarPatch> auxiliary;
    //! \brief Correlated clock at the start of the accepted step, on its carried domain.
    std::optional<ValidatedScalarMultivariateFunctionPatch> initial_clock = std::nullopt;
    //! \brief Correlated trajectory-constant parameters on the same domain.
    std::optional<ValidatedVectorMultivariateFunctionPatch> parameters = std::nullopt;
};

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
class CoordinatedAccuracyController {
    CoordinatedAccuracyConfiguration _configuration;
    std::shared_ptr<const CoordinatedAccuracyHistory> _history;
    CoordinatedAccuracyAttemptReport _attempt;

  public:
    //! \brief Configure one independent controller, initially without history.
    explicit CoordinatedAccuracyController(CoordinatedAccuracyConfiguration configuration)
        : _configuration(std::move(configuration)) {
        const auto& targets = _configuration.targets;
        if (_configuration.retry_limit > 16u ||
            (_configuration.retry_limit != 0u && !targets.reach && !targets.endpoint && !_configuration.local)) {
            throw std::invalid_argument("Coordinated accuracy retries require a target and a limit of 0..16");
        }
        if (_configuration.predict_thresholds && !targets.reach && !targets.endpoint) {
            throw std::invalid_argument("Coordinated prediction requires an accuracy target");
        }
        if (_configuration.local) {
            const auto& local = *_configuration.local;
            if (!is_finite(local.maximum_error) || !(local.maximum_error > FloatDP(0u, dp)) ||
                local.retry_limit > 16u || (local.recover && !local.predict) ||
                (local.initial_sweep_divisor && *local.initial_sweep_divisor == 0u)) {
                throw std::invalid_argument("Invalid coordinated local accuracy configuration");
            }
        }
        if (_configuration.predict_affine_scalar &&
            (!_configuration.local || !_configuration.local->predict)) {
            throw std::invalid_argument("Affine scalar prediction requires local accuracy prediction");
        }
        reset_history();
    }

    //! \brief Compatibility constructor for the existing explicit experiment.
    explicit CoordinatedAccuracyController(CoordinatedAccuracyTargets targets, unsigned retry_limit = 0u,
                                           bool predict = false)
        : CoordinatedAccuracyController(
              CoordinatedAccuracyConfiguration{std::move(targets), retry_limit, predict, std::nullopt}) {}

    //! \brief Immutable numerical configuration.
    const CoordinatedAccuracyConfiguration& configuration() const { return _configuration; }

    //! \brief Last accepted threshold proposals.
    const CoordinatedThresholdSuggestions& suggestions() const { return _history->suggestions; }

    //! \brief Last accepted native trial proposal (if prediction is enabled).
    const std::optional<LocalAccuracyProposal>& local_suggestion() const { return _history->local; }

    //! \brief Candidate evidence, not the accepted proposal history.
    const CoordinatedAccuracyAttemptReport& last_attempt() const { return _attempt; }

    //! \brief Propose an upper duration without changing the accepted history.
    StepSizeType propose_maximum_duration(const StepSizeType& remaining) const {
        if (!(remaining > StepSizeType(0u))) {
            throw std::invalid_argument("Coordinated accuracy requires a positive maximum duration");
        }
        return _history->duration ? _history->duration->propose(remaining) : remaining;
    }

    //! \brief Reset all accepted proposals, retaining the last attempt for diagnosis.
    void reset_history() {
        CoordinatedAccuracyHistory initial;
        if (_configuration.duration) {
            initial.duration.emplace(_configuration.duration->cap, _configuration.duration->growth_interval);
        }
        _history = std::make_shared<const CoordinatedAccuracyHistory>(std::move(initial));
    }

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
    //! the returned clock by the accepted duration. Directional continuation is unsupported.
    ReconditionedAccuracyStep step_reconditioned(
        const IntegratorBase& integrator, const ValidatedIntegrationRequest& request,
        const AdaptiveReconditioningPolicy& reconditioning,
        const std::vector<bool>& protected_axes = {},
        const std::vector<ReconditioningAuxiliaryMap>& auxiliary = {});
};

} // namespace Ariadne::IntegrationDetail

#endif
