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

#include "coordinated_composition.hpp"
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

//! \brief Local trial settings and independently inspected patch radii.
struct CoordinatedLocalAccuracyEvidence {
    LocalAccuracyProposal proposal;
    std::vector<std::vector<FloatDP>> reaches;
    std::vector<FloatDP> endpoint;
};

//! \brief Distinguish same-cap local retuning from reducing the time cap.
enum class CoordinatedAccuracyRetry { LocalRetuning,
                                      ShorterDuration };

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
    bool symbolic_remainder = true;

    static AffinePredictionFrame from(AffinePreconditioningStrategy strategy, const PreconditionedState& state) {
        const auto* symbolic = state.symbolic_mapping();
        if (symbolic != nullptr) {
            const auto properties = symbolic->local.properties();
            return {strategy, state.linear_map(), state.parameter_domain(), symbolic->physical_policy.max_generators,
                    properties.absolute_sweep_threshold(), properties.supports_graded_threshold_trials(), true};
        }
        const auto* native = dynamic_cast<const ValidatedVectorMultivariateTaylorFunctionModelDP*>(
            state.normalised_mapping().raw_pointer());
        if (native == nullptr)
            throw std::invalid_argument("Affine prediction requires a native Taylor frame");
        const auto properties = native->properties();
        return {strategy, state.linear_map(), state.parameter_domain(), 0u,
                properties.absolute_sweep_threshold(), properties.supports_graded_threshold_trials(), false};
    }

    //! \brief Same continuation context, independent of orientation.
    bool same_context(const AffinePredictionFrame& other) const {
        if (strategy != other.strategy || !(domain == other.domain) ||
            symbolic_remainder != other.symbolic_remainder ||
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
    //! \brief Optional representation trials, not numerical retries.
    SizeType output_compression_trials = 0u;
    SizeType output_compression_fallbacks = 0u;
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

//! \brief Physical output map for a fresh composition.
//! \details Only rows that the caller will exactly restore from the carried
//! state may be masked. Their inherited uncertainty is not a fresh charge.
struct PreparedAffineOutput {
    Matrix<FloatDPBounds> linear;
    Vector<FloatDP> offset;

    PreparedAffineOutput(const PreconditionedState& frame, const Vector<Bool>& stationary,
                         bool restore_stationary)
        : linear(frame.linear_map()), offset(frame.centre()) {
        if (stationary.size() != offset.size())
            throw std::logic_error("Missing prepared affine stationarity evidence");
        if (restore_stationary) {
            for (SizeType i = 0u; i != linear.row_size(); ++i) {
                if (!stationary[i]) continue;
                offset[i] = FloatDP(0u, dp);
                for (SizeType j = 0u; j != linear.column_size(); ++j)
                    linear[i][j] = FloatDPBounds(0u, dp);
            }
        }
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
                                const std::vector<FloatDP>& correction, bool reach,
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

    //! \brief Whether either branch requests fresh composition accuracy.
    bool has_composition_targets() const {
        return _configuration.targets.reach.has_value() ||
               _configuration.targets.endpoint.has_value();
    }

  public:
    //! \brief Configure one independent controller, initially without history.
    explicit CoordinatedAccuracyController(CoordinatedAccuracyConfiguration configuration)
        : _configuration(std::move(configuration)) {
        validate_coordinated_accuracy_configuration(_configuration);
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
    //! the returned clock by the accepted duration. Carry directional endpoint
    //! maps through the same plan, keeping their errors uniform.
    ReconditionedAccuracyStep step_reconditioned(
        const IntegratorBase& integrator, const ValidatedIntegrationRequest& request,
        const AdaptiveReconditioningPolicy& reconditioning,
        const std::vector<bool>& protected_axes = {},
        const std::vector<ReconditioningAuxiliaryMap>& auxiliary = {});
};

} // namespace Ariadne::IntegrationDetail

#endif
