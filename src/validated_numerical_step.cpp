/***************************************************************************
 *            src/validated_numerical_step.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/validated_numerical_step.cpp
 *  @brief Common numerical producer transaction and completion policy.
 */

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

#include "bounding_search_context.hpp"
#include "coordinated_accuracy_controller.hpp"
#include "flow_argument_coordinates.hpp"
#include "function/symbolic_function.hpp"
#include "function/taylor_function.hpp"
#include "integration/exponential_integration_profile.hpp"
#include "integration/integrator.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "integration/validated_integration_request.hpp"
#include "native_parameter_step.hpp"
#include "numerical_producer.hpp"

namespace Ariadne {
namespace IntegrationDetail {

//! \brief One duration-scoped explicit bound preparation for either arithmetic.
//! \details Retain the tube across alternatives at the same duration; a failed
//! proof rejects the proposal, and the common retry ladder owns the duration.
template<class Raw>
std::optional<NumericalCandidateHandle> generate_with_prepared_bound(
    NumericalProducerInterface<Raw>& producer, const PreparedNumericalStep& prepared,
    const ValidatedIntegrationRequest& fixed, SizeType slot,
    const std::optional<TypedNativeProposalFeedback<Raw>>& previous,
    const std::function<std::optional<TypedPreparedFlowBounds<Raw>>(const StepSizeType&)>& prepare_bound,
    std::optional<TypedPreparedFlowBounds<Raw>>& retained,
    const ValidatedVectorMultivariateFunctionPatch* factory_projection = nullptr) {
    if (prepare_bound && slot == 0u)
        retained = prepare_bound(fixed.time_step());
    ScopedBoundingSearch::FixedProposal bounding_proposal;
    if (prepare_bound && !retained) return std::nullopt;
    std::optional<ValidatedIntegrationRequest> bounded;
    if (retained) bounded.emplace(CertifiedFlowBoundAccess::fixed(fixed, retained->local));
    std::optional<UpperBoxType> physical;
    std::optional<Vector<FloatMPBounds>> mp_physical;
    if (retained && retained->physical) {
        if constexpr (std::is_same_v<Raw, FloatDP>)
            physical = retained->physical;
        else
            mp_physical = cast_singleton(*retained->physical);
    }
    return generate_prepared_numerical_candidate(producer, prepared,
        bounded ? *bounded : fixed, slot, previous, physical, factory_projection, mp_physical);
}

//! \brief Attempt-local evidence and completion restart policy shared by DP/MP.
//! \details Only a typed accuracy rejection can trigger retuning. Optional
//! compression and recombination restore original evidence before retry.
template<class Raw, class Candidate, class Trials>
struct PreparedCoordinatedCompletion {
    using Fresh = TypedNativeParameterFreshEvidence<Raw>;
    using Envelope = TypedNativeParameterErrorEnvelope<Raw>;
    Candidate* candidate;
    Trials& trials;
    std::optional<Envelope> errors = std::nullopt;
    std::optional<CompositionAccuracyExceeded> failure = std::nullopt;
    std::shared_ptr<const Fresh> compression_source = nullptr;

    void reset_attempt() {
        candidate->clear_completion_evidence();
        trials.record_proposal();
    }

    void before_assembly() {
        if (candidate == nullptr) return;
        reset_attempt();
        failure.reset();
        errors.reset();
    }

    void after_assembly(const TypedNativeParameterStepMaps<Raw>& maps,
                        const TypedNumericalCovering<Raw>& covering) {
        compression_source = maps.fresh && maps.fresh->output_compression ? maps.fresh : nullptr;
        if (candidate != nullptr)
            errors = covering_parameter_errors(covering,
                [](const TypedNumericalCertificate<Raw>& certificate) { return certificate.errors; });
    }

    template<class Operation>
    bool complete_trial(ValidatedIntegrationStep& tentative, const Operation& operation) {
        if (candidate == nullptr) return operation();
        try {
            if (!errors) throw std::logic_error("Missing coordinated covering evidence");
            candidate->inspect_local_errors(tentative.time_step(), errors->reach, errors->endpoint);
            return operation();
        } catch (const CompositionAccuracyExceeded& rejected) {
            failure = rejected;
            return false;
        }
    }

    void prepare_compression(const Fresh& compressed) {
        if (candidate == nullptr) return;
        ++candidate->attempt.output_compression_trials;
        errors = typed_native_additive_error_envelope(*compressed.points, compressed.correction);
        if (!errors) throw FlowTimeStepException("Nonfinite compressed local evidence");
    }

    void rollback_compression(const std::optional<Envelope>& original_errors, bool attempted) {
        errors = original_errors;
        failure.reset();
        if (attempted && candidate != nullptr) {
            ++candidate->attempt.output_compression_fallbacks;
            reset_attempt();
        }
    }

    SizeType maximum_restarts() const {
        if (candidate == nullptr) return SizeType(0u);
        const auto& configuration = candidate->configuration;
        return SizeType(configuration.retry_limit +
            (configuration.local ? configuration.local->retry_limit : 0u));
    }

    //! \brief Replace a producer only after all old candidates/proofs left scope.
    template<class Producer, class Tuned, class Retune, class Make, class Limit>
    std::optional<TypedNativeParameterRestartPlan<Raw>> restart(
        const StepSizeType& duration, bool temporal_retry_available,
        const StepSizeType& minimum, const StepSizeType& producer_minimum,
        const std::optional<SizeType>& temporal_limit,
        Producer& producer, Tuned& tuned, const Retune& retune, const Make& make, const Limit& limit) {
        if (!failure) return std::nullopt;
        auto cap = duration;
        if (!trials.retry_at_boundary(*failure, cap, minimum, temporal_retry_available))
            throw *failure;
        auto replacement = retune();
        auto next = make(replacement);
        if (!next || next->minimum_duration() != producer_minimum ||
            next->maximum_temporal_retries() != temporal_limit)
            throw std::logic_error("Retuning changed the native temporal contract");
        producer = std::move(next); // destroy old producer before its clone
        tuned = std::move(replacement);
        failure.reset();
        errors.reset();
        trials.record_proposal();
        return TypedNativeParameterRestartPlan<Raw>{cap, limit(), producer->candidate_count(),
                                                   producer->strict_maximum_error()};
    }
};

} // namespace IntegrationDetail

std::unique_ptr<IntegrationDetail::NumericalProducer> IntegratorBase::_numerical_producer() const {
    return nullptr;
}

std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
IntegratorBase::_mp_numerical_producer(const FloatMP&) const {
    return nullptr;
}

StepSizeType IntegratorBase::_affine_numerical_retry_floor(const StepSizeType& method_floor) const {
    return _effective_numerical_retry_floor(_affine_configuration
        ? std::max(method_floor, StepSizeType(_affine_configuration->minimum_step.value()))
        : method_floor);
}

ValidatedIntegrationStep IntegratorBase::_accept_mp_producer(
    const IntegrationDetail::PreparedNumericalStep& prepared, const FloatMP& native_limit,
    const std::function<bool(ValidatedIntegrationStep&,
        const IntegrationDetail::TypedNativeParameterFreshEvidence<FloatMP>&)>& complete_fresh,
    const std::function<std::optional<IntegrationDetail::TypedPreparedFlowBounds<FloatMP>>(
        const StepSizeType&)>& prepare_bound,
    const IntegrationDetail::TypedNativeLocalAccuracyProposal<FloatMP>* proposal,
    IntegrationDetail::TypedNativeCoordinatedAccuracyCandidate<FloatMP>* coordinated) const {
    using namespace IntegrationDetail;
    using Raw = FloatMP;
    const auto& request = prepared.numerical();
    const auto symbolic = prepared.native_symbolic_state<Raw>();
    const bool controlled_composition = coordinated != nullptr &&
        coordinated->supports_prepared_composition() && !_affine_configuration &&
        (symbolic || (std::holds_alternative<IntervalRemainderPolicy>(_remainder_policy) &&
                      prepared.has_initial_mapping()));
    const bool controlled_affine_completion = coordinated != nullptr &&
        coordinated->supports_prepared_composition() && _affine_configuration &&
        prepared.has_initial_mapping() && complete_fresh;
    std::optional<TypedNativeLocalAccuracyProposal<Raw>> initial;
    if (coordinated != nullptr) {
        if (proposal != nullptr ||
            (!coordinated->supports_prepared_local_only() && !controlled_composition && !controlled_affine_completion))
            throw std::invalid_argument("Unsupported prepared native MP controller composition configuration");
        validate_coordinated_accuracy_precision(coordinated->configuration, native_limit.precision());
        if (coordinated->configuration.local)
            initial = coordinated->initial_proposal(native_mp_local_accuracy_baseline(*this, native_limit),
                native_limit.precision());
    }
    NativeCoordinatedTrials<Raw> trials(coordinated, request.step_size_is_maximum(),
        StepSizeType(DEFAULT_MINIMUM_STEP_SIZE.value()), std::move(initial));
    trials.record_proposal();
    const auto retune = [&]() {
        const auto* active = trials.proposal() ? &*trials.proposal() : proposal;
        return active ? retune_native_mp_producer(*this, native_limit, *active)
                      : NativeMPProducerTrial{nullptr, native_limit};
    };
    const auto make = [&](const NativeMPProducerTrial& trial) {
        return (trial.solver ? *trial.solver : *this)._mp_numerical_producer(trial.limit);
    };
    auto tuned = retune();
    auto producer = make(tuned);
    if (!producer)
        throw std::invalid_argument("Native MP numerical producer is not available for this integrator");
    std::optional<TypedPreparedFlowBounds<FloatMP>> prepared_bound;
    const auto generate = [&](const ValidatedIntegrationRequest& fixed, SizeType slot,
                              const std::optional<TypedNativeProposalFeedback<FloatMP>>& previous) {
        return generate_with_prepared_bound(*producer, prepared, fixed, slot, previous,
            prepare_bound, prepared_bound);
    };
    PreparedCoordinatedCompletion<Raw, TypedNativeCoordinatedAccuracyCandidate<Raw>,
        NativeCoordinatedTrials<Raw>> completion{coordinated, trials};
    const auto before_assembly = [&] { completion.before_assembly(); };
    const auto after_assembly = [&](const auto& maps, const auto& covering) {
        completion.after_assembly(maps, covering);
    };
    using Fresh = TypedNativeParameterFreshEvidence<Raw>;
    const auto finish_optional = [&](ValidatedIntegrationStep& tentative, const Fresh* original_fresh) {
        const auto original_errors = completion.errors;
        return complete_with_optional_native_compression<Raw>(tentative, original_fresh,
            completion.compression_source.get(), request,
            request.has_state_bound_constraint() && !_affine_configuration,
            [&](const auto& original, const auto& fresh) {
                ExponentialProfileTimer timer(ExponentialProfileStage::OutputCompression);
                return compressed_native_output_maps(original, fresh, request,
                    prepared.native_symbolic_state<Raw>().get(), prepared.conditioning());
            },
            [&](auto& compressed, const auto& fresh) {
                compressed._parameter_partition = tentative._parameter_partition;
                completion.prepare_compression(fresh);
            },
            [&](bool attempted) { completion.rollback_compression(original_errors, attempted); },
            [&](auto& value, const Fresh* evidence) {
                return completion.complete_trial(value, [&] {
                    if (controlled_composition || complete_fresh) {
                        if (evidence == nullptr)
                            throw std::logic_error("Native MP completion lost its fresh evidence");
                        if (controlled_composition)
                            value = symbolic
                                ? PreparedSymbolicComposition::complete_controlled_native<Raw>(
                                    value, *evidence, *symbolic, request.constant_parameter_domain(),
                                    prepared.conditioning(), *coordinated)
                                : complete_prepared_interval_composition_native<Raw>(value, *evidence, *coordinated);
                        if (complete_fresh) return complete_fresh(value, *evidence);
                    }
                    return true;
                });
            });
    };
    const auto producer_minimum = producer->minimum_duration();
    const auto temporal_limit = producer->maximum_temporal_retries();
    const auto minimum = _affine_numerical_retry_floor(producer_minimum);
    const auto limit = [&] { return producer->maximum_error(); };
    const TypedNativeParameterRestartPolicy<Raw> restart{completion.maximum_restarts(),
        [&](const StepSizeType& duration, bool temporal_retry_available) {
            return completion.restart(duration, temporal_retry_available, minimum, producer_minimum,
                temporal_limit, producer, tuned, retune, make, limit);
        }};
    if (complete_fresh || controlled_composition) {
        const std::function<bool(ValidatedIntegrationStep&, const Fresh&)> finish =
            [&](ValidatedIntegrationStep& tentative, const Fresh& fresh) {
                return finish_optional(tentative, &fresh);
            };
        return this->_accept_prepared_producer<Raw>(prepared, producer, minimum,
            limit(), generate, before_assembly, after_assembly, {}, nullptr, finish,
            coordinated ? &restart : nullptr);
    }
    const auto finish = [&](ValidatedIntegrationStep& tentative) {
        return finish_optional(tentative, nullptr);
    };
    return this->_accept_prepared_producer<Raw>(prepared, producer, minimum,
        limit(), generate, before_assembly, after_assembly, finish, nullptr, {},
        coordinated ? &restart : nullptr);
}

ValidatedIntegrationStep IntegratorBase::_accept_numerical_producer(const IntegrationDetail::PreparedNumericalStep& prepared,
    const std::function<bool(ValidatedIntegrationStep&)>& complete,
    const std::function<bool(ValidatedIntegrationStep&, const IntegrationDetail::NativeParameterFreshEvidence&)>& complete_fresh,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated,
    const std::function<std::optional<IntegrationDetail::PreparedFlowBounds>(const StepSizeType&)>& prepare_bound) const {
    using namespace IntegrationDetail;
    const auto& request = prepared.numerical();
    // Native factories created by the solver already satisfy the
    // representation contract. An explicitly configured external factory
    // is checked on the actual numerical chart, once per transaction.
    // Keep an implicit exact projection separate from inherited geometry.
    std::optional<ValidatedVectorMultivariateFunctionPatch> factory_projection;
    if (!_native_taylor_factory && request.field_as<ValidatedVectorMultivariateFunction>() != nullptr) {
        // A carried/prepared map replaces the implicit projection. Still
        // check the external factory's representation, but do not require
        // its unused local projection to have zero rounding remainder.
        const bool implicit = !prepared.has_initial_mapping();
        auto checked = checked_native_factory_projection(function_factory(),
            product(request.initial(), request.constant_parameter_domain()), request.initial().dimension(), implicit);
        if (implicit) factory_projection = std::move(checked);
    }
    const bool controlled_composition = coordinated != nullptr &&
        coordinated->supports_prepared_composition() && !_affine_configuration &&
        ((std::holds_alternative<IntervalRemainderPolicy>(_remainder_policy) &&
          (request.has_initial_mapping() || prepared.conditioning() != nullptr)) ||
         (std::holds_alternative<SymbolicRemainderPolicy>(_remainder_policy) && prepared.symbolic_state() != nullptr));
    // The affine completion owns the physical reconstruction, so the
    // common driver must not apply the ordinary native-chart composition.
    const bool controlled_affine_completion = coordinated != nullptr &&
        coordinated->supports_prepared_composition() && _affine_configuration &&
        complete_fresh;
    if (coordinated != nullptr && !coordinated->supports_prepared_local_only() &&
        !controlled_composition && !controlled_affine_completion)
        throw std::invalid_argument("Unsupported prepared controller composition configuration");
    if (complete && complete_fresh)
        throw std::invalid_argument("Numerical transaction requires one completion operation");
    // Retune only the numerical producer, never the carried state or frame.
    // The existing controller owns the proposal and the native transaction
    // owns the covering, alternatives and duration. No outer trial loop.
    CoordinatedNativeTrials trials(*this, coordinated, request.step_size_is_maximum(),
                                   StepSizeType(DEFAULT_MINIMUM_STEP_SIZE.value()));
    trials.record_proposal();
    auto tuned = trials.retuned_clone(*this);
    auto producer = tuned ? tuned->_numerical_producer() : _numerical_producer();
    if (!producer) throw std::logic_error("Native numerical producer has not been migrated");
    // Prepare an optional prescribed numerical tube once per duration's
    // proposal sequence. It is an input to the native theorem, not an
    // acceptance certificate or an independent adaptive search.
    std::optional<PreparedFlowBounds> prepared_bound;
    const auto generate = [&](const ValidatedIntegrationRequest& fixed, SizeType proposal_index,
                              const std::optional<NativeProposalFeedback>& previous) -> std::optional<NumericalCandidateHandle> {
        return generate_with_prepared_bound(*producer, prepared, fixed, proposal_index, previous,
            prepare_bound, prepared_bound, factory_projection ? &*factory_projection : nullptr);
    };
    PreparedCoordinatedCompletion<FloatDP, CoordinatedAccuracyCandidate, CoordinatedNativeTrials>
        completion{coordinated, trials};
    const auto before_assembly = [&] { completion.before_assembly(); };
    const auto after_assembly = [&](const NativeParameterStepMaps& maps, const NumericalCovering& covering) {
        completion.after_assembly(maps, covering);
    };
    auto finish = complete;
    auto finish_fresh = complete_fresh;
    if (coordinated != nullptr) {
        if (controlled_composition) {
            finish = {};
            finish_fresh = [&](ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh) {
                return completion.complete_trial(tentative, [&] {
                    tentative = prepared.symbolic_state() != nullptr
                        ? PreparedSymbolicComposition::complete_controlled(tentative, fresh, *prepared.symbolic_state(),
                            request.constant_parameter_domain(), prepared.conditioning(), *coordinated)
                        : complete_prepared_interval_composition(tentative, fresh, *coordinated);
                    return complete_fresh ? complete_fresh(tentative, fresh) : (!complete || complete(tentative));
                });
            };
        } else if (complete_fresh) {
            finish_fresh = [&](ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh) {
                return completion.complete_trial(tentative, [&] { return complete_fresh(tentative, fresh); });
            };
        } else {
            finish = [&](ValidatedIntegrationStep& tentative) {
                return completion.complete_trial(tentative, [&] { return !complete || complete(tentative); });
            };
        }
    }
    // Optional output compression is a representation trial INSIDE the
    // same covering completion. Run the existing completion on the exact
    // compressed operands; a refusal restores the original evidence before
    // the original completion runs. No new leaf, proposal or retry is used.
    const auto finish_optional = [&](ValidatedIntegrationStep& tentative,
                                     const NativeParameterFreshEvidence* fresh,
                                     const auto& operation) {
        const auto original_errors = completion.errors;
        return complete_with_optional_native_compression<FloatDP>(tentative, fresh,
            completion.compression_source.get(), request, request.has_state_bound_constraint() && !_affine_configuration,
            [&](const auto& original, const auto& source) {
                ExponentialProfileTimer timer(ExponentialProfileStage::OutputCompression);
                return compressed_native_output_maps(original, source, request,
                    prepared.symbolic_state(), prepared.conditioning());
            },
            [&](auto& compressed, const auto& compressed_fresh) {
                compressed._parameter_partition = tentative._parameter_partition;
                completion.prepare_compression(compressed_fresh);
            },
            [&](bool attempted) { completion.rollback_compression(original_errors, attempted); }, operation);
    };
    if (finish_fresh) {
        const auto original_finish = finish_fresh;
        finish_fresh = [&, original_finish](ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh) {
            return finish_optional(tentative, &fresh, [&](auto& value, const NativeParameterFreshEvidence* evidence) {
                return original_finish(value, *evidence);
            });
        };
    } else {
        const auto original_finish = finish;
        finish = [&, original_finish](ValidatedIntegrationStep& tentative) {
            return finish_optional(tentative, nullptr, [&](auto& value, const NativeParameterFreshEvidence*) {
                return !original_finish || original_finish(value);
            });
        };
    }
    // Affine completion is part of the same retry transaction. Its minimum
    // duration cannot be bypassed by the native producer's smaller minimum.
    const auto producer_minimum = producer->minimum_duration();
    const auto temporal_limit = producer->maximum_temporal_retries();
    const auto minimum = _affine_numerical_retry_floor(producer_minimum);
    const auto native_limit = [&]() -> std::optional<FloatDP> {
        if (const auto limit = producer->maximum_error()) return limit;
        if (const auto settings = (tuned ? *tuned : *this).local_accuracy_settings()) {
            if (settings->step_maximum_error) return FloatDP(*settings->step_maximum_error, dp);
        }
        return std::nullopt;
    };
    const NativeParameterRestartPolicy restart{completion.maximum_restarts(),
        [&](const StepSizeType& duration, bool temporal_retry_available) {
            return completion.restart(duration, temporal_retry_available, minimum, producer_minimum,
                temporal_limit, producer, tuned,
                [&] { return trials.retuned_clone(*this); },
                [&](const auto& replacement) {
                    return replacement ? replacement->_numerical_producer() : _numerical_producer();
                }, native_limit);
        }};
    return _accept_prepared_producer<FloatDP>(prepared, producer, minimum, native_limit(),
        generate, before_assembly, after_assembly, finish, nullptr,
        finish_fresh, coordinated != nullptr ? &restart : nullptr);
}

} // namespace Ariadne
