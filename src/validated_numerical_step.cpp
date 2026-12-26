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
    if constexpr (std::is_same_v<Raw, FloatDP>) {
        if (retained) physical = retained->physical;
    }
    // Only the existing DP original-procedure producer consumes a separate
    // physical tube; MP Picard consumes the inverse-transformed native tube.
    return generate_prepared_numerical_candidate(producer, prepared,
        bounded ? *bounded : fixed, slot, previous, physical, factory_projection);
}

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
    const IntegrationDetail::TypedNativeLocalAccuracyProposal<FloatMP>* proposal) const {
    using namespace IntegrationDetail;
    // The prepared geometry and carried state remain on the original solver.
    // The private retuned clone outlives the producer and its candidates.
    auto tuned = proposal ? retune_native_mp_producer(*this, native_limit, *proposal)
                          : NativeMPProducerTrial{nullptr, native_limit};
    auto producer = (tuned.solver ? *tuned.solver : *this)._mp_numerical_producer(tuned.limit);
    if (!producer)
        throw std::invalid_argument("Native MP numerical producer is not available for this integrator");
    std::optional<TypedPreparedFlowBounds<FloatMP>> prepared_bound;
    const auto generate = [&](const ValidatedIntegrationRequest& fixed, SizeType slot,
                              const std::optional<TypedNativeProposalFeedback<FloatMP>>& previous) {
        return generate_with_prepared_bound(*producer, prepared, fixed, slot, previous,
            prepare_bound, prepared_bound);
    };
    std::shared_ptr<const TypedNativeParameterFreshEvidence<FloatMP>> compression_source;
    const auto after_assembly = [&](const auto& maps, const auto&) {
        compression_source = maps.fresh && maps.fresh->output_compression ? maps.fresh : nullptr;
    };
    using Fresh = TypedNativeParameterFreshEvidence<FloatMP>;
    const auto finish_optional = [&](ValidatedIntegrationStep& tentative, const Fresh* original_fresh) {
        return complete_with_optional_native_compression<FloatMP>(tentative, original_fresh,
            compression_source.get(), prepared.numerical(),
            prepared.numerical().has_state_bound_constraint() && !_affine_configuration,
            [&](const auto& original, const auto& fresh) {
                ExponentialProfileTimer timer(ExponentialProfileStage::OutputCompression);
                return compressed_native_output_maps(original, fresh, prepared.numerical(),
                    prepared.native_symbolic_state<FloatMP>().get(), prepared.conditioning());
            },
            [&](auto& compressed, const auto&) {
                compressed._parameter_partition = tentative._parameter_partition;
            },
            [](bool) {},
            [&](auto& value, const Fresh* evidence) {
                if (!complete_fresh) return true;
                if (evidence == nullptr)
                    throw std::logic_error("Native MP completion lost its fresh evidence");
                return complete_fresh(value, *evidence);
            });
    };
    const auto minimum = _affine_numerical_retry_floor(producer->minimum_duration());
    if (complete_fresh) {
        const std::function<bool(ValidatedIntegrationStep&, const Fresh&)> finish =
            [&](ValidatedIntegrationStep& tentative, const Fresh& fresh) {
                return finish_optional(tentative, &fresh);
            };
        return this->_accept_prepared_producer<FloatMP>(prepared, producer, minimum,
            producer->maximum_error(), generate, [] {}, after_assembly, {}, nullptr, finish);
    }
    const auto finish = [&](ValidatedIntegrationStep& tentative) {
        return finish_optional(tentative, nullptr);
    };
    return this->_accept_prepared_producer<FloatMP>(prepared, producer, minimum,
        producer->maximum_error(), generate, [] {}, after_assembly, finish);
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
    std::optional<NativeParameterErrorEnvelope> local_errors;
    std::optional<CompositionAccuracyExceeded> completion_failure;
    std::shared_ptr<const NativeParameterFreshEvidence> compression_source;
    const auto before_assembly = [&] {
        if (coordinated != nullptr) {
            // Every covering, including recombination rollback, is a new
            // completion. Do not mix its records or samples with the previous one.
            coordinated->clear_completion_evidence();
            trials.record_proposal();
            completion_failure.reset();
            local_errors.reset();
        }
    };
    const auto after_assembly = [&](const NativeParameterStepMaps& maps, const NumericalCovering& covering) {
        compression_source = maps.fresh && maps.fresh->output_compression ? maps.fresh : nullptr;
        if (coordinated != nullptr) {
            local_errors = covering_parameter_errors(covering,
                [](const NumericalCertificate& certificate) { return certificate.errors; });
        }
    };
    // Translate only the controller's typed accuracy rejection at the
    // completion boundary. The native driver can first restore the children
    // or exhaust its remaining proposal slots. Other exceptions propagate.
    const auto complete_trial = [&](ValidatedIntegrationStep& tentative, const auto& operation) {
        try {
            if (!local_errors) throw std::logic_error("Missing coordinated covering evidence");
            coordinated->inspect_local_errors(tentative.time_step(), local_errors->reach, local_errors->endpoint);
            return operation();
        } catch (const CompositionAccuracyExceeded& failure) {
            completion_failure = failure;
            return false;
        }
    };
    auto finish = complete;
    auto finish_fresh = complete_fresh;
    if (coordinated != nullptr) {
        if (controlled_composition) {
            finish = {};
            finish_fresh = [&](ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh) {
                return complete_trial(tentative, [&] {
                    tentative = prepared.symbolic_state() != nullptr
                        ? PreparedSymbolicComposition::complete_controlled(tentative, fresh, *prepared.symbolic_state(),
                            request.constant_parameter_domain(), prepared.conditioning(), *coordinated)
                        : complete_prepared_interval_composition(tentative, fresh, *coordinated);
                    return complete_fresh ? complete_fresh(tentative, fresh) : (!complete || complete(tentative));
                });
            };
        } else if (complete_fresh) {
            finish_fresh = [&](ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh) {
                return complete_trial(tentative, [&] { return complete_fresh(tentative, fresh); });
            };
        } else {
            finish = [&](ValidatedIntegrationStep& tentative) {
                return complete_trial(tentative, [&] { return !complete || complete(tentative); });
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
        const auto original_errors = local_errors;
        return complete_with_optional_native_compression<FloatDP>(tentative, fresh,
            compression_source.get(), request, request.has_state_bound_constraint() && !_affine_configuration,
            [&](const auto& original, const auto& source) {
                ExponentialProfileTimer timer(ExponentialProfileStage::OutputCompression);
                return compressed_native_output_maps(original, source, request,
                    prepared.symbolic_state(), prepared.conditioning());
            },
            [&](auto& compressed, const auto& compressed_fresh) {
                compressed._parameter_partition = tentative._parameter_partition;
                if (coordinated != nullptr) {
                    ++coordinated->attempt.output_compression_trials;
                    local_errors = native_additive_error_envelope(compressed_fresh.points,
                        compressed_fresh.correction);
                    if (!local_errors) throw FlowTimeStepException("Nonfinite compressed local evidence");
                }
            },
            [&](bool attempted) {
                local_errors = original_errors;
                completion_failure.reset();
                if (attempted && coordinated != nullptr) {
                    ++coordinated->attempt.output_compression_fallbacks;
                    coordinated->clear_completion_evidence();
                    trials.record_proposal();
                }
            }, operation);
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
    const NativeParameterRestartPolicy restart{
        coordinated != nullptr ? SizeType(coordinated->configuration.local->retry_limit +
                                           coordinated->configuration.retry_limit) : SizeType(0u),
        [&](const StepSizeType& duration, bool temporal_retry_available) -> std::optional<NativeParameterRestartPlan> {
            if (!completion_failure) return std::nullopt;
            auto cap = duration;
            if (!trials.retry_at_boundary(*completion_failure, cap, minimum, temporal_retry_available))
                throw *completion_failure;
            // All old candidates and proofs have already left scope. Rebuild
            // even for a shorter-duration retry so the producer's proposal
            // cursor cannot retain data from the rejected transaction.
            auto replacement = trials.retuned_clone(*this);
            auto next = replacement ? replacement->_numerical_producer() : _numerical_producer();
            if (!next || next->minimum_duration() != producer_minimum ||
                next->maximum_temporal_retries() != temporal_limit)
                throw std::logic_error("Retuning changed the native temporal contract");
            producer = std::move(next); // destroy old producer before its clone
            tuned = std::move(replacement);
            completion_failure.reset();
            local_errors.reset();
            trials.record_proposal();
            return NativeParameterRestartPlan{cap, native_limit(), producer->candidate_count(),
                                              producer->strict_maximum_error()};
        }};
    return _accept_prepared_producer<FloatDP>(prepared, producer, minimum, native_limit(),
        generate, before_assembly, after_assembly, finish, nullptr,
        finish_fresh, coordinated != nullptr ? &restart : nullptr);
}

} // namespace Ariadne
