/***************************************************************************
 *            integrator.cpp
 *
 *  Copyright  2006-20  Pieter Collins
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

/** @file src/ordinary_additive_producer.hpp
 *  @brief Shared additive numerical producer construction.
 */

#ifndef ARIADNE_ORDINARY_ADDITIVE_PRODUCER_HPP
#define ARIADNE_ORDINARY_ADDITIVE_PRODUCER_HPP

#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include "native_flow_chart.hpp"
#include "numerical_producer.hpp"

namespace Ariadne::IntegrationDetail {

template<class NativeCandidate>
const auto& ordinary_native_point(const NativeCandidate& candidate) {
    if constexpr (requires { candidate.point(); }) return candidate.point();
    else return candidate.point;
}

template<class Evidence>
const auto& ordinary_native_radii(const Evidence& proof) {
    if constexpr (requires { proof.radii(); }) return proof.radii();
    else return proof.radii;
}

//! \brief Normalize a single uniform radius vector or a per-slab envelope.
template<class Raw, class Evidence>
TypedNativeParameterErrorEnvelope<Raw> ordinary_native_correction(const Evidence& proof) {
    if constexpr (std::is_same_v<Evidence, TypedNativeParameterErrorEnvelope<Raw>>)
        return proof;
    else {
        const auto& radii = ordinary_native_radii(proof);
        return {{radii}, radii};
    }
}

//! \brief Representation and method-specific constraints of an additive point.
//! \details The elapsed-last convention is shared by posterior methods;
//! it does not change the common covering, composition or retry policy.
struct OrdinaryAdditiveLayout {
    bool elapsed_time_last = false;
    bool check_corrected_ranges = false;
    StepSizeType minimum = StepSizeType(DEFAULT_MINIMUM_STEP_SIZE.value());
    SizeType retries = 63u;
    bool retain_flow_representation = true;
};

//! \brief Shared ordinary additive composition and complete local error budget.
//! \details The numerical recurrence and leaf proof remain native to each
//! method; this adapter knows only the fixed point and additive evidence.
//! The native candidate must retain the supplied immutable mapping unchanged
//! as its splitting_map() (a value-copy is sufficient). The full-chart
//! Bernstein observation belongs to that mapping, not to the local flow.
template<class NativeCandidate, class LeafEvidence,
         class Raw = FloatDP, class PrepareNative, class EvaluateNative, class PreferredNative = std::nullptr_t>
std::unique_ptr<IntegrationDetail::NumericalProducerInterface<Raw>> make_ordinary_additive_producer(
    const std::type_identity_t<std::optional<Raw>>& limit,
    PrepareNative prepare_native, EvaluateNative evaluate_native, SizeType candidate_count = 1u,
    bool strict_maximum_error = false, bool extended_chart = false,
    const ValidatedFunctionPatchFactory* native_factory = nullptr,
    OrdinaryAdditiveLayout layout = {},
    std::type_identity_t<std::optional<TypedNativeParameterOutputCompression<Raw>>> output_compression = std::nullopt,
    PreferredNative evaluate_preferred = nullptr) {
    using namespace IntegrationDetail;
    using Model = std::decay_t<decltype(ordinary_native_point(std::declval<const NativeCandidate&>()))>;
    using Maps = TypedNativeParameterAdditiveMaps<Model>;
    using Composition = TypedNativeParameterAdditiveComposition<Model>;
    using Envelope = TypedNativeParameterErrorEnvelope<Raw>;
    using Proof = NativeParameterErrorProof<LeafEvidence, Raw>;
    using Feedback = TypedNativeProposalFeedback<Raw>;
    using StateObservation = std::conditional_t<std::is_same_v<Raw, FloatDP>,
        ExactBoxType, typename Model::RangeType>;
    static_assert(std::is_same_v<Raw, RawFloat<typename Model::PrecisionType>>);
    struct SeriesCandidate {
        NativeCandidate native;
        std::shared_ptr<const Maps> local;
        // Only a genuinely composed interval map needs separate storage.
        std::optional<Maps> composed;
        std::shared_ptr<const Composition> interval_composition;
        StepSizeType initial_time;
        SizeType time_index;
        bool explicit_time;
        ExactBoxType parameters;
        StepSizeType time_offset;
        ExactBoxType native_parameters;
        ExactBoxType carried_parameters;
        std::optional<ValidatedVectorMultivariateFunctionPatch> conditioning;
        std::shared_ptr<const SymbolicRemainderPolicy::Function<Raw>> symbolic;
        bool native_explicit_time;
        SizeType native_time_index;
        SeriesFlowChart reference_chart;
        // Exact full-chart Bernstein depth-zero observation retained during
        // proposal generation; absent for fresh requests.
        std::optional<StateObservation> full_state_observation;
        const Maps& carried() const { return composed ? *composed : *local; }
        const StepSizeType& time_step() const { return native.time_step(); }
        const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return native.splitting_map(); }
    };
    auto generate = [prepare_native, extended_chart, native_factory, layout](const FixedNumericalRequest& request, SizeType proposal_index,
                      const std::optional<Feedback>& previous) mutable -> std::optional<SeriesCandidate> {
        const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
        if (field == nullptr || (!extended_chart && (request.has_explicit_time() || request.has_bounding_box() ||
            request.has_native_mp_bounding_box() || request.constant_parameter_domain().dimension() != 0u))) {
            throw std::invalid_argument("Unsupported additive numerical producer chart or supplied bound");
        }
        const auto& native_parameters = request.constant_parameter_domain();
        const auto parameters = request.carried_parameter_domain();
        if (layout.elapsed_time_last &&
            ((!request.has_explicit_time() && native_parameters.dimension() != 0u) ||
             parameters.dimension() != native_parameters.dimension()))
            throw std::invalid_argument("Invalid elapsed-last equation chart");
        const auto symbolic = request.template native_symbolic_state<Raw>();
        if (request.has_symbolic_state() && !symbolic)
            throw std::invalid_argument("Symbolic source and producer arithmetic differ");
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            if (request.has_native_mp_bounding_box() || request.mp_affine_context())
                throw std::invalid_argument("Native MP state tube or affine context requires MP producer");
        } else {
            if (request.affine_context())
                throw std::invalid_argument("Native MP producer cannot use legacy DP affine provenance");
        }
        const auto mapping = [&]() {
            if (!request.has_initial_mapping() && request.factory_projection() == nullptr) {
                // A supplied native factory is usable at either precision.
                // Existing DP callers omit it and retain their original
                // projection; MP must never fall back to a DP projection.
                if (native_factory != nullptr)
                    return native_factory->create_projection(product(request.initial(), parameters),
                        range(0u, request.initial().dimension()));
                if constexpr (!std::is_same_v<Raw, FloatDP>)
                    throw std::logic_error("Missing native projection factory");
            }
            return native_initial_mapping(request);
        }();
        std::optional<StateObservation> full_state_observation;
        const auto initial = [&]() {
            if constexpr (std::is_same_v<Raw, FloatDP>) {
                return native_initial_domain(request, mapping, full_state_observation);
            } else {
                const auto& concrete = native_picard_model<Model>(mapping);
                if (!request.has_initial_mapping()) {
                    // A fresh factory projection has exact original coordinates.
                    if (!definitely(concrete.domain() == product(request.initial(), parameters)) ||
                        concrete.result_size() != request.initial().dimension())
                        throw std::invalid_argument("Invalid native projection chart");
                    for (SizeType i = 0u; i != concrete.result_size(); ++i)
                        if (concrete.model(i).error().raw() != Raw(0u, concrete.precision()))
                            throw std::invalid_argument("Inexact native factory projection");
                    return request.initial();
                }
                const auto default_range = [&]() {
                    AffineProfileTimer timer(AffineProfileStage::ProducerInitialDefaultRange);
                    return outward_function_chart(concrete.range(), concrete.precision());
                }();
                const auto chart = concrete.domain();
                {
                    AffineProfileTimer timer(AffineProfileStage::ProducerInitialBernsteinObservation);
                    full_state_observation = carried_argument_range(concrete, chart, chart);
                }
                const auto observed = hull(default_range,
                    outward_function_chart(*full_state_observation, concrete.precision()));
                return symbolic ? hull(request.initial(), observed) : observed;
            }
        }();
        const StepSizeType native_start = request.has_explicit_time() && !layout.elapsed_time_last
            ? request.initial_time() : StepSizeType(0u);
        const StepSizeType native_end = native_start + request.time_step();
        // Only coordinates of the function domain must be representable
        // in DP. Do not recover the elapsed-last equation clock from it.
        const FloatDP chart_start(native_start, down, dp), chart_end(native_end, down, dp);
        if (!is_finite(chart_start) || !is_finite(chart_end) ||
            Dyadic(chart_start) != native_start || Dyadic(chart_end) != native_end)
            return std::nullopt;
        const SeriesFlowChart reference_chart{initial, ExactIntervalType(chart_start, chart_end), native_parameters,
            request.has_bounding_box() ? std::optional<UpperBoxType>(request.bounding_box()) : std::nullopt,
            request.affine_context(), request.certified_physical_bound(initial),
            request.has_native_mp_bounding_box()
                ? std::optional<Vector<FloatMPBounds>>(request.native_mp_bounding_box()) : std::nullopt,
            (request.has_bounding_box() || request.has_native_mp_bounding_box()) &&
                !request.has_state_bound_constraint(), request.mp_affine_context(),
            request.certified_mp_physical_bound(initial),
            layout.elapsed_time_last ? std::optional<StepSizeType>(request.initial_time()) : std::nullopt};
        try {
            auto native = [&]() {
                AffineProfileTimer local_timer(AffineProfileStage::ProducerLocalGeneration);
                return prepare_native(*field, mapping, reference_chart, proposal_index, previous);
            }();
            if (!native) return std::nullopt;
            const SizeType time_index = initial.dimension() +
                (layout.elapsed_time_last ? native_parameters.dimension() : 0u);
            const ExactIntervalType forward_time = layout.elapsed_time_last
                ? ExactIntervalType(0u, request.time_step()) : reference_chart.time;
            // A method can supply certified reference slabs and its own
            // independently generated endpoint, or a single immutable point.
            // Forward restriction, composition and acceptance remain common.
            auto local_value = [&]() -> Maps {
                AffineProfileTimer local_map_timer(AffineProfileStage::ProducerLocalMapPreparation);
                if constexpr (requires { native->native_maps(); }) {
                    return native->native_maps();
                } else {
                    const auto& point = ordinary_native_point(*native);
                    auto forward_domain = point.domain();
                    forward_domain[time_index] = forward_time;
                    auto forward_point = [&]() -> Model {
                        if (layout.elapsed_time_last) return point;
                        AffineProfileTimer restriction_timer(AffineProfileStage::ProducerLocalForwardRestriction);
                        return restriction(point, forward_domain);
                    }();
                    auto endpoint = [&]() {
                        AffineProfileTimer section_timer(AffineProfileStage::ProducerLocalEndpointSection);
                        return partial_evaluate(forward_point, time_index, StepSizeType(forward_time.upper_bound()));
                    }();
                    std::vector<Model> reaches;
                    reaches.push_back(std::move(forward_point));
                    return {std::move(reaches), std::move(endpoint)};
                }
            }();
            auto local = std::make_shared<const Maps>(std::move(local_value));
            const auto composition = [&]() -> std::shared_ptr<const Composition> {
                AffineProfileTimer argument_timer(AffineProfileStage::ProducerArgumentPreparation);
                if (!request.has_initial_mapping() || symbolic) return nullptr;
                std::vector<TypedNativeParameterAdditiveBranch<Model>> branches;
                if constexpr (requires { native->native_maps(); }) {
                    branches.reserve(local->reaches.size());
                    for (const auto& slab : local->reaches)
                        branches.push_back(native_additive_branch(slab, mapping, parameters, time_index,
                            slab.domain()[time_index], request.conditioning()));
                } else {
                    branches.push_back(native_additive_branch(ordinary_native_point(*native), mapping,
                        parameters, time_index, forward_time, request.conditioning()));
                }
                return std::make_shared<const Composition>(Composition{
                    std::move(branches), native_additive_branch(local->endpoint, mapping, parameters,
                        std::nullopt, std::nullopt, request.conditioning())});
            }();
            auto composed = [&]() -> std::optional<Maps> {
                if (!composition) return std::nullopt;
                AffineProfileTimer assembly_timer(AffineProfileStage::ProducerCarriedMapAssembly);
                return prepare_native_additive_maps(*composition);
            }();
            const SizeType carried_time = request.has_initial_mapping() ? mapping.argument_size() : time_index;
            const StepSizeType offset = request.has_explicit_time() && !layout.elapsed_time_last
                ? StepSizeType(0u) : request.initial_time();
            return SeriesCandidate{std::move(*native), std::move(local), std::move(composed), composition, request.initial_time(),
                carried_time, request.result_has_explicit_time(), request.result_parameter_domain(), offset,
                native_parameters, parameters, request.conditioning() != nullptr
                    ? std::optional<ValidatedVectorMultivariateFunctionPatch>(*request.conditioning()) : std::nullopt,
                symbolic, request.has_explicit_time(), time_index, reference_chart, std::move(full_state_observation)};
        } catch (const FlowTimeStepException&) {
            return std::nullopt;
        }
    };
    const auto certify = [evaluate_native, evaluate_preferred, layout](const SeriesCandidate& candidate, const ExactBoxType& domain,
        const std::optional<Raw>& active_limit, bool strict) -> std::optional<Proof> {
        // The preferred evaluator is intentionally absent for single-certificate producers.
        if constexpr (std::is_same_v<PreferredNative, std::nullptr_t>) {
            (void)evaluate_preferred;
            (void)active_limit;
            (void)strict;
        }
        AffineProfileTimer local_timer(AffineProfileStage::ProducerLocalCertification);
        const auto complete_proof = [&](std::optional<LeafEvidence> proof) -> std::optional<Proof> {
            local_timer.stop();
            if (!proof) return std::nullopt;
            const Envelope correction = ordinary_native_correction<Raw>(*proof);
            auto local_error = typed_native_additive_error_envelope(*candidate.local, correction);
            if (!local_error) return std::nullopt;
            // Without composition the carried and local maps are identical.
            // Preserve both reported envelopes, but evaluate the arithmetic once.
            std::optional<Envelope> carried_error;
            if (!candidate.symbolic)
                carried_error = candidate.composed
                    ? typed_native_additive_error_envelope(*candidate.composed, correction) : local_error;
            if (!candidate.symbolic && !carried_error) return std::nullopt;
            if (layout.check_corrected_ranges) {
                // Validate complete corrected local maps, not a local replacement
                // of the fixed point. Internal existence tubes are not hard bounds.
                const auto checked_range = [](Model patch, const std::vector<Raw>& errors)
                    -> std::optional<typename Model::RangeType> {
                    for (SizeType i = 0u; i != patch.result_size(); ++i)
                        patch.model(i).set_error(Error<Raw>(errors[i]));
                    const auto enclosure = patch.range();
                    for (SizeType i = 0u; i != enclosure.dimension(); ++i) {
                        const auto lo = enclosure[i].lower_bound().raw();
                        const auto hi = enclosure[i].upper_bound().raw();
                        if (lo.precision() != patch.precision() || hi.precision() != patch.precision() ||
                            !is_finite(lo) || !is_finite(hi) || !(lo <= hi)) return std::nullopt;
                    }
                    return enclosure;
                };
                const auto& chart = candidate.reference_chart;
                for (SizeType i = 0u; i != candidate.local->reaches.size(); ++i) {
                    const auto local_tube = checked_range(candidate.local->reaches[i], local_error->reach[i]);
                    if (!local_tube) return std::nullopt;
                    if (!chart.supplied_bound_is_existence_evidence) {
                        if constexpr (std::is_same_v<Raw, FloatDP>) {
                            if (chart.supplied_bound &&
                                !definitely(subset(cast_exact_box(UpperBoxType(*local_tube)), cast_exact_box(*chart.supplied_bound))))
                                return std::nullopt;
                        } else {
                            if (!native_mp_supplied_flow_tube_contains(chart, cast_singleton(*local_tube)))
                                return std::nullopt;
                        }
                    }
                    if (candidate.composed && carried_error && !checked_range(candidate.composed->reaches[i], carried_error->reach[i]))
                        return std::nullopt;
                }
                if (!checked_range(candidate.local->endpoint, local_error->endpoint) ||
                    (candidate.composed && carried_error && !checked_range(candidate.composed->endpoint, carried_error->endpoint)))
                    return std::nullopt;
            }
            return Proof{std::move(*proof), std::move(*local_error),
                std::move(carried_error)};
        };
        // Build the complete local envelope before selecting a proof. Both
        // attempts share the same carried observation and assembly checks.
        const auto evaluate = [&](const auto&... args) -> std::optional<Proof> {
            const auto fallback = [&]() {
                AffineProfileTimer fallback_timer(AffineProfileStage::ProducerLocalCertification);
                auto native_proof = evaluate_native(candidate.native, args...);
                fallback_timer.stop();
                return complete_proof(std::move(native_proof));
            };
            if constexpr (!std::is_same_v<PreferredNative, std::nullptr_t>) {
                // A full-chart preferred proof cannot exploit leaf-specific
                // tightening. Do not retry it on every split leaf.
                if (definitely(domain == candidate.splitting_map().domain())) {
                    auto preferred = complete_proof(evaluate_preferred(candidate.native, args...));
                    return prefer_native_parameter_proof(std::move(preferred), fallback, active_limit, strict);
                }
            }
            return fallback();
        };
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            const auto observed = candidate.conditioning
                ? std::optional<ExactBoxType>(carried_conditioning_with_suffix_observation(*candidate.conditioning,
                      candidate.native_parameters, candidate.splitting_map().domain(), domain))
                : std::nullopt;
            const auto& mapping = candidate.splitting_map();
            const auto chart = mapping.domain();
            const CarriedStateObservation states{carried_state_observation_for_leaf(
                chart, domain, candidate.full_state_observation,
                [&]() { return carried_argument_observation(mapping, chart, domain); }), domain};
            return evaluate(states, observed ? &*observed : nullptr);
        } else {
            const auto& mapping = native_picard_model<Model>(candidate.splitting_map());
            const Model* conditioning = candidate.conditioning
                ? &native_picard_model<Model>(*candidate.conditioning) : nullptr;
            const auto combined = carried_state_parameter_range(mapping, candidate.carried_parameters, domain,
                conditioning, candidate.full_state_observation);
            const auto precision = mapping.precision();
            using RangeBox = typename Model::RangeType;
            using RangeInterval = typename RangeBox::IntervalType;
            const SizeType n = mapping.result_size();
            RangeBox states(n, RangeInterval(0, 0, precision));
            RangeBox parameters(UpperBoxType(candidate.native_parameters), precision);
            for (SizeType i = 0u; i != n; ++i) states[i] = combined[i];
            for (SizeType j = 0u; j != candidate.carried_parameters.dimension(); ++j)
                parameters[j] = combined[n + j];
            return evaluate(states, parameters);
        }
    };
    const auto assemble = [layout, output_compression](const SeriesCandidate& candidate, const auto& certificates) {
        const auto correction = covering_parameter_errors(certificates,
            [](const Proof& proof) { return ordinary_native_correction<Raw>(proof.native); });
        if (candidate.symbolic) {
            if constexpr (std::is_same_v<Raw, FloatDP>)
                return PreparedSymbolicComposition::assemble(*candidate.local, correction, *candidate.symbolic,
                    candidate.conditioning ? &*candidate.conditioning : nullptr,
                    candidate.initial_time, candidate.time_step(), candidate.native_time_index,
                    candidate.native_explicit_time, candidate.native_parameters, candidate.time_offset, output_compression);
            else
                return PreparedSymbolicComposition::assemble_native<Raw>(*candidate.local, correction, *candidate.symbolic,
                    candidate.conditioning ? &*candidate.conditioning : nullptr,
                    candidate.initial_time, candidate.time_step(), candidate.native_time_index,
                    candidate.native_explicit_time, candidate.native_parameters, candidate.time_offset, output_compression);
        }
        auto maps = assemble_typed_native_additive_maps(candidate.carried(), correction, candidate.initial_time,
            candidate.time_index, candidate.explicit_time, candidate.parameters, candidate.time_offset);
        if (layout.retain_flow_representation)
            maps.representation = FlowStepModelType(maps.reaches[0u]);
        return retain_native_fresh_evidence(std::move(maps), candidate.local, correction,
            std::nullopt, candidate.interval_composition, output_compression);
    };
    // This is the common requested-duration-first qualification path;
    // the existing adaptive native flow_step remains unchanged.
    return make_numerical_producer<SeriesCandidate, LeafEvidence, Raw>(
        layout.minimum, limit, layout.retries,
        std::move(generate), certify, assemble, candidate_count, strict_maximum_error);
}

} // namespace Ariadne::IntegrationDetail

#endif
