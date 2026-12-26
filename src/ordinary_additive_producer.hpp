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

//! \brief Shared ordinary additive composition and complete local error budget.
//! \details The numerical recurrence and leaf proof remain native to each
//! method; this adapter knows only the fixed point and additive evidence.
template<class NativeCandidate, class LeafEvidence,
         class Raw = FloatDP, class PrepareNative, class EvaluateNative>
std::unique_ptr<IntegrationDetail::NumericalProducerInterface<Raw>> make_ordinary_additive_producer(
    const std::type_identity_t<std::optional<Raw>>& limit,
    PrepareNative prepare_native, EvaluateNative evaluate_native, SizeType candidate_count = 1u,
    bool strict_maximum_error = false, bool extended_chart = false,
    const ValidatedFunctionPatchFactory* native_factory = nullptr) {
    using namespace IntegrationDetail;
    using Model = std::decay_t<decltype(ordinary_native_point(std::declval<const NativeCandidate&>()))>;
    using Maps = TypedNativeParameterAdditiveMaps<Model>;
    using Composition = TypedNativeParameterAdditiveComposition<Model>;
    using Envelope = TypedNativeParameterErrorEnvelope<Raw>;
    using Proof = NativeParameterErrorProof<LeafEvidence, Raw>;
    using Feedback = TypedNativeProposalFeedback<Raw>;
    static_assert(std::is_same_v<Raw, RawFloat<typename Model::PrecisionType>>);
    struct SeriesCandidate {
        NativeCandidate native;
        Maps local;
        Maps carried;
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
        const StepSizeType& time_step() const { return native.time_step(); }
        const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return native.splitting_map(); }
    };
    auto generate = [prepare_native, extended_chart, native_factory](const FixedNumericalRequest& request, SizeType proposal_index,
                      const std::optional<Feedback>& previous) mutable -> std::optional<SeriesCandidate> {
        const auto* field = request.field_as<ValidatedVectorMultivariateFunction>();
        if (field == nullptr || (!extended_chart && (request.has_explicit_time() || request.has_bounding_box() ||
            request.has_native_mp_bounding_box() || request.constant_parameter_domain().dimension() != 0u))) {
            throw std::invalid_argument("Unsupported additive numerical producer chart or supplied bound");
        }
        const auto& native_parameters = request.constant_parameter_domain();
        const auto parameters = request.carried_parameter_domain();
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
        const auto initial = [&]() {
            if constexpr (std::is_same_v<Raw, FloatDP>) {
                return native_initial_domain(request, mapping);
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
                const auto observed = hull(outward_function_chart(concrete.range(), concrete.precision()),
                    outward_function_chart(carried_argument_range(concrete, concrete.domain(), concrete.domain()),
                        concrete.precision()));
                return symbolic ? hull(request.initial(), observed) : observed;
            }
        }();
        const StepSizeType native_start = request.has_explicit_time() ? request.initial_time() : StepSizeType(0u);
        const StepSizeType native_end = native_start + request.time_step();
        const SeriesFlowChart reference_chart{initial, ExactIntervalType(native_start, native_end), native_parameters,
            request.has_bounding_box() ? std::optional<UpperBoxType>(request.bounding_box()) : std::nullopt,
            request.affine_context(), request.certified_physical_bound(initial),
            request.has_native_mp_bounding_box()
                ? std::optional<Vector<FloatMPBounds>>(request.native_mp_bounding_box()) : std::nullopt,
            (request.has_bounding_box() || request.has_native_mp_bounding_box()) &&
                !request.has_state_bound_constraint(), request.mp_affine_context(),
            request.certified_mp_physical_bound(initial)};
        try {
            auto native = prepare_native(*field, mapping, reference_chart, proposal_index, previous);
            if (!native) return std::nullopt;
            const SizeType time_index = initial.dimension();
            // The immutable point lives on the symmetric reference chart.
            // Account for native forward restriction and endpoint arithmetic
            // before measuring the local budget, independently of composition.
            const auto& point = ordinary_native_point(*native);
            auto forward_domain = point.domain();
            forward_domain[time_index] = reference_chart.time;
            auto forward_point = restriction(point, forward_domain);
            Maps local{{forward_point},
                partial_evaluate(forward_point, time_index, native_end)};
            const auto composition = request.has_initial_mapping() && !symbolic
                ? std::make_shared<const Composition>(Composition{
                    {native_additive_branch(point, mapping, parameters, time_index, reference_chart.time, request.conditioning())},
                    native_additive_branch(local.endpoint, mapping, parameters, std::nullopt, std::nullopt, request.conditioning())})
                : nullptr;
            auto carried = composition ? prepare_native_additive_maps(*composition) : local;
            const SizeType carried_time = request.has_initial_mapping() ? mapping.argument_size() : time_index;
            const StepSizeType offset = request.has_explicit_time() ? StepSizeType(0u) : request.initial_time();
            return SeriesCandidate{std::move(*native), std::move(local), std::move(carried), composition, request.initial_time(),
                carried_time, request.result_has_explicit_time(), request.result_parameter_domain(), offset,
                native_parameters, parameters, request.conditioning() != nullptr
                    ? std::optional<ValidatedVectorMultivariateFunctionPatch>(*request.conditioning()) : std::nullopt,
                symbolic, request.has_explicit_time()};
        } catch (const FlowTimeStepException&) {
            return std::nullopt;
        }
    };
    const auto certify = [evaluate_native](const SeriesCandidate& candidate, const ExactBoxType& domain)
        -> std::optional<Proof> {
        auto proof = [&]() {
            if constexpr (std::is_same_v<Raw, FloatDP>) {
                const auto observed = candidate.conditioning
                    ? std::optional<ExactBoxType>(carried_conditioning_with_suffix_observation(*candidate.conditioning,
                          candidate.native_parameters, candidate.splitting_map().domain(), domain))
                    : std::nullopt;
                if constexpr (std::is_invocable_v<const EvaluateNative&, const NativeCandidate&, const ExactBoxType&, const ExactBoxType*>) {
                    return evaluate_native(candidate.native, domain, observed ? &*observed : nullptr);
                } else {
                    if (observed) throw std::logic_error("Native proof does not support conditioned observations");
                    return evaluate_native(candidate.native, domain);
                }
            } else {
                const auto& mapping = native_picard_model<Model>(candidate.splitting_map());
                const Model* conditioning = candidate.conditioning
                    ? &native_picard_model<Model>(*candidate.conditioning) : nullptr;
                const auto combined = carried_state_parameter_range(mapping, candidate.carried_parameters, domain, conditioning);
                const auto precision = mapping.precision();
                using RangeBox = typename Model::RangeType;
                using RangeInterval = typename RangeBox::IntervalType;
                const SizeType n = mapping.result_size();
                RangeBox states(n, RangeInterval(0, 0, precision));
                RangeBox parameters(UpperBoxType(candidate.native_parameters), precision);
                for (SizeType i = 0u; i != n; ++i) states[i] = combined[i];
                for (SizeType j = 0u; j != candidate.carried_parameters.dimension(); ++j)
                    parameters[j] = combined[n + j];
                return evaluate_native(candidate.native, states, parameters);
            }
        }();
        if (!proof) return std::nullopt;
        const auto& radii = ordinary_native_radii(*proof);
        const Envelope correction{{radii}, radii};
        auto local_error = typed_native_additive_error_envelope(candidate.local, correction);
        if (!local_error) return std::nullopt;
        auto carried_error = candidate.symbolic ? std::nullopt
            : typed_native_additive_error_envelope(candidate.carried, correction);
        if (!candidate.symbolic && !carried_error) return std::nullopt;
        return Proof{std::move(*proof), std::move(*local_error),
            std::move(carried_error)};
    };
    const auto assemble = [](const SeriesCandidate& candidate, const auto& certificates) {
        const auto correction = covering_parameter_errors(certificates,
            [](const Proof& proof) {
                const auto& radii = ordinary_native_radii(proof.native);
                return Envelope{{radii}, radii};
            });
        if (candidate.symbolic) {
            if constexpr (std::is_same_v<Raw, FloatDP>)
                return PreparedSymbolicComposition::assemble(candidate.local, correction, *candidate.symbolic,
                    candidate.conditioning ? &*candidate.conditioning : nullptr,
                    candidate.initial_time, candidate.time_step(), candidate.local.endpoint.result_size(),
                    candidate.native_explicit_time, candidate.native_parameters, candidate.time_offset);
            else
                return PreparedSymbolicComposition::assemble_native<Raw>(candidate.local, correction, *candidate.symbolic,
                    candidate.conditioning ? &*candidate.conditioning : nullptr,
                    candidate.initial_time, candidate.time_step(), candidate.local.endpoint.result_size(),
                    candidate.native_explicit_time, candidate.native_parameters, candidate.time_offset);
        }
        auto maps = assemble_typed_native_additive_maps(candidate.carried, correction, candidate.initial_time,
            candidate.time_index, candidate.explicit_time, candidate.parameters, candidate.time_offset);
        maps.representation = FlowStepModelType(maps.reaches[0u]);
        return retain_native_fresh_evidence(std::move(maps), candidate.local, correction,
            std::nullopt, candidate.interval_composition);
    };
    // This is the common requested-duration-first qualification path;
    // the existing adaptive native flow_step remains unchanged.
    return make_numerical_producer<SeriesCandidate, LeafEvidence, Raw>(
        StepSizeType(DEFAULT_MINIMUM_STEP_SIZE.value()), limit, SizeType(63u),
        std::move(generate), certify, assemble, candidate_count, strict_maximum_error);
}

} // namespace Ariadne::IntegrationDetail

#endif
