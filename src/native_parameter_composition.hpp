/***************************************************************************
 *            src/native_parameter_composition.hpp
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

/** @file src/native_parameter_composition.hpp
 *  @brief Common native map composition, additive evidence and output compression.
 */
#ifndef ARIADNE_NATIVE_PARAMETER_COMPOSITION_HPP
#define ARIADNE_NATIVE_PARAMETER_COMPOSITION_HPP

#include <any>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "affine_step_profile.hpp"
#include "flow_argument_coordinates.hpp"
#include "function/taylor_function.hpp"
#include "integration/integrator_base.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "integration/validated_integration_step.hpp"
#include "integration/validated_integration_request.hpp"

#include "native_parameter_certification.hpp"

namespace Ariadne::IntegrationDetail {

//! \brief Try a validated coefficient sweep while reserving a separate correction.
//! \details The point's remainder receives only the removed coefficient mass.
//! A covering-scoped correction must not be added to the globally defined
//! point. Test the outward sum against the local budget, but leave the
//! correction separate for subsequent composition and attachment.
//! The overload without a correction serves ordinary rectangular outputs.
template<class Model, class Raw>
bool compress_output_model(Model& model, const Raw& threshold,
                           const Raw& limit, const Raw& correction) {
    const auto precision = model.error().precision();
    const Raw zero(0u, precision);
    if (threshold.precision() != precision || limit.precision() != precision ||
        correction.precision() != precision)
        throw std::invalid_argument("Incompatible output compression precision");
    if (!is_finite(correction) || correction < zero)
        throw std::invalid_argument("Invalid scoped output compression correction");
    if (!(threshold > zero)) {
        return false;
    }
    auto trial = model;
    const Sweeper<Raw> sweeper = ThresholdSweeper<Raw>(precision, threshold);
    trial.sweep(sweeper);
    if (trial.number_of_terms() >= model.number_of_terms() || !is_finite(trial.error().raw())) {
        return false;
    }
    using Error = std::remove_cvref_t<decltype(trial.error())>;
    const auto augmented = trial.error() + Error(correction);
    if (!is_finite(augmented.raw()) || augmented.raw() > limit) {
        return false;
    }
    model = std::move(trial);
    return true;
}

//! \brief Sweep an ordinary rectangular output without a separate correction.
template<class Model, class Raw>
bool compress_output_model(Model& model, const Raw& threshold, const Raw& limit) {
    return compress_output_model(model, threshold, limit, Raw(0u, model.error().precision()));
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
    std::shared_ptr<const TypedSymbolicTaylorFlowStep<Raw>> symbolic = nullptr;
    std::shared_ptr<const TypedNativeParameterFreshEvidence<Raw>> fresh = nullptr;

    //! \brief Retain independently certified full-cover bounds of completed maps.
    static void retain_certified_bounds(ValidatedIntegrationStep& step,
        Box<Interval<UpperBound<Raw>>> tube, Box<Interval<UpperBound<Raw>>> endpoint) {
        step._reach = UpperBoxType(tube);
        step._evolve = UpperBoxType(endpoint);
        if constexpr (std::is_same_v<Raw, FloatMP>)
            step._native_mp_bounds.emplace(std::move(tube), std::move(endpoint));
    }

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
                symbolic->reach_time_index() != step.reach_time_index().value() ||
                symbolic->has_explicit_time() != step.has_explicit_time() ||
                !definitely(symbolic->constant_parameter_domain() == step.constant_parameter_domain()) ||
                !definitely(symbolic->evolve_model().domain() == step.evolve_model().domain()) ||
                symbolic->reach_models().size() != step.reach_models().size()) {
                throw std::logic_error("Inconsistent assembled symbolic continuation");
            }
            for (SizeType i = 0u; i != symbolic->reach_models().size(); ++i) {
                if (!definitely(symbolic->reach_models()[i].domain() == step.reach_models()[i].domain()))
                    throw std::logic_error("Inconsistent assembled symbolic reach domain");
            }
            using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
            const auto* native = dynamic_cast<const Model*>(step.evolve_model().raw_pointer());
            if (native == nullptr || native->precision() != symbolic->precision())
                throw std::logic_error("Inconsistent assembled symbolic precision");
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
    //! \brief Shared native assembly after the covering-scoped proof.
    template<class F>
    static TypedNativeParameterStepMaps<F> assemble_native(
        const TypedNativeParameterAdditiveMaps<ValidatedVectorMultivariateTaylorFunctionModel<F>>& points,
        const TypedNativeParameterErrorEnvelope<F>& correction,
        const SymbolicRemainderPolicy::Function<F>& previous,
        const ValidatedVectorMultivariateFunctionPatch* conditioning,
        const StepSizeType& initial_time, const StepSizeType& duration,
        SizeType native_time_index, bool native_explicit_time,
        const ExactBoxType& native_parameters, const StepSizeType& time_offset,
        std::type_identity_t<std::optional<TypedNativeParameterOutputCompression<F>>> output_compression = std::nullopt);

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
    template<class Raw>
    static ValidatedIntegrationStep complete_controlled_native(
        const ValidatedIntegrationStep& tentative,
        const TypedNativeParameterFreshEvidence<Raw>& fresh,
        const SymbolicRemainderPolicy::Function<Raw>& previous,
        const ExactBoxType& native_parameters,
        const ValidatedVectorMultivariateFunctionPatch* conditioning,
        PreparedAccuracyCandidate<Raw>& coordinated);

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
    template<class Raw>
    static TypedSymbolicTaylorFlowStep<Raw> reconstruct_physical_native(
        const TypedSymbolicTaylorFlowStep<Raw>& local, const PreconditionedState& frame);

    static SymbolicTaylorFlowStep reconstruct_physical(
        const SymbolicTaylorFlowStep& local, const PreconditionedState& frame);

    //! \brief Temporary joint physical and numerical charts for stationary restoration.
    template<class Raw>
    struct TypedStationaryPreparation {
        SymbolicRemainderPolicy::Function<Raw> exposed;
        SymbolicRemainderPolicy::Function<Raw> normalized;
        ExactBoxType numerical_domain;
    };
    using StationaryPreparation = TypedStationaryPreparation<FloatDP>;

    template<class Raw>
    static TypedStationaryPreparation<Raw> prepare_stationary_physical_native(
        const PreconditionedState& frame, const SymbolicRemainderPolicy::Function<Raw>& original);

    //! \brief Prepare the actual composition segments before native generation.
    static StationaryPreparation prepare_stationary_physical(
        const PreconditionedState& frame, const SymbolicTaylorState& original);

    //! \brief Reassemble a joint physical flow with exactly stationary rows.
    //! \details Use shared temporary remainder coordinates for moving and
    //! stationary rows, then abstract them before publishing the carried chart.
    //! An optional physical section replaces the endpoint point before composition.
    //! Its correction is the reach correction in the original numerical frame.
    template<class Raw>
    static TypedSymbolicTaylorFlowStep<Raw> restore_stationary_physical_native(
        const TypedSymbolicTaylorFlowStep<Raw>& local, const PreconditionedState& frame,
        const SymbolicRemainderPolicy::Function<Raw>& original,
        const TypedStationaryPreparation<Raw>& preparation,
        const Vector<Bool>& stationary, const TypedNativeParameterFreshEvidence<Raw>& fresh,
        const ExactBoxType& native_parameters,
        const ValidatedVectorMultivariateFunctionPatch* conditioning,
        PreparedAccuracyCandidate<Raw>* coordinated = nullptr,
        const std::type_identity_t<ValidatedVectorMultivariateTaylorFunctionModel<Raw>>* physical_section_point = nullptr);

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
    auto arguments = carried_flow_arguments<Native, true>(
        previous, argument_domain, parameters, time_index, conditioning, &composition_chart);
    if (arguments.precision() != point.precision())
        throw std::invalid_argument("Incompatible native additive argument precision");
    if (composition_chart == point.domain())
        return {point, std::move(arguments)};
    return {Native(composition_chart, point.models()), std::move(arguments)};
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
    std::shared_ptr<const TypedNativeParameterAdditiveMaps<Model>> points;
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

    TypedNativeParameterFreshEvidence(
        TypedNativeParameterAdditiveMaps<Model> point_maps,
        TypedNativeParameterErrorEnvelope<Raw> corrections,
        std::optional<SizeType> native_time_index = std::nullopt,
        std::shared_ptr<const TypedNativeParameterAdditiveComposition<Model>> composition = nullptr,
        std::optional<TypedNativeParameterOutputCompression<Raw>> compression = std::nullopt)
        : points(std::make_shared<const TypedNativeParameterAdditiveMaps<Model>>(std::move(point_maps))),
          correction(std::move(corrections)), symbolic_native_time_index(native_time_index),
          interval_composition(std::move(composition)), output_compression(std::move(compression)) { }

    TypedNativeParameterFreshEvidence(
        std::shared_ptr<const TypedNativeParameterAdditiveMaps<Model>> point_maps,
        TypedNativeParameterErrorEnvelope<Raw> corrections,
        std::optional<SizeType> native_time_index = std::nullopt,
        std::shared_ptr<const TypedNativeParameterAdditiveComposition<Model>> composition = nullptr,
        std::optional<TypedNativeParameterOutputCompression<Raw>> compression = std::nullopt)
        : points(std::move(point_maps)), correction(std::move(corrections)),
          symbolic_native_time_index(native_time_index), interval_composition(std::move(composition)),
          output_compression(std::move(compression)) {
        if (!points) throw std::invalid_argument("Missing immutable fresh native points");
    }
};

//! \brief Retain the same fresh proof alongside the assembled carried maps.
//! \details Optional output representations that modify these maps must
//! explicitly establish their own evidence before offering this boundary.
template<class Raw>
TypedNativeParameterStepMaps<Raw> retain_native_fresh_evidence(
    TypedNativeParameterStepMaps<Raw> maps,
    std::shared_ptr<const TypedNativeParameterAdditiveMaps<typename TypedNativeParameterFreshEvidence<Raw>::Model>> points,
    const std::type_identity_t<TypedNativeParameterErrorEnvelope<Raw>>& correction,
    std::optional<SizeType> symbolic_native_time_index = std::nullopt,
    std::type_identity_t<std::shared_ptr<const TypedNativeParameterAdditiveComposition<typename TypedNativeParameterFreshEvidence<Raw>::Model>>> interval_composition = nullptr,
    std::type_identity_t<std::optional<TypedNativeParameterOutputCompression<Raw>>> output_compression = std::nullopt) {
    if (!points) throw std::invalid_argument("Missing immutable fresh native points");
    if (interval_composition && interval_composition->reaches.size() != points->reaches.size())
        throw std::logic_error("Inconsistent native interval composition evidence");
    maps.fresh = std::make_shared<const TypedNativeParameterFreshEvidence<Raw>>(
        TypedNativeParameterFreshEvidence<Raw>{std::move(points), correction, symbolic_native_time_index,
            std::move(interval_composition), std::move(output_compression)});
    return maps;
}

template<class Raw>
TypedNativeParameterStepMaps<Raw> retain_native_fresh_evidence(
    TypedNativeParameterStepMaps<Raw> maps,
    const TypedNativeParameterAdditiveMaps<typename TypedNativeParameterFreshEvidence<Raw>::Model>& points,
    const std::type_identity_t<TypedNativeParameterErrorEnvelope<Raw>>& correction,
    std::optional<SizeType> symbolic_native_time_index = std::nullopt,
    std::type_identity_t<std::shared_ptr<const TypedNativeParameterAdditiveComposition<typename TypedNativeParameterFreshEvidence<Raw>::Model>>> interval_composition = nullptr,
    std::type_identity_t<std::optional<TypedNativeParameterOutputCompression<Raw>>> output_compression = std::nullopt) {
    using Maps = TypedNativeParameterAdditiveMaps<typename TypedNativeParameterFreshEvidence<Raw>::Model>;
    return retain_native_fresh_evidence(std::move(maps), std::make_shared<const Maps>(points), correction,
        symbolic_native_time_index, std::move(interval_composition), std::move(output_compression));
}

template<class Raw>
TypedNativeParameterStepMaps<Raw> retain_native_fresh_evidence(
    TypedNativeParameterStepMaps<Raw> maps,
    TypedNativeParameterAdditiveMaps<typename TypedNativeParameterFreshEvidence<Raw>::Model>&& points,
    const std::type_identity_t<TypedNativeParameterErrorEnvelope<Raw>>& correction,
    std::optional<SizeType> symbolic_native_time_index = std::nullopt,
    std::type_identity_t<std::shared_ptr<const TypedNativeParameterAdditiveComposition<typename TypedNativeParameterFreshEvidence<Raw>::Model>>> interval_composition = nullptr,
    std::type_identity_t<std::optional<TypedNativeParameterOutputCompression<Raw>>> output_compression = std::nullopt) {
    using Maps = TypedNativeParameterAdditiveMaps<typename TypedNativeParameterFreshEvidence<Raw>::Model>;
    return retain_native_fresh_evidence(std::move(maps), std::make_shared<const Maps>(std::move(points)), correction,
        symbolic_native_time_index, std::move(interval_composition), std::move(output_compression));
}

//! \brief Compose one global native branch, retaining validated arithmetic.
//! \pre The explicit argument map lies in the native point's domain.
template<class Model>
Model compose_native_parameter_branch(const TypedNativeParameterAdditiveBranch<Model>& branch) {
    AffineProfileTimer composition_timer(AffineProfileStage::CompositionKernel);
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

//! \brief Reconstruct native fresh points and transport covering radii.
//! \details The point transformation owns arithmetic remainder; the separate
//! covering correction uses |A|r with outward sums. A caller may replace a
//! certified stationary row through its existing point reconstruction and
//! radius mask. No change of chart, covering or numerical proof is made.
template<class Raw, class Transform>
std::optional<std::pair<
    TypedNativeParameterAdditiveMaps<typename TypedNativeParameterFreshEvidence<Raw>::Model>,
    TypedNativeParameterErrorEnvelope<Raw>>> reconstruct_native_affine_fresh(
    const TypedNativeParameterFreshEvidence<Raw>& fresh, const Matrix<Raw>& matrix,
    const Transform& transform, const Vector<Bool>* stationary = nullptr) {
    if (!typed_native_additive_error_envelope(*fresh.points, fresh.correction))
        return std::nullopt;
    const auto precision = fresh.points->endpoint.precision();
    const SizeType n = matrix.row_size();
    if (matrix.column_size() != fresh.correction.endpoint.size() ||
        matrix.zero_element().precision() != precision ||
        (stationary != nullptr && stationary->size() != n))
        throw std::invalid_argument("Incompatible fresh affine error coordinates");
    using B = Bounds<Raw>;
    using Model = typename TypedNativeParameterFreshEvidence<Raw>::Model;
    const Raw zero(0u, precision);
    for (SizeType i = 0u; i != n; ++i)
        for (SizeType j = 0u; j != matrix.column_size(); ++j)
            if (matrix[i][j].precision() != precision || !is_finite(matrix[i][j]))
                throw std::invalid_argument("Invalid fresh affine matrix coefficient");
    const auto checked_transform = [&](const Model& point) {
        Model mapped = transform(point);
        if (mapped.precision() != precision || mapped.result_size() != n ||
            !definitely(mapped.domain() == point.domain()))
            throw std::logic_error("Fresh affine reconstruction changed native chart or precision");
        return mapped;
    };
    const auto transport = [&](const std::vector<Raw>& radii) {
        if (radii.size() != matrix.column_size())
            throw std::invalid_argument("Incompatible fresh affine radius dimension");
        std::vector<Raw> mapped(n, zero);
        for (SizeType i = 0u; i != n; ++i) {
            if (stationary != nullptr && (*stationary)[i]) continue;
            B sum(0u, precision);
            for (SizeType j = 0u; j != matrix.column_size(); ++j) {
                if (matrix[i][j].precision() != precision ||
                    radii[j].precision() != precision)
                    throw std::invalid_argument("Incompatible fresh affine radius precision");
                sum += abs(B(matrix[i][j])) * B(radii[j]);
            }
            mapped[i] = sum.upper_raw();
        }
        return mapped;
    };
    TypedNativeParameterAdditiveMaps<Model> points{{}, checked_transform(fresh.points->endpoint)};
    TypedNativeParameterErrorEnvelope<Raw> correction{{}, transport(fresh.correction.endpoint)};
    for (SizeType slab = 0u; slab != fresh.points->reaches.size(); ++slab) {
        points.reaches.push_back(checked_transform(fresh.points->reaches[slab]));
        correction.reach.push_back(transport(fresh.correction.reach[slab]));
    }
    const auto finite = [&](const std::vector<Raw>& radii) {
        for (const auto& radius : radii)
            if (!is_finite(radius) || radius < zero) return false;
        return true;
    };
    if (!finite(correction.endpoint)) return std::nullopt;
    for (const auto& radii : correction.reach)
        if (!finite(radii)) return std::nullopt;
    if (!typed_native_additive_error_envelope(points, correction))
        return std::nullopt;
    return std::make_pair(std::move(points), std::move(correction));
}

//! \brief Extract a physical time section in the arithmetic of the patch.
//! \details Time remains exact in the geometric check. The type-erased
//! partial evaluation already converts that exact value at the model's
//! precision; it must not pass through a FloatDP numerical value.
inline ValidatedVectorMultivariateFunctionPatch physical_flow_section(
    const ValidatedVectorMultivariateFunctionPatch& reach, SizeType time_index,
    const StepSizeType& time, const ExactBoxType& endpoint_domain) {
    if (time_index >= reach.argument_size() ||
        time < reach.domain()[time_index].lower_bound() ||
        time > reach.domain()[time_index].upper_bound())
        throw std::invalid_argument("Physical flow section excludes the final time");
    auto section = partial_evaluate(reach, time_index, time);
    if (!definitely(section.domain() == endpoint_domain))
        throw std::invalid_argument("Physical flow section has incompatible endpoint domain");
    return section;
}

//! \brief Replace an independent physical endpoint by a certified reach section.
//! \details Copy the selected slab's correction, not the independent endpoint
//! correction. Commit the pair only after checking the new point and radius.
template<class Raw, class Model>
bool select_native_affine_section(TypedNativeParameterAdditiveMaps<Model>& points,
    TypedNativeParameterErrorEnvelope<Raw>& correction, SizeType slab,
    SizeType time_index, const StepSizeType& time) {
    if (!typed_native_additive_error_envelope(points, correction))
        return false;
    if (slab >= points.reaches.size())
        throw std::invalid_argument("Invalid native physical section slab");
    const auto section = physical_flow_section(
        ValidatedVectorMultivariateFunctionPatch(points.reaches[slab]), time_index,
        time, points.endpoint.domain());
    const auto* native = dynamic_cast<const Model*>(section.raw_pointer());
    if (native == nullptr || native->precision() != points.endpoint.precision())
        throw std::logic_error("Native physical section changed arithmetic precision");
    // The reach maps and radii were checked above and are unchanged.
    // Validate only the replacement endpoint; avoid copying all slabs.
    const auto& radii = correction.reach[slab];
    if (native->result_size() != radii.size())
        throw std::logic_error("Native physical section changed output dimension");
    for (SizeType j = 0u; j != radii.size(); ++j) {
        const auto error = NativeParameterStepDetail::augmented_native_error(*native, j, radii[j]);
        if (!is_finite(error.raw())) return false;
    }
    points.endpoint = *native;
    correction.endpoint = radii;
    return true;
}

//! \brief Check finite augmented errors against a caller-supplied budget.
//! \details The caller chooses whether this budget applies in these
//! coordinates; it is not a new universal tolerance or a replacement for
//! the native numerical theorem. Call before accepting each leaf. Because
//! the same global maps and monotone componentwise addition are used,
//! maxima of accepted radii also satisfy the same budget.
template<class Model, class Raw>
bool native_additive_errors_fit(const TypedNativeParameterAdditiveMaps<Model>& maps,
                                const TypedNativeParameterErrorEnvelope<Raw>& errors,
                                const Raw& limit) {
    if (limit.precision() != maps.endpoint.precision() ||
        !is_finite(limit) || limit < Raw(0u, limit.precision())) {
        throw std::invalid_argument("Invalid native additive error budget");
    }
    bool accepted = true;
    NativeParameterStepDetail::visit_native_additive_errors(maps, errors,
        [&](std::optional<SizeType>, SizeType, const auto& error) {
            if (error.precision() != limit.precision())
                throw std::logic_error("Incompatible native additive branch precision");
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
template<class Model, class Raw>
std::optional<TypedNativeParameterAdditiveMaps<Model>> compress_native_additive_points(
    const TypedNativeParameterAdditiveMaps<Model>& points,
    const TypedNativeParameterErrorEnvelope<Raw>& correction,
    const Raw& threshold, const Raw& limit) {
    if (threshold.precision() != points.endpoint.precision())
        throw std::invalid_argument("Incompatible native compression threshold precision");
    if (!native_additive_errors_fit(points, correction, limit))
        return std::nullopt;
    auto compressed = points;
    bool changed = false;
    NativeParameterStepDetail::visit_native_additive_errors(points, correction,
        [&](std::optional<SizeType> slab, SizeType j, const auto&) {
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
    // FunctionPatch owns an independent concrete clone. Construct the
    // output representation directly and attach the certified correction
    // there, rather than first cloning the complete native map aggregate.
    TypedNativeParameterStepMaps<Raw> result{
        {}, ValidatedVectorMultivariateFunctionPatch(maps.endpoint),
        initial_time, time_index, has_explicit_time, constant_parameters, time_offset};
    for (const auto& reach : maps.reaches)
        result.reaches.append(ValidatedVectorMultivariateFunctionPatch(reach));
    NativeParameterStepDetail::visit_native_additive_errors(maps, errors,
        [&](std::optional<SizeType> slab, SizeType j, const auto& error) {
            if (!is_finite(error.raw())) throw std::logic_error("Nonfinite certified native additive error");
            auto& patch = slab ? result.reaches[*slab] : result.endpoint;
            auto& model = dynamic_cast<Model&>(patch.reference());
            model.model(j).set_error(error);
        });
    return result;
}

inline NativeParameterStepMaps assemble_native_additive_maps(
    const NativeParameterAdditiveMaps& maps, const NativeParameterErrorEnvelope& errors,
    const StepSizeType& initial_time, SizeType time_index, bool has_explicit_time,
    const ExactBoxType& constant_parameters, const StepSizeType& time_offset) {
    return assemble_typed_native_additive_maps(maps, errors, initial_time, time_index,
        has_explicit_time, constant_parameters, time_offset);
}

//! \brief Check an optional representation against its actual native state bound.
//! \details DP compatibility constraints are compared as exact dyadic endpoints;
//! never round an MP range through the legacy DP box API. The caller decides
//! whether the supplied constraint is in the coordinates being checked.
template<class Raw>
bool native_compression_box_fits(const Box<Interval<UpperBound<Raw>>>& box,
    typename Raw::PrecisionType precision, const ValidatedIntegrationRequest& numerical,
    bool check_constraint = true) {
    if (check_constraint && numerical.has_native_mp_bounding_box()) {
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            throw std::invalid_argument("Native MP bound requires MP compression");
        } else {
            if (numerical.native_mp_bounding_box().size() != box.dimension())
                throw std::invalid_argument("Incompatible native compression bound dimension");
        }
    }
    if (check_constraint && numerical.has_bounding_box() &&
        numerical.bounding_box().dimension() != box.dimension())
        throw std::invalid_argument("Incompatible compression bound dimension");
    for (SizeType i = 0u; i != box.dimension(); ++i) {
        const auto lower = box[i].lower_bound().raw();
        const auto upper = box[i].upper_bound().raw();
        if (lower.precision() != precision || upper.precision() != precision)
            throw std::logic_error("Incompatible native compression range precision");
        if (!is_finite(lower) || !is_finite(upper) || !(lower <= upper)) return false;
        if (!check_constraint) continue;
        if constexpr (std::is_same_v<Raw, FloatMP>) {
            if (numerical.has_native_mp_bounding_box()) {
                const auto& bound = numerical.native_mp_bounding_box()[i];
                if (bound.lower_raw().precision() != precision || bound.upper_raw().precision() != precision)
                    throw std::invalid_argument("Incompatible native compression bound precision");
                if (!(bound.lower_raw() <= lower && upper <= bound.upper_raw())) return false;
            }
        }
        if (numerical.has_bounding_box()) {
            const auto& bound = numerical.bounding_box()[i];
            const auto lo = bound.lower_bound().raw(), hi = bound.upper_bound().raw();
            if constexpr (std::is_same_v<Raw, FloatDP>) {
                if (!(lo <= lower && upper <= hi)) return false;
            } else {
                // Infinities are valid unbounded constraints; only finite
                // endpoints have exact dyadic representations.
                if (is_finite(lo) && !(Dyadic(lo) <= Dyadic(lower))) return false;
                if (is_finite(hi) && !(Dyadic(upper) <= Dyadic(hi))) return false;
                if (!is_finite(lo) && !(lo < FloatDP(0u, dp))) return false;
                if (!is_finite(hi) && !(hi > FloatDP(0u, dp))) return false;
            }
        }
    }
    return true;
}

//! \brief Build an optional representation from the exact accepted point proof.
//! \details Sweep the same native points for either remainder policy. Interval
//! operands retain their argument maps; symbolic operands are recomposed
//! with the original symbolic state, never with a materialized interval hull.
//! The covering correction remains separate and scoped to the certified fibres.
template<class Raw>
std::optional<TypedNativeParameterStepMaps<Raw>> compressed_native_output_maps(
    const ValidatedIntegrationStep& original, const TypedNativeParameterFreshEvidence<Raw>& fresh,
    const ValidatedIntegrationRequest& numerical,
    const std::type_identity_t<SymbolicRemainderPolicy::Function<Raw>>* symbolic,
    const ValidatedVectorMultivariateFunctionPatch* conditioning) {
    if (!fresh.output_compression) return std::nullopt;
    using Native = typename TypedNativeParameterFreshEvidence<Raw>::Model;
    using Branch = TypedNativeParameterAdditiveBranch<Native>;
    using Composition = TypedNativeParameterAdditiveComposition<Native>;
    if (symbolic != nullptr && symbolic->precision() != fresh.points->endpoint.precision())
        throw std::invalid_argument("Incompatible native symbolic compression precision");
    if (original.has_symbolic_continuation() != (symbolic != nullptr) ||
        fresh.symbolic_native_time_index.has_value() != (symbolic != nullptr) ||
        (symbolic != nullptr && fresh.interval_composition))
        throw std::logic_error("Inconsistent native compression representation");
    const auto& policy = *fresh.output_compression;
    auto points = compress_native_additive_points(*fresh.points, fresh.correction, policy.threshold, policy.limit);
    if (!points) return std::nullopt;
    const auto precision = fresh.points->endpoint.precision();
    const auto finite_and_bounded = [&](const ValidatedVectorMultivariateFunctionPatch& patch) {
        const auto* model = dynamic_cast<const Native*>(patch.raw_pointer());
        if (model == nullptr || model->precision() != precision)
            throw std::logic_error("Incompatible compressed native map representation");
        return native_compression_box_fits<Raw>(model->range(), precision, numerical);
    };
    // These are only conservative range checks on arithmetic maps with
    // attached radii, not a certificate beyond the accepted carried fibres.
    auto local = assemble_typed_native_additive_maps(*points, fresh.correction,
        original.initial_time(), original.reach_time_index().value(), original.has_explicit_time(),
        original.constant_parameter_domain(), original.reach_time_offset());
    for (const auto& reach : local.reaches)
        if (!finite_and_bounded(reach)) return std::nullopt;
    if (!finite_and_bounded(local.endpoint)) return std::nullopt;
    if (symbolic != nullptr) {
        const auto assemble = [&](const auto& state) {
            if constexpr (std::is_same_v<Raw, FloatDP>)
                return PreparedSymbolicComposition::assemble(*points, fresh.correction, state,
                    conditioning, original.initial_time(), original.time_step(), *fresh.symbolic_native_time_index,
                    numerical.has_explicit_time(), numerical.constant_parameter_domain(), original.reach_time_offset());
            else
                return PreparedSymbolicComposition::assemble_native<Raw>(*points, fresh.correction, state,
                    conditioning, original.initial_time(), original.time_step(), *fresh.symbolic_native_time_index,
                    numerical.has_explicit_time(), numerical.constant_parameter_domain(), original.reach_time_offset());
        };
        auto maps = assemble(*symbolic);
        for (const auto& reach : maps.reaches)
            if (!finite_and_bounded(reach)) return std::nullopt;
        if (!finite_and_bounded(maps.endpoint)) return std::nullopt;
        return maps;
    }
    std::shared_ptr<const Composition> operands;
    if (fresh.interval_composition) {
        const auto rebind = [](const Branch& branch, const Native& point) {
            if (branch.point.argument_size() != point.argument_size() ||
                branch.point.result_size() != point.result_size())
                throw std::logic_error("Incompatible compressed native operand");
            if (branch.point.precision() != point.precision() || branch.arguments.precision() != point.precision())
                throw std::logic_error("Incompatible compressed native operand precision");
            return Branch{Native(branch.point.domain(), point.models()), branch.arguments};
        };
        const auto& source = *fresh.interval_composition;
        if (source.reaches.size() != points->reaches.size())
            throw std::logic_error("Inconsistent compressed native reach operands");
        std::vector<Branch> reaches;
        reaches.reserve(source.reaches.size());
        for (SizeType i = 0u; i != source.reaches.size(); ++i)
            reaches.push_back(rebind(source.reaches[i], points->reaches[i]));
        operands = std::make_shared<const Composition>(
            Composition{std::move(reaches), rebind(source.endpoint, points->endpoint)});
    }
    auto maps = operands
        ? assemble_typed_native_additive_maps(prepare_native_additive_maps(*operands), fresh.correction,
            original.initial_time(), original.reach_time_index().value(), original.has_explicit_time(),
            original.constant_parameter_domain(), original.reach_time_offset())
        : std::move(local);
    for (const auto& reach : maps.reaches)
        if (!finite_and_bounded(reach)) return std::nullopt;
    if (!finite_and_bounded(maps.endpoint)) return std::nullopt;
    return retain_native_fresh_evidence(std::move(maps), *points, fresh.correction,
        std::nullopt, std::move(operands));
}


} // namespace Ariadne::IntegrationDetail

#endif
