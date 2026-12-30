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
 *  @brief Common numerical step completion and publication transaction.
 */
#ifndef ARIADNE_NATIVE_PARAMETER_STEP_HPP
#define ARIADNE_NATIVE_PARAMETER_STEP_HPP

#include <any>
#include <functional>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "affine_step_profile.hpp"
#include "flow_argument_coordinates.hpp"
#include "function/taylor_function.hpp"
#include "integration/bounder.hpp"
#include "integration/integrator_base.hpp"
#include "integration/parameter_partition.hpp"
#include "integration/symbolic_flow_step.hpp"
#include "integration/validated_integration_step.hpp"
#include "integration/validated_integration_request.hpp"

#include "native_parameter_composition.hpp"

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

//! \brief Check a native MP map without re-evaluating its range.
inline void validate_native_mp_step_patch_precision(
    const ValidatedVectorMultivariateFunctionPatch& patch, MultiplePrecision precision) {
    using Model = TypedNativeParameterFreshEvidence<FloatMP>::Model;
    const auto* model = dynamic_cast<const Model*>(patch.raw_pointer());
    if (model == nullptr)
        throw std::invalid_argument("Native MP step requires its concrete map representation");
    if (model->precision() != precision)
        throw std::logic_error("Native step map changed certified precision");
}

//! \brief Check the assembled MP representation against its certified precision.
//! \details Mutual agreement of reach and endpoint precision is insufficient:
//! all maps and optional fresh replay operands must match the leaf evidence
//! before materializing ranges or exposing them to a completion policy.
//! Legacy DP patch types retain their existing representation contract.
template<class Raw>
void validate_native_step_precision(const TypedNativeParameterStepMaps<Raw>& maps,
    typename Raw::PrecisionType precision) {
    if constexpr (std::is_same_v<Raw, FloatMP>) {
        using Model = typename TypedNativeParameterFreshEvidence<Raw>::Model;
        const auto check_model = [&](const Model& model) {
            if (model.precision() != precision)
                throw std::logic_error("Native assembly changed certified precision");
        };
        validate_native_mp_step_patch_precision(maps.endpoint, precision);
        for (const auto& reach : maps.reaches)
            validate_native_mp_step_patch_precision(reach, precision);
        if (maps.fresh) {
            const auto& fresh = *maps.fresh;
            check_model(fresh.points->endpoint);
            for (const auto& reach : fresh.points->reaches) check_model(reach);
            (void)typed_native_parameter_errors_fit(fresh.correction, std::nullopt);
            if (fresh.correction.endpoint.front().precision() != precision)
                throw std::logic_error("Incompatible fresh correction precision");
            if (fresh.interval_composition) {
                const auto check_branch = [&](const auto& branch) {
                    check_model(branch.point);
                    check_model(branch.arguments);
                };
                check_branch(fresh.interval_composition->endpoint);
                for (const auto& reach : fresh.interval_composition->reaches) check_branch(reach);
            }
            if (fresh.output_compression) {
                if (fresh.output_compression->threshold.precision() != precision ||
                    fresh.output_compression->limit.precision() != precision)
                    throw std::logic_error("Incompatible native output compression precision");
            }
        }
    }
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

//! \brief Check the completed maps against a hard state constraint.
//! \details If global bounds fail, bound the same maps on the certified
//! partition, retaining all unmatched independent axes and full slab time.
template<class Raw>
bool completed_native_maps_fit_constraint(ValidatedIntegrationStep& step,
    const ValidatedIntegrationRequest& numerical, bool check_constraint = true) {
    using NativeBox = Box<Interval<UpperBound<Raw>>>;
    using Model = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    const auto& reach = step.template native_reach<Raw>();
    const auto& endpoint = step.template native_evolve<Raw>();
    if (reach.dimension() == 0u || endpoint.dimension() != reach.dimension())
        throw std::logic_error("Invalid native completion range dimension");
    const auto precision = reach[0u].lower_bound().raw().precision();
    if (native_compression_box_fits<Raw>(reach, precision, numerical, check_constraint) &&
        native_compression_box_fits<Raw>(endpoint, precision, numerical, check_constraint))
        return true;
    if (!check_constraint || !step.parameter_partition() || !step.has_evolve_model() ||
        !step.has_reach_models())
        return false;
    const auto& partition = *step.parameter_partition();
    const auto leaves = partition.subdomains();
    const auto merge = [](std::optional<NativeBox>& total, const NativeBox& box) {
        if (!total) total = box;
        else for (SizeType i = 0u; i != box.dimension(); ++i)
            (*total)[i] = hull((*total)[i], box[i]);
    };
    const auto certify = [&](const ValidatedVectorMultivariateFunctionPatch& patch,
                             std::optional<SizeType> time, std::optional<NativeBox>& total) {
        const auto domain = patch.domain();
        SizeType prefix = 0u;
        for (SizeType j = 0u; j != domain.dimension() && prefix != partition.domain().dimension(); ++j) {
            if (time && j == *time) continue;
            if (!definitely(domain[j] == partition.domain()[prefix])) break;
            ++prefix;
        }
        for (const auto& leaf : leaves) {
            auto subdomain = domain;
            SizeType parameter = 0u;
            for (SizeType j = 0u; j != domain.dimension() && parameter != prefix; ++j) {
                if (time && j == *time) continue;
                subdomain[j] = leaf[parameter++];
            }
            const auto box = [&]() -> NativeBox {
                if constexpr (std::is_same_v<Raw, FloatDP>) {
                    return UpperBoxType(patch.range(subdomain, BoundingMethod::Bernstein, 0u));
                } else {
                    const auto* native = dynamic_cast<const Model*>(patch.raw_pointer());
                    if (native == nullptr || native->precision() != precision)
                        throw std::logic_error("Incompatible native completion range map");
                    return native->range(subdomain, BoundingMethod::Bernstein, 0u);
                }
            }();
            if (!native_compression_box_fits<Raw>(box, precision, numerical)) return false;
            merge(total, box);
        }
        return true;
    };
    std::optional<NativeBox> certified_reach, certified_endpoint;
    if (!certify(step.evolve_model(), std::nullopt, certified_endpoint)) return false;
    for (const auto& slab : step.reach_models())
        if (!certify(slab, step.reach_time_index(), certified_reach)) return false;
    if (!certified_reach || !certified_endpoint) return false;
    TypedNativeParameterStepMaps<Raw>::retain_certified_bounds(step,
        std::move(*certified_reach), std::move(*certified_endpoint));
    return true;
}

//! \brief Try an optional output representation inside the same completion.
//! \details Both precisions share the trial, range gate and fallback. The
//! caller supplies only attempt-local bookkeeping (including the partition)
//! and the existing completion operation. The original step is not mutated
//! until the trial is accepted; no new numerical generation or proof occurs.
template<class Raw, class Build, class Prepare, class Rollback, class Complete>
bool complete_with_optional_native_compression(ValidatedIntegrationStep& tentative,
    const TypedNativeParameterFreshEvidence<Raw>* original_fresh,
    const TypedNativeParameterFreshEvidence<Raw>* compression_source,
    const ValidatedIntegrationRequest& numerical, bool check_constraint,
    const Build& build, const Prepare& prepare, const Rollback& rollback,
    const Complete& complete) {
    if (compression_source != nullptr) {
        bool attempted = false;
        try {
            auto maps = build(tentative, *compression_source);
            if (maps) {
                const auto compressed_fresh = maps->fresh;
                if (!compressed_fresh)
                    throw std::logic_error("Compressed native output lost its fresh evidence");
                const auto precision = compression_source->points->endpoint.precision();
                validate_native_step_precision(*maps, precision);
                auto compressed = materialize_native_step_maps(tentative.time_step(), *maps);
                attempted = true;
                prepare(compressed, *compressed_fresh);
                if (complete(compressed, compressed_fresh.get()) &&
                    completed_native_maps_fit_constraint<Raw>(compressed, numerical, check_constraint)) {
                    tentative = std::move(compressed);
                    return true;
                }
            }
        } catch (const FlowTimeStepException&) {
            // Optional numerical representation failure, not a solver retry.
        } catch (const DomainException&) {
            // Optional composition domain failure, keep the original maps.
        }
        rollback(attempted);
    }
    if (!complete(tentative, original_fresh)) return false;
    if (!check_constraint) return true;
    // The original representation must satisfy the same hard physical
    // constraint as the optional compressed representation. Certification
    // of a numerical point does not alone imply this after composition.
    return completed_native_maps_fit_constraint<Raw>(tentative, numerical);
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
    AffineProfileTimer assembly_timer(AffineProfileStage::ProducerAssembly);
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
    // Validate certificate operands before invoking producer assembly, not
    // only before range materialization. Direct callers must obey the same
    // native precision contract as the common certification transaction.
    const auto maps_from_certificates = [&]() {
        if constexpr (std::is_same_v<Raw, FloatMP>) {
            const auto& first = certified.certificates.front().evidence.errors;
            (void)typed_native_parameter_errors_fit(first, std::nullopt);
            const auto precision = first.endpoint.front().precision();
            validate_native_mp_step_patch_precision(certified.candidate.splitting_map(), precision);
            for (const auto& leaf : certified.certificates) {
                const auto& errors = leaf.evidence.errors;
                (void)typed_native_parameter_errors_fit(errors, std::nullopt);
                if (errors.endpoint.front().precision() != precision)
                    throw std::logic_error("Incompatible native assembly certificate precision");
                if (leaf.evidence.carried_errors) {
                    const auto& carried = *leaf.evidence.carried_errors;
                    (void)typed_native_parameter_errors_fit(carried, std::nullopt);
                    if (carried.endpoint.front().precision() != precision)
                        throw std::logic_error("Incompatible native assembly carried error precision");
                }
            }
            auto assembled = std::invoke(assemble, certified.candidate, certified.certificates);
            validate_native_step_precision(assembled, precision);
            return assembled;
        } else {
            return std::invoke(assemble, certified.candidate, certified.certificates);
        }
    };
    auto maps = maps_from_certificates();
    auto step = materialize_native_step_maps(certified.duration, maps);
    const auto& chart = certified.partition.domain();
    (void)step.endpoint_added_parameter_domain(chart);
    for (SizeType i = 0u; i != step.reach_models().size(); ++i) {
        (void)step.reach_added_parameter_domain(i, chart);
    }
    return {std::move(step), certified.partition, certified.temporal_retries, certified.proof_counts,
        std::move(maps.fresh)};
}

//! \brief Validate a successfully completed MP step against the original proof.
//! \details Stored native boxes alone cannot identify the arithmetic of the
//! replacement maps. Check each concrete branch and each box endpoint, even
//! for a zero-dimensional state (whose boxes cannot reveal a bit count).
inline void validate_completed_native_mp_step_precision(
    const ValidatedIntegrationStep& step, MultiplePrecision precision, SizeType state_dimension) {
    if (!step.has_evolve_model() || !step.has_reach_models())
        throw std::logic_error("Native MP completion removed its structured maps");
    validate_native_mp_step_patch_precision(step.evolve_model(), precision);
    for (const auto& reach : step.reach_models())
        validate_native_mp_step_patch_precision(reach, precision);
    const auto& endpoint = step.native_evolve<FloatMP>();
    const auto& tube = step.native_reach<FloatMP>();
    if (endpoint.dimension() != state_dimension || tube.dimension() != state_dimension)
        throw std::logic_error("Completion changed the native state dimension");
    const auto check_box = [&](const auto& box) {
        for (SizeType i = 0u; i != box.dimension(); ++i) {
            if (box[i].lower_bound().raw().precision() != precision ||
                box[i].upper_bound().raw().precision() != precision)
                throw std::logic_error("Completion changed the native enclosure precision");
        }
    };
    check_box(endpoint);
    check_box(tube);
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
            // Capture the pre-completion dimension, not the precision of
            // an arbitrary result subsequently supplied by the callback.
            AffineProfileTimer completion_timer(AffineProfileStage::ProducerCompletion);
            const auto dimension = tentative.step.evolve().dimension();
            if (!std::invoke(complete, tentative)) return false;
            if constexpr (std::is_same_v<Raw, FloatMP>) {
                const auto precision = certified.certificates.front().evidence.errors.endpoint.front().precision();
                validate_completed_native_mp_step_precision(tentative.step, precision, dimension);
            }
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
    const std::type_identity_t<IntegrationDetail::TypedNativeParameterRestartPolicy<Raw>>* restart_policy,
    bool dp_relative_time_axis) const {
    if (complete && complete_fresh)
        throw std::invalid_argument("Numerical transaction requires one completion operation");
    // All ordinary numerical configuration remains in the producer's
    // request and candidate construction. This layer knows only the
    // requested duration, chart, proof operation and covering assembly.
    const auto prepare_fixed = [&](const StepSizeType& duration, SizeType proposal_index,
                                   const std::optional<IntegrationDetail::TypedNativeProposalFeedback<Raw>>& previous) {
        IntegrationDetail::AffineProfileTimer generation_timer(IntegrationDetail::AffineProfileStage::ProducerGeneration);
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
    // The current public MP API selects precision through its native
    // tolerance; an untoleranced carried request can select it from the
    // actual carried map instead. Never infer precision from a later proof.
    std::optional<typename Raw::PrecisionType> selected_precision;
    if constexpr (std::is_same_v<Raw, FloatMP>) {
        if (maximum_error) selected_precision = maximum_error->precision();
        if (request.has_initial_mapping()) {
            using Model = typename IntegrationDetail::TypedNativeParameterFreshEvidence<Raw>::Model;
            const auto* mapping = dynamic_cast<const Model*>(request.initial_mapping().raw_pointer());
            if (mapping == nullptr ||
                (selected_precision && *selected_precision != mapping->precision()))
                throw std::invalid_argument("Incompatible native MP carried request precision");
            selected_precision = mapping->precision();
        }
    }
    const IntegrationDetail::TypedNativeParameterStepTrial<Raw> trial{
        request.time_step(), _effective_numerical_retry_floor(minimum_duration), request.step_size_is_maximum(),
        _numerical_partition_depth, _numerical_partition_policy, maximum_error, maximum_temporal_retries,
        candidate_count, strict_maximum_error, restart_policy, selected_precision, dp_relative_time_axis};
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
            if (complete_fresh) {
                if (!tentative.fresh)
                    throw std::invalid_argument("Numerical output does not provide scoped fresh evidence");
                if (!complete_fresh(tentative.step, *tentative.fresh)) return false;
            } else if (!complete(tentative.step)) return false;
            // The common assembly transaction validates the completed MP
            // map and box precision before accepting this covering.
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
