/***************************************************************************
 *            integration/validated_integration_step.hpp
 *
 *  Copyright  2026  Luca Geretti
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
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 *  General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file integration/validated_integration_step.hpp
 *  @brief Common validated step result independent of the numerical method.
 */

#ifndef ARIADNE_VALIDATED_INTEGRATION_STEP_HPP
#define ARIADNE_VALIDATED_INTEGRATION_STEP_HPP

#include <any>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

#include "function/function_patch.hpp"
#include "geometry/box.hpp"
#include "integration/integrator_interface.hpp"
#include "integration/parameter_partition.hpp"
#include "integration/preconditioning.hpp"

namespace Ariadne {

template<class Raw> class TypedSymbolicTaylorFlowStep;
using SymbolicTaylorFlowStep = TypedSymbolicTaylorFlowStep<FloatDP>;
namespace IntegrationDetail {
template<class Raw> struct TypedNativeParameterStepMaps;
using NativeParameterStepMaps = TypedNativeParameterStepMaps<FloatDP>;
}

//! \brief Geometry and temporal search hint for the next native bounding call.
//! \details Not the persistent original parameter chart, and not a proof.
//! All boxes and numerical certificates are checked/rebuilt as appropriate.
struct BoundingPartitionHistory {
    ParameterPartition partition;
    SizeType ascent_level;
    StepSizeType baseline_duration;
    StepSizeType bounded_duration;
};

//! \brief Certified scalar maps for one physical linear observable.
//! \details Each map encloses the same trajectory and uses the same arguments
//! as the corresponding physical map. Reach patches follow the physical
//! partition. The endpoint is independently certified and used for continuation.
//! For inclusions the certificate bounds the observable of admitted trajectories
//! over the fresh input coordinates of each corresponding physical map.
template<class Raw>
struct TypedDirectionalContinuation {
    Matrix<Bounds<Raw>> direction;
    List<ValidatedScalarMultivariateFunctionPatch> reach_models;
    ValidatedScalarMultivariateFunctionPatch evolve_model;
    bool dynamically_selected = false; //!< Also selected by the dynamic heuristic.
};

using DirectionalContinuation = TypedDirectionalContinuation<FloatDP>;

namespace IntegrationDetail {

//! \brief One immutable directional continuation in the selected arithmetic.
class DirectionalContinuationStorage {
    std::variant<std::monostate,
        std::shared_ptr<const List<TypedDirectionalContinuation<FloatDP>>>,
        std::shared_ptr<const List<TypedDirectionalContinuation<FloatMP>>>> _value;
  public:
    template<class Raw>
    const List<TypedDirectionalContinuation<Raw>>& get() const {
        static const List<TypedDirectionalContinuation<Raw>> empty;
        const auto* retained = std::get_if<std::shared_ptr<const List<TypedDirectionalContinuation<Raw>>>>(&_value);
        return retained != nullptr && *retained ? **retained : empty;
    }
    template<class Raw>
    bool has() const {
        return !get<Raw>().empty();
    }
    template<class Raw>
    void set(List<TypedDirectionalContinuation<Raw>> value) {
        if (value.empty()) reset();
        else _value = std::make_shared<const List<TypedDirectionalContinuation<Raw>>>(std::move(value));
    }
    void reset() { _value = std::monostate{}; }
};

} // namespace IntegrationDetail

/** @brief Common, validated enclosures of a single integration step.
 *
 *  reach() contains every intermediate state; evolve() contains every final
 *  state. These two independently certified bounds must not be conflated.
 *
 *  Algorithms which compute richer validated flow or inclusion patches expose
 *  their certified reach/endpoint maps through the same typed interface.
 *  Reach patches certify a tube; an endpoint patch certifies only the end.
 *  The original algorithm-specific result remains optional provenance and
 *  is not required for generic propagation or reconditioning.
 *
 *  This is a numerical result, not a representation of a dynamical system.
 *  It deliberately does not choose or retry an integration method.
 */
class ValidatedIntegrationStep {
    StepSizeType _time_step;
    StepSizeType _initial_time;
    UpperBoxType _reach;
    UpperBoxType _evolve;
    // The existing DP box API is a compatibility view for a native MP step.
    // Keep its actual numerical enclosures independently of that projection.
    std::optional<std::pair<FloatMPUpperBox, FloatMPUpperBox>> _native_mp_bounds;
    List<ValidatedVectorMultivariateFunctionPatch> _reach_models;
    std::optional<ValidatedVectorMultivariateFunctionPatch> _evolve_model;
    std::optional<SizeType> _reach_time_index;
    StepSizeType _reach_time_offset;
    bool _has_explicit_time;
    ExactBoxType _constant_parameter_domain;
    std::any _representation;
    std::shared_ptr<const AffineContinuation> _affine_continuation;
    IntegrationDetail::DirectionalContinuationStorage _directional_continuations;
    std::variant<std::monostate,
        std::shared_ptr<const TypedSymbolicTaylorFlowStep<FloatDP>>,
        std::shared_ptr<const TypedSymbolicTaylorFlowStep<FloatMP>>> _symbolic_continuation;
    std::optional<ParameterPartition> _parameter_partition;
    std::optional<BoundingPartitionHistory> _bounding_partition_history;
    //! \brief Checked access to an existing structured reach slab.
    const ValidatedVectorMultivariateFunctionPatch& checked_reach_model(SizeType slab) const;

    friend class IntegratorBase;
    template<class Raw> friend struct IntegrationDetail::TypedNativeParameterStepMaps;
    friend class ValidatedIntegrationRequest;
    template<class Raw> friend ValidatedIntegrationStep retain_native_symbolic_continuation(
        std::shared_ptr<const TypedSymbolicTaylorFlowStep<Raw>>);

  public:
    //! \brief Construct a validated step from its physical bounds and maps.
    //! \pre Multiple reach slabs are supplied in nondecreasing order of their
    //! start times. Their intervals together cover the whole step.
    //! \throws std::invalid_argument if the slab order or coverage is invalid.
    ValidatedIntegrationStep(const StepSizeType& time_step,
                             const UpperBoxType& reach,
                             const UpperBoxType& evolve,
                             std::any representation = {},
                             List<ValidatedVectorMultivariateFunctionPatch> reach_models = {},
                             std::optional<ValidatedVectorMultivariateFunctionPatch> evolve_model = std::nullopt,
                             const StepSizeType& initial_time = StepSizeType(0u),
                             std::optional<SizeType> reach_time_index = std::nullopt,
                             bool has_explicit_time = false,
                             ExactBoxType constant_parameter_domain = ExactBoxType(0u),
                             const StepSizeType& reach_time_offset = StepSizeType(0u));

    const StepSizeType& time_step() const;
    const StepSizeType& initial_time() const;
    StepSizeType final_time() const;
    /** @brief Whether the numerical field uses an explicit time coordinate.
     *  This is numerical continuation metadata, not a system classification.
     */
    bool has_explicit_time() const;
    /** @brief Fixed numerical conditioning arguments within this solver step.
     *  Their coordinates occupy the prefix immediately after original states.
     *  Model parameters retain their original trajectory-constant maps across
     *  steps. An explicit clock chart may additionally condition a step on its
     *  source time map; this does not add a model parameter or physical state.
     *  Later inclusion steps may append independent time-varying inputs.
     *  Structured maps must preserve this domain after removing reach time;
     *  inconsistent metadata is rejected when the step is constructed.
     */
    const ExactBoxType& constant_parameter_domain() const;
    //! \brief Existing DP box view (outward compatibility view for native MP).
    const UpperBoxType& reach() const;
    //! \brief Existing DP endpoint view (outward compatibility view for native MP).
    const UpperBoxType& evolve() const;

    //! \brief Arithmetic of the authoritative numerical result (not its DP view).
    IntegrationPrecision native_precision() const;

    //! \brief Access the retained numerical tube at its original precision.
    //! \details A mismatched scalar type is rejected, never converted.
    //! This does not select or change the precision of the step.
    template<class Raw>
    const Box<Interval<UpperBound<Raw>>>& native_reach() const {
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            if (_native_mp_bounds) throw std::invalid_argument("Native reach enclosure uses MP");
            return _reach;
        } else {
            static_assert(std::is_same_v<Raw, FloatMP>);
            if (!_native_mp_bounds) throw std::invalid_argument("Native MP reach enclosure is not retained");
            return _native_mp_bounds->first;
        }
    }

    //! \brief Access the independently retained endpoint at its original precision.
    template<class Raw>
    const Box<Interval<UpperBound<Raw>>>& native_evolve() const {
        if constexpr (std::is_same_v<Raw, FloatDP>) {
            if (_native_mp_bounds) throw std::invalid_argument("Native endpoint enclosure uses MP");
            return _evolve;
        } else {
            static_assert(std::is_same_v<Raw, FloatMP>);
            if (!_native_mp_bounds) throw std::invalid_argument("Native MP endpoint enclosure is not retained");
            return _native_mp_bounds->second;
        }
    }

    /** @brief Structured reach-tube certificates, if the algorithm provides any.
     *  Multiple slabs are in chronological order by the lower bound of
     *  their time interval at reach_time_index(). Equal starts, overlaps
     *  and different parameter domains are allowed. The intervals cover
     *  the whole step. An empty list means only box enclosures are available.
     */
    const List<ValidatedVectorMultivariateFunctionPatch>& reach_models() const;
    bool has_reach_models() const;
    /** @brief Time-coordinate index in each reach patch, if maps are provided.
     *  The time coordinate may differ from the state dimension when a prior
     *  structured mapping has additional uncertainty parameters.
     */
    std::optional<SizeType> reach_time_index() const;

    /** @brief Add this numerical offset to patch time to obtain absolute time.
     *  Autonomous flow solvers can use step-local time; nonautonomous
     *  flows and inclusion solvers ordinarily use absolute time.
     */
    const StepSizeType& reach_time_offset() const;

    /** @brief Validated state sections at an absolute instant inside this step.
     *
     *  Returns one state patch for each reach patch containing that instant.
     *  Retains the original state and input parameter coordinates and removes
     *  only the numerical time argument. No box restart or solver-specific
     *  downcast is performed. An empty reach structure is not fabricated.
     */
    List<ValidatedVectorMultivariateFunctionPatch>
        reach_sections(const StepSizeType& absolute_time) const;

    /** @brief Return the parameter domain of one reach slab, excluding time.
     *  @param slab Zero-based index in reach_models().
     *  @return Exact box retaining every non-time coordinate in its original
     *  order. This domain may differ between slabs and from the endpoint.
     *  @throws std::logic_error If no structured reach models exist.
     *  @throws std::out_of_range If slab is not a valid reach model index.
     *  @note This query removes only the numerical time coordinate from
     *  the domain description; it does not evaluate a time section or
     *  transform the reach model.
     */
    ExactBoxType reach_parameter_domain(SizeType slab) const;

    /** @brief Insert the full native slab time interval into a parameter subbox.
     *  @details The supplied box contains every non-time coordinate in its
     *  original order, including any independently added input coordinates.
     *  This is a domain query, not a local map restriction.
     *  @throws std::invalid_argument For an empty or out-of-domain subbox.
     */
    ExactBoxType reach_subdomain(SizeType slab, const ExactBoxType& parameter_subbox) const;

    /** @brief Enclose one reach slab on a parameter subbox and its full time interval.
     *  @details Evaluate the existing shared map with the selected certified
     *  bounding strategy. Do not materialize a local map or modify the result.
     */
    UpperBoxType reach_range(SizeType slab, const ExactBoxType& parameter_subbox,
                             BoundingMethod method = BoundingMethod::Bernstein,
                             SizeType subdivision_depth = 0u) const;

    /** @brief Enclose the independently certified endpoint on a parameter subbox.
     *  @details The supplied box must lie inside the full endpoint domain.
     *  No reach section, local map or box fallback is used.
     */
    UpperBoxType endpoint_range(const ExactBoxType& parameter_subbox,
                                BoundingMethod method = BoundingMethod::Bernstein,
                                SizeType subdivision_depth = 0u) const;

    //! \brief Partition recorded after successful supplemental certification.
    //! \details Absence means no such certification was requested. This
    //! geometry does not itself describe or replace the numerical proof.
    const std::optional<ParameterPartition>& parameter_partition() const {
        return _parameter_partition;
    }

    //! \brief Optional native bounding search hint from this accepted step.
    const std::optional<BoundingPartitionHistory>& bounding_partition_history() const {
        return _bounding_partition_history;
    }

    /** @brief Try a supplemental domain-sensitive certificate on a fixed result.
     *  @param inherited Partition from the preceding accepted result, or absent
     *         to start at the full chart. With STATIC, an inherited certified
     *         partition is frozen, even if it consists of just the root.
     *         Caller establishes chart provenance.
     *  @param maximum_partition_depth Maximum permitted refinement depth.
     *  @param certify_domain Sound predicate for all required local conditions
     *         on the immutable candidate; may use reach_range/endpoint_range.
     *  @param policy Select the partition adaptation strategy.
     *  @return True and record the successful partition, or false and leave the
     *          result unchanged. Exceptions also preserve recorded geometry.
     *  @details Requires a structured endpoint and all reach slabs on exactly
     *  the same parameter domain after removing time. Do not implicitly drop,
     *  add or reorder coordinates. The endpoint map supplies the original
     *  splitting heuristic. This does not certify the underlying ODE,
     *  modify any map/remainder, change the duration, or update controller
     *  history. Native proofs are required independently. No predicate may
     *  modify the candidate while certification is in progress.
     */
    bool certify_parameter_partition(
        const std::optional<ParameterPartition>& inherited,
        SizeType maximum_partition_depth,
        const std::function<bool(const ExactBoxType&)>& certify_domain,
        ParameterPartitionPolicy policy = DEFAULT_PARAMETER_PARTITION_POLICY);

    /** @brief Return the additional parameter domain of one reach slab.
     *  @param slab Zero-based index in reach_models().
     *  @param carried_domain Complete carried initial parameter domain after
     *  any reconditioning, excluding the numerical time coordinate.
     *  @return Exact suffix of reach_parameter_domain(slab) after the
     *  supplied domain, in original order; empty if no axes are added.
     *  @pre The caller establishes the provenance of the carried chart.
     *  @throws std::logic_error If no structured reach models exist.
     *  @throws std::out_of_range If slab is invalid.
     *  @throws std::invalid_argument If carried_domain is not an exact prefix
     *  of the slab's non-time domain, including if it is too large.
     *  @note No endpoint domain or box fallback is used.
     */
    ExactBoxType reach_added_parameter_domain(SizeType slab, const ExactBoxType& carried_domain) const;

    /** @brief Return a scalar map on one slab's non-time parameter domain.
     *  @param slab Zero-based index in reach_models().
     *  @param map Auxiliary map on the complete carried initial domain
     *  after any reconditioning, describing the same trajectory coordinates.
     *  @return The map extended over the independent suffix of that slab,
     *  retaining its original dependencies and validated uncertainty.
     *  @throws std::logic_error If no structured reach models exist.
     *  @throws std::out_of_range If slab is invalid.
     *  @throws std::invalid_argument If the map domain is not an exact prefix
     *  of the slab's non-time domain.
     *  @note No numerical time argument is added. The result is not a
     *  physical clock along the tube, and the original map is not modified.
     *  The caller establishes provenance. No integration is performed.
     */
    ValidatedScalarMultivariateFunctionPatch lift_map_to_reach_parameter_domain(
        SizeType slab, const ValidatedScalarMultivariateFunctionPatch& map) const;

    /** @brief Return a vector map on one slab's non-time parameter domain.
     *  @param slab Zero-based index in reach_models().
     *  @param map Fixed parameter or auxiliary maps on the complete carried
     *  initial domain, after any reconditioning.
     *  @return Original component maps extended over the slab-specific
     *  independent suffix, retaining dependencies and validated uncertainty.
     *  @throws std::logic_error If no structured reach models exist.
     *  @throws std::out_of_range If slab is invalid.
     *  @throws std::invalid_argument If the map domain is not an exact prefix
     *  of the slab's non-time domain.
     *  @note No time axis, flow composition, resampling or mutation.
     *  The caller establishes provenance of the auxiliary maps.
     */
    ValidatedVectorMultivariateFunctionPatch lift_map_to_reach_parameter_domain(
        SizeType slab, const ValidatedVectorMultivariateFunctionPatch& map) const;

    /** @brief Return a scalar auxiliary map on the full native domain of one reach slab.
     *  @param slab Zero-based index in reach_models().
     *  @param map Map on the complete carried initial domain after reconditioning.
     *  @return Validated map on reach_models()[slab].domain(), independent of
     *  time and added input axes, retaining the supplied carried dependencies.
     *  @pre The caller establishes the provenance of the carried map.
     *  @throws std::logic_error If no structured reach models exist.
     *  @throws std::out_of_range If slab is invalid.
     *  @throws std::invalid_argument If the map domain is not an exact prefix
     *  of reach_parameter_domain(slab).
     *  @note Unlike lift_map_to_reach_parameter_domain(), the returned map
     *  includes the native time argument in its original position.
     *  Validated projection composition may introduce arithmetic remainder.
     *  No input map or reach model is modified; no integration is performed.
     */
    ValidatedScalarMultivariateFunctionPatch lift_map_to_reach_domain(
        SizeType slab, const ValidatedScalarMultivariateFunctionPatch& map) const;

    /** @brief Return vector auxiliary maps on the full native domain of a reach slab.
     *  @param slab Zero-based index in reach_models().
     *  @param map Fixed parameter or auxiliary maps on the complete carried
     *  initial domain after reconditioning.
     *  @return Component maps on reach_models()[slab].domain(), independent
     *  of time and added input axes, retaining validated carried dependencies.
     *  @pre The caller establishes the provenance of the carried maps.
     *  @throws std::logic_error If no structured reach models exist.
     *  @throws std::out_of_range If slab is invalid.
     *  @throws std::invalid_argument If the map domain is not an exact prefix
     *  of reach_parameter_domain(slab).
     *  @note The original time position is retained. Validated projection
     *  composition may introduce arithmetic remainder. No resampling,
     *  mutation, time evolution or new integration.
     */
    ValidatedVectorMultivariateFunctionPatch lift_map_to_reach_domain(
        SizeType slab, const ValidatedVectorMultivariateFunctionPatch& map) const;

    /** @brief Return elapsed time since the start of this step as a reach map.
     *  @param slab Zero-based index in reach_models().
     *  @return Validated scalar map on the full native slab domain, enclosing
     *  q[reach_time_index()] + reach_time_offset() - initial_time().
     *  Its values represent elapsed time within the entire certified step,
     *  not just the selected slab.
     *  @throws std::logic_error If no structured reach models exist.
     *  @throws std::out_of_range If slab is invalid.
     *  @note Does not reparameterize the state model, move its time argument,
     *  evaluate a section or advance time. Numerical initial_time() need
     *  not represent the absolute physical clock of a conditioned trajectory.
     */
    ValidatedScalarMultivariateFunctionPatch reach_elapsed_time_map(SizeType slab) const;

    /** @brief Return the physical clock map along one certified reach slab.
     *  @param slab Zero-based index in reach_models().
     *  @param initial_clock Absolute physical clock at the beginning of this
     *  step, on its complete carried initial domain after reconditioning.
     *  @return Validated scalar map on the full native slab domain enclosing
     *  the lifted initial clock plus reach_elapsed_time_map(slab).
     *  @throws std::logic_error If no structured reach models exist.
     *  @throws std::out_of_range If slab is invalid.
     *  @throws std::invalid_argument If the clock domain is not an exact prefix
     *  of the slab's non-time parameter domain.
     *  @note No integration, counter update or mutation. Repeated calls
     *  with the same inputs do not accumulate time. Use the start clock,
     *  not the endpoint clock of this step.
     */
    ValidatedScalarMultivariateFunctionPatch reach_clock_map(
        SizeType slab, const ValidatedScalarMultivariateFunctionPatch& initial_clock) const;

    /** @brief Endpoint mapping suitable for structured continuation.
     *  An integrator computing only box enclosures does not fabricate a map.
     *  Callers may use has_evolve_model() to choose a sound box-based path.
     */
    bool has_evolve_model() const;
    const ValidatedVectorMultivariateFunctionPatch& evolve_model() const;

    /** @brief Return the endpoint parameter-domain suffix after the carried initial domain.
     *  @param carried_domain Complete parameter domain at the beginning of this
     *  certified step, after any reconditioning.
     *  @return Exact box of additional endpoint coordinates, in their original
     *  order; a zero-dimensional box if the domains coincide.
     *  @pre The caller establishes the provenance of the carried domain.
     *  Matching interval domains alone does not establish a shared trajectory.
     *  @throws std::logic_error If no structured endpoint exists.
     *  @throws std::invalid_argument If the supplied domain is not an exact prefix
     *  of the endpoint domain, including if it has too many coordinates.
     *  @note Does not change a chart, introduce uncertainty, inspect the reach
     *  domain or restart from a box.
     */
    ExactBoxType endpoint_added_parameter_domain(const ExactBoxType& carried_domain) const;

    /** @brief Return a scalar map on the certified endpoint parameter domain.
     *  @param map Auxiliary map on the complete carried initial domain after
     *  any reconditioning, describing the same trajectory coordinates.
     *  @return The map extended over the independent endpoint suffix, retaining
     *  its original dependencies and validated uncertainty. If the domains
     *  coincide, return the map unchanged.
     *  @throws std::logic_error If no structured endpoint exists.
     *  @throws std::invalid_argument If the map domain is not an exact prefix
     *  of the endpoint domain.
     *  @note Non-mutating domain extension only: no state-flow composition,
     *  time evolution or new integration. The caller establishes provenance.
     */
    ValidatedScalarMultivariateFunctionPatch lift_map_to_endpoint_domain(
        const ValidatedScalarMultivariateFunctionPatch& map) const;

    /** @brief Return a vector map on the certified endpoint parameter domain.
     *  @param map Fixed model parameter or auxiliary maps on the complete
     *  carried initial domain, after any reconditioning.
     *  @return Component maps extended over independent endpoint coordinates,
     *  retaining original dependencies and validated uncertainty without
     *  resampling. If the domains coincide, return the map unchanged.
     *  @throws std::logic_error If no structured endpoint exists.
     *  @throws std::invalid_argument If the map domain is not an exact prefix
     *  of the endpoint domain.
     *  @note Non-mutating domain extension, not state-flow composition or time
     *  evolution. The caller establishes provenance.
     */
    ValidatedVectorMultivariateFunctionPatch lift_map_to_endpoint_domain(
        const ValidatedVectorMultivariateFunctionPatch& map) const;

    /** @brief Return the physical clock map associated with this certified endpoint.
     *  @param initial_clock Absolute physical clock at the beginning of this
     *  step, on its complete carried initial domain after any reconditioning.
     *  @return Validated scalar map enclosing initial_clock(s) + time_step(),
     *  independent of the additional endpoint arguments.
     *  @throws std::logic_error If no structured endpoint exists.
     *  @throws std::invalid_argument If the clock domain is not an exact prefix
     *  of the endpoint domain.
     *  @note Uses the certified duration, not the requested duration or
     *  numerical initial_time()/final_time(). A conditioned numerical step
     *  can have elapsed origin zero and a nonzero physical clock.
     *  This is a pure query: no time counter, state, solver or controller is
     *  updated and no integration is performed. Repeated calls with the same
     *  initial clock do not accumulate time. Do not supply an already advanced
     *  endpoint clock as the initial clock of this same step.
     */
    ValidatedScalarMultivariateFunctionPatch endpoint_clock_map(
        const ValidatedScalarMultivariateFunctionPatch& initial_clock) const;

    //! \brief Whether the configured common step produced a carried affine frame.
    bool has_affine_continuation() const { return static_cast<bool>(_affine_continuation); }
    //! \brief Read-only continuation data, or nullptr for ordinary results.
    const AffineContinuation* affine_continuation() const { return _affine_continuation.get(); }

    //! \brief All successfully certified physical observables, in selection order.
    template<class Raw>
    const List<TypedDirectionalContinuation<Raw>>& native_directional_continuations() const {
        return _directional_continuations.template get<Raw>();
    }

    //! \brief Historical DP view; native MP certificates require explicit access.
    const List<DirectionalContinuation>& directional_continuations() const {
        if (_directional_continuations.has<FloatMP>())
            throw std::invalid_argument("Directional continuation uses native MP arithmetic");
        return native_directional_continuations<FloatDP>();
    }

    //! \brief Whether the authoritative continuation retains symbolic uncertainty.
    bool has_symbolic_continuation() const {
        return !std::holds_alternative<std::monostate>(_symbolic_continuation);
    }

    //! \brief Access the symbolic tube and endpoint at the selected arithmetic.
    //! \details No representation is converted; absence or another arithmetic returns nullptr.
    template<class Raw>
    const TypedSymbolicTaylorFlowStep<Raw>* native_symbolic_continuation() const {
        static_assert(std::is_same_v<Raw, FloatDP> || std::is_same_v<Raw, FloatMP>);
        const auto* retained = std::get_if<std::shared_ptr<const TypedSymbolicTaylorFlowStep<Raw>>>(
            &_symbolic_continuation);
        return retained == nullptr ? nullptr : retained->get();
    }

    //! \brief Historical DP symbolic accessor. Do not silently drop native MP uncertainty.
    const SymbolicTaylorFlowStep* symbolic_continuation() const {
        if (native_symbolic_continuation<FloatMP>() != nullptr)
            throw std::invalid_argument("Symbolic continuation uses native MP arithmetic");
        return native_symbolic_continuation<FloatDP>();
    }

    bool has_representation() const;

    /** @brief Recover an algorithm-specific validated result, when available.
     *  The returned pointer is owned by this step and remains valid for its
     *  lifetime. A mismatched type produces nullptr, never a lossy conversion.
     */
    template<class T>
    const T* representation_as() const {
        return std::any_cast<T>(&_representation);
    }
};

} // namespace Ariadne

#endif /* ARIADNE_VALIDATED_INTEGRATION_STEP_HPP */
