/***************************************************************************
 *            integration/validated_integration_request.hpp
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

/** @file integration/validated_integration_request.hpp
 *  @brief Common numerical step interface for different validated field types.
 */

#ifndef ARIADNE_VALIDATED_INTEGRATION_REQUEST_HPP
#define ARIADNE_VALIDATED_INTEGRATION_REQUEST_HPP

#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <variant>

#include "function/taylor_remainder_policy.hpp"
#include "integration/integration_step_adapters.hpp"

namespace Ariadne {

namespace IntegrationDetail {
class CoordinatedAccuracyController;
class NativeMPCoordinatedAccuracyController;
struct NumericalProducerTestAccess;
struct CertifiedFlowBoundAccess;
}

/** @brief Validated step request, independent of the algorithm.
 *
 *  This is a numerical request, not a system model. Single-valued function
 *  handles are retained by value, including implicit conversions from effective
 *  functions. Polymorphic multifunction fields are borrowed from lvalues and
 *  must outlive every request referring to them. Temporaries cannot be borrowed.
 *  A continuation request retains the original
 *  state-coordinate domain and all earlier input parameters when a validated
 *  endpoint map is available. Numerical field overloads support both
 *  autonomous and explicit-time requests, according to solver capability.
 *
 *  A single-valued function can still represent a system with uncertain
 *  parameters: the distinction here is the numerical input capability,
 *  NOT the classification of the dynamical system.
 */
class ValidatedIntegrationRequest {
  public:
    using Field = std::variant<
        ValidatedVectorMultivariateFunction,
        std::reference_wrapper<const ValidatedBoxMultifunctionInterface>,
        std::reference_wrapper<const ValidatedTimedBoxMultifunctionInterface>>;

  private:
    Field _field;
    ExactBoxType _initial;
    StepSizeType _time_step;
    StepSizeType _initial_time;
    std::optional<UpperBoxType> _bounding_box;
    std::optional<Vector<FloatMPBounds>> _native_mp_bounding_box;
    bool _bounding_box_is_existence_evidence = false;
    std::optional<ValidatedVectorMultivariateFunctionPatch> _initial_mapping;
    std::shared_ptr<const AffineContinuation> _affine_continuation;
    std::shared_ptr<const List<DirectionalContinuation>> _directional_continuations;
    std::variant<std::monostate,
        std::shared_ptr<const SymbolicTaylorState>,
        std::shared_ptr<const SymbolicRemainderPolicy::Function<FloatMP>>> _symbolic_initial_mapping;
    std::optional<ParameterPartition> _inherited_parameter_partition;
    std::optional<BoundingPartitionHistory> _inherited_bounding_partition_history;
    struct ExternalConditioning {
        ValidatedScalarMultivariateFunctionPatch clock;
        ValidatedVectorMultivariateFunctionPatch parameters;
    };
    std::optional<ExternalConditioning> _external_conditioning;
    std::optional<UpperBoxType> _affine_local_bound;
    friend class IntegratorBase;
    friend class IntegrationDetail::CoordinatedAccuracyController;
    friend class IntegrationDetail::NativeMPCoordinatedAccuracyController;
    friend struct IntegrationDetail::NumericalProducerTestAccess;
    friend struct IntegrationDetail::CertifiedFlowBoundAccess;
    bool _maximum_step = false;
    bool _has_explicit_time = false;
    ExactBoxType _constant_parameter_domain = ExactBoxType(0u);

  public:
    /** @brief Autonomous equation step with a maximum duration.
     *  The solver chooses its own state bound and may reduce the step.
     *  The certified result never exceeds the requested maximum.
     */
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const ExactBoxType& initial,
                                const Suggestion<StepSizeType>& maximum_step,
                                const StepSizeType& initial_time = StepSizeType(0u));

    /** @brief Start an adaptive autonomous equation from a validated state map.
     *  Preserve the caller's original parameterization, including singleton
     *  physical states represented on non-singleton parameter domains.
     *  The parameter dimension is independent of the physical state dimension.
     */
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const ValidatedVectorMultivariateFunctionPatch& initial,
                                const Suggestion<StepSizeType>& maximum_step,
                                const StepSizeType& initial_time = StepSizeType(0u));

    //! \brief Adaptive autonomous step from a caller-supplied symbolic map.
    //! \details Preserve its parameter domain and remaining correlated error.
    //! Requires the integrator's symbolic remainder policy.
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const SymbolicTaylorState& initial,
                                const Suggestion<StepSizeType>& maximum_step,
                                const StepSizeType& initial_time = StepSizeType(0u));

    //! \brief Adaptive equation request with an authoritative native MP symbolic state.
    //! \details Requires a native MP symbolic solver policy at matching precision.
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const SymbolicRemainderPolicy::Function<FloatMP>& initial,
                                const Suggestion<StepSizeType>& maximum_step,
                                const StepSizeType& initial_time = StepSizeType(0u));

    /** @brief Adaptive equation continuation retaining the previous map and clock. */
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const ValidatedIntegrationStep& previous,
                                const Suggestion<StepSizeType>& maximum_step);

    /** @brief Prescribed autonomous equation step with an optional absolute start.
     *  The start is metadata, not an additional argument of the field.
     */
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const ExactBoxType& initial,
                                const StepSizeType& time_step,
                                const UpperBoxType& bounding_box,
                                const StepSizeType& initial_time = StepSizeType(0u));

    //! \brief Prescribed autonomous step from a caller-supplied symbolic map.
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const SymbolicTaylorState& initial,
                                const StepSizeType& time_step,
                                const UpperBoxType& bounding_box,
                                const StepSizeType& initial_time = StepSizeType(0u));

    ValidatedIntegrationRequest(std::reference_wrapper<const ValidatedBoxMultifunctionInterface> field,
                                const ExactBoxType& initial,
                                const StepSizeType& time_step,
                                const UpperBoxType& bounding_box,
                                const StepSizeType& initial_time = StepSizeType(0u));

    /** @brief Fresh nonautonomous equation step with fixed parameters.
     *  The numerical chart is [state, absolute time, constant parameters].
     *  A parameter-only field [state, constant parameters] with a nonempty
     *  parameter domain is lifted by ignoring the time coordinate. The
     *  request and result retain absolute-time chart metadata. A
     *  zero-dimensional parameter domain is permitted for timed fields.
     */
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const ExactBoxType& initial,
                                const StepSizeType& initial_time,
                                const StepSizeType& time_step,
                                const ExactBoxType& constant_parameters,
                                const UpperBoxType& bounding_box);

    //! \brief Adaptive timed equation step with fixed parameters and a maximum duration.
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const ExactBoxType& initial,
                                const StepSizeType& initial_time,
                                const Suggestion<StepSizeType>& maximum_step,
                                const ExactBoxType& constant_parameters);

    //! \brief Adaptive timed equation step from an ordinary state map.
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const ValidatedVectorMultivariateFunctionPatch& initial,
                                const StepSizeType& initial_time,
                                const Suggestion<StepSizeType>& maximum_step,
                                const ExactBoxType& constant_parameters);

    //! \brief Adaptive timed equation step from a symbolic state map.
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const SymbolicTaylorState& initial,
                                const StepSizeType& initial_time,
                                const Suggestion<StepSizeType>& maximum_step,
                                const ExactBoxType& constant_parameters);

    //! \brief Prescribed timed step from a caller-supplied symbolic map.
    //! \details Fixed parameter coordinates immediately follow the original
    //! state coordinates, as in ordinary timed continuation.
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const SymbolicTaylorState& initial,
                                const StepSizeType& initial_time,
                                const StepSizeType& time_step,
                                const ExactBoxType& constant_parameters,
                                const UpperBoxType& bounding_box);

    /** @brief Fresh timed inclusion step with fixed parameter coordinates.
     *  Input uncertainty is represented by the numerical field itself.
     */
    ValidatedIntegrationRequest(std::reference_wrapper<const ValidatedTimedBoxMultifunctionInterface> field,
                                const ExactBoxType& initial,
                                const StepSizeType& initial_time,
                                const StepSizeType& time_step,
                                const ExactBoxType& constant_parameters,
                                const UpperBoxType& bounding_box);

    /** @brief Legacy original state-prefix query, or the physical endpoint
     *  hull when a result has no such prefix. Continuation requests retain
     *  the complete endpoint map, including charts with fewer than n axes.
     */
    static ExactBoxType continuation_domain(const ValidatedIntegrationStep& previous);

    /** @brief Continue from a validated step without inspecting its solver type.
     *  When previous has an endpoint map, retain it and its original domain.
     *  For a box-only result, the exact hull of the certified endpoint is used.
     *  Prescribed parameter-only equations may reuse the same unlifted field.
     */
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const ValidatedIntegrationStep& previous,
                                const StepSizeType& time_step,
                                const UpperBoxType& bounding_box);

    ValidatedIntegrationRequest(std::reference_wrapper<const ValidatedBoxMultifunctionInterface> field,
                                const ValidatedIntegrationStep& previous,
                                const StepSizeType& time_step,
                                const UpperBoxType& bounding_box);

    /** @brief Continue a timed inclusion from the previous common result.
     *  Its parameter domain is retained, not independently reselected.
     *  A box-only algorithm still cannot accept a structured endpoint map.
     */
    ValidatedIntegrationRequest(std::reference_wrapper<const ValidatedTimedBoxMultifunctionInterface> field,
                                const ValidatedIntegrationStep& previous,
                                const StepSizeType& time_step,
                                const UpperBoxType& bounding_box);

    //! \brief Adaptive equation step with correlated external clock and parameter maps.
    //! \details All maps share the original parameter domain. The clock gives the absolute
    //! time at the start; result times are elapsed. Model parameters remain fixed over the step.
    static ValidatedIntegrationRequest with_conditioning(
        const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunctionPatch& initial,
        const ValidatedScalarMultivariateFunctionPatch& clock,
        const ValidatedVectorMultivariateFunctionPatch& parameters,
        const Suggestion<StepSizeType>& maximum_step);
    //! \brief Start an externally conditioned equation from a native symbolic state.
    //! \details Requires the symbolic remainder policy.
    static ValidatedIntegrationRequest with_conditioning(
        const ValidatedVectorMultivariateFunction& field,
        const SymbolicTaylorState& initial,
        const ValidatedScalarMultivariateFunctionPatch& clock,
        const ValidatedVectorMultivariateFunctionPatch& parameters,
        const Suggestion<StepSizeType>& maximum_step);
    //! \brief Continue an externally conditioned equation with the available continuation data.
    //! \details Supply the clock at the new start, on the same domain as the previous endpoint.
    static ValidatedIntegrationRequest with_conditioning(
        const ValidatedVectorMultivariateFunction& field,
        const ValidatedIntegrationStep& previous,
        const ValidatedScalarMultivariateFunctionPatch& clock,
        const ValidatedVectorMultivariateFunctionPatch& parameters,
        const Suggestion<StepSizeType>& maximum_step);
    //! \brief Prescribed inclusion step with correlated external clock and parameter maps.
    //! \details The field is borrowed and the bound is in physical state coordinates.
    static ValidatedIntegrationRequest with_conditioning(
        std::reference_wrapper<const ValidatedTimedBoxMultifunctionInterface> field,
        const ValidatedVectorMultivariateFunctionPatch& initial,
        const ValidatedScalarMultivariateFunctionPatch& clock,
        const ValidatedVectorMultivariateFunctionPatch& parameters,
        const StepSizeType& duration, const UpperBoxType& physical_bound);
    //! \brief Continue an externally conditioned inclusion, retaining the affine frame if available.
    static ValidatedIntegrationRequest with_conditioning(
        std::reference_wrapper<const ValidatedTimedBoxMultifunctionInterface> field,
        const ValidatedIntegrationStep& previous,
        const ValidatedScalarMultivariateFunctionPatch& clock,
        const ValidatedVectorMultivariateFunctionPatch& parameters,
        const StepSizeType& duration, const UpperBoxType& physical_bound);

    //! \brief Optional caller-certified bound in the current affine inclusion frame.
    //! \details This is per-step numerical data, not a preconditioning strategy.
    //! If absent, the integrator proposes and independently certifies a local box.
    void set_affine_local_bound(const UpperBoxType& bound);
    void clear_affine_local_bound() { _affine_local_bound.reset(); }
    bool has_affine_local_bound() const { return _affine_local_bound.has_value(); }
    bool has_external_conditioning() const { return _external_conditioning.has_value(); }
    const ValidatedScalarMultivariateFunctionPatch& initial_clock() const;
    const ValidatedVectorMultivariateFunctionPatch& parameter_mapping() const;

    const Field& field() const;
    const ExactBoxType& initial() const;
    const StepSizeType& time_step() const;
    const StepSizeType& initial_time() const;
    bool step_size_is_maximum() const;
    //! \brief Whether the legacy DP bounding box is present.
    bool has_bounding_box() const;
    //! \brief Copy this ordinary equation request with a native MP hard state tube.
    //! \details The requested duration becomes prescribed, as with the legacy
    //! bounded constructors. Preserve the carried chart and all other metadata.
    //! Use step_native() with matching precision. Do not combine with a DP tube.
    ValidatedIntegrationRequest with_native_mp_bounding_box(const Vector<FloatMPBounds>& bound) const;
    //! \brief Whether the request carries a native MP hard state tube.
    bool has_native_mp_bounding_box() const { return _native_mp_bounding_box.has_value(); }
    //! \brief Borrow the native MP hard state tube, without a DP conversion.
    const Vector<FloatMPBounds>& native_mp_bounding_box() const;
    //! \brief A caller-imposed state constraint, distinct from an internal certified tube.
    bool has_state_bound_constraint() const {
        return (has_native_mp_bounding_box() || has_bounding_box()) && !_bounding_box_is_existence_evidence;
    }
    /** @throws std::logic_error if the solver must choose its own bound. */
    const UpperBoxType& bounding_box() const;
    /** @brief Generic numerical metadata, also valid for timed inclusions. */
    bool has_explicit_time() const;
    const ExactBoxType& constant_parameter_domain() const;
    //! \brief Partition geometry inherited from the preceding structured step.
    //! \details Absent on a fresh request; no previous local certificate is
    //! valid for a new candidate. Native dispatch does not use this metadata
    //! until a numerical certification path explicitly consumes it.
    const std::optional<ParameterPartition>& inherited_parameter_partition() const {
        return _inherited_parameter_partition;
    }
    //! \brief Geometry and ascent-level hint inherited from the accepted predecessor.
    const std::optional<BoundingPartitionHistory>& inherited_bounding_partition_history() const {
        return _inherited_bounding_partition_history;
    }
    bool has_initial_mapping() const;

    //! \brief Whether the request retains an authoritative symbolic initial map.
    bool has_symbolic_initial_mapping() const {
        return !std::holds_alternative<std::monostate>(_symbolic_initial_mapping);
    }

    //! \brief Access a symbolic initial map without changing arithmetic or policy.
    template<class Raw>
    const SymbolicRemainderPolicy::Function<Raw>* native_symbolic_initial_mapping() const {
        static_assert(std::is_same_v<Raw, FloatDP> || std::is_same_v<Raw, FloatMP>);
        using State = SymbolicRemainderPolicy::Function<Raw>;
        const auto* retained = std::get_if<std::shared_ptr<const State>>(&_symbolic_initial_mapping);
        return retained == nullptr ? nullptr : retained->get();
    }
    const ValidatedVectorMultivariateFunctionPatch& initial_mapping() const;

    template<class T>
    const T* field_as() const {
        if constexpr (std::is_same_v<T, ValidatedVectorMultivariateFunction>) {
            return std::get_if<T>(&_field);
        } else {
            const auto* reference = std::get_if<std::reference_wrapper<const T>>(&_field);
            return reference == nullptr ? nullptr : &reference->get();
        }
    }

  private:
    ValidatedIntegrationRequest(const ValidatedVectorMultivariateFunction& field,
                                const ExactBoxType& initial, const StepSizeType& initial_time,
                                const StepSizeType& duration, const ExactBoxType& constant_parameters,
                                std::optional<UpperBoxType> bound);
    template<class State> void _set_symbolic_initial_mapping(const State& initial);
    template<class State> void _retain_symbolic_initial_mapping(std::shared_ptr<const State> initial);
    void _clear_symbolic_initial_mapping() { _symbolic_initial_mapping = std::monostate{}; }
    //! \brief Inherit the authoritative symbolic state without a lossy interval fallback.
    void _inherit_symbolic_initial_mapping(const ValidatedIntegrationStep& previous);

    ValidatedIntegrationRequest(Field field, const ValidatedVectorMultivariateFunctionPatch& initial,
                                const ValidatedScalarMultivariateFunctionPatch& clock,
                                const ValidatedVectorMultivariateFunctionPatch& parameters,
                                const StepSizeType& duration, std::optional<UpperBoxType> physical_bound,
                                bool maximum_step);
    void validate() const;
};

//! \brief Compose a certified local single-valued flow with a carried ordinary map.
//! \details The local endpoint arguments are [state, fixed parameters];
//! the local tube inserts time at its reported reach_time_index (at or
//! after the state prefix). The output uses the previous argument domain,
//! appending time only for the tube. Every local patch and the independent
//! endpoint are composed from the same previous map. Existing parameter
//! coordinates are reused, not independently resampled. This is ordinary
//! validated composition, not symbolic remainder propagation.
//! Reject missing maps, incompatible local domains, or extra local input
//! coordinates. The result does not retain solver-specific provenance.
ValidatedIntegrationStep compose_validated_flow_step(
    const ValidatedIntegrationStep& local,
    const ValidatedVectorMultivariateFunctionPatch& previous);

//! \brief Common physical step and its carried affine state factorization.
struct PreconditionedFlowStep {
    ValidatedIntegrationStep physical; //!< Certified physical reach slabs and independent endpoint.
    PreconditionedState next;          //!< Factorized continuation on the original parameter domain.
};

//! \brief Adaptive preconditioned equation step using any compatible common solver.
//! \details Accept physical local-map error, not just the error in local
//! coordinates. Retry a smaller suggestion on a failed local certificate.
//! Re-factor the fresh physical local endpoint before composing its
//! normalized mapping with the old carried state. Native DP Taylor maps
//! and structured equation reach/endpoint certificates are required;
//! an incompatible capability is rejected, never silently bypassed.
//! No preconditioning is obtained by using the ordinary step directly.
PreconditionedFlowStep preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedState& previous,
    const Suggestion<StepSizeType>& maximum_step,
    AffinePreconditioningStrategy strategy,
    const ExactDouble& physical_maximum_error,
    const StepSizeType& initial_time = StepSizeType(0u),
    const MinimumStepSize& minimum_step = DEFAULT_MINIMUM_STEP_SIZE);

//! \brief Prescribed equation step with fixed parameters on an absolute-time chart.
//! \details A parameter-only field with nonempty parameter domain is lifted
//! to the timed signature without changing the parameter coordinates.
//! Certify a fresh local bound using the supplied bounder. An
//! inverse image of the old physical bound alone need not certify the
//! entire widened local initial box. No shortening of a prescribed
//! step is permitted; failure is explicit. Constant parameters retain
//! the original domain prefix after the state coordinates.
PreconditionedFlowStep preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const BounderInterface& bounder,
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedState& previous,
    const StepSizeType& initial_time,
    const StepSizeType& duration,
    const ExactBoxType& constant_parameters,
    AffinePreconditioningStrategy strategy,
    const ExactDouble& physical_maximum_error);

//! \brief Adaptive equation step with an external correlated clock and parameters.
//! \details All supplied maps share the previous parameter domain. For
//! f(x,t,p), use t=initial_clock(s)+elapsed; f(x,p) is also supported.
//! The local solver conditions on the clock and parameter ranges, then
//! composes with the original maps, not independent resampled values.
//! The returned common step is indexed by elapsed time starting at zero;
//! the physical clock is an external map, not scalar absolute-time metadata.
//! The returned endpoint has no additional conditioning coordinates.
PreconditionedFlowStep preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const BounderInterface& bounder,
    const ValidatedVectorMultivariateFunction& field,
    const PreconditionedState& previous,
    const ValidatedScalarMultivariateFunctionPatch& initial_clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    const Suggestion<StepSizeType>& maximum_step,
    AffinePreconditioningStrategy strategy,
    const ExactDouble& physical_maximum_error,
    const MinimumStepSize& minimum_step = DEFAULT_MINIMUM_STEP_SIZE);

//! \brief Prescribed autonomous structured inclusion step in an affine frame.
//! \details The supplied bound is in LOCAL coordinates and must certify
//! the whole widened local initial box. The numerical field adapter checks
//! its physical image against the original field domain. Reach and endpoint
//! retain all old input coordinates and append their own fresh input axes.
//! A result without structured maps is rejected; no carried map is fabricated.
//! Input-approximation errors are part of the backend's inclusion certificate,
//! not an ordinary equation local truncation tolerance.
PreconditionedFlowStep preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const ValidatedBoxMultifunctionInterface& field,
    const PreconditionedState& previous,
    const StepSizeType& duration,
    const UpperBoxType& local_bound,
    AffinePreconditioningStrategy strategy,
    const StepSizeType& initial_time = StepSizeType(0u));

//! \brief Prescribed structured timed inclusion with fixed parameter axes.
//! \details Fixed parameters occupy the original state-domain suffix
//! immediately following the state prefix. They are never resampled.
//! Local bound and structured-map requirements match the autonomous overload.
PreconditionedFlowStep preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const ValidatedTimedBoxMultifunctionInterface& field,
    const PreconditionedState& previous,
    const StepSizeType& initial_time,
    const StepSizeType& duration,
    const ExactBoxType& constant_parameters,
    const UpperBoxType& local_bound,
    AffinePreconditioningStrategy strategy);

//! \brief Prescribed timed inclusion with externally correlated clock and parameters.
//! \details The maps share the previous parameter domain. Solve in elapsed
//! time with fixed conditioning axes for the initial clock and parameters;
//! compose these with their original maps instead of resampling them.
//! Only fresh input axes are appended to the carried endpoint; reach also
//! appends its elapsed-time axis. The result uses elapsed-time metadata
//! starting at zero, with no independent fixed parameter axes. The caller
//! embeds and advances its clock and embeds its parameter maps for the
//! next step. The local state bound must certify the entire widened box.
PreconditionedFlowStep preconditioned_flow_step(
    const IntegratorInterface& integrator,
    const ValidatedTimedBoxMultifunctionInterface& field,
    const PreconditionedState& previous,
    const ValidatedScalarMultivariateFunctionPatch& initial_clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    const StepSizeType& duration,
    const UpperBoxType& local_bound,
    AffinePreconditioningStrategy strategy);

} // namespace Ariadne

#endif /* ARIADNE_VALIDATED_INTEGRATION_REQUEST_HPP */
