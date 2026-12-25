/***************************************************************************
 *            integration/symbolic_flow_step.hpp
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

/** @file integration/symbolic_flow_step.hpp
 *  @brief Preserve symbolic Taylor remainders across ordinary validated flow steps.
 */
#ifndef ARIADNE_SYMBOLIC_FLOW_STEP_HPP
#define ARIADNE_SYMBOLIC_FLOW_STEP_HPP

#include <utility>
#include <vector>

#include "integration/validated_integration_request.hpp"

namespace Ariadne {

namespace IntegrationDetail {
struct CoordinatedSymbolicComposition;
struct PreparedSymbolicComposition;
}

//! \brief Native symbolic state in local coordinates and its physical generator policy.
template<class Raw>
struct TypedSymbolicPreconditionedMapping {
    SymbolicRemainderPolicy::Function<Raw> local;
    SymbolicRemainderPolicy physical_policy;
};

//! \brief A complete symbolic reach tube and an independently composed endpoint.
//! \details The endpoint keeps the original parameter domain and the correlated
//! error, and can be passed directly to the next step. Coordinated first-order
//! inclusions absorb their temporary velocity axes into the symbolic remainder,
//! so no new carried input parameters are introduced. The tube has one extra
//! argument for time, after its own carried and fresh input arguments. High-order
//! reach and endpoint may have different fresh input domains. Neither model is implicitly converted to a scalar-error
//! patch. No reconditioning or choice of local solver is performed here.
template<class Raw>
class TypedSymbolicTaylorFlowStep {
    using State = SymbolicRemainderPolicy::Function<Raw>;
    std::vector<State> _reach_models;
    State _evolve_model;
    StepSizeType _initial_time;
    StepSizeType _time_step;
    StepSizeType _reach_time_offset;
    bool _has_explicit_time;
    ExactBoxType _constant_parameter_domain;

    TypedSymbolicTaylorFlowStep(std::vector<State> reaches, State evolve,
                           const ValidatedIntegrationStep& local, bool externally_conditioned);
    //! \brief Assemble directly from already composed certified symbolic branches.
    //! \details Used when no native ValidatedIntegrationStep describes the
    //! actual physical inclusion. Materialization validates the final maps.
    TypedSymbolicTaylorFlowStep(std::vector<State> reaches, State evolve,
                           const StepSizeType& initial_time, const StepSizeType& duration,
                           const StepSizeType& reach_time_offset, bool explicit_time,
                           ExactBoxType parameters);

    friend class IntegratorBase;
    friend struct IntegrationDetail::CoordinatedSymbolicComposition;
    friend struct IntegrationDetail::PreparedSymbolicComposition;
    friend SymbolicTaylorFlowStep compose_symbolic_flow_step(
        const ValidatedIntegrationStep&, const SymbolicTaylorState&, const ValidatedVectorMultivariateFunctionPatch*);
    friend SymbolicTaylorFlowStep compose_affine_symbolic_flow_step(
        const ValidatedIntegrationStep&, const PreconditionedState&, AffineEndpointEvaluation,
        const ValidatedVectorMultivariateFunctionPatch*);

  public:
    //! \brief Assemble already certified symbolic reach and endpoint branches.
    //! \pre Each branch is a validated enclosure of the same accepted step.
    //! \details This operation checks structural compatibility, not the
    //! underlying numerical proof. The public integration dispatch remains
    //! responsible for acquiring that proof.
    static TypedSymbolicTaylorFlowStep from_certified_branches(
        std::vector<State> reaches, State evolve, const StepSizeType& initial_time,
        const StepSizeType& duration, const StepSizeType& reach_time_offset,
        bool explicit_time, ExactBoxType parameters) {
        return TypedSymbolicTaylorFlowStep(std::move(reaches), std::move(evolve),
            initial_time, duration, reach_time_offset, explicit_time, std::move(parameters));
    }

    //! \brief Actual arithmetic precision shared by every branch.
    auto precision() const { return _evolve_model.precision(); }

    //! \brief All validated reach patches on the original arguments and their time slabs.
    //! \details Slabs are ordered by nondecreasing start time.
    //! Every patch is composed from the same carried state, not the
    //! previous slab's endpoint. The collection covers the entire step.
    const std::vector<State>& reach_models() const { return _reach_models; }
    //! \brief Single-patch convenience accessor retained for ordinary local solvers.
    //! \throws std::logic_error if the tube consists of more than one patch.
    const State& reach_model() const;
    //! \brief Validated endpoint over the original arguments, including fixed parameters.
    const State& evolve_model() const { return _evolve_model; }
    //! \brief Duration actually certified by the local solver.
    const StepSizeType& time_step() const { return _time_step; }
    //! \brief Absolute start time.
    const StepSizeType& initial_time() const { return _initial_time; }
    //! \brief Absolute end time.
    StepSizeType final_time() const { return _initial_time + _time_step; }
    //! \brief Index of the new independent time coordinate in the reach map.
    SizeType reach_time_index() const { return _reach_models.front().argument_size() - 1u; }
    //! \brief Offset converting reach-map time into absolute time.
    const StepSizeType& reach_time_offset() const { return _reach_time_offset; }
    //! \brief Whether the underlying equation uses absolute time.
    bool has_explicit_time() const { return _has_explicit_time; }
    //! \brief Domain of fixed parameters, preserved across steps.
    const ExactBoxType& constant_parameter_domain() const { return _constant_parameter_domain; }
    //! \brief All certified sections at an absolute time in this step.
    //! \details Overlapping slabs, including shared boundary times, may
    //! provide several independent certificates for the same flow section.
    std::vector<State> reach_sections(const StepSizeType& absolute_time) const;
    //! \brief One certified reach section at an absolute time in this step.
    //! \details Select the first containing slab in collection order.
    //! Use reach_sections to obtain every available certificate.
    State reach_section(const StepSizeType& absolute_time) const;
    //! \brief Explicitly box the remainder for existing common step consumers.
    //! \details This produces a conservative ordinary result; it is not the
    //! symbolic state to carry forward. The native maps are unchanged.
    ValidatedIntegrationStep materialize() const;
};

//! \brief Materialize the physical patches while retaining the native symbolic continuation.
ValidatedIntegrationStep retain_symbolic_continuation(std::shared_ptr<const SymbolicTaylorFlowStep> symbolic);

//! \brief Materialize the certified compatibility maps and retain the original native symbolic branches.
//! \details The symbolic source remains authoritative and owned by the resulting common step.
template<class Raw>
ValidatedIntegrationStep retain_native_symbolic_continuation(
    std::shared_ptr<const TypedSymbolicTaylorFlowStep<Raw>> symbolic);

//! \brief Construct a sufficient physical domain for symbolic composition.
//! \details Includes p(D) and p(D)+R, not merely the range after
//! materialization. The convex hull certifies the segments required by
//! the nonlinear symbolic composition. This does not change the state.
ExactBoxType symbolic_flow_domain(const SymbolicTaylorState& state);

//! \brief Compose a certified local ordinary Taylor tube and endpoint with a carried state.
//! \details The local endpoint arguments must be [state, fixed parameters];
//! each local tube inserts time at the reported reach_time_index at or
//! after the state prefix. Both time-before-parameters and time-last
//! layouts are supported. Output reach arguments append time after all
//! original carried coordinates. Fixed parameters
//! are the original coordinates immediately following the original states,
//! not new uncertain values. Append a zero remainder component for time and
//! each fixed parameter, preserving all existing generator correlations.
//! Every slab is composed with the same previous state, preserving its
//! original parameterization and policy. The endpoint is composed independently from the local endpoint (rather
//! than slicing the propagated tube and retaining its uniform time error).
//! Unsupported local patch representations or inconsistent metadata throw;
//! no unchecked downcast, box restart or silent policy change is performed.
//!
//! \par References
//! X. Chen and S. Sankaranarayanan, Decomposed Reachability Analysis
//! for Nonlinear Systems, RTSS 2016, pp. 13-24, Section III,
//! equations (1)-(2), Algorithm 1 and Theorem III.1. The symbolic
//! propagation of previous remainders by local linear maps and the
//! accumulation of newly certified errors are the relevant ideas.
//! The generator-based representation and its budget policy are Ariadne
//! implementation choices. This operation is independent of the local
//! integration method; it does not implement Section IV's decomposition.
//! When supplied, conditioning maps the original parameters to the local fixed
//! coordinates, with the initial clock first. The composed step uses elapsed time.
SymbolicTaylorFlowStep compose_symbolic_flow_step(const ValidatedIntegrationStep& local,
                                                  const SymbolicTaylorState& previous,
                                                  const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr);

//! \brief Compose the local Taylor maps and transform their remainders to physical space.
SymbolicTaylorFlowStep compose_affine_symbolic_flow_step(const ValidatedIntegrationStep& local,
                                                         const PreconditionedState& previous,
                                                         AffineEndpointEvaluation endpoint_evaluation,
                                                         const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr);

//! \brief Compute and propagate an autonomous step of a prescribed duration.
//! \details The supplied state bound must satisfy the local solver's
//! certification contract. Preserve the reported absolute start time without
//! adding an explicit time argument to the autonomous equation field.
SymbolicTaylorFlowStep symbolic_flow_step(const IntegratorInterface& integrator,
                                          const ValidatedVectorMultivariateFunction& field,
                                          const SymbolicTaylorState& previous,
                                          const StepSizeType& time_step,
                                          const UpperBoxType& bounding_box,
                                          const StepSizeType& initial_time = StepSizeType(0u));

//! \brief Compute and propagate an adaptive autonomous common-interface step.
//! \details The numerical solver chooses the duration; all local patches
//! are composed with the same symbolic state. No solver type is assumed.
SymbolicTaylorFlowStep symbolic_flow_step(const IntegratorInterface& integrator,
                                          const ValidatedVectorMultivariateFunction& field,
                                          const SymbolicTaylorState& previous,
                                          const Suggestion<StepSizeType>& maximum_step,
                                          const StepSizeType& initial_time = StepSizeType(0u));

//! \brief Compute and propagate a prescribed timed common-interface step.
//! \details Preserves fixed parameter coordinates and the solver's time
//! metadata. The bounding box must contain the symbolic initial domain
//! and satisfy the selected solver's local certification contract.
SymbolicTaylorFlowStep symbolic_flow_step(const IntegratorInterface& integrator,
                                          const ValidatedVectorMultivariateFunction& field,
                                          const SymbolicTaylorState& previous,
                                          const StepSizeType& initial_time,
                                          const StepSizeType& time_step,
                                          const ExactBoxType& constant_parameters,
                                          const UpperBoxType& bounding_box);

} // namespace Ariadne

#endif // ARIADNE_SYMBOLIC_FLOW_STEP_HPP
