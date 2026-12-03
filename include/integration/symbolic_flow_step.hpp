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

#include <vector>

#include "function/taylor_remainder_policy.hpp"
#include "integration/validated_step_integrator.hpp"

namespace Ariadne {

//! \brief The native DP symbolic Taylor state used for ordinary flow continuation.
//! \details The local integrators retain their original numerical algorithm and
//! DP Taylor patch factory. The state representation is independent of that algorithm.
using SymbolicTaylorState = ValidatedVectorTaylorFunction<FloatDP, SymbolicRemainderPolicy>;

//! \brief A complete symbolic reach tube and an independently composed endpoint.
//! \details The endpoint keeps the original parameter domain and the correlated
//! error, and can be passed directly to the next step. The tube has one extra
//! argument for time. Neither model is implicitly converted to a scalar-error
//! patch. No reconditioning or choice of local solver is performed here.
class SymbolicTaylorFlowStep {
    std::vector<SymbolicTaylorState> _reach_models;
    SymbolicTaylorState _evolve_model;
    StepSizeType _initial_time;
    StepSizeType _time_step;
    StepSizeType _reach_time_offset;
    bool _has_explicit_time;
    ExactBoxType _constant_parameter_domain;

    SymbolicTaylorFlowStep(std::vector<SymbolicTaylorState> reaches, SymbolicTaylorState evolve,
                           const ValidatedIntegrationStep& local);

    friend SymbolicTaylorFlowStep compose_symbolic_flow_step(
        const ValidatedIntegrationStep&, const SymbolicTaylorState&);

  public:
    //! \brief All validated reach patches on the original arguments and their time slabs.
    //! \details Every patch is composed from the same carried state, not the
    //! previous slab's endpoint. The collection covers the entire step.
    const std::vector<SymbolicTaylorState>& reach_models() const { return _reach_models; }
    //! \brief Single-patch convenience accessor retained for ordinary local solvers.
    //! \throws std::logic_error if the tube consists of more than one patch.
    const SymbolicTaylorState& reach_model() const;
    //! \brief Validated endpoint over the original arguments, including fixed parameters.
    const SymbolicTaylorState& evolve_model() const { return _evolve_model; }
    //! \brief Duration actually certified by the local solver.
    const StepSizeType& time_step() const { return _time_step; }
    //! \brief Absolute start time.
    const StepSizeType& initial_time() const { return _initial_time; }
    //! \brief Absolute end time.
    StepSizeType final_time() const { return _initial_time + _time_step; }
    //! \brief Index of the new independent time coordinate in the reach map.
    SizeType reach_time_index() const { return _evolve_model.argument_size(); }
    //! \brief Offset converting reach-map time into absolute time.
    const StepSizeType& reach_time_offset() const { return _reach_time_offset; }
    //! \brief Whether the underlying equation uses absolute time.
    bool has_explicit_time() const { return _has_explicit_time; }
    //! \brief Domain of fixed parameters, preserved across steps.
    const ExactBoxType& constant_parameter_domain() const { return _constant_parameter_domain; }
    //! \brief All certified sections at an absolute time in this step.
    //! \details Overlapping slabs, including shared boundary times, may
    //! provide several independent certificates for the same flow section.
    std::vector<SymbolicTaylorState> reach_sections(const StepSizeType& absolute_time) const;
    //! \brief One certified reach section at an absolute time in this step.
    //! \details Select the first containing slab in collection order.
    //! Use reach_sections to obtain every available certificate.
    SymbolicTaylorState reach_section(const StepSizeType& absolute_time) const;
    //! \brief Explicitly box the remainder for existing common step consumers.
    //! \details This produces a conservative ordinary result; it is not the
    //! symbolic state to carry forward. The native maps are unchanged.
    ValidatedIntegrationStep materialize() const;
};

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
SymbolicTaylorFlowStep compose_symbolic_flow_step(const ValidatedIntegrationStep& local,
                                                 const SymbolicTaylorState& previous);

//! \brief Compute and propagate an adaptive autonomous ordinary Taylor step.
//! \details Delegate local integration and time restriction to the existing
//! FlowStepIntegratorAdapter. Use the actual returned step duration and
//! compose it with the original carried state. Propagate solver failures.
SymbolicTaylorFlowStep symbolic_flow_step(const IntegratorInterface& integrator,
                                        const ValidatedVectorMultivariateFunction& field,
                                        const SymbolicTaylorState& previous,
                                        const Suggestion<StepSizeType>& maximum_step,
                                        const StepSizeType& initial_time = StepSizeType(0u));

//! \brief Compute and propagate an autonomous step of a prescribed duration.
//! \details The supplied state bound must satisfy the local solver's original
//! certification contract. The local time coordinate is [0,h], even if the
//! reported absolute start time is nonzero.
SymbolicTaylorFlowStep symbolic_flow_step(const IntegratorInterface& integrator,
                                        const ValidatedVectorMultivariateFunction& field,
                                        const SymbolicTaylorState& previous,
                                        const StepSizeType& time_step,
                                        const UpperBoxType& bounding_box,
                                        const StepSizeType& initial_time = StepSizeType(0u));

//! \brief Compute and propagate a prescribed nonautonomous step with fixed parameters.
//! \details The field arguments are [state, absolute time, fixed parameters].
//! The fixed parameter coordinates are retained from the original state domain.
//! The supplied bound must meet the existing solver's certification contract.
SymbolicTaylorFlowStep symbolic_flow_step(const IntegratorInterface& integrator,
                                        const ValidatedVectorMultivariateFunction& field,
                                        const SymbolicTaylorState& previous,
                                        const StepSizeType& initial_time,
                                        const StepSizeType& time_step,
                                        const ExactBoxType& constant_parameters,
                                        const UpperBoxType& bounding_box);

//! \brief Compute and propagate an adaptive autonomous common-interface step.
//! \details The numerical solver chooses the duration; all local patches
//! are composed with the same symbolic state. No solver type is assumed.
SymbolicTaylorFlowStep symbolic_flow_step(const ValidatedStepIntegratorInterface& integrator,
                                        const ValidatedVectorMultivariateFunction& field,
                                        const SymbolicTaylorState& previous,
                                        const Suggestion<StepSizeType>& maximum_step,
                                        const StepSizeType& initial_time = StepSizeType(0u));

//! \brief Compute and propagate a prescribed timed common-interface step.
//! \details Preserves fixed parameter coordinates and the solver's time
//! metadata. The bounding box must contain the symbolic initial domain
//! and satisfy the selected solver's local certification contract.
SymbolicTaylorFlowStep symbolic_flow_step(const ValidatedStepIntegratorInterface& integrator,
                                        const ValidatedVectorMultivariateFunction& field,
                                        const SymbolicTaylorState& previous,
                                        const StepSizeType& initial_time,
                                        const StepSizeType& time_step,
                                        const ExactBoxType& constant_parameters,
                                        const UpperBoxType& bounding_box);

} // namespace Ariadne

#endif // ARIADNE_SYMBOLIC_FLOW_STEP_HPP
