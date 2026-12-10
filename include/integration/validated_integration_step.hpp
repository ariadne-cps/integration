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
#include <utility>

#include "function/function_patch.hpp"
#include "geometry/box.hpp"
#include "integration/integrator_interface.hpp"
#include "integration/preconditioning.hpp"

namespace Ariadne {

class SymbolicTaylorFlowStep;

//! \brief Certified scalar maps for one physical linear observable.
//! \details Each map encloses the same trajectory and uses the same arguments
//! as the corresponding physical map. Reach patches follow the physical
//! partition. The endpoint is independently certified and used for continuation.
//! For inclusions the certificate bounds the observable of admitted trajectories
//! over the fresh input coordinates of each corresponding physical map.
struct DirectionalContinuation {
    Matrix<FloatDPBounds> direction;
    List<ValidatedScalarMultivariateFunctionPatch> reach_models;
    ValidatedScalarMultivariateFunctionPatch evolve_model;
    bool dynamically_selected = false; //!< Also selected by the dynamic heuristic.
};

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
    List<ValidatedVectorMultivariateFunctionPatch> _reach_models;
    std::optional<ValidatedVectorMultivariateFunctionPatch> _evolve_model;
    std::optional<SizeType> _reach_time_index;
    StepSizeType _reach_time_offset;
    bool _has_explicit_time;
    ExactBoxType _constant_parameter_domain;
    std::any _representation;
    std::shared_ptr<const AffineContinuation> _affine_continuation;
    std::shared_ptr<const List<DirectionalContinuation>> _directional_continuations;
    std::shared_ptr<const SymbolicTaylorFlowStep> _symbolic_continuation;
    friend class IntegratorBase;
    friend class ValidatedIntegrationRequest;
    friend ValidatedIntegrationStep retain_symbolic_continuation(
        std::shared_ptr<const SymbolicTaylorFlowStep>);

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
    const UpperBoxType& reach() const;
    const UpperBoxType& evolve() const;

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

    /** @brief Endpoint mapping suitable for structured continuation.
     *  An integrator computing only box enclosures does not fabricate a map.
     *  Callers may use has_evolve_model() to choose a sound box-based path.
     */
    bool has_evolve_model() const;
    const ValidatedVectorMultivariateFunctionPatch& evolve_model() const;

    //! \brief Additional independent endpoint coordinates after the carried domain.
    //! \details The caller supplies the complete domain of the maps used at the
    //! start of this step, after any reconditioning. It must be an exact prefix
    //! of the certified endpoint domain. No state-box or reach-domain fallback.
    //! \throws std::logic_error if no endpoint map exists.
    //! \throws std::invalid_argument if the prefix does not match.
    ExactBoxType endpoint_parameter_extension(const ExactBoxType& carried_domain) const;

    //! \brief Lift an unchanged auxiliary or clock map onto the endpoint chart.
    //! \details The map must describe the full carried initial domain of this
    //! step. New endpoint input axes are independent of this map; its existing
    //! dependencies and errors are retained. The caller establishes provenance
    //! of the map; matching domains alone do not prove a shared trajectory.
    ValidatedScalarMultivariateFunctionPatch lift_endpoint_map(
        const ValidatedScalarMultivariateFunctionPatch& map) const;

    //! \brief Lift fixed parameter or other vector maps without resampling.
    ValidatedVectorMultivariateFunctionPatch lift_endpoint_map(
        const ValidatedVectorMultivariateFunctionPatch& map) const;

    //! \brief Lift the supplied absolute clock and advance by the certified duration.
    //! \details Use the clock at the start of this step, not the numerical
    //! time origin. For externally conditioned steps that origin is zero.
    ValidatedScalarMultivariateFunctionPatch advance_clock(
        const ValidatedScalarMultivariateFunctionPatch& initial_clock) const;

    //! \brief Whether the configured common step produced a carried affine frame.
    bool has_affine_continuation() const { return static_cast<bool>(_affine_continuation); }
    //! \brief Read-only continuation data, or nullptr for ordinary results.
    const AffineContinuation* affine_continuation() const { return _affine_continuation.get(); }

    //! \brief All successfully certified physical observables, in selection order.
    const List<DirectionalContinuation>& directional_continuations() const {
        static const List<DirectionalContinuation> empty;
        return _directional_continuations ? *_directional_continuations : empty;
    }

    //! \brief The native symbolic tube and endpoint, or nullptr for ordinary results.
    const SymbolicTaylorFlowStep* symbolic_continuation() const { return _symbolic_continuation.get(); }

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
