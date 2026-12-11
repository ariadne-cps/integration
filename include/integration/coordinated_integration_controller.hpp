/***************************************************************************
 *            integration/coordinated_integration_controller.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file integration/coordinated_integration_controller.hpp
 *  @brief Public controller for one certified numerical continuation.
 */
#ifndef ARIADNE_COORDINATED_INTEGRATION_CONTROLLER_HPP
#define ARIADNE_COORDINATED_INTEGRATION_CONTROLLER_HPP

#include <memory>
#include <optional>
#include <vector>

#include "integration/coordinated_accuracy.hpp"
#include "integration/reconditioning.hpp"
#include "integration/validated_integration_request.hpp"
#include "integration/validated_integration_step.hpp"

namespace Ariadne {

class IntegratorBase;
namespace IntegrationDetail {
class CoordinatedAccuracyController;
}

//! \brief A reconditioning decision and, when permitted, the next certified step.
//! \details Auxiliary maps are transformed to the step's initial parameter
//! domain, not advanced in time by the controller. For a high-order inclusion
//! use the step's endpoint map-lifting queries to carry these maps forward.
//! A blocked decision has
//! no step or auxiliary replacement. Inactive decisions retain the maps.
struct ReconditionedAccuracyStep {
    ReconditioningDecision decision;
    std::optional<ValidatedIntegrationStep> step;
    std::vector<ReconditioningPlan::ScalarPatch> auxiliary;
    //! \brief Correlated clock at the start of the accepted step, on its carried domain.
    std::optional<ValidatedScalarMultivariateFunctionPatch> initial_clock = std::nullopt;
    //! \brief Correlated trajectory-constant parameters on the same domain.
    std::optional<ValidatedVectorMultivariateFunctionPatch> parameters = std::nullopt;
    //! \brief Physical START map, materialized from the actual prepared symbolic state.
    //! \details Present only when an accepted Ready decision changes the chart.
    //! For an unchanged chart the caller already owns its source map.
    //! Use this map for queries at the source of the accepted step (e.g. hybrid
    //! guards). It is not a new numerical continuation or the endpoint.
    std::optional<ValidatedVectorMultivariateFunctionPatch> initial_state = std::nullopt;
};

//! \brief Physical numerical evidence of one controlled branch.
//! \details The errors exclude inherited uncertainty and intrinsic input
//! approximation. An incomplete branch has no certified_physical_errors;
//! it does not certify the full target vector. A complete branch does not
//! imply acceptance of the entire integration step.
struct CoordinatedBranchCertificate {
    std::vector<FloatDP> physical_targets;
    std::vector<FloatDP> certified_physical_errors;
    bool complete;
};

//! \brief Detached evidence of the latest attempted step, not accepted history.
//! \details Failed or blocked attempts can have partial evidence. Uncontrolled
//! branches have no certificate record, not a certificate of zero error.
//! Input approximation radii are separate physical quantities, not budget
//! charges or bounds on the total trajectory error.
struct CoordinatedAccuracyAttemptSummary {
    std::optional<StepSizeType> requested_duration;           //!< Original requested duration or maximum.
    std::optional<StepSizeType> dispatched_duration;          //!< Initial numerical cap, before retries.
    std::optional<StepSizeType> local_duration;               //!< Last completed local numerical duration.
    bool accepted;                                            //!< Complete step and history successfully published.
    std::size_t rejected_attempt_count;                       //!< Archived retry candidates, excluding terminal failure.
    std::vector<CoordinatedBranchCertificate> reaches;        //!< Controlled slabs in numerical order.
    std::optional<CoordinatedBranchCertificate> endpoint;     //!< Independent controlled endpoint.
    std::vector<FloatDP> reach_input_approximation_errors;    //!< Completed high-order reach radii.
    std::vector<FloatDP> endpoint_input_approximation_errors; //!< Completed high-order endpoint radii.
};

/** @brief Coordinate validated accuracy for a single uninterrupted continuation.
 *  @details Owns accepted numerical proposal history, not the physical state,
 *  clock, field or integrator. Each call independently certifies the request.
 *  A copy forks accepted history and latest diagnostics; subsequent operations
 *  on either copy do not change the other. Reset history after changing field,
 *  chart, carried policy or parameterization; advancing the same physical clock
 *  does not itself require a reset. Use independent controllers for concurrent
 *  trajectories. Concurrent use of the same controller requires synchronization.
 *  Supports physical symbolic equations, including supported affine/timed and
 *  conditioned paths, and prescribed bound-supplied symbolic inclusions without
 *  native retuning. Optional directional certificates are constructed on the
 *  accepted physical step and their endpoint maps follow reconditioning.
 *  Caller-supplied affine local bounds are not supported.
 *  The original integrator and request are unchanged.
 *  Numerical proposal history is a heuristic, not a certificate.
 */
class CoordinatedIntegrationController {
    std::unique_ptr<IntegrationDetail::CoordinatedAccuracyController> _implementation;

  public:
    /** @brief Configure a new continuation with empty accepted history.
     *  @param configuration Numerical allowances and optional proposal policy.
     *  @throws std::invalid_argument If the configuration is inconsistent.
     */
    explicit CoordinatedIntegrationController(CoordinatedAccuracyConfiguration configuration);

    //! \brief Copy an independent continuation and latest diagnostic evidence.
    CoordinatedIntegrationController(const CoordinatedIntegrationController& other);
    //! \brief Replace this continuation with an independent copy of other.
    CoordinatedIntegrationController& operator=(const CoordinatedIntegrationController& other);
    //! \brief Release owned proposal history and diagnostic evidence.
    ~CoordinatedIntegrationController();

    //! \brief Return the immutable numerical configuration.
    const CoordinatedAccuracyConfiguration& configuration() const;

    /** @brief Return a detached summary of the latest attempt, successful or not.
     *  @return Physical branch evidence and duration metadata by value.
     *  @note No native Horner trials or accepted heuristic history are exposed.
     *  Calling this query does not integrate or modify history.
     */
    CoordinatedAccuracyAttemptSummary last_attempt_summary() const;

    /** @brief Return a proposed upper duration bounded by remaining time.
     *  @param remaining Positive maximum duration still available to the caller.
     *  @return Heuristic upper duration, not a certified step.
     *  @throws std::invalid_argument If remaining is not positive.
     *  @note Does not modify proposal history or the physical clock.
     */
    StepSizeType propose_maximum_duration(const StepSizeType& remaining) const;

    //! \brief Discard accepted proposals, retaining the latest attempt for diagnosis.
    void reset_history();

    /** @brief Certify one requested step using the configured numerical controller.
     *  @param integrator Supported physical symbolic numerical backend.
     *  @param request Initial chart, field, duration contract and optional bound.
     *  @return Independently certified reach and endpoint, retaining native continuation.
     *  @throws CompositionAccuracyExceeded If the bounded accuracy retries are exhausted.
     *  @throws std::invalid_argument If the request or backend is unsupported.
     *  @note Other backend errors propagate. Failure preserves accepted history;
     *  latest attempt diagnostics may be partial. No state or clock is advanced
     *  outside the returned result.
     */
    ValidatedIntegrationStep step(const IntegratorBase& integrator, const ValidatedIntegrationRequest& request);

    /** @brief Recondition the initial chart and certify a step as one transaction.
     *  @param integrator Supported physical symbolic numerical backend.
     *  @param request Original carried request.
     *  @param reconditioning Policy governing whether a chart change is permitted.
     *  @param protected_axes Optional protection mask on the original chart.
     *  @param auxiliary Other scalar maps to transform with the same plan.
     *  @return Decision, optional certified step, and transformed START maps.
     *  @note A blocked decision has no step and leaves accepted history unchanged.
     *  A Ready decision restarts proposals only if the step succeeds. Use
     *  the returned start maps for the result's endpoint/reach map queries;
     *  no clock is advanced by this operation. Exceptions propagate and
     *  preserve accepted history. Caller establishes map provenance.
     */
    ReconditionedAccuracyStep step_reconditioned(
        const IntegratorBase& integrator, const ValidatedIntegrationRequest& request,
        const AdaptiveReconditioningPolicy& reconditioning,
        const std::vector<bool>& protected_axes = {},
        const std::vector<ReconditioningAuxiliaryMap>& auxiliary = {});
};

} // namespace Ariadne

#endif
