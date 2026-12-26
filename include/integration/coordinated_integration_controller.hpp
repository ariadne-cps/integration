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
class NativeMPCoordinatedAccuracyController;
}

//! \brief Compatibility name for the common reconditioned numerical result.
using ReconditionedAccuracyStep = ReconditionedIntegrationStep;

//! \brief Physical numerical evidence of one controlled branch.
//! \details The errors exclude inherited uncertainty and intrinsic input
//! approximation. An incomplete branch has no certified_physical_errors;
//! it does not certify the full target vector. A complete branch does not
//! imply acceptance of the entire integration step.
template<class Raw>
struct TypedCoordinatedBranchCertificate {
    std::vector<Raw> physical_targets;
    std::vector<Raw> certified_physical_errors;
    bool complete;
};

//! \brief Detached evidence of the latest attempted step, not accepted history.
//! \details Failed or blocked attempts can have partial evidence. Uncontrolled
//! branches have no certificate record, not a certificate of zero error.
//! Input approximation radii are separate physical quantities, not budget
//! charges or bounds on the total trajectory error.
template<class Raw>
struct TypedCoordinatedAccuracyAttemptSummary {
    std::optional<StepSizeType> requested_duration;           //!< Original requested duration or maximum.
    std::optional<StepSizeType> dispatched_duration;          //!< Initial numerical cap, before retries.
    std::optional<StepSizeType> local_duration;               //!< Last completed local numerical duration.
    bool accepted;                                            //!< Complete step and history successfully published.
    std::size_t rejected_attempt_count;                       //!< Archived retry candidates, excluding terminal failure.
    std::vector<TypedCoordinatedBranchCertificate<Raw>> reaches;        //!< Controlled slabs in numerical order.
    std::optional<TypedCoordinatedBranchCertificate<Raw>> endpoint;     //!< Independent controlled endpoint.
    std::vector<Raw> reach_input_approximation_errors;    //!< Completed high-order reach radii.
    std::vector<Raw> endpoint_input_approximation_errors; //!< Completed high-order endpoint radii.
};

using CoordinatedBranchCertificate = TypedCoordinatedBranchCertificate<FloatDP>;
using CoordinatedAccuracyAttemptSummary = TypedCoordinatedAccuracyAttemptSummary<FloatDP>;
using CoordinatedAccuracyAttemptSummaryMP = TypedCoordinatedAccuracyAttemptSummary<FloatMP>;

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
 *  native retuning. Native interval equations also support duration, local
 *  and fresh composition accuracy, including native affine certificates
 *  and compatible affine prediction. Native interval inclusions support
 *  prescribed composition budgets without native retuning; intrinsic
 *  high-order input approximation errors remain separate, including
 *  when neither branch has a numerical composition target.
 *  Supplied clock and parameter uncertainty is inherited; exact structural
 *  coordinate lifting introduces no separate conditioning charge.
 *  No implicit remainder conversion is made.
 *  Optional directional certificates are constructed on the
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
     *  @param integrator Supported physical numerical backend and remainder policy.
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
     *  @param integrator Supported physical numerical backend and remainder policy.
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

//! \brief Provisional explicit native MP controller for the qualified equation producers.
//! \details Same continuation/history semantics as the existing DP controller.
//! The positive native baseline tolerance fixes the MP bit count for this
//! continuation. All targets and returned numerical certificates retain that
//! precision. The final unified precision API and bindings are P7 work.
//! Native reconditioning and directional continuation retain the selected precision; other
//! unsupported policies are not silently converted to DP.
class CoordinatedIntegrationControllerMP {
    std::unique_ptr<IntegrationDetail::NativeMPCoordinatedAccuracyController> _implementation;
  public:
    //! \brief Construct an independent native continuation at the selected precision.
    CoordinatedIntegrationControllerMP(TypedCoordinatedAccuracyConfiguration<FloatMP> configuration,
                                       FloatMP native_limit);
    CoordinatedIntegrationControllerMP(const CoordinatedIntegrationControllerMP& other);
    CoordinatedIntegrationControllerMP& operator=(const CoordinatedIntegrationControllerMP& other);
    ~CoordinatedIntegrationControllerMP();

    const TypedCoordinatedAccuracyConfiguration<FloatMP>& configuration() const;
    const FloatMP& native_limit() const;
    CoordinatedAccuracyAttemptSummaryMP last_attempt_summary() const;
    StepSizeType propose_maximum_duration(const StepSizeType& remaining) const;
    void reset_history();
    ValidatedIntegrationStep step(const IntegratorBase& integrator, const ValidatedIntegrationRequest& request);
    //! \brief Recondition and certify transactionally in the selected native precision.
    TypedReconditionedIntegrationStep<FloatMP> step_reconditioned(
        const IntegratorBase& integrator, const ValidatedIntegrationRequest& request,
        const TypedAdaptiveReconditioningPolicy<FloatMP>& reconditioning,
        const std::vector<bool>& protected_axes = {},
        const std::vector<TypedReconditioningAuxiliaryMap<FloatMP>>& auxiliary = {});
};

} // namespace Ariadne

#endif
