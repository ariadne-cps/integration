/***************************************************************************
 *            integration/integrator_base.hpp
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

/** @file integration/integrator_base.hpp
 *  @brief Common implementation base for validated numerical solvers.
 */
#ifndef ARIADNE_INTEGRATOR_BASE_HPP
#define ARIADNE_INTEGRATOR_BASE_HPP

#include <functional>
#include <memory>
#include <optional>
#include <type_traits>
#include <variant>

#include "algebra/sweeper.hpp"
#include "function/function_patch.hpp"
#include "function/taylor_remainder_policy.hpp"
#include "integration/bounder.hpp"
#include "integration/integrator_interface.hpp"
#include "integration/parameter_partition.hpp"
#include "integration/preconditioning.hpp"
#include "integration/reconditioning.hpp"

namespace Ariadne {

struct PreconditionedFlowStep;

namespace IntegrationDetail {
class CoordinatedAccuracyController;
class NativeMPCoordinatedAccuracyController;
template<class Raw> class NumericalProducerInterface;
using NumericalProducer = NumericalProducerInterface<FloatDP>;
class PreparedNumericalStep;
template<class Raw> struct TypedNativeParameterFreshEvidence;
using NativeParameterFreshEvidence = TypedNativeParameterFreshEvidence<FloatDP>;
template<class Raw> struct TypedNativeParameterRestartPolicy;
using NativeParameterRestartPolicy = TypedNativeParameterRestartPolicy<FloatDP>;
struct NumericalProducerTestAccess;
struct CoordinatedAccuracyCandidate;
//! \brief Native trial settings; absent entries preserve the baseline.
template<class Raw>
struct TypedNativeLocalAccuracyProposal {
    std::optional<Raw> step_maximum_error;
    std::optional<Raw> absolute_sweep_threshold;
    std::optional<Raw> ordinary_sweep_budget;
};
template<class Raw> struct TypedNativeCoordinatedAccuracyCandidate;
template<class Raw>
using PreparedAccuracyCandidate = std::conditional_t<std::is_same_v<Raw, FloatDP>,
    CoordinatedAccuracyCandidate, TypedNativeCoordinatedAccuracyCandidate<Raw>>;

//! \brief Fixed trial tube in numerical coordinates, with optional directly
//! certified physical enclosure of the same initial trajectories.
template<class Raw>
struct TypedPreparedFlowBounds {
    using BoxType = Box<Interval<UpperBound<Raw>>>;
    BoxType local;
    std::optional<BoxType> physical;
};
using PreparedFlowBounds = TypedPreparedFlowBounds<FloatDP>;
} // namespace IntegrationDetail

//! \brief Native solver accuracy settings, not a local flow certificate.
//! \details An absent step tolerance means the backend has no configured
//! acceptance tolerance. The sweeper controls individual arithmetic sweeps,
//! not the aggregate local or trajectory error.
struct LocalAccuracySettings {
    std::optional<ExactDouble> step_maximum_error;
    Sweeper<FloatDP> sweeper;
};

//! \brief Immutable trial changes to native solver accuracy.
//! \details Absent entries retain the baseline settings. Specify at most
//! one of the absolute threshold and ordinary budget. The sweeper family,
//! degree cap, orders, precision, bounder and numerical method are unchanged.
//! A requested native tolerance must be finite and strictly positive.
struct LocalAccuracyProposal {
    std::optional<ExactDouble> step_maximum_error;
    std::optional<FloatDP> absolute_sweep_threshold;
    std::optional<FloatDP> ordinary_sweep_budget;
};

using NativeMPLocalAccuracyProposal = IntegrationDetail::TypedNativeLocalAccuracyProposal<FloatMP>;

class IntegratorBase;

//! \brief A private solver clone and its native effective tolerance.
struct NativeMPLocalAccuracyTrial {
    std::unique_ptr<IntegratorBase> solver;
    FloatMP limit;
};

//! \brief Shared configuration for every native validated integrator.
//! \details The factory represents validated function patches; it does not
//! impose a particular numerical method or a single-patch result.
class IntegratorBase : public IntegratorInterface {
  protected:
    IntegratorBase();
    explicit IntegratorBase(Sweeper<FloatDP> sweeper);
    explicit IntegratorBase(const ValidatedFunctionPatchFactory& factory);

  public:
    IntegratorBase* clone() const override = 0;
    //! \brief Dispatch the configured continuation around the native numerical step.
    ValidatedIntegrationStep step(const ValidatedIntegrationRequest& request) const final;
    //! \brief Select DP or native MP on the same polymorphic solver interface.
    ValidatedIntegrationStep step_at_precision(const ValidatedIntegrationRequest& request,
        const IntegrationStepSelection& selection) const final;

    //! \brief Compatibility shorthand for a native MP selection.
    ValidatedIntegrationStep step_native(const ValidatedIntegrationRequest& request, const FloatMP& native_limit) const;

    //! \brief Prepare a common carried chart and certify a step without an accuracy controller.
    //! \details A blocked plan returns no step. Ready transforms the physical state,
    //! clock, parameters, auxiliary maps and directional endpoints together.
    //! The original request and solver are unchanged; returned maps are START maps.
    ReconditionedIntegrationStep step_reconditioned(
        const ValidatedIntegrationRequest& request, const AdaptiveReconditioningPolicy& reconditioning,
        const std::vector<bool>& protected_axes = {},
        const std::vector<ReconditioningAuxiliaryMap>& auxiliary = {}) const;

    //! \brief Provisional explicit MP counterpart, retaining native start and auxiliary maps.
    TypedReconditionedIntegrationStep<FloatMP> step_reconditioned_native(
        const ValidatedIntegrationRequest& request, const FloatMP& native_limit,
        const TypedAdaptiveReconditioningPolicy<FloatMP>& reconditioning,
        const std::vector<bool>& protected_axes = {},
        const std::vector<TypedReconditioningAuxiliaryMap<FloatMP>>& auxiliary = {}) const;

    //! \brief Select how the remainder is carried by common equation steps.
    //! \details Interval is the default. Symbolic continuation uses native
    //! Taylor maps in the selected arithmetic and supports affine conditioning.
    using RemainderPolicy = std::variant<IntervalRemainderPolicy, SymbolicRemainderPolicy>;
    Void set_remainder_policy(RemainderPolicy policy) { _remainder_policy = policy; }
    RemainderPolicy remainder_policy() const { return _remainder_policy; }

    //! \brief Select the strategy used when the caller reconditions an enclosure.
    Void set_reconditioning_strategy(ReconditioningStrategy strategy) { _reconditioning_strategy = strategy; }
    ReconditioningStrategy reconditioning_strategy() const override { return _reconditioning_strategy; }

    //! \brief Enable the automatic dynamic selection of a physical observable.
    //! \details Disabled by default. Independent of explicitly requested rows.
    //! A failed directional proof leaves the validated step intact.
    Void set_dynamic_directional_continuation(bool enabled) { _directional_continuation_enabled = enabled; }
    bool dynamic_directional_continuation_enabled() const { return _directional_continuation_enabled; }
    //! \brief Supply exact nonzero physical rows for independent certification.
    //! \details Reject nonfinite, nonsingleton or zero rows; check their
    //! physical dimension at step dispatch. No property threshold is stored.
    Void set_directional_directions(const Matrix<FloatDPBounds>& directions);
    //! \brief Supply exact nonzero physical rows in the selected MP arithmetic.
    Void set_native_directional_directions(const Matrix<FloatMPBounds>& directions);
    Void clear_directional_directions() { _directional_directions.reset(); _native_directional_directions.reset(); }
    //! \brief Whether either automatic or explicit selection is enabled.
    bool directional_continuation_enabled() const {
        return _directional_continuation_enabled || _directional_directions.has_value() || _native_directional_directions.has_value();
    }

    //! \brief Configure affine preconditioning for common step requests.
    //! \details Disabled by default. TRANSLATE centres without rotating.
    //! The physical error budget is distinct from the numerical local budget.
    //! For coordinated symbolic equations a configured physical branch
    //! target supersedes this intermediate physical-local radius guard
    //! on that branch. Uncontrolled branches retain the guard.
    //! Supported for common autonomous, timed and externally conditioned
    //! equations and structured inclusion requests. Unsupported numerical
    //! solver/field combinations are rejected, not silently replaced.
    Void set_affine_preconditioning(AffinePreconditioningStrategy strategy,
                                    const ExactDouble& physical_maximum_error,
                                    const MinimumStepSize& minimum_step = DEFAULT_MINIMUM_STEP_SIZE);
    //! \brief Configure the physical error budget at an explicit native MP bit count.
    //! \details This budget is independent of the local numerical tolerance.
    Void set_native_affine_preconditioning(AffinePreconditioningStrategy strategy,
                                    const FloatMP& physical_maximum_error,
                                    const MinimumStepSize& minimum_step = DEFAULT_MINIMUM_STEP_SIZE);
    //! \brief Disable affine continuation (ordinary numerical step).
    //! \details Direct flow_step calls are native operations regardless of this configuration.
    Void clear_affine_preconditioning();
    std::optional<AffinePreconditioningStrategy> affine_preconditioning() const;
    ExactDouble affine_physical_maximum_error() const;
    //! \brief Return the native MP budget; embed legacy exact dyadic limits outward.
    FloatMP native_affine_physical_maximum_error(MultiplePrecision precision) const;
    ExactDouble affine_minimum_step() const;
    //! \brief Override the bounder for explicit affine bounding paths.
    //! \details Used for prescribed timed and correlated equations and explicit autonomous kernels.
    //! By default a bounded numerical solver's own bounder is used;
    //! otherwise use EulerBounder. Configuration owns a clone.
    Void set_affine_bounder(const BounderInterface& bounder);
    Void clear_affine_bounder();
    const BounderInterface& affine_bounder() const;
    //! \brief Select how the autonomous affine equation's flow bound is computed.
    //! \details NATIVE is the default; PHYSICAL uses affine_bounder().
    //! The physical option is currently restricted to autonomous equations.
    Void set_affine_bounding_coordinates(AffineBoundingCoordinates coordinates);
    AffineBoundingCoordinates affine_bounding_coordinates() const;
    //! \brief Select the order of endpoint evaluation in affine continuation.
    //! \details NATIVE_ENDPOINT is default. PHYSICAL_FLOW_SECTION is
    //! supported for autonomous single-flow solvers only.
    Void set_affine_endpoint_evaluation(AffineEndpointEvaluation evaluation);
    AffineEndpointEvaluation affine_endpoint_evaluation() const;
    const ValidatedFunctionPatchFactory& function_factory() const override;
    //! \brief Install an externally supplied factory; native retuning is disabled.
    Void set_function_factory(const ValidatedFunctionPatchFactory& factory);

    //! \brief Install the ordinary native MP Taylor factory with an explicit sweeper.
    //! \details Does not implicitly change the arithmetic selected by step().
    Void set_native_mp_sweeper(const Sweeper<FloatMP>& sweeper);

    //! \brief Read the native baseline tolerance and sweep settings for MP.
    NativeMPLocalAccuracyProposal native_local_accuracy_settings(const FloatMP& limit) const;

    //! \brief Retune a private MP solver clone, without changing bit count or method.
    NativeMPLocalAccuracyTrial with_native_local_accuracy(const FloatMP& limit,
        const NativeMPLocalAccuracyProposal& proposal) const;

    //! \brief Native local accuracy settings, or no capability for this backend/factory.
    std::optional<LocalAccuracySettings> local_accuracy_settings() const;
    //! \brief Clone and configure a native local accuracy trial.
    //! \details Unsupported or invalid changes throw. Never modify this
    //! solver or replace an externally supplied factory implicitly.
    //! A successful clone still needs independent validation of its flow.
    std::unique_ptr<IntegratorBase> with_local_accuracy(const LocalAccuracyProposal& proposal) const;

  protected:
    //! \brief Install a factory generated from the backend's own native sweeper.
    Void _set_native_taylor_factory(const Sweeper<FloatDP>& sweeper);
    //! \brief Backend capability; unsupported by default.
    virtual std::optional<LocalAccuracySettings> _local_accuracy_settings() const { return std::nullopt; }
    //! \brief Apply validated trial settings to a private clone.
    virtual Void _apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                                       const std::optional<Sweeper<FloatDP>>& sweeper);

    //! \brief Native candidate/certificate/assembly operations during migration.
    //! \details An absent producer denotes a legacy implementation, not a
    //! certified numerical failure. The common dispatch owns all acceptance.
    virtual std::unique_ptr<IntegrationDetail::NumericalProducer> _numerical_producer() const;
    virtual std::unique_ptr<IntegrationDetail::NumericalProducerInterface<FloatMP>>
        _mp_numerical_producer(const FloatMP& native_limit) const;

    //! \brief Native numerical step without the common affine orchestration.
    virtual ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const = 0;

    //! \brief Configure the common partition policy, independently of numerical proof.
    //! \details Internal until ordinary numerical producers use the common
    //! certification contract. Depth zero retains a single root.
    void _set_numerical_partition_policy(SizeType depth, ParameterPartitionPolicy policy) {
        _numerical_partition_depth = depth;
        _numerical_partition_policy = policy;
    }

    //! \brief Configure an additional exact retry floor for the common transaction.
    //! \details Internal until the public precision and duration API is settled.
    //! Never lower the method's own minimum; initial and prescribed proposals
    //! remain legal below the floor. An absent value retains the method policy.
    void _set_numerical_retry_floor(std::optional<StepSizeType> floor);
    StepSizeType _effective_numerical_retry_floor(const StepSizeType& method_floor) const;

    //! \brief Certify one global function candidate through the common numerical transaction.
    //! \details Called at the native proof boundary, with the actual carried
    //! chart and the existing candidate construction, domain certificate and
    //! result assembly operations. The producer does not receive or choose
    //! the partition policy. No solver type or representation is inspected.
    //! A producer may return an explicit complete local error envelope
    //! independently of its tolerance. The common driver then uses the
    //! existing local_accuracy_settings() budget (if configured).
    //! The complete covering certificate and result are committed together.
    //! Definition in the internal native_parameter_step.hpp.
    template<class Raw = FloatDP, class Prepare, class Certify, class Assemble>
    ValidatedIntegrationStep _certify_native_function(
        const ValidatedIntegrationRequest& request, const ExactBoxType& chart,
        const StepSizeType& minimum_duration, Prepare&& prepare, Certify&& certify,
        Assemble&& assemble, std::type_identity_t<std::optional<Raw>> native_limit = std::nullopt,
        std::optional<SizeType> maximum_temporal_retries = std::nullopt,
        SizeType candidate_count = 1u, bool strict_maximum_error = false,
        const std::function<bool(ValidatedIntegrationStep&)>& complete = {},
        const std::optional<ParameterPartition>* inherited_geometry = nullptr,
        const ValidatedIntegrationRequest* result_request = nullptr,
        const std::type_identity_t<std::function<bool(ValidatedIntegrationStep&, const IntegrationDetail::TypedNativeParameterFreshEvidence<Raw>&)>>& complete_fresh = {},
        const std::type_identity_t<IntegrationDetail::TypedNativeParameterRestartPolicy<Raw>>* restart_policy = nullptr,
        bool dp_relative_time_axis = false) const;
    virtual const BounderInterface& _default_affine_bounder() const;

    //! \brief Reject unsupported combinations before starting an affine request.
    virtual Void _validate_affine_request(const ValidatedIntegrationRequest& request) const;
    //! \brief Whether the backend's endpoint is a section of its sole flow patch.
    virtual bool _supports_affine_flow_section_endpoint() const { return false; }
    //! \brief Autonomous numerical capability, with common carried continuation.
    virtual PreconditionedFlowStep _affine_autonomous_step(
        const ValidatedVectorMultivariateFunction& field,
        const PreconditionedState& previous,
        const Suggestion<StepSizeType>& maximum_step,
        AffinePreconditioningStrategy strategy, const ExactDouble& physical_error,
        const StepSizeType& initial_time, const MinimumStepSize& minimum_step) const;
    //! \brief Compute one certified local step with explicit validated bounds.
    //! \details physical_bound encloses the same trajectories as local_bound.
    //! physical_error is the caller's physical budget, independent of the local
    //! solver's disabled affine configuration. The default uses the ordinary
    //! fixed-step solver on the transformed field.
    virtual ValidatedIntegrationStep _affine_bounded_local_step(
        const ValidatedVectorMultivariateFunction& field,
        const ValidatedVectorMultivariateFunction& transformed,
        const PreconditionedState& previous,
        const StepSizeType& duration, const UpperBoxType& local_bound,
        const UpperBoxType& physical_bound, const ExactDouble& physical_error,
        const StepSizeType& initial_time) const;
    //! \brief Shared bounding, adaptive retry and composition for explicit-bound kernels.
    PreconditionedFlowStep _explicit_affine_autonomous_step(
        const ValidatedVectorMultivariateFunction& field,
        const PreconditionedState& previous,
        const Suggestion<StepSizeType>& maximum_step,
        AffinePreconditioningStrategy strategy, const ExactDouble& physical_error,
        const StepSizeType& initial_time, const MinimumStepSize& minimum_step) const;

  private:
    SymbolicTaylorState _symbolic_initial_state(
        const ValidatedIntegrationRequest& request, SymbolicRemainderPolicy policy,
        bool first_order_inclusion = false) const;

    template<class Raw> struct PreparedReconditionedRequest;
    //! \brief Prepare the same native numerical request for controlled and uncontrolled execution.
    template<class Raw>
    PreparedReconditionedRequest<Raw> _prepare_reconditioned_request(
        const ValidatedIntegrationRequest&, const TypedAdaptiveReconditioningPolicy<Raw>&,
        const std::vector<bool>&, const std::vector<TypedReconditioningAuxiliaryMap<Raw>>&) const;

    friend class IntegrationDetail::CoordinatedAccuracyController;
    friend class IntegrationDetail::NativeMPCoordinatedAccuracyController;
    friend class InclusionIntegratorFactory;
    //! \brief Common numerical dispatch, with optional fresh-error accuracy evidence.
    ValidatedIntegrationStep _dispatch_step(
        const ValidatedIntegrationRequest& request,
        IntegrationDetail::CoordinatedAccuracyCandidate* coordinated,
        const FloatMP* native_limit = nullptr,
        IntegrationDetail::TypedNativeCoordinatedAccuracyCandidate<FloatMP>* native_coordinated = nullptr) const;
    //! \brief Native local surrogate certificates before carried composition.
    struct HighOrderInclusionLocalStep {
        ValidatedVectorMultivariateTaylorFunctionModelDP reach;
        ValidatedVectorMultivariateTaylorFunctionModelDP endpoint;
        Vector<FloatDPError> reach_input_errors;
        Vector<FloatDPError> endpoint_input_errors;
    };

    //! \brief Shared high-order numerical preparation, independent of the carried remainder policy.
    HighOrderInclusionLocalStep _high_order_inclusion_local_step(
        const ValidatedIntegrationRequest& numerical, const ExactBoxType& domain,
        IntegrationDetail::CoordinatedAccuracyCandidate* candidate) const;

    //! \brief Common symbolic high-order inclusion with separate input error and optional accuracy control.
    //! \details Borrow the prepared carried state and its symbolic flow domain
    //! in numerical coordinates. For external conditioning, the numerical
    //! request supplies the elapsed-time field and fixed-coordinate domain;
    //! conditioning maps these coordinates to the original carried arguments.
    //! An affine caller supplies the native symbolic state, not its widened box.
    ValidatedIntegrationStep _symbolic_high_order_step(
        const ValidatedIntegrationRequest& numerical, SymbolicRemainderPolicy policy,
        IntegrationDetail::CoordinatedAccuracyCandidate* candidate,
        const SymbolicTaylorState& previous, const ExactBoxType& domain,
        const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr,
        const PreconditionedState* frame = nullptr,
        ValidatedVectorMultivariateFunctionPatch* fresh_endpoint = nullptr) const;
    //! \brief Prepare a prescribed correlated inclusion in elapsed time.
    //! \details Both inclusion backends borrow the same numerical clocked
    //! request; the selected native backend determines the composition path.
    ValidatedIntegrationStep _conditioned_inclusion_step(
        const ValidatedIntegrationRequest& request, const SymbolicRemainderPolicy* policy,
        IntegrationDetail::CoordinatedAccuracyCandidate* candidate) const;
    ValidatedIntegrationStep _symbolic_step(
        const ValidatedIntegrationRequest& request, SymbolicRemainderPolicy policy,
        IntegrationDetail::CoordinatedAccuracyCandidate* coordinated = nullptr) const;

    ValidatedIntegrationStep _conditioned_equation_step(
        const ValidatedIntegrationRequest& request, const SymbolicRemainderPolicy* policy,
        IntegrationDetail::CoordinatedAccuracyCandidate* coordinated = nullptr) const;

    //! \brief Certify native local accuracy before ordinary interval composition.
    ValidatedIntegrationStep _interval_equation_step(
        const ValidatedIntegrationRequest& request, ValidatedIntegrationRequest numerical,
        const ValidatedVectorMultivariateFunctionPatch* conditioning,
        IntegrationDetail::CoordinatedAccuracyCandidate* coordinated) const;

    //! \brief Compose a native interval inclusion without charging inherited or intrinsic input error.
    ValidatedIntegrationStep _interval_inclusion_step(
        const ValidatedIntegrationRequest& numerical,
        const ValidatedVectorMultivariateFunctionPatch& previous,
        const ValidatedVectorMultivariateFunctionPatch* conditioning,
        IntegrationDetail::CoordinatedAccuracyCandidate* coordinated,
        const PreconditionedState* frame = nullptr,
        ValidatedVectorMultivariateFunctionPatch* fresh_endpoint = nullptr) const;

    //! \brief Common ordinary symbolic numerical solve, composition and accuracy retry transaction.
    ValidatedIntegrationStep _symbolic_numerical_step(
        const ValidatedIntegrationRequest& request, ValidatedIntegrationRequest numerical,
        const SymbolicTaylorState& previous,
        const ValidatedVectorMultivariateFunctionPatch* conditioning,
        IntegrationDetail::CoordinatedAccuracyCandidate* coordinated) const;

    //! \brief Common affine orchestration with optional coordinated native accuracy.
    ValidatedIntegrationStep _affine_step(
        const ValidatedIntegrationRequest& request, const SymbolicRemainderPolicy* policy,
        IntegrationDetail::CoordinatedAccuracyCandidate* coordinated = nullptr,
        const FloatMP* native_limit = nullptr) const;

    //! \brief Common affine preparation and completion, parameterized by arithmetic.
    template<class Raw>
    ValidatedIntegrationStep _affine_step_native(
        const ValidatedIntegrationRequest& request, const SymbolicRemainderPolicy* policy,
        IntegrationDetail::PreparedAccuracyCandidate<Raw>* coordinated,
        const Raw* native_limit) const;

    //! \brief Reject directional rows or inherited evidence in incompatible arithmetic.
    Void _validate_directional_request(const ValidatedIntegrationRequest&, const FloatMP* native_limit = nullptr) const;

    //! \brief Check precision compatibility before any numerical generation.
    Void _validate_step_precision(const ValidatedIntegrationRequest&, const FloatMP* native_limit = nullptr) const;

    Void _attach_directional_continuation(
        const ValidatedIntegrationRequest& request, ValidatedIntegrationStep& result,
        const SymbolicTaylorState* symbolic_initial = nullptr) const;

    template<class Raw>
    Void _attach_native_directional_continuation(
        const ValidatedIntegrationRequest& request, ValidatedIntegrationStep& result,
        typename Raw::PrecisionType precision, const SymbolicRemainderPolicy::Function<Raw>* symbolic_initial) const;

    //! \brief Transitional internal qualification gate; not a public policy.
    friend struct IntegrationDetail::NumericalProducerTestAccess;
    bool _qualify_numerical_producer = false;
    ValidatedIntegrationStep _accept_numerical_producer(const IntegrationDetail::PreparedNumericalStep& prepared,
        const std::function<bool(ValidatedIntegrationStep&)>& complete = {},
        const std::function<bool(ValidatedIntegrationStep&, const IntegrationDetail::NativeParameterFreshEvidence&)>& complete_fresh = {},
        IntegrationDetail::CoordinatedAccuracyCandidate* coordinated = nullptr,
        const std::function<std::optional<IntegrationDetail::PreparedFlowBounds>(const StepSizeType&)>& prepare_bound = {}) const;

    //! \brief Native MP acceptance with the same scoped completion contract as DP.
    ValidatedIntegrationStep _accept_mp_producer(const IntegrationDetail::PreparedNumericalStep& prepared,
        const FloatMP& native_limit,
        const std::function<bool(ValidatedIntegrationStep&,
            const IntegrationDetail::TypedNativeParameterFreshEvidence<FloatMP>&)>& complete_fresh = {},
        const std::function<std::optional<IntegrationDetail::TypedPreparedFlowBounds<FloatMP>>(
            const StepSizeType&)>& prepare_bound = {},
        const IntegrationDetail::TypedNativeLocalAccuracyProposal<FloatMP>* proposal = nullptr,
        IntegrationDetail::TypedNativeCoordinatedAccuracyCandidate<FloatMP>* coordinated = nullptr) const;

    //! \brief Shared method, affine configuration and caller retry floor.
    StepSizeType _affine_numerical_retry_floor(const StepSizeType& method_floor) const;

    //! \brief Common typed producer transaction, with attempt-local assembly observations.
    //! \details The producer holder is borrowed so a completion restart may replace
    //! the producer without invalidating the generation or certification callbacks.
    template<class Raw, class Producer, class Generate, class BeforeAssembly, class AfterAssembly>
    ValidatedIntegrationStep _accept_prepared_producer(
        const IntegrationDetail::PreparedNumericalStep& prepared, Producer& producer,
        const StepSizeType& minimum, const std::type_identity_t<std::optional<Raw>>& limit,
        Generate&& generate, BeforeAssembly&& before_assembly, AfterAssembly&& after_assembly,
        const std::function<bool(ValidatedIntegrationStep&)>& complete = {},
        const std::optional<ParameterPartition>* inherited_geometry = nullptr,
        const std::type_identity_t<std::function<bool(ValidatedIntegrationStep&, const IntegrationDetail::TypedNativeParameterFreshEvidence<Raw>&)>>& complete_fresh = {},
        const std::type_identity_t<IntegrationDetail::TypedNativeParameterRestartPolicy<Raw>>* restart_policy = nullptr) const;

    std::optional<StepSizeType> _numerical_retry_floor;
    SizeType _numerical_partition_depth = 0u;
    ParameterPartitionPolicy _numerical_partition_policy = DEFAULT_PARAMETER_PARTITION_POLICY;
    bool _directional_continuation_enabled = false;
    std::optional<Matrix<FloatDPBounds>> _directional_directions;
    std::optional<Matrix<FloatMPBounds>> _native_directional_directions;
    struct AffineConfiguration {
        AffinePreconditioningStrategy strategy;
        std::variant<ExactDouble, FloatMP> physical_maximum_error;
        MinimumStepSize minimum_step;
    };
    ValidatedFunctionPatchFactory _function_factory;
    bool _native_taylor_factory = false;
    bool _explicit_native_mp_factory = false; // Distinguish the new MP setter from legacy external factories.
    RemainderPolicy _remainder_policy = IntervalRemainderPolicy{};
    ReconditioningStrategy _reconditioning_strategy = DEFAULT_RECONDITIONING_STRATEGY;
    std::optional<AffineConfiguration> _affine_configuration;
    std::shared_ptr<const BounderInterface> _affine_bounder_override;
    AffineBoundingCoordinates _affine_bounding_coordinates = AffineBoundingCoordinates::NATIVE;
    AffineEndpointEvaluation _affine_endpoint_evaluation = AffineEndpointEvaluation::NATIVE_ENDPOINT;
};

} // namespace Ariadne

#endif // ARIADNE_INTEGRATOR_BASE_HPP
