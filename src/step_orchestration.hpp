/***************************************************************************
 *            src/step_orchestration.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file src/step_orchestration.hpp
 *  @brief Private shared interval and affine orchestration boundaries.
 */

#ifndef ARIADNE_INTEGRATION_STEP_ORCHESTRATION_HPP
#define ARIADNE_INTEGRATION_STEP_ORCHESTRATION_HPP

#include <optional>
#include <stdexcept>

#include "function/symbolic_function.hpp"
#include "integration/multifunction_integrator.hpp"
#include "integration/preconditioning.hpp"
#include "integration/validated_integration_step.hpp"

namespace Ariadne::IntegrationDetail::StepOrchestration {

ValidatedIntegrationStep compose_interval_flow_step(
    const ValidatedIntegrationStep& local,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated = nullptr,
    const PreconditionedState* frame = nullptr,
    const ValidatedIntegrationStep* native_local = nullptr,
    const ValidatedVectorMultivariateFunctionPatch* conditioning = nullptr);

ValidatedVectorMultivariateFunctionPatch physical_flow_patch(
    const ValidatedVectorMultivariateFunctionPatch& local,
    const PreconditionedState& previous,
    const ValidatedFunctionPatchFactory& factory);

void restore_carried_stationary_components(
    ValidatedVectorMultivariateFunctionPatch& patch,
    const Vector<Bool>& stationary,
    const PreconditionedState& previous);

ValidatedVectorMultivariateFunction conditioned_equation_field(
    const ValidatedVectorMultivariateFunction& field, SizeType n, SizeType parameter_count);

//! \brief The joined carried clock/parameter map and its certified numerical box.
//! \details Retain the joint map for composition; the box only supplies local
//! numerical coordinates. Symbolic and interval range extraction stay distinct.
struct ConditioningChart {
    ValidatedVectorMultivariateFunctionPatch mapping;
    ExactBoxType domain;
};

ConditioningChart prepare_conditioning(
    const ValidatedScalarMultivariateFunctionPatch& initial_clock,
    const ValidatedVectorMultivariateFunctionPatch& parameters,
    bool symbolic);

ValidatedIntegrationStep compose_conditioned_flow(
    const ValidatedIntegrationStep& local,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    const ValidatedVectorMultivariateFunctionPatch& conditioning,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated = nullptr,
    const PreconditionedState* frame = nullptr,
    const ValidatedIntegrationStep* native_local = nullptr);

ValidatedVectorMultivariateFunctionPatch compose_interval_inclusion_branch(
    const ValidatedVectorMultivariateFunctionPatch& physical_outer,
    const ValidatedVectorMultivariateFunctionPatch& native_outer,
    const ValidatedVectorMultivariateFunctionPatch& previous,
    const ExactBoxType& parameters, const std::optional<SizeType>& time,
    const ValidatedVectorMultivariateFunctionPatch* conditioning,
    IntegrationDetail::CoordinatedAccuracyCandidate* coordinated,
    const PreconditionedState* frame = nullptr);

// Re-express a timed inclusion as F(x,elapsed+clock,p). The clock
// and p are fixed conditioning coordinates, not new free inputs.
// Delegate the box extension to the original physical multifunction.
class ClockedTimedInclusion final : public ValidatedTimedBoxMultifunctionInterface,
                                    public TimedInclusionIntegratorFieldProvider {
    const ValidatedTimedBoxMultifunctionInterface& _field;
    BoxDomainType _conditioning;
    IntervalDomainType _elapsed;

  public:
    ClockedTimedInclusion(const ValidatedTimedBoxMultifunctionInterface& field,
                          const BoxDomainType& conditioning, const StepSizeType& duration)
        : _field(field), _conditioning(conditioning), _elapsed(0u, duration) {
        const SizeType np = field.parameter_domain().dimension();
        if (conditioning.dimension() != np + 1u || conditioning.is_empty() ||
            !conditioning.is_bounded() || !(duration > StepSizeType(0u)) ||
            !definitely(subset(UpperIntervalType(conditioning[0u]) + UpperIntervalType(_elapsed),
                               field.time_domain())) ||
            !definitely(subset(conditioning[range(1u, np + 1u)], field.parameter_domain()))) {
            throw std::invalid_argument("Correlated inclusion conditioning exceeds field domain");
        }
    }

    SizeType argument_size() const override { return _field.argument_size(); }
    SizeType result_size() const override { return _field.result_size(); }
    BoxDomainType domain() const override { return _field.domain(); }
    IntervalDomainType time_domain() const override { return _elapsed; }
    BoxDomainType parameter_domain() const override { return _conditioning; }

    UpperBoxType evaluate(const UpperBoxType& states, const UpperIntervalType& elapsed,
                          const UpperBoxType& conditioning) const override {
        if (conditioning.dimension() != _conditioning.dimension() ||
            !definitely(subset(elapsed, _elapsed)) ||
            !definitely(subset(conditioning, _conditioning))) {
            throw std::invalid_argument("Elapsed inclusion evaluation outside conditioning domain");
        }
        // The carried clock is always present, but the physical parameter
        // space may be zero-dimensional. The generator constructor of
        // Vector requires a nonzero size.
        UpperBoxType parameters(conditioning.dimension() - 1u);
        for (SizeType j = 0u; j != parameters.dimension(); ++j) {
            parameters[j] = conditioning[j + 1u];
        }
        return _field.evaluate(states, elapsed + conditioning[0u], parameters);
    }

    InclusionIntegratorFieldData timed_inclusion_integrator_field() const override {
        const auto* provider = dynamic_cast<const TimedInclusionIntegratorFieldProvider*>(&_field);
        if (!provider) {
            throw std::invalid_argument("Original timed inclusion lacks structured field data");
        }
        const auto data = provider->timed_inclusion_integrator_field();
        const SizeType n = argument_size();
        const SizeType arity = n + _conditioning.dimension() + data.inputs.dimension();
        if (data.field.argument_size() != arity || data.field.result_size() != result_size()) {
            throw std::invalid_argument("Invalid original timed inclusion field data");
        }
        const Vector<EffectiveFormula> arguments(arity, [&](SizeType i) {
            if (i == n) {
                return EffectiveFormula::coordinate(n) + EffectiveFormula::coordinate(n + 1u);
            }
            return EffectiveFormula::coordinate(i < n ? i : i + 1u);
        });
        return InclusionIntegratorFieldData{
            EffectiveVectorMultivariateFunction(
                EffectiveVectorMultivariateFormulaFunction(arity + 1u, data.field(arguments))),
            data.inputs};
    }
};

} // namespace Ariadne::IntegrationDetail::StepOrchestration

#endif
